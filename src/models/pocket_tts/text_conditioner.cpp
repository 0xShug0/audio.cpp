#include "engine/models/pocket_tts/text_conditioner.h"

#include "engine/framework/debug/profiler.h"
#include "engine/framework/debug/trace.h"
#include "engine/models/pocket_tts/assets.h"
#include "graph_common.h"
#include "unicode.h"
#include "prompt_text.h"
#include "engine/framework/text/codepoints.h"
#include "engine/framework/text/preparation.h"
#include "engine/framework/io/text.h"
#include <algorithm>
#include <cctype>
#include <iterator>
#include <stdexcept>
#include <string_view>
#include <unordered_set>
#include <utility>

namespace engine::models::pocket_tts {
namespace {

// Combining marks Unicode counts as Alphabetic in the scripts the Phonon checkpoints speak
// (Unicode 15.1): Devanagari vowel signs end "नमस्ते", Arabic harakat end "مرحباً". The
// virama, the nukta, Latin accents and the kana voicing marks are not Alphabetic.
constexpr engine::text::CodepointRange kAlphabeticMarks[] = {
    {0x0345, 0x0345}, {0x0363, 0x036F}, {0x0610, 0x061A}, {0x064B, 0x0657}, {0x0659, 0x065F},
    {0x0670, 0x0670}, {0x06D6, 0x06DC}, {0x06E1, 0x06E4}, {0x06E7, 0x06E8}, {0x06ED, 0x06ED},
    {0x08D4, 0x08DF}, {0x08E3, 0x08E9}, {0x08F0, 0x08FF}, {0x0900, 0x0903}, {0x093A, 0x093B},
    {0x093E, 0x094C}, {0x094E, 0x094F}, {0x0955, 0x0957}, {0x0962, 0x0963},
};

// The scripts Gradium's full_stop ends with "。": kana, ideographs and halfwidth katakana.
// The last range is the Supplementary Ideographic Plane, extension B to the compatibility
// supplement.
constexpr engine::text::CodepointRange kHalfwidthKatakana{0xFF66, 0xFF9F};
constexpr engine::text::CodepointRange kIdeographicStopScripts[] = {
    engine::text::kana,
    engine::text::cjk_extension_a_block,
    engine::text::cjk_unified_ideographs_block,
    engine::text::cjk_compatibility_ideographs_block,
    kHalfwidthKatakana,
    {engine::text::cjk_extension_b_block.first, engine::text::cjk_compatibility_ideographs_supplement_block.last},
};

constexpr char32_t kIdeographicFullStop = U'。';

template <size_t N>
bool in_ranges(uint32_t value, const engine::text::CodepointRange (&ranges)[N]) {
    return std::any_of(std::begin(ranges), std::end(ranges), [value](const engine::text::CodepointRange & range) {
        return range.contains(value);
    });
}

// Rust's char::is_alphanumeric(), which Gradium's runtime tests the last character with:
// letters and numbers of every script, plus the Alphabetic combining marks above.
bool is_alphanumeric(uint32_t value) {
    return engine::text::is_unicode_letter(value) || engine::text::is_unicode_number(value) ||
        in_ranges(value, kAlphabeticMarks);
}

// Gradium's full_stop: the full stop of the script `value` is written in, "。" after kana and
// ideographs, the danda after Devanagari, "." otherwise.
char32_t full_stop(uint32_t value) {
    if (engine::text::devanagari_block.contains(value)) {
        return U'।';
    }
    if (in_ranges(value, kIdeographicStopScripts)) {
        return kIdeographicFullStop;
    }
    return U'.';
}

// Gradium Phonon Japanese (space_chars): the checkpoints were trained on text with one space
// between characters. Runs of ASCII letters and digits stay whole, as does a point or comma
// between two digits ("2.5", "1,500"), and a text that ends on a character gets a spaced "。".
std::u32string space_characters(std::u32string_view text) {
    const auto digit_at = [text](size_t index) { return index < text.size() && engine::text::is_ascii_digit(text[index]); };
    std::u32string out;
    bool run = false;
    char32_t last = 0;
    for (size_t i = 0; i < text.size(); ++i) {
        const char32_t value = text[i];
        if (engine::text::is_unicode_whitespace(value)) {
            run = false;
            continue;
        }
        const bool ascii_alnum = engine::text::is_ascii_alnum(value);
        const bool inner_point = (value == U'.' || value == U',') && i > 0 && digit_at(i - 1) && digit_at(i + 1);
        const bool joins = run && (ascii_alnum || inner_point);
        if (!joins && !out.empty()) {
            out.push_back(U' ');
        }
        out.push_back(value);
        run = joins || ascii_alnum;
        last = value;
    }
    if (!out.empty() && is_alphanumeric(last)) {
        out += U' ';
        out += kIdeographicFullStop;
    }
    return out;
}

// Gradium Phonon (prepare_text_prompt): a final letter or digit gets the full stop of its
// script, any other ending is kept. Text spaced one character at a time, as Japanese is,
// keeps its "。" spaced too.
void end_after_letter_or_digit(std::u32string & text) {
    const char32_t last = text.back();
    if (!is_alphanumeric(last)) {
        return;
    }
    const char32_t stop = full_stop(last);
    if (stop == kIdeographicFullStop && text.size() > 1 && text[text.size() - 2] == U' ') {
        text.push_back(U' ');
    }
    text.push_back(stop);
}

std::u32string prepare_unpadded_prompt(
    const PocketTTSModelConfig & config,
    const std::string & text,
    PromptPunctuation punctuation) {
    namespace prep = engine::text::normalization;
    // Gradium Phonon (prepare_text_prompt, split_whitespace().join(" ")): every whitespace run,
    // line breaks included, becomes one space, and both edges are trimmed.
    const std::string input = punctuation == PromptPunctuation::LetterOrDigit
        ? prep::prepare_text(text, {prep::UnicodeForm::Preserve, prep::Whitespace::Collapse})
        : text;
    auto prepared = prompt_text::prepare_prompt(input, config.replace_characters, config.remove_semicolons);
    if (config.space_characters) {
        prepared = space_characters(prepared);
    }
    if (prepared.empty()) {
        throw std::runtime_error("PocketTTS text prompt cannot be empty");
    }
    if (config.capitalize_first_letter) {
        if (punctuation == PromptPunctuation::PocketTTS) {
            prompt_text::capitalize(prepared);
        } else {
            // Preserve Phonon's existing Latin and monotonic Greek initials. Expanding
            // the repertoire changes the checkpoint's input tokens, including Japanese.
            const auto c = prepared.front();
            if (engine::text::ascii_lower.contains(c) || (c >= 0xE0 && c <= 0x137) ||
                (c >= 0x139 && c <= 0x148) || (c >= 0x14A && c <= 0x17E) ||
                c == 0x390 || (c >= 0x3AC && c <= 0x3CE)) {
                prepared.replace(0, 1, prep::uppercase_initial(c));
            }
        }
    }
    if (config.append_terminal_punctuation) {
        if (punctuation == PromptPunctuation::PocketTTS) {
            prompt_text::ensure_terminal_punctuation(prepared);
        } else {
            end_after_letter_or_digit(prepared);
        }
    }
    return prepared;
}

}  // namespace

std::string prepare_prompt_text(
    const PocketTTSModelConfig & config,
    const std::string & text,
    PromptPunctuation punctuation,
    bool * short_prompt) {
    const auto prepared = prepare_unpadded_prompt(config, text, punctuation);
    return prompt_text::finish_prompt(prepared, config.pad_with_spaces_for_short_inputs, short_prompt);
}

namespace {

std::vector<float> gather_token_embeddings(
    const assets::TensorDataF32 & embedding_table,
    const std::vector<int32_t> & tokens,
    int64_t hidden_size) {
    if (embedding_table.shape.rank != 2 || embedding_table.shape.dims[1] != hidden_size) {
        throw std::runtime_error("PocketTTS embedding table must have shape [vocab, hidden_size]");
    }
    const int64_t vocab = embedding_table.shape.dims[0];
    const int64_t dim = embedding_table.shape.dims[1];

    std::vector<float> output(static_cast<size_t>(tokens.size() * dim));
    for (size_t token_index = 0; token_index < tokens.size(); ++token_index) {
        const int32_t token = tokens[token_index];
        if (token < 0 || token >= vocab) {
            throw std::runtime_error("PocketTTS token id is out of range for embedding table");
        }
        const size_t src_offset = static_cast<size_t>(token) * static_cast<size_t>(dim);
        const size_t dst_offset = token_index * static_cast<size_t>(dim);
        std::copy_n(
            embedding_table.values.begin() + static_cast<ptrdiff_t>(src_offset),
            static_cast<size_t>(dim),
            output.begin() + static_cast<ptrdiff_t>(dst_offset));
    }
    return output;
}

// Token ids of `symbols` minus the first one, exactly as the reference builds its boundary
// sets: SentencePiece prefixes the string with its word marker, and only the ids that
// follow it stand for the punctuation.
std::unordered_set<int32_t> boundary_token_ids(
    const std::vector<tokenizers::SentencePiecePiece> & pieces,
    const std::string & symbols) {
    const std::vector<int32_t> ids = tokenizers::tokenize_sentencepiece(pieces, symbols);
    std::unordered_set<int32_t> out;
    for (size_t i = 1; i < ids.size(); ++i) {
        out.insert(ids[i]);
    }
    return out;
}

// The sentence marks Gradium's runtime splits on besides ".!...?": "。！？" in Japanese and
// Chinese, the danda in Hindi and the question mark in Arabic. A token ends a sentence when its
// piece, without the word marker, is one of them; a tokenizer without such a piece has none.
std::unordered_set<int32_t> script_sentence_end_ids(const std::vector<tokenizers::SentencePiecePiece> & pieces) {
    static const std::string kMarks[] = {"。", "！", "？", "।", "؟"};
    static const std::string kWordMarker = "▁";
    std::unordered_set<int32_t> out;
    for (const auto & piece : pieces) {
        if (piece.type != tokenizers::SentencePieceType::Normal && piece.type != tokenizers::SentencePieceType::UserDefined) {
            continue;
        }
        std::string_view value = piece.text;
        while (value.substr(0, kWordMarker.size()) == kWordMarker) {
            value.remove_prefix(kWordMarker.size());
        }
        if (std::find(std::begin(kMarks), std::end(kMarks), value) != std::end(kMarks)) {
            out.insert(piece.id);
        }
    }
    return out;
}

std::string decode_range(
    const std::vector<tokenizers::SentencePiecePiece> & pieces,
    const std::vector<int32_t> & tokens,
    size_t begin,
    size_t end) {
    return tokenizers::decode_sentencepiece(
        pieces,
        std::vector<int32_t>(
            tokens.begin() + static_cast<ptrdiff_t>(begin),
            tokens.begin() + static_cast<ptrdiff_t>(end)));
}

// "3.5": a period between two digits does not end a sentence.
bool is_decimal_period_boundary(
    const std::vector<tokenizers::SentencePiecePiece> & pieces,
    const std::vector<int32_t> & tokens,
    size_t segment_start) {
    const std::string prefix = decode_range(pieces, tokens, 0, segment_start);
    const std::string suffix = decode_range(pieces, tokens, segment_start, tokens.size());
    return prefix.size() >= 2 && prefix.back() == '.' &&
        std::isdigit(static_cast<unsigned char>(prefix[prefix.size() - 2])) != 0 && !suffix.empty() &&
        std::isdigit(static_cast<unsigned char>(suffix.front())) != 0;
}

// Python's str.isalnum(), from the Unicode letter and number tables.
bool is_alnum(uint32_t value) {
    const unicode_cpt_flags flags = unicode_cpt_flags_from_cpt(value);
    return flags.is_letter || flags.is_number;
}

// The reference's _is_inner_punctuation: the punctuation before `segment_start` ends no
// sentence or clause when a letter or digit follows it without a space ("3.14", "3,14",
// "1,000", "4 p.m.", "www.kyutai.org", "jo@icloud.com"), or when it ends a title before a
// name ("Dr. Miller", "e.g. this"). Only the tokens next to the boundary are decoded. The
// period is decoded with the next token, which keeps the space in "I counted to 3. 14 people
// were there.": there the period ends a sentence.
bool is_inner_punctuation(
    const std::vector<tokenizers::SentencePiecePiece> & pieces,
    const std::vector<int32_t> & tokens,
    size_t segment_start) {
    const auto around = text::utf8_to_utf32(decode_range(pieces, tokens, segment_start - 1, segment_start + 1));
    if (around.size() > 1 && is_alnum(around[1])) {
        return true;
    }
    // The first word of the window may be cut, unless the window starts the text.
    const size_t window_start = segment_start >= 6 ? segment_start - 6 : 0;
    const auto window = text::utf8_to_utf32(decode_range(pieces, tokens, window_start, segment_start));
    std::vector<std::u32string> words(1);
    for (const auto character : window) {
        if (!text::is_extended_whitespace(character)) words.back().push_back(character);
        else if (!words.back().empty()) words.emplace_back();
    }
    if (words.back().empty()) words.pop_back();
    static constexpr std::u32string_view titles[] = {U"Mr.", U"Mrs.", U"Ms.", U"Dr.", U"Prof.", U"Rev.", U"vs.", U"e.g.", U"i.e."};
    return !words.empty() && (words.size() > 1 || window_start == 0) &&
        std::find(std::begin(titles), std::end(titles), std::u32string_view(words.back())) != std::end(titles);
}

// The reference's _ENDS_WITH_DECIMAL_NUMBER, r"\d[.,]\d+\W*$": text that ends on a decimal
// number, as in "... a fee of $822.95,", "... is 3.14." or "... de 822,95 €,". `\d` is an
// ASCII digit here.
bool ends_with_decimal_number(const std::string & text) {
    const auto characters = text::utf8_to_utf32(text);
    size_t end = characters.size();
    while (end > 0 && characters[end - 1] != U'_' && !is_alnum(characters[end - 1])) --end;
    size_t digits = end;
    while (digits > 0 && text::is_ascii_digit(characters[digits - 1])) --digits;
    return digits < end && digits >= 2 && (characters[digits - 1] == U'.' || characters[digits - 1] == U',') &&
        text::is_ascii_digit(characters[digits - 2]);
}

bool is_closer(uint32_t value) {
    return value == '"' || value == '\'' || value == 0x201D || value == 0x2019 || value == ')' || value == ']' ||
        value == 0x00BB;
}

// The reference's _skip_closers: where the segment that starts at `segment_start` really starts,
// after the closing quotes and brackets that directly follow the punctuation ("“Stop.”",
// "(quietly.)"), so that they stay with their sentence. A curly quote is several byte tokens
// that decode to U+FFFD on their own, so the start only moves past complete closers. A closer
// after a space opens the next sentence and is left alone.
size_t skip_closers(
    const std::vector<tokenizers::SentencePiecePiece> & pieces,
    const std::vector<int32_t> & tokens,
    size_t segment_start) {
    const std::string punctuation = decode_range(pieces, tokens, segment_start - 1, segment_start);
    size_t start = segment_start;
    const size_t stop = std::min(tokens.size(), segment_start + 8);
    for (size_t end = segment_start + 1; end <= stop; ++end) {
        const std::string window = decode_range(pieces, tokens, segment_start - 1, end);
        if (window.size() <= punctuation.size() || window.compare(0, punctuation.size(), punctuation) != 0) {
            break;
        }
        bool closers_only = true;
        bool partial = false;
        for (const auto character : text::utf8_to_utf32(std::string_view(window).substr(punctuation.size()))) {
            if (character == 0xFFFD) partial = true;
            else if (!is_closer(character)) {
                closers_only = false;
                break;
            }
        }
        if (!closers_only) {
            break;
        }
        if (!partial) {
            start = end;
        }
    }
    return start;
}

// Which boundary tokens do not end a segment.
enum class InnerPunctuation {
    None,
    DecimalPeriod,  // a period between two digits
    PocketTTS,      // is_inner_punctuation
};

// A segment starts at the first token that is not a boundary token after a run of boundary
// tokens, or past the closers right after them when `closers_stay` is set. Returns
// [0, starts..., size], so consecutive pairs are the segments.
std::vector<size_t> find_boundary_indices(
    const std::vector<int32_t> & tokens,
    const std::unordered_set<int32_t> & boundary_ids,
    const std::vector<tokenizers::SentencePiecePiece> & pieces,
    InnerPunctuation inner,
    bool closers_stay) {
    std::vector<size_t> indices{0};
    bool previous_was_boundary = false;
    for (size_t index = 0; index < tokens.size(); ++index) {
        if (boundary_ids.count(tokens[index]) != 0) {
            previous_was_boundary = true;
            continue;
        }
        if (previous_was_boundary &&
            !(inner == InnerPunctuation::DecimalPeriod && is_decimal_period_boundary(pieces, tokens, index)) &&
            !(inner == InnerPunctuation::PocketTTS && is_inner_punctuation(pieces, tokens, index))) {
            const size_t start = closers_stay ? skip_closers(pieces, tokens, index) : index;
            if (start < tokens.size()) {
                indices.push_back(start);
            }
        }
        previous_was_boundary = false;
    }
    indices.push_back(tokens.size());
    return indices;
}

struct TextSegment {
    int64_t token_count = 0;
    std::string text;
};

std::vector<TextSegment> segments_from_boundaries(
    const std::vector<tokenizers::SentencePiecePiece> & pieces,
    const std::vector<int32_t> & tokens,
    const std::vector<size_t> & boundaries) {
    std::vector<TextSegment> segments;
    for (size_t i = 0; i + 1 < boundaries.size(); ++i) {
        segments.push_back(TextSegment{
            static_cast<int64_t>(boundaries[i + 1] - boundaries[i]),
            decode_range(pieces, tokens, boundaries[i], boundaries[i + 1]),
        });
    }
    return segments;
}

PromptPunctuation prompt_punctuation(const models::pocket_tts::PocketTTSAssets & manifest) {
    return manifest.impl != nullptr ? manifest.impl->prompt_punctuation : PromptPunctuation::PocketTTS;
}

}  // namespace

TextConditioner::TextConditioner(TextConditionerConfig config) : config_(config) {}

TextConditioningResult TextConditioner::prepare(
    const models::pocket_tts::PocketTTSAssets & manifest,
    const models::pocket_tts::PocketTTSHostWeights & weights,
    const std::string & text) const {
    TextConditioningResult result;
    const double prepare_ms = engine::debug::measure_ms([&]() {
        result.prepared_text = prepare_prompt_text(manifest.model_config, text, prompt_punctuation(manifest), &result.short_prompt);
        if (manifest.tokenizer_pieces.empty()) {
            throw std::runtime_error("PocketTTS tokenizer pieces are not loaded");
        }
        result.tokens = tokenizers::tokenize_sentencepiece(manifest.tokenizer_pieces, result.prepared_text);
        const auto & embedding_table = weights.conditioner_embedding_table;
        result.text_embeddings = gather_token_embeddings(embedding_table, result.tokens, config_.hidden_size);
    });
    engine::debug::timing_log_scalar("pocket_tts.text.prepare_ms", prepare_ms);
    return result;
}

std::string TextConditioner::apply_replace_characters(
    const models::pocket_tts::PocketTTSAssets & manifest,
    const std::string & text) const {
    const auto & replace_characters = manifest.model_config.replace_characters;
    if (replace_characters.empty()) return text;
    return text::utf32_to_utf8(prompt_text::prepare_prompt(text, replace_characters, false));
}

std::vector<std::string> TextConditioner::split_into_sentence_chunks(
    const models::pocket_tts::PocketTTSAssets & manifest,
    const std::string & text,
    int64_t max_tokens) const {
    if (manifest.tokenizer_pieces.empty()) {
        throw std::runtime_error("PocketTTS tokenizer pieces are not loaded");
    }
    if (max_tokens <= 0) {
        throw std::runtime_error("PocketTTS max_tokens must be positive");
    }
    const auto & pieces = manifest.tokenizer_pieces;
    const auto prepared = text::utf32_to_utf8(prepare_unpadded_prompt(
        manifest.model_config, text, prompt_punctuation(manifest)));
    // PocketTTS follows the reference chunker. Gradium Phonon keeps the older rules: only a
    // period between two digits stays inside a sentence.
    const bool pocket_tts = prompt_punctuation(manifest) == PromptPunctuation::PocketTTS;
    const bool closers_stay = pocket_tts;
    const InnerPunctuation sentence_inner = pocket_tts ? InnerPunctuation::PocketTTS : InnerPunctuation::DecimalPeriod;
    const InnerPunctuation clause_inner = pocket_tts ? InnerPunctuation::PocketTTS : InnerPunctuation::None;
    const std::vector<int32_t> tokens = tokenizers::tokenize_sentencepiece(pieces, prepared);
    std::unordered_set<int32_t> sentence_ends = boundary_token_ids(pieces, ".!...?");
    if (!pocket_tts) {
        const std::unordered_set<int32_t> script_ends = script_sentence_end_ids(pieces);
        sentence_ends.insert(script_ends.begin(), script_ends.end());
    }
    const std::vector<TextSegment> sentences = segments_from_boundaries(
        pieces,
        tokens,
        find_boundary_indices(tokens, sentence_ends, pieces, sentence_inner, closers_stay));

    // A sentence longer than the budget is split again on commas, semicolons and colons,
    // which keeps the model from skipping words at the end of an overlong chunk.
    const std::unordered_set<int32_t> fallback_ids = boundary_token_ids(pieces, ",;:");
    std::vector<TextSegment> refined;
    for (const TextSegment & sentence : sentences) {
        if (sentence.token_count <= max_tokens) {
            refined.push_back(sentence);
            continue;
        }
        const std::vector<int32_t> sub_tokens =
            tokenizers::tokenize_sentencepiece(pieces, io::trim_ascii_whitespace(sentence.text));
        std::vector<TextSegment> parts = segments_from_boundaries(
            pieces,
            sub_tokens,
            find_boundary_indices(sub_tokens, fallback_ids, pieces, clause_inner, closers_stay));
        if (parts.size() > 1) {
            refined.insert(refined.end(), parts.begin(), parts.end());
        } else {
            refined.push_back(sentence);
        }
    }

    // As in the reference, a segment that ends on a decimal number stays with the next one,
    // even past the budget: "... $822.95," would become the chunk "... $822.95." and the model
    // takes the decimal point for the end of the sentence, stopping before the decimals.
    if (pocket_tts) {
        std::vector<TextSegment> glued;
        for (TextSegment & segment : refined) {
            if (glued.empty() || !ends_with_decimal_number(glued.back().text)) {
                glued.push_back(std::move(segment));
                continue;
            }
            std::string & previous = glued.back().text;
            while (!previous.empty() && std::isspace(static_cast<unsigned char>(previous.back()))) {
                previous.pop_back();
            }
            previous += " " + io::trim_ascii_whitespace(segment.text);
            glued.back().token_count += segment.token_count;
        }
        refined = std::move(glued);
    }

    std::vector<std::string> chunks;
    std::string current;
    int64_t current_tokens = 0;
    for (const TextSegment & segment : refined) {
        if (current.empty()) {
            current = segment.text;
            current_tokens = segment.token_count;
            continue;
        }
        if (current_tokens + segment.token_count > max_tokens) {
            chunks.push_back(io::trim_ascii_whitespace(current));
            current = segment.text;
            current_tokens = segment.token_count;
        } else {
            current += " " + segment.text;
            current_tokens += segment.token_count;
        }
    }
    if (!current.empty()) {
        chunks.push_back(io::trim_ascii_whitespace(current));
    }
    return chunks;
}

}  // namespace engine::models::pocket_tts
