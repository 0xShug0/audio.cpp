#include "engine/models/pocket_tts/text_conditioner.h"

#include "engine/framework/debug/profiler.h"
#include "engine/framework/debug/trace.h"
#include "engine/models/pocket_tts/assets.h"
#include "graph_common.h"
#include "unicode.h"
#include "prompt_text.h"
#include "engine/framework/text/codepoints.h"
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

// The reference works on Python str, where "é".isalnum() is true. Testing the last BYTE of
// a UTF-8 string instead left every sentence ending in an accented letter without its
// final period ("C'est réglé"). Covers ASCII plus the Latin-1 Supplement and Latin
// Extended-A/B letters used by every Pocket TTS language; other scripts keep the byte rule.
bool is_letter_or_digit(uint32_t value) {
    if (value < 0x80) {
        return std::isalnum(static_cast<int>(value)) != 0;
    }
    return value >= 0x00C0 && value <= 0x024F && value != 0x00D7 && value != 0x00F7;
}

// str.upper() of a lowercase modern (monotonic) Greek letter, or an empty sequence when it has none.
// ΐ and ΰ have no precomposed capital: Python spells them as three code points.
std::u32string greek_uppercase(uint32_t value) {
    if (value == 0x0390) {
        return {0x0399, 0x0308, 0x0301};
    }
    if (value == 0x03B0) {
        return {0x03A5, 0x0308, 0x0301};
    }
    if (value == 0x03C2) {
        return std::u32string(1, static_cast<char32_t>(0x03A3));
    }
    if ((value >= 0x03B1 && value <= 0x03C1) || (value >= 0x03C3 && value <= 0x03CB)) {
        return std::u32string(1, static_cast<char32_t>(value - 0x20));
    }
    if (value == 0x03AC) {
        return std::u32string(1, static_cast<char32_t>(0x0386));
    }
    if (value >= 0x03AD && value <= 0x03AF) {
        return std::u32string(1, static_cast<char32_t>(value - 0x25));
    }
    if (value == 0x03CC) {
        return std::u32string(1, static_cast<char32_t>(0x038C));
    }
    if (value == 0x03CD || value == 0x03CE) {
        return std::u32string(1, static_cast<char32_t>(value - 0x3F));
    }
    return {};
}

// The characters Python's str.split() separates on (str.isspace()), so the collapse below also
// folds the no-break spaces French text puts before ":" and inside guillemets.
bool is_python_whitespace(uint32_t value) {
    return (value >= 0x09 && value <= 0x0D) || (value >= 0x1C && value <= 0x20) || value == 0x85 ||
        value == 0xA0 || value == 0x1680 || (value >= 0x2000 && value <= 0x200A) || value == 0x2028 ||
        value == 0x2029 || value == 0x202F || value == 0x205F || value == 0x3000;
}

// The reference's replace_characters step (pocket_tts prepare_text_prompt):
//     text = " ".join(text.translate(str.maketrans(replace_characters)).split())
//     text = re.sub(r"([.!?…])\s*[,;:]", r"\1", text)
// Each character is replaced once, in a single pass. Deleted quotes leave '"Hi?", she said' as
// 'Hi?, she said', which reads as a sentence end followed by a stray comma; the second step keeps
// only the sentence mark.
std::u32string translate_replace_characters(
    const std::u32string & text,
    const std::vector<std::pair<std::string, std::string>> & replace_characters) {
    std::vector<std::pair<std::u32string, std::u32string>> replacements;
    replacements.reserve(replace_characters.size());
    for (const auto & entry : replace_characters) {
        replacements.emplace_back(text::utf8_to_utf32(entry.first), text::utf8_to_utf32(entry.second));
    }
    std::u32string translated;
    translated.reserve(text.size());
    for (const auto character : text) {
        const auto replacement = std::find_if(replacements.begin(), replacements.end(), [&](const auto & entry) {
            return entry.first.size() == 1 && entry.first.front() == character;
        });
        if (replacement == replacements.end()) translated.push_back(character);
        else translated += replacement->second;
    }
    size_t written = 0;
    bool pending_space = false;
    for (const auto character : translated) {
        if (is_python_whitespace(character)) {
            pending_space = written != 0;
        } else {
            if (pending_space) translated[written++] = U' ';
            translated[written++] = character;
            pending_space = false;
        }
    }
    translated.resize(written);
    written = 0;
    for (size_t pos = 0; pos < translated.size();) {
        const auto mark = translated[pos++];
        translated[written++] = mark;
        if (mark == U'.' || mark == U'!' || mark == U'?' || mark == U'…') {
            size_t next = pos;
            while (next < translated.size() && translated[next] == U' ') ++next;
            if (next < translated.size() &&
                (translated[next] == U',' || translated[next] == U';' || translated[next] == U':')) {
                pos = next + 1;
            }
        }
    }
    translated.resize(written);
    return translated;
}

}  // namespace

std::string prepare_prompt_text(
    const PocketTTSModelConfig & config,
    std::string text,
    PromptPunctuation punctuation) {
    auto prepared = text::utf8_to_utf32(io::trim_ascii_whitespace(text));
    if (!config.replace_characters.empty()) {
        prepared = translate_replace_characters(prepared, config.replace_characters);
    }
    if (prepared.empty()) {
        throw std::runtime_error("PocketTTS text prompt cannot be empty");
    }
    size_t written = 0;
    for (auto character : prepared) {
        if (character == U'\n' || character == U'\r') character = U' ';
        if (character == U' ' && written > 0 && prepared[written - 1] == U' ') continue;
        prepared[written++] = config.remove_semicolons && character == U';' ? U',' : character;
    }
    prepared.resize(written);
    if (config.capitalize_first_letter) {
        size_t start = 0;
        while (punctuation == PromptPunctuation::PocketTTS && start + 1 < prepared.size() &&
               (prepared[start] == U'"' || prepared[start] == U'\'' || prepared[start] == U'“' ||
                prepared[start] == U'‘' || prepared[start] == U'(' || prepared[start] == U'[' || prepared[start] == U'«')) {
            ++start;
        }
        if (const auto upper = prompt_text::latin_uppercase(prepared[start]); upper != 0) {
            prepared[start] = upper;
        } else if (const auto greek = greek_uppercase(prepared[start]); !greek.empty()) {
            prepared.replace(start, 1, greek);
        }
    }
    if (config.append_terminal_punctuation) {
        if (punctuation == PromptPunctuation::PocketTTS) {
            prompt_text::ensure_terminal_punctuation(prepared);
        } else if (is_letter_or_digit(prepared.back())) {
            prepared.push_back(U'.');
        }
    }
    text = text::utf32_to_utf8(prepared);
    if (config.pad_with_spaces_for_short_inputs) {
        int words = 0;
        bool in_word = false;
        for (const char ch : text) {
            if (std::isspace(static_cast<unsigned char>(ch))) {
                if (in_word) {
                    ++words;
                    in_word = false;
                }
            } else {
                in_word = true;
            }
        }
        if (in_word) {
            ++words;
        }
        if (words < 5) {
            text = "        " + text;
        }
    }
    return text;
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
        if (!is_python_whitespace(character)) words.back().push_back(character);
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
    while (digits > 0 && characters[digits - 1] >= U'0' && characters[digits - 1] <= U'9') --digits;
    return digits < end && digits >= 2 && (characters[digits - 1] == U'.' || characters[digits - 1] == U',') &&
        characters[digits - 2] >= U'0' && characters[digits - 2] <= U'9';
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
        result.prepared_text = prepare_prompt_text(manifest.model_config, text, prompt_punctuation(manifest));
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
    return replace_characters.empty() ? text : text::utf32_to_utf8(translate_replace_characters(text::utf8_to_utf32(text), replace_characters));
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
    // Same normalization as the prompt the model will see, then stripped: the reference drops
    // the short-input padding here and adds it back chunk by chunk in prepare().
    const std::string prepared =
        io::trim_ascii_whitespace(prepare_prompt_text(manifest.model_config, text, prompt_punctuation(manifest)));
    // PocketTTS follows the reference chunker. Gradium Phonon keeps the older rules: only a
    // period between two digits stays inside a sentence.
    const bool pocket_tts = prompt_punctuation(manifest) == PromptPunctuation::PocketTTS;
    const bool closers_stay = pocket_tts;
    const InnerPunctuation sentence_inner = pocket_tts ? InnerPunctuation::PocketTTS : InnerPunctuation::DecimalPeriod;
    const InnerPunctuation clause_inner = pocket_tts ? InnerPunctuation::PocketTTS : InnerPunctuation::None;
    const std::vector<int32_t> tokens = tokenizers::tokenize_sentencepiece(pieces, prepared);
    const std::vector<TextSegment> sentences = segments_from_boundaries(
        pieces,
        tokens,
        find_boundary_indices(tokens, boundary_token_ids(pieces, ".!...?"), pieces, sentence_inner, closers_stay));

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
