#include "engine/community_models/sanotts/frontend.h"
#include "engine/framework/text/text_normalization.h"

#include "engine/framework/text/espeak_phonemizer.h"
#include "engine/framework/text/codepoints.h"
#include "engine/framework/text/unicode_normalization.h"

#include <algorithm>
#include <array>
#include <deque>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace engine::models::sanotts {
namespace {

// IPA output (0x02), tie flag (bit 7), and U+0361 COMBINING DOUBLE INVERTED
// BREVE in bits 8..23 as the tie character -- exactly the phonemes_mode
// phonemizer computes, so the E2M diphthong patterns ("a͡ɪ" -> "I") can match.
constexpr int kEspeakPhonemesIpaTie = 0x02 | (0x01 << 7) | (0x0361 << 8);
// The piperlite voices phonemize with tie=False: IPA with '_' as the phoneme
// separator in bits 8..23, exactly phonemizer's untied phonemes_mode.
constexpr int kEspeakPhonemesIpaUnderscore = 0x02 | ('_' << 8);

constexpr std::string_view kTieDefault = "͡";   // COMBINING DOUBLE INVERTED BREVE
constexpr std::string_view kTieMisaki = "^";
constexpr std::string_view kSyllabic = "̩";     // COMBINING VERTICAL LINE BELOW
constexpr std::string_view kNasal = "̃";        // COMBINING TILDE

/**
 * The frozen 62-symbol inventory, exactly as the trained package records it.
 *
 * Ids are positional and contiguous from zero; 0..2 are <pad>, <bos>, <eos>
 * and never appear in text.
 */
const std::unordered_map<std::string, int32_t> & vocabulary() {
    static const std::unordered_map<std::string, int32_t> table = [] {
        static constexpr std::array<const char *, 59> symbols = {
            " ", "!", "\"", "(", ")", ",", ".", ":", ";",
            "?", "A", "I", "O", "T", "W", "Y", "b",
            "d", "f", "h", "i", "j", "k", "l", "m",
            "n", "p", "s", "t", "u", "v", "w", "z",
            "æ", "ð", "ŋ", "ɐ", "ɑ",
            "ɔ", "ə", "ɛ", "ɜ", "ɡ",
            "ɪ", "ɹ", "ʃ", "ʊ", "ʌ",
            "ʒ", "ʤ", "ʧ", "ˈ", "ˌ",
            "θ", "ᵊ", "ᵻ", "—", "“",
            "”",
        };
        std::unordered_map<std::string, int32_t> out;
        int32_t id = 3;   // 0..2 are the specials
        for (const char * symbol : symbols) {
            out.emplace(symbol, id++);
        }
        if (out.size() + 3 != 62) {
            throw std::runtime_error("sanoTTS compiled symbol inventory is invalid");
        }
        return out;
    }();
    return table;
}

/**
 * misaki EspeakFallback's E2M rewrite, british=false.
 *
 * Order is load-bearing and matches the Python source, which sorts by
 * descending key length: "e͡ɪ" must be tried before the bare "e",
 * or every diphthong collapses to the wrong symbol.
 */
std::string apply_e2m(std::string ps) {
    static const std::array<std::pair<const char *, const char *>, 20> kE2M = {{
        {"ʔˌn̩", "ʔn"},
        {"ʔn̩", "ʔn"},
        {"a^ɪ", "I"}, {"a^ʊ", "W"}, {"d^ʒ", "ʤ"},
        {"e^ɪ", "A"}, {"t^ʃ", "ʧ"}, {"ɔ^ɪ", "Y"},
        {"ə^l", "ᵊl"},
        {"ʲo", "jo"}, {"ʲə", "jə"}, {"e", "A"}, {"ʲ", ""},
        {"ɚ", "əɹ"}, {"r", "ɹ"}, {"x", "k"}, {"ç", "k"},
        {"ɐ", "ə"}, {"ɬ", "l"}, {"̃", ""},
    }};
    // trim
    const auto not_space = [](unsigned char ch) { return std::isspace(ch) == 0; };
    ps.erase(ps.begin(), std::find_if(ps.begin(), ps.end(), not_space));
    ps.erase(std::find_if(ps.rbegin(), ps.rend(), not_space).base(), ps.end());

    for (const auto & [from, to] : kE2M) {
        ps = text::replace_all(std::move(ps), from, to);
    }
    // re.sub(r'(\S)̩', r'ᵊ\1', ps) then drop any remaining syllabic
    if (ps.find(kSyllabic) != std::string::npos) {
        auto symbols = text::utf8_to_utf32(ps);
        size_t written = 0;
        for (const auto cp : symbols) {
            if (cp != U'\u0329') {
                symbols[written++] = cp;
            } else if (written && (symbols[written - 1] > 127 ||
                       !std::isspace(static_cast<unsigned char>(symbols[written - 1])))) {
                const auto previous = symbols[written - 1];
                symbols[written - 1] = U'ᵊ';
                symbols[written++] = previous;
            }
        }
        symbols.resize(written);
        ps = text::utf32_to_utf8(symbols);
    }
    ps = text::replace_all(std::move(ps), "o^ʊ", "O");
    ps = text::replace_all(std::move(ps), "ɜːɹ", "ɜɹ");
    ps = text::replace_all(std::move(ps), "ɜː", "ɜɹ");
    ps = text::replace_all(std::move(ps), "ɪə", "iə");
    ps = text::replace_all(std::move(ps), "ː", "");
    ps = text::replace_all(std::move(ps), "o", "ɔ");        // espeak < 1.52
    ps = text::replace_all(std::move(ps), "ɾ", "T");        // version != '2.0'
    ps = text::replace_all(std::move(ps), "ʔ", "t");
    ps = text::replace_all(std::move(ps), "^", "");
    return ps;
}


// ---- phonemizer-fork punctuation preserve/restore ------------------------
//
// The reference front ends run eSpeak through phonemizer with
// preserve_punctuation=True: punctuation is cut out before phonemization and
// spliced back afterwards, so marks like "," and "." survive as tokens (the
// model was trained with them). This reproduces phonemizer's Punctuation
// class for the fixed marks and separator this model uses.

constexpr std::string_view kPunctuationMarks = "!'(),-.:;?\"";

bool is_punctuation_mark(char ch) {
    return kPunctuationMarks.find(ch) != std::string_view::npos;
}

bool is_ascii_space(char ch) {
    return std::isspace(static_cast<unsigned char>(ch)) != 0;
}

struct MarkIndex {
    std::string mark;
    char position = 'I';   // B(egin), E(nd), I(nside), A(lone)
};

/** Matches of phonemizer's (\s*[marks]+\s*)+ -- maximal runs of spaces and
 *  marks that contain at least one mark. */
std::vector<std::pair<size_t, size_t>> find_mark_runs(const std::string & line) {
    std::vector<std::pair<size_t, size_t>> runs;
    size_t i = 0;
    while (i < line.size()) {
        if (!is_ascii_space(line[i]) && !is_punctuation_mark(line[i])) {
            ++i;
            continue;
        }
        size_t end = i;
        bool has_mark = false;
        while (end < line.size() &&
               (is_ascii_space(line[end]) || is_punctuation_mark(line[end]))) {
            has_mark = has_mark || is_punctuation_mark(line[end]);
            ++end;
        }
        if (has_mark) {
            runs.emplace_back(i, end);
        }
        i = end;
    }
    return runs;
}

/** Punctuation._preserve_line: chunks without punctuation + ordered marks.
 *  Empty chunks are filtered, as Punctuation.preserve() does. */
std::pair<std::vector<std::string>, std::vector<MarkIndex>> preserve_punctuation(
    const std::string & line) {
    const auto runs = find_mark_runs(line);
    if (runs.empty()) {
        return {{line}, {}};
    }
    if (runs.size() == 1 && runs[0].first == 0 && runs[0].second == line.size()) {
        return {{}, {{line, 'A'}}};
    }
    std::vector<MarkIndex> marks;
    marks.reserve(runs.size());
    for (size_t index = 0; index < runs.size(); ++index) {
        const auto & run = runs[index];
        char position = 'I';
        if (index == 0 && run.first == 0) {
            position = 'B';
        } else if (index + 1 == runs.size() && run.second == line.size()) {
            position = 'E';
        }
        marks.push_back({line.substr(run.first, run.second - run.first), position});
    }
    // The find-first split dance, exactly as the Python does it.
    std::vector<std::string> chunks;
    std::string rest = line;
    for (const auto & mark : marks) {
        const size_t at = rest.find(mark.mark);
        if (at == std::string::npos) {
            chunks.push_back(rest);
            rest.clear();
            continue;
        }
        chunks.push_back(rest.substr(0, at));
        rest.erase(0, at + mark.mark.size());
    }
    chunks.push_back(rest);
    chunks.erase(
        std::remove_if(chunks.begin(), chunks.end(),
                       [](const std::string & chunk) { return chunk.empty(); }),
        chunks.end());
    return {std::move(chunks), std::move(marks)};
}

/** Punctuation.restore for a single line, sep.word = " ", strip = False. */
std::string restore_punctuation(
    std::vector<std::string> chunk_phonemes,
    std::vector<MarkIndex> marks) {
    std::deque<std::string> text(chunk_phonemes.begin(), chunk_phonemes.end());
    std::deque<MarkIndex> pending(marks.begin(), marks.end());
    std::vector<std::string> out;
    size_t pos = 0;
    while (!text.empty() || !pending.empty()) {
        if (pending.empty()) {
            for (auto & line : text) {
                if (line.empty() || line.back() != ' ') {
                    line.push_back(' ');
                }
                out.push_back(std::move(line));
            }
            text.clear();
        } else if (text.empty()) {
            std::string joined;
            for (const auto & mark : pending) {
                joined += mark.mark;
            }
            out.push_back(std::move(joined));
            pending.clear();
        } else if (pos == 0) {   // single line: every mark carries index 0
            const auto current = pending.front();
            pending.pop_front();
            if (!text.front().empty() && text.front().back() == ' ') {
                text.front().pop_back();
            }
            const bool mark_ends_with_sep =
                !current.mark.empty() && current.mark.back() == ' ';
            if (current.position == 'B') {
                text.front() = current.mark + text.front();
            } else if (current.position == 'E') {
                out.push_back(text.front() + current.mark + (mark_ends_with_sep ? "" : " "));
                text.pop_front();
                ++pos;
            } else if (current.position == 'A') {
                out.push_back(current.mark + (mark_ends_with_sep ? "" : " "));
                ++pos;
            } else {   // 'I'
                if (text.size() == 1) {
                    text.front() += current.mark;
                } else {
                    auto first = std::move(text.front());
                    text.pop_front();
                    text.front() = first + current.mark + text.front();
                }
            }
        } else {
            auto & line = text.front();
            if (line.empty() || line.back() != ' ') {
                line.push_back(' ');
            }
            out.push_back(std::move(line));
            text.pop_front();
            ++pos;
        }
    }
    // phonemizer would return these as separate lines and the reference
    // takes the first; a single input line produces one in practice.
    std::string result;
    for (const auto & line : out) {
        result += line;
    }
    return result;
}

/** phonemizer EspeakBackend._postprocess_line with tie enabled,
 *  with_stress=True, strip=False, word separator " ", phone separator "". */
std::string postprocess_espeak_line(std::string line) {
    const auto not_space = [](unsigned char ch) { return std::isspace(ch) == 0; };
    line.erase(line.begin(), std::find_if(line.begin(), line.end(), not_space));
    line.erase(std::find_if(line.rbegin(), line.rend(), not_space).base(), line.end());
    std::replace(line.begin(), line.end(), '\n', ' ');
    line = text::replace_all(std::move(line), "  ", " ");
    // espeak-ng#694: stray '_' separators at word ends
    std::string squeezed;
    squeezed.reserve(line.size());
    for (const char ch : line) {
        if (ch == '_' && !squeezed.empty() && squeezed.back() == '_') {
            continue;
        }
        squeezed.push_back(ch);
    }
    line = std::move(squeezed);
    line = text::replace_all(std::move(line), "_ ", " ");
    // language_switch="remove-flags": strip espeak's (lang) switch flags
    if (line.find('(') != std::string::npos) {
        std::string unflagged;
        size_t at = 0;
        while (at < line.size()) {
            if (line[at] == '(') {
                const size_t close = line.find(')', at + 1);
                if (close != std::string::npos) {
                    at = close + 1;
                    continue;
                }
            }
            unflagged.push_back(line[at++]);
        }
        line = std::move(unflagged);
    }
    if (line.empty()) {
        return line;
    }
    // per word: strip, drop in-word '_' (phone separator is empty), append " "
    std::string out;
    size_t start = 0;
    while (start <= line.size()) {
        size_t end = line.find(' ', start);
        if (end == std::string::npos) {
            end = line.size();
        }
        std::string word = line.substr(start, end - start);
        word.erase(std::remove(word.begin(), word.end(), '_'), word.end());
        out += word;
        out.push_back(' ');
        if (end == line.size()) {
            break;
        }
        start = end + 1;
    }
    return out;
}

/** The reference front end's own line post-processing: rewrite eSpeak's tie
 *  to '^' per word so the E2M diphthong patterns can match. */
std::string rewrite_ties_per_word(const std::string & line_in) {
    std::string line = line_in;
    const auto not_space = [](unsigned char ch) { return std::isspace(ch) == 0; };
    line.erase(line.begin(), std::find_if(line.begin(), line.end(), not_space));
    line.erase(std::find_if(line.rbegin(), line.rend(), not_space).base(), line.end());
    std::replace(line.begin(), line.end(), '\n', ' ');
    line = text::replace_all(std::move(line), "  ", " ");
    if (line.empty()) {
        return line;
    }
    std::string out;
    size_t start = 0;
    while (start <= line.size()) {
        size_t end = line.find(' ', start);
        if (end == std::string::npos) {
            end = line.size();
        }
        std::string word = line.substr(start, end - start);
        word = text::replace_all(std::move(word), kTieDefault, kTieMisaki);
        out += word;
        out.push_back(' ');
        if (end == line.size()) {
            break;
        }
        start = end + 1;
    }
    return out;
}


struct EspeakApi {
    audio::EspeakPhonemizer phonemizer;

    // Preserve SanoTTS/phonemizer's regional-voice preference, rather than
    // imposing this model-specific fallback on every shared-component user.
    static std::vector<std::string> candidates(const std::string & voice) {
        std::vector<std::string> result;
        if (voice.find('-') == std::string::npos) {
            result.push_back(voice + "-us");
            result.push_back(voice + "-gb");
        }
        result.push_back(voice);
        return result;
    }
    EspeakApi(const std::filesystem::path & library,
              const std::filesystem::path & data, const std::string & voice)
        : phonemizer(library, data, candidates(voice)) {}
    std::string phonemize(const std::string & text, int mode) const {
        return phonemizer.phonemize(text, mode);
    }
};

}  // namespace

struct SanoTtsFrontend::Impl {
    EspeakApi espeak;
    Impl(const std::filesystem::path & library, const std::filesystem::path & data)
        : espeak(library, data, "en-us") {}
};

SanoTtsFrontend::SanoTtsFrontend(
    std::filesystem::path espeak_library_path,
    std::filesystem::path espeak_data_path,
    int64_t max_tokens)
    : impl_(std::make_unique<Impl>(espeak_library_path, espeak_data_path)),
      max_tokens_(max_tokens > 2 ? max_tokens : 207) {}

SanoTtsFrontend::~SanoTtsFrontend() = default;

std::string SanoTtsFrontend::keep_contractions(const std::string & text) {
    const auto is_letter = [](char ch) {
        return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z');
    };
    std::string out;
    out.reserve(text.size());
    for (size_t i = 0; i < text.size(); ++i) {
        if (text[i] == '\'' && i > 0 && i + 1 < text.size() &&
            is_letter(text[i - 1]) && is_letter(text[i + 1])) {
            out += "\xE2\x80\x99";
        } else {
            out += text[i];
        }
    }
    return out;
}

SanoTtsEncoded SanoTtsFrontend::encode(const std::string & text) const {
    // Differs from the reference front end on purpose: it counts the
    // apostrophe as punctuation, so "don't" is read as "don" plus the letter T.
    auto [chunks, marks] = preserve_punctuation(keep_contractions(text));
    std::vector<std::string> chunk_phonemes;
    chunk_phonemes.reserve(chunks.size());
    for (const auto & chunk : chunks) {
        chunk_phonemes.push_back(postprocess_espeak_line(
            impl_->espeak.phonemize(chunk, kEspeakPhonemesIpaTie)));
    }
    const std::string restored =
        restore_punctuation(std::move(chunk_phonemes), std::move(marks));
    // Ties become '^' BEFORE E2M runs: every diphthong pattern in the table
    // ("o^ʊ" -> "O", "t^ʃ" -> "ʧ", ...) matches on the rewritten form.
    std::string ipa = apply_e2m(rewrite_ties_per_word(restored));

    const auto & vocab = vocabulary();
    SanoTtsEncoded out;
    out.token_ids.push_back(1);   // <bos>
    // Iterate whole UTF-8 codepoints: every vocabulary symbol is one
    // codepoint, so anything else can only be dropped -- which is what the
    // reference front ends do with unknown symbols.
    for (const auto & symbol : text::split_codepoints(ipa)) {
        const auto found = vocab.find(symbol);
        if (found != vocab.end()) {
            out.token_ids.push_back(found->second);
        } else {
            out.dropped.append(symbol);
        }
    }
    if (out.token_ids.size() == 1) {
        throw std::runtime_error(
            "sanoTTS phonemization produced no symbols in the packaged vocabulary");
    }
    out.token_ids.push_back(2);   // <eos>
    if (static_cast<int64_t>(out.token_ids.size()) > max_tokens_) {
        throw SanoTtsTooLongError(
            "sanoTTS phoneme sequence has " + std::to_string(out.token_ids.size()) +
            " tokens including BOS/EOS; the duration model was trained for at most " +
            std::to_string(max_tokens_) + ".");
    }
    return out;
}

std::vector<std::string> SanoTtsFrontend::split_text(
    const std::string & text,
    int64_t max_codepoints) {
    const size_t budget = max_codepoints > 0 ? static_cast<size_t>(max_codepoints) : 280U;
    std::vector<std::string> chunks;
    const auto characters = text::utf8_to_utf32(text);
    size_t start = 0;
    for (size_t i = 0; i < characters.size(); ++i) {
        const auto ch = characters[i];
        const size_t length = i + 1 - start;
        const bool sentence_end = ch == U'.' || ch == U'!' || ch == U'?';
        if ((sentence_end && length >= budget / 4) || length >= budget || i + 1 == characters.size()) {
            chunks.push_back(text::utf32_to_utf8(std::u32string_view(characters).substr(start, length)));
            start = i + 1;
        }
    }
    if (chunks.empty()) {
        chunks.push_back(text);
    }
    return chunks;
}

std::string SanoTtsFrontend::symbol_for_id(int32_t id) {
    for (const auto & [symbol, symbol_id] : vocabulary()) {
        if (symbol_id == id) {
            return symbol;
        }
    }
    return {};
}

double SanoTtsFrontend::boundary_pause_seconds(const std::string & chunk) {
    for (auto it = chunk.rbegin(); it != chunk.rend(); ++it) {
        if (std::isspace(static_cast<unsigned char>(*it)) != 0) {
            continue;
        }
        return (*it == '.' || *it == '!' || *it == '?') ? 0.20 : 0.08;
    }
    return 0.08;
}

// ---- piperlite front end -------------------------------------------------

struct SanoTtsPiperFrontend::Impl {
    EspeakApi espeak;
    Impl(const std::filesystem::path & library,
         const std::filesystem::path & data,
         const std::string & voice)
        : espeak(library, data, voice) {}
};

SanoTtsPiperFrontend::SanoTtsPiperFrontend(
    std::filesystem::path espeak_library_path,
    std::filesystem::path espeak_data_path,
    std::string espeak_voice,
    std::unordered_map<std::string, int32_t> phoneme_id_map,
    int64_t max_tokens)
    : impl_(std::make_unique<Impl>(espeak_library_path, espeak_data_path, espeak_voice)),
      id_map_(std::move(phoneme_id_map)),
      max_tokens_(max_tokens > 3 ? max_tokens : 3) {}

SanoTtsPiperFrontend::~SanoTtsPiperFrontend() = default;

SanoTtsEncoded SanoTtsPiperFrontend::encode(const std::string & text) const {
    auto [chunks, marks] = preserve_punctuation(text);
    std::vector<std::string> chunk_phonemes;
    chunk_phonemes.reserve(chunks.size());
    for (const auto & chunk : chunks) {
        chunk_phonemes.push_back(postprocess_espeak_line(
            impl_->espeak.phonemize(chunk, kEspeakPhonemesIpaUnderscore)));
    }
    std::string restored =
        restore_punctuation(std::move(chunk_phonemes), std::move(marks));
    // phonemizer leaves a trailing word separator that piper's own bridge
    // does not emit at true end of input; the reference rstrips before NFD.
    while (!restored.empty() &&
           std::isspace(static_cast<unsigned char>(restored.back())) != 0) {
        restored.pop_back();
    }
    const std::string decomposed = text::normalization::normalize_unicode(restored, text::normalization::UnicodeForm::NFD);

    // piper.phoneme_ids.phonemes_to_ids: bos, pad, then (id, pad) per
    // codepoint, then eos. The exporter validated the framing symbols
    // ('_' -> 0, '^' -> 1, '$' -> 2) against the voice's own map.
    SanoTtsEncoded out;
    out.token_ids.push_back(1);   // <bos>
    out.token_ids.push_back(0);   // <pad>
    for (const auto & symbol : text::split_codepoints(decomposed)) {
        const auto found = id_map_.find(symbol);
        if (found != id_map_.end()) {
            out.token_ids.push_back(found->second);
            out.token_ids.push_back(0);
        } else {
            // skipped with a note, exactly as piper skips unmapped phonemes
            out.dropped.append(symbol);
        }
    }
    if (out.token_ids.size() <= 2) {
        throw std::runtime_error(
            "sanoTTS phonemization produced no symbols in the voice's phoneme_id_map");
    }
    out.token_ids.push_back(2);   // <eos>
    if (static_cast<int64_t>(out.token_ids.size()) > max_tokens_) {
        throw SanoTtsTooLongError(
            "sanoTTS phoneme sequence has " + std::to_string(out.token_ids.size()) +
            " ids including framing; the duration model was trained for at most " +
            std::to_string(max_tokens_) + ".");
    }
    return out;
}

}  // namespace engine::models::sanotts
