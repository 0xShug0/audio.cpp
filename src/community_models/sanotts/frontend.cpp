#include "engine/community_models/sanotts/frontend.h"
#include "engine/framework/text/text_normalization.h"

#include "engine/framework/text/espeak_phonemizer.h"
#include "engine/framework/text/codepoints.h"
#include "engine/framework/text/preparation.h"

#include <array>
#include <cctype>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace engine::models::sanotts {
namespace {

constexpr std::string_view kPunctuationMarks = "!'(),-.:;?\"";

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
    for (const auto & [from, to] : kE2M) {
        ps = text::replace_all(std::move(ps), from, to);
    }
    ps = audio::syllabic_to_schwa(std::move(ps));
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

// Prefer regional voices before the generic language, as in the reference frontend.
std::vector<std::string> voice_candidates(const std::string & voice) {
    if (voice.find('-') == std::string::npos) return {voice + "-us", voice + "-gb", voice};
    return {voice};
}

}  // namespace

struct SanoTtsFrontend::Impl {
    audio::EspeakPhonemizer espeak;
    Impl(const std::filesystem::path & library, const std::filesystem::path & data)
        : espeak(library, data, {"en-us"}) {}
};

SanoTtsFrontend::SanoTtsFrontend(
    std::filesystem::path espeak_library_path,
    std::filesystem::path espeak_data_path,
    int64_t max_tokens)
    : impl_(std::make_unique<Impl>(espeak_library_path, espeak_data_path)),
      max_tokens_(max_tokens > 2 ? max_tokens : 207) {}

SanoTtsFrontend::~SanoTtsFrontend() = default;

std::string SanoTtsFrontend::keep_contractions(const std::string & text) {
    std::string out;
    out.reserve(text.size());
    for (size_t i = 0; i < text.size(); ++i) {
        if (text[i] == '\'' && i > 0 && i + 1 < text.size() &&
            text::is_ascii_alpha(text[i - 1]) && text::is_ascii_alpha(text[i + 1])) {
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
    const auto restored = impl_->espeak.phonemize(
        keep_contractions(text), {kPunctuationMarks, audio::EspeakIpa::Tied, true, U'^'});
    namespace prep = text::normalization;
    const auto ipa = apply_e2m(prep::prepare_text(restored, {prep::UnicodeForm::Preserve, prep::Whitespace::Collapse}));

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
    audio::EspeakPhonemizer espeak;
    Impl(const std::filesystem::path & library,
         const std::filesystem::path & data,
         const std::string & voice)
        : espeak(library, data, voice_candidates(voice)) {}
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
    const auto restored = impl_->espeak.phonemize(text, {kPunctuationMarks});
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
