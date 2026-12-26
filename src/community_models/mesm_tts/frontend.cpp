#include "engine/community_models/mesm_tts/frontend.h"

#include "engine/framework/text/codepoints.h"
#include "engine/framework/text/espeak_phonemizer.h"
#include "engine/framework/text/text_normalization.h"

namespace engine::community_models::mesm_tts {
namespace {

void replace(std::string & text, const std::string & from, const std::string & to) {
    if (from.empty()) return;
    size_t pos = 0;
    while ((pos = text.find(from, pos)) != std::string::npos) {
        text.replace(pos, from.size(), to);
        pos += to.size();
    }
}

bool is_space(char32_t cp) { return text::is_extended_whitespace(cp); }

std::u32string strip(const std::u32string & text) {
    size_t begin = 0;
    size_t end = text.size();
    while (begin < end && is_space(text[begin])) ++begin;
    while (end > begin && is_space(text[end - 1])) --end;
    return text.substr(begin, end - begin);
}

std::u32string lstrip(const std::u32string & text) {
    size_t begin = 0;
    while (begin < text.size() && is_space(text[begin])) ++begin;
    return text.substr(begin);
}

}  // namespace

std::vector<std::string> split_sentences(std::string_view text) {
    // Paradee tts.py: re.split(r"(?<=[.!?…])\s+|(?<=[।॥])\s*|\n+", text.strip())
    const std::u32string source = strip(text::utf8_to_utf32(text));
    std::vector<std::string> sentences;
    std::u32string current;
    current.reserve(source.size());
    for (size_t i = 0; i < source.size();) {
        const char32_t cp = source[i];
        if (cp == U'\n') {
            while (i < source.size() && source[i] == U'\n') ++i;
            if (!strip(current).empty()) sentences.push_back(text::utf32_to_utf8(current));
            current.clear();
            continue;
        }
        const bool terminator = cp == U'.' || cp == U'!' || cp == U'?' || cp == U'\u2026';
        const bool danda = cp == U'\u0964' || cp == U'\u0965';
        current.push_back(cp);
        ++i;
        if (terminator) {
            // The mark ends a sentence only when whitespace follows; the run is
            // consumed by the split.
            size_t j = i;
            while (j < source.size() && is_space(source[j])) ++j;
            if (j > i) {
                i = j;
                if (!strip(current).empty()) sentences.push_back(text::utf32_to_utf8(current));
                current.clear();
            }
        } else if (danda) {
            while (i < source.size() && is_space(source[i])) ++i;
            if (!strip(current).empty()) sentences.push_back(text::utf32_to_utf8(current));
            current.clear();
        }
    }
    if (!strip(current).empty()) sentences.push_back(text::utf32_to_utf8(current));
    return sentences;
}

std::string fold_espeak_to_mesm(std::string ipa) {
    // The misaki espeak-fallback E2M map plus the American-English adjustments;
    // same Kokoro/misaki alphabet as chotu_tts (mesm-tts distills af_heart).
    static const std::vector<std::pair<std::string, std::string>> mapping{
        {u8"ʔˌn\u0329", u8"ʔn"}, {u8"ʔn\u0329", u8"ʔn"},
        {u8"a^ɪ", "I"}, {u8"a^ʊ", "W"}, {u8"d^ʒ", u8"ʤ"}, {u8"e^ɪ", "A"},
        {u8"t^ʃ", u8"ʧ"}, {u8"ɔ^ɪ", "Y"}, {u8"ə^l", u8"ᵊl"}, {u8"ʲo", "jo"}, {u8"ʲə", "jə"},
        {"e", "A"}, {u8"ʲ", ""}, {u8"ɚ", u8"əɹ"}, {"r", u8"ɹ"}, {"x", "k"}, {u8"ç", "k"},
        {u8"ɐ", u8"ə"}, {u8"ɬ", "l"}, {u8"\u0303", ""}};
    for (const auto & item : mapping) replace(ipa, item.first, item.second);
    ipa = audio::syllabic_to_schwa(std::move(ipa));
    // american = True, version != '2.0'
    replace(ipa, u8"o^ʊ", "O");
    replace(ipa, u8"ɜːɹ", u8"ɜɹ");
    replace(ipa, u8"ɜː", u8"ɜɹ");
    replace(ipa, u8"ɪə", u8"iə");
    replace(ipa, u8"ː", "");
    replace(ipa, "o", u8"ɔ");
    replace(ipa, u8"ɾ", "T");
    replace(ipa, u8"ʔ", "t");
    replace(ipa, "^", "");
    return text::collapse_ascii_whitespace(ipa);
}

std::vector<std::string> chunk_phonemes(std::string_view phonemes, std::size_t max_chars) {
    // tts.py _chunks: while len(ps) > MAX_PHONEMES, cut at the last space that
    // fits (index < max), else at max; the remainder is left-stripped.
    std::vector<std::string> chunks;
    std::u32string ps = text::utf8_to_utf32(phonemes);
    while (ps.size() > max_chars) {
        std::size_t cut = max_chars;
        for (std::size_t i = max_chars; i-- > 0;) {
            if (ps[i] == U' ') {
                cut = i;
                break;
            }
        }
        if (cut == 0) cut = max_chars;  // rfind(" ", 0, max) == 0 falls back to max
        chunks.push_back(text::utf32_to_utf8(ps.substr(0, cut)));
        ps = lstrip(ps.substr(cut));
    }
    if (!ps.empty()) chunks.push_back(text::utf32_to_utf8(ps));
    return chunks;
}

}  // namespace engine::community_models::mesm_tts