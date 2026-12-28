#include "engine/community_models/mesm_tts/frontend.h"

#include "engine/framework/text/codepoints.h"
#include "engine/framework/text/espeak_phonemizer.h"
#include "engine/framework/text/text_normalization.h"

#include <regex>

namespace engine::community_models::mesm_tts {
namespace {

std::u32string strip(const std::u32string & text) {
    size_t begin = 0;
    size_t end = text.size();
    while (begin < end && text::is_extended_whitespace(text[begin])) ++begin;
    while (end > begin && text::is_extended_whitespace(text[end - 1])) --end;
    return text.substr(begin, end - begin);
}

// Pinned tts.py protects titles, initials and dotted abbreviations.
bool abbreviation(std::u32string_view sentence) {
    static const std::regex pattern(
        R"((Mr|Mrs|Ms|Dr|St|Jr|Sr|Prof|Rev|Gen|Gov|Sen|Rep|Capt|Lt|Col|Sgt|Adm|Mt|Ft|No|Nos|vs|etc|Inc|Ltd|Co|Corp|Bros|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec|[A-Z]|([A-Za-z]\.)+[A-Za-z])\.)");
    const auto start = sentence.find_last_of(U" \"“(");
    return std::regex_match(text::utf32_to_utf8(sentence.substr(start + 1)), pattern);
}

}  // namespace

std::vector<std::string> split_sentences(std::string_view input) {
    std::vector<std::string> sentences;
    std::u32string current;
    bool space = false;
    for (const auto cp : text::utf8_to_utf32(input)) {
        if (text::is_extended_whitespace(cp)) {
            space = true;
            continue;
        }
        if (space && !current.empty()) {
            const bool starts = (cp >= U'A' && cp <= U'Z') || text::is_ascii_digit(cp) ||
                                std::u32string_view(U"\"“(").find(cp) != std::u32string_view::npos;
            const auto end = current.find_last_not_of(U"\"”’')]");
            if (starts && end != current.npos && std::u32string_view(U".!?…").find(current[end]) != current.npos &&
                !(current.back() == U'.' && abbreviation(current))) {
                sentences.push_back(text::utf32_to_utf8(current));
                current.clear();
            } else {
                current.push_back(U' ');
            }
        }
        space = false;
        current.push_back(cp);
    }
    if (!current.empty()) sentences.push_back(text::utf32_to_utf8(current));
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
    for (const auto & item : mapping) ipa = text::replace_all(std::move(ipa), item.first, item.second);
    ipa = audio::syllabic_to_schwa(std::move(ipa));
    // american = True, version != '2.0'
    ipa = text::replace_all(std::move(ipa), u8"o^ʊ", "O");
    ipa = text::replace_all(std::move(ipa), u8"ɜːɹ", u8"ɜɹ");
    ipa = text::replace_all(std::move(ipa), u8"ɜː", u8"ɜɹ");
    ipa = text::replace_all(std::move(ipa), u8"ɪə", u8"iə");
    ipa = text::replace_all(std::move(ipa), u8"ː", "");
    ipa = text::replace_all(std::move(ipa), "o", u8"ɔ");
    ipa = text::replace_all(std::move(ipa), u8"ɾ", "T");
    ipa = text::replace_all(std::move(ipa), u8"ʔ", "t");
    ipa = text::replace_all(std::move(ipa), "^", "");
    return text::collapse_ascii_whitespace(ipa);
}

std::vector<std::string> chunk_phonemes(std::string_view phonemes, std::size_t max_chars) {
    std::vector<std::string> chunks;
    if (!max_chars) throw std::invalid_argument("mesm-tts requires a positive chunk limit");
    auto ps = text::utf8_to_utf32(phonemes);
    while (ps.size() > max_chars) {
        const auto head = std::u32string_view(ps).substr(0, max_chars);
        auto cut = head.rfind(U' ');
        for (auto i = cut; i != head.npos && i > max_chars / 3 + 1; i = head.rfind(U' ', i - 1)) {
            if (std::u32string_view(U",;:—…").find(head[i - 1]) != head.npos) {
                cut = i;
                break;
            }
        }
        if (cut == 0 || cut == head.npos) cut = max_chars;
        chunks.push_back(text::utf32_to_utf8(strip(ps.substr(0, cut))));
        ps = strip(ps.substr(cut));
    }
    if (!ps.empty()) chunks.push_back(text::utf32_to_utf8(ps));
    return chunks;
}

}  // namespace engine::community_models::mesm_tts