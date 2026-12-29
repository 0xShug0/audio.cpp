#include "english_pronunciation.h"

#include "engine/framework/io/text.h"
#include "engine/framework/text/transliteration/ascii.h"
#include "engine/framework/text/codepoints.h"

#include <utf8proc.h>

#include <algorithm>
#include <sstream>
#include <vector>

namespace engine::community_models::libra_tts {
namespace {

// Unstressed spellings of the English letter names.
const std::string_view letter_names[]{
    u8"eɪ", "bi", "si", "di", "i", u8"ɛf", u8"dʒi", u8"eɪtʃ", u8"aɪ", u8"dʒeɪ",
    u8"keɪ", u8"ɛl", u8"ɛm", u8"ɛn", u8"oʊ", "pi", "kju", u8"ɑɹ", u8"ɛs", "ti",
    "ju", "vi", u8"dʌbəlju", u8"ɛks", u8"waɪ", "zi",
};

std::string spell(std::string_view letters, bool joined, bool suffix) {
    // Stress follows the consonant onset in the upstream IPA hints.
    constexpr size_t onsets[]{0,1,1,1,0,0,3,0,0,3,1,0,0,0,0,1,2,0,0,1,1,1,1,0,1,1};
    std::string result;
    for (size_t i = 0; i < letters.size(); ++i) {
        const size_t index = letters[i] - 'A';
        const auto name = letter_names[index];
        if (i == 0 || !joined) result += '/';
        result += name.substr(0, onsets[index]);
        result += !joined || i + 1 == letters.size() ? u8"ˈ" : u8"ˌ";
        result += name.substr(onsets[index]);
        if (i + 1 == letters.size() && suffix) result += 'z';
        if (!joined || i + 1 == letters.size()) result += '/';
        if (!joined && i + 1 < letters.size()) result += ' ';
    }
    return result;
}

}  // namespace

void EnglishPronunciation::load(std::string_view lexicon, std::string_view acronyms) {
    using Config = text::LexiconConfig;
    lexicon_ = text::PronunciationLexicon({text::LexiconFormat::ArpabetTsv,
        Config::Inflection::EnglishArpabet, Config::Keys::AccentFoldedLower}, {lexicon});
    std::istringstream acronym_lines{std::string(acronyms)};
    for (std::string line; std::getline(acronym_lines, line);) {
        if (line.empty() || line.front() == '#') continue;
        std::istringstream fields(line);
        std::string name, form;
        if (fields >> name && name.size() >= 2 && name.size() <= 6 &&
            std::all_of(name.begin(), name.end(), [](char c) { return c >= 'A' && c <= 'Z'; })) {
            fields >> form;
            acronyms_[name] = form == "joined";
        }
    }
}

std::string EnglishPronunciation::apply(std::string_view input) const {
    const auto apply_segment = [&](std::string_view segment) {
        size_t letters = 0, uppercase = 0;
        for (auto cp : text::decode_codepoints(segment)) {
            letters += text::is_unicode_letter(cp);
            uppercase += utf8proc_isupper(cp) != 0;
        }
        std::string result;
        size_t last = 0;
        for (auto & span : lexicon_.resolve(segment)) {
            if (span.kind == text::PronunciationSpan::Kind::Unresolved && uppercase <= letters / 2) {
                auto & key = span.value;
                const auto stem = io::lowercase_ascii(text::transliterate_ascii(key)) == "tts" ?
                    std::string("TTS") : key.substr(0, key.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZ"));
                const auto suffix = key.substr(stem.size());
                const auto at = acronyms_.find(stem);
                if (at != acronyms_.end() && (suffix.empty() || suffix == "s" || suffix == "'s" || suffix == "’s"))
                    key = spell(stem, at->second, !suffix.empty());
            }
            result += segment.substr(last, span.begin - last);
            if (span.kind == text::PronunciationSpan::Kind::Reading) {
                // The checkpoint expects a slash-delimited hint for each spoken group.
                result += '/';
                for (char ch : span.value) {
                    if (ch == ' ') result += "/ /";
                    else result += ch;
                }
                result += '/';
            } else result += span.value;
            last = span.end;
        }
        result += segment.substr(last);
        return result;
    };

    std::string result;
    size_t start = 0;
    for (size_t tag = input.find('<'); tag != std::string_view::npos; tag = input.find('<', tag + 1)) {
        const auto end = input.find_first_of("<>", tag + 1);
        if (end == std::string_view::npos || input[end] != '>' || end == tag + 1 || end - tag > 41) continue;
        result += apply_segment(input.substr(start, tag - start));
        result += input.substr(tag, end + 1 - tag);
        start = end + 1;
        tag = end;
    }
    result += apply_segment(input.substr(start));
    return result;
}

}  // namespace engine::community_models::libra_tts
