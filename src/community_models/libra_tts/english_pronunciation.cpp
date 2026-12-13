#include "english_pronunciation.h"

#include "engine/framework/io/text.h"
#include "engine/framework/text/preparation.h"
#include "unicode.h"

#include <utf8proc.h>

#include <algorithm>
#include <sstream>
#include <vector>

namespace engine::community_models::libra_tts {
namespace prep = engine::text::normalization;
namespace {

// The checkpoint expects the slash-delimited IPA hints used by its Python frontend.
const std::unordered_map<std::string, std::string_view> phones{
    {"AA",u8"ɑ"}, {"AE",u8"æ"}, {"AH",u8"ʌ"}, {"AO",u8"ɔ"}, {"AW",u8"aʊ"}, {"AY",u8"aɪ"},
    {"EH",u8"ɛ"}, {"ER",u8"ɜɹ"}, {"EY",u8"eɪ"}, {"IH",u8"ɪ"}, {"IY","i"}, {"OW",u8"oʊ"},
    {"OY",u8"ɔɪ"}, {"UH",u8"ʊ"}, {"UW","u"}, {"B","b"}, {"CH",u8"tʃ"}, {"D","d"},
    {"DH",u8"ð"}, {"F","f"}, {"G","g"}, {"HH","h"}, {"JH",u8"dʒ"}, {"K","k"}, {"L","l"},
    {"M","m"}, {"N","n"}, {"NG",u8"ŋ"}, {"P","p"}, {"R",u8"ɹ"}, {"S","s"}, {"SH",u8"ʃ"},
    {"T","t"}, {"TH",u8"θ"}, {"V","v"}, {"W","w"}, {"Y","j"}, {"Z","z"}, {"ZH",u8"ʒ"},
};

// Unstressed spellings of the English letter names.
const std::string_view letter_names[]{
    u8"eɪ", "bi", "si", "di", "i", u8"ɛf", u8"dʒi", u8"eɪtʃ", u8"aɪ", u8"dʒeɪ",
    u8"keɪ", u8"ɛl", u8"ɛm", u8"ɛn", u8"oʊ", "pi", "kju", u8"ɑɹ", u8"ɛs", "ti",
    "ju", "vi", u8"dʌbəlju", u8"ɛks", u8"waɪ", "zi",
};

struct Word {
    size_t start;
    size_t end;
};

bool letter(uint32_t cp) {
    const auto category = utf8proc_category(cp);
    return category >= UTF8PROC_CATEGORY_LU && category <= UTF8PROC_CATEGORY_LO;
}

std::vector<Word> words(std::string_view input) {
    const auto cps = unicode_cpts_from_utf8(std::string(input));
    std::vector<Word> result;
    size_t offset = 0;
    bool in_word = false;
    for (size_t i = 0; i < cps.size(); ++i) {
        const size_t next = offset + unicode_cpt_to_utf8(cps[i]).size();
        const bool apostrophe = cps[i] == '\'' || cps[i] == 0x2019;
        const bool continues = letter(cps[i]) || (in_word && apostrophe && i + 1 < cps.size() && letter(cps[i + 1]));
        if (continues) {
            if (!in_word) result.push_back({offset, next});
            else result.back().end = next;
        }
        in_word = continues;
        offset = next;
    }
    return result;
}

std::string fold(std::string_view word) {
    // Fold dictionary keys only. Exact matches and acronyms need the original spelling.
    auto key = prep::prepare_text(word, {prep::UnicodeForm::NFKD, prep::Whitespace::Preserve,
                                         prep::LetterCase::Lower, prep::Quotes::Ascii});
    key.erase(std::remove_if(key.begin(), key.end(), [](unsigned char byte) { return byte >= 128; }), key.end());
    return key;
}

std::string ipa_hint(std::string arpa, const std::vector<std::string> & gaps, bool possessive) {
    std::replace(arpa.begin(), arpa.end(), '|', '\n');
    std::istringstream groups(arpa);
    std::string result, group;
    size_t index = 0;
    while (std::getline(groups, group)) {
        if (index) result += gaps.empty() ? " " : gaps.at(index - 1);
        std::istringstream input(group);
        std::string phone, last;
        result += '/';
        while (input >> phone) {
            char stress = phone.back();
            if (stress >= '0' && stress <= '2') phone.pop_back();
            if (stress == '1') result += u8"ˈ";
            if (stress == '2') result += u8"ˌ";
            result += stress == '0' && phone == "AH" ? u8"ə" :
                      stress == '0' && phone == "ER" ? u8"əɹ" : phones.at(phone);
            last = phone;
        }
        if (possessive && groups.peek() == EOF) {
            if (last == "S" || last == "Z" || last == "SH" || last == "ZH" || last == "CH" || last == "JH")
                result += u8"ɪz";
            else result += last == "P" || last == "T" || last == "K" || last == "F" || last == "TH" ? 's' : 'z';
        }
        result += '/';
        ++index;
    }
    return result;
}

bool word_gap(std::string_view gap) {
    return gap == " " || gap == "-" || gap == u8"‐";
}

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
    std::istringstream lexicon_lines{std::string(lexicon)};
    for (std::string line; std::getline(lexicon_lines, line);) {
        if (line.empty() || line.front() == '#') continue;
        std::istringstream fields(line);
        std::string name, arpa, match;
        if (!std::getline(fields, name, '\t') || !std::getline(fields, arpa, '\t') ||
            !std::getline(fields, match, '\t')) continue;
        const auto tokens = words(name);
        if (tokens.empty()) continue;
        const bool exact = io::trim_ascii_whitespace(match) == "exact";
        std::string key = exact ? "=" : "";
        for (size_t i = 0; i < tokens.size(); ++i) {
            const auto & token = tokens[i];
            const auto word = std::string_view(name).substr(token.start, token.end - token.start);
            if (i) key += ' ';
            key += exact ? std::string(word) : fold(word);
        }
        const auto groups = static_cast<size_t>(1 + std::count(arpa.begin(), arpa.end(), '|'));
        if (tokens.size() > 1 && groups != tokens.size()) continue;
        // Multiword matches retain the input's actual spaces or hyphens.
        std::vector<std::string> gaps(groups > 1 && tokens.size() > 1 ? groups - 1 : 0, "\t");
        entries_[key] = {ipa_hint(arpa, gaps, false), ipa_hint(arpa, gaps, true)};
        longest_ = std::max(longest_, tokens.size());
    }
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
    if (entries_.empty() && acronyms_.empty()) return std::string(input);
    const auto apply_segment = [&](std::string_view segment) {
        const auto tokens = words(segment);
        std::string result;
        size_t last = 0, letter_count = 0, upper_count = 0;
        for (auto cp : unicode_cpts_from_utf8(std::string(segment))) {
            letter_count += letter(cp);
            upper_count += utf8proc_isupper(cp) != 0;
        }
        for (size_t i = 0; i < tokens.size();) {
            std::string replacement;
            size_t matched = 0;
            for (size_t n = std::min(std::max<size_t>(1, longest_), tokens.size() - i); n > 0; --n) {
                std::string key, folded;
                std::vector<std::string_view> gaps;
                for (size_t j = 0; j < n; ++j) {
                    const auto & word = tokens[i + j];
                    if (j) {
                        const auto end = tokens[i + j - 1].end;
                        const auto gap = segment.substr(end, word.start - end);
                        if (!word_gap(gap)) break;
                        gaps.push_back(gap);
                        key += ' ';
                        folded += ' ';
                    }
                    const auto part = segment.substr(word.start, word.end - word.start);
                    key += part;
                    folded += fold(part);
                }
                if (gaps.size() + 1 != n) continue;
                const auto find = [&](const std::string & exact, const std::string & normalized) {
                    auto at = entries_.find("=" + exact);
                    return at != entries_.end() ? at : entries_.find(normalized);
                };
                auto hint = find(key, folded);
                bool possessive = false;
                if (hint == entries_.end() && folded.size() > 2 && folded.compare(folded.size() - 2, 2, "'s") == 0) {
                    const size_t suffix = key[key.size() - 2] == '\'' ? 2 : 4;
                    hint = find(key.substr(0, key.size() - suffix), folded.substr(0, folded.size() - 2));
                    possessive = true;
                }
                if (hint != entries_.end()) {
                    const auto & ipa = possessive ? hint->second.possessive : hint->second.normal;
                    size_t gap = 0;
                    for (char c : ipa) {
                        if (c == '\t') replacement += gaps[gap++];
                        else replacement += c;
                    }
                } else if (n == 1 && upper_count <= letter_count / 2) {
                    if (folded == "tts") key = "TTS";
                    const auto end = key.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZ");
                    const auto stem = key.substr(0, end);
                    const auto suffix = key.substr(stem.size());
                    const auto at = acronyms_.find(stem);
                    if (at != acronyms_.end() && (suffix.empty() || suffix == "s" || suffix == "'s" || suffix == u8"’s"))
                        replacement = spell(stem, at->second, !suffix.empty());
                }
                if (!replacement.empty()) {
                    matched = n;
                    break;
                }
            }
            if (matched == 0) {
                ++i;
                continue;
            }
            result += segment.substr(last, tokens[i].start - last);
            result += replacement;
            last = tokens[i + matched - 1].end;
            i += matched;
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
