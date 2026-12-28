#include "engine/framework/text/pronunciation/lexicon.h"
#include "engine/framework/text/codepoints.h"
#include "engine/framework/text/preparation.h"
#include "engine/framework/text/transliteration/ascii.h"
#include "engine/framework/io/text.h"

#include <algorithm>
#include <stdexcept>
#include <sstream>

namespace engine::text {
namespace {

struct Word {
    size_t start;
    size_t end;
};

std::vector<Word> scan_words(std::string_view input) {
    const auto chars = text::codepoint_spans(input);
    std::vector<Word> result;
    bool in_word = false;
    for (size_t i = 0; i < chars.size(); ++i) {
        const auto & ch = chars[i];
        const bool letter = text::is_unicode_letter(ch.codepoint);
        const bool apostrophe = ch.codepoint == U'\'' || ch.codepoint == 0x2019;
        const bool continues = letter || (in_word && apostrophe && i + 1 < chars.size() &&
                                          text::is_unicode_letter(chars[i + 1].codepoint));
        if (continues) {
            if (!in_word) result.push_back({ch.start, ch.end});
            else result.back().end = ch.end;
        }
        in_word = continues;
    }
    return result;
}

bool is_word_char(std::string_view c) {
    if (c.size() == 1) {
        const char ch = c[0];
        return text::is_ascii_alnum(ch) || ch == '\'' || ch == '-';
    }
    static const std::unordered_set<std::string_view> utf8_punct = {
        "¡", "«", "»", "¿", "‘", "’", "‚", "“", "”", "„", "‹", "›", "‒", "–", "—",
    };
    return utf8_punct.count(c) == 0;
}

struct Piece {
    size_t begin, end;
    std::string value;
    bool word = false;
    bool single = false;
};

std::vector<Piece> lexical_pieces(std::string_view input) {
    const auto chars = text::codepoint_spans(input);
    std::vector<Piece> pieces;
    pieces.reserve(chars.size() / 2);
    for (size_t i = 0; i < chars.size();) {
        const auto cp = chars[i].codepoint;
        if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r') {
            if (pieces.empty() || pieces.back().value != " ") pieces.push_back({chars[i].start, chars[i].end, " "});
            else pieces.back().end = chars[i].end;
            ++i;
            continue;
        }
        const size_t start = i;
        bool word = false;
        bool curly = false;
        while (i < chars.size() && (chars[i].text == "’" || is_word_char(chars[i].text))) {
            if (chars[i].text == "’") curly = true;
            if (chars[i].text != "-") word = true;
            ++i;
        }
        if (!word) {
            // Punctuation and hyphen-only runs emit one symbol per character.
            if (start == i) ++i;
            for (size_t j = start; j < i; ++j) pieces.push_back({chars[j].start, chars[j].end, std::string(chars[j].text)});
            continue;
        }
        std::string value(input.substr(chars[start].start, chars[i - 1].end - chars[start].start));
        if (curly)
            for (size_t pos = 0; (pos = value.find("’", pos)) != value.npos;) value.replace(pos, 3, "'");
        pieces.push_back({chars[start].start, chars[i - 1].end, std::move(value), true, i == start + 1 && !curly && chars[start].text != "'"});
    }
    return pieces;
}

using Kind = PronunciationSpan::Kind;
using Inflection = LexiconConfig::Inflection;

// IPA lookup has a restricted case map. Full Unicode uppercase changes
// Spanish and Portuguese dictionary hits and can discard fallback graphemes.
std::string ipa_dictionary_key(std::string_view spelling) {
    std::string word(spelling);
    bool ascii = true;
    for (char & ch : word) {
        if (text::ascii_lower.contains(static_cast<unsigned char>(ch))) ch -= 'a' - 'A';
        else if (static_cast<unsigned char>(ch) >= 128) ascii = false;
    }
    if (ascii) return word;
    static const std::vector<text::CodepointReplacement> accents = {
        {{U'ä', U'ä'}, "Ä"}, {{U'ö', U'ö'}, "Ö"}, {{U'ü', U'ü'}, "Ü"}, {{U'ß', U'ß'}, "ẞ"},
        {{U'é', U'é'}, "É"}, {{U'è', U'è'}, "È"}, {{U'ê', U'ê'}, "Ê"}, {{U'à', U'à'}, "À"}, {{U'á', U'á'}, "Á"},
    };
    return text::replace_codepoints(word, accents);
}

const std::unordered_map<std::string, std::string_view> phones{
    {"AA",u8"ɑ"}, {"AE",u8"æ"}, {"AH",u8"ʌ"}, {"AO",u8"ɔ"}, {"AW",u8"aʊ"}, {"AY",u8"aɪ"},
    {"EH",u8"ɛ"}, {"ER",u8"ɜɹ"}, {"EY",u8"eɪ"}, {"IH",u8"ɪ"}, {"IY","i"}, {"OW",u8"oʊ"},
    {"OY",u8"ɔɪ"}, {"UH",u8"ʊ"}, {"UW","u"}, {"B","b"}, {"CH",u8"tʃ"}, {"D","d"},
    {"DH",u8"ð"}, {"F","f"}, {"G","g"}, {"HH","h"}, {"JH",u8"dʒ"}, {"K","k"}, {"L","l"},
    {"M","m"}, {"N","n"}, {"NG",u8"ŋ"}, {"P","p"}, {"R",u8"ɹ"}, {"S","s"}, {"SH",u8"ʃ"},
    {"T","t"}, {"TH",u8"θ"}, {"V","v"}, {"W","w"}, {"Y","j"}, {"Z","z"}, {"ZH",u8"ʒ"},
};

std::string arpabet_to_ipa(std::string arpa, bool possessive) {
    std::replace(arpa.begin(), arpa.end(), '|', '\n');
    std::istringstream groups(arpa);
    std::string result, group;
    while (std::getline(groups, group)) {
        if (!result.empty()) result += '\t';
        std::istringstream input(group);
        std::string phone, last;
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
    }
    return result;
}

// Mixed-case lexicons also index full uppercase spellings (Straße -> STRASSE).
std::string uppercase_alias(std::string_view word) {
    std::u32string result;
    for (auto cp : decode_codepoints(word)) result += normalization::uppercase_initial(cp);
    return utf32_to_utf8(result);
}

using Keys = LexiconConfig::Keys;

std::string fold(std::string_view word, Keys keys) {
    if (keys == Keys::LatinUpper) return ipa_dictionary_key(word);
    if (keys == Keys::AsciiLower) return io::lowercase_ascii(word);
    if (keys == Keys::AccentFoldedLower) {
        static const AsciiTransliteration ascii{UnmappedCharacter::Remove, {{U'’', "'"}}};
        return io::lowercase_ascii(transliterate_ascii(word, ascii));
    }
    return std::string(word);
}

} // namespace

const std::string * PronunciationLexicon::lookup(const std::string & key, bool possessive) const {
    const auto & exact = possessive ? exact_possessive_ : exact_;
    if (auto it = exact.find(key); it != exact.end()) return &it->second;
    const auto & folded = possessive ? folded_possessive_ : folded_;
    if (config_.keys == Keys::ExactThenUpper) {
        const auto it = exact.find(uppercase_alias(key));
        return it == exact.end() ? nullptr : &it->second;
    }
    if (config_.format == LexiconFormat::IpaTsv) {
        const auto it = exact.find(fold(key, config_.keys));
        return it == exact.end() ? nullptr : &it->second;
    }
    if (folded.empty()) return nullptr;
    if (config_.keys == Keys::LatinUpper) {
        // The token and its stems already use the vocabulary's case.
        const auto it = folded.find(key);
        return it == folded.end() ? nullptr : &it->second;
    }
    const auto it = folded.find(fold(key, config_.keys));
    return it == folded.end() ? nullptr : &it->second;
}

std::string PronunciationLexicon::reading(const std::string & word) const {
    if (auto hit = lookup(word)) return *hit;
    if (config_.inflection == Inflection::None) return {};
    const bool spelling = config_.inflection == Inflection::EnglishBySpelling;
    for (std::string_view suffix : {"'s", "’s", "'S", "s", "S"}) {
        if (!spelling && suffix != "'s" && suffix != "’s") break;
        if (word.size() <= suffix.size()) continue;
        const auto end = word.size() - suffix.size();
        if (word.compare(end, suffix.size(), suffix)) continue;
        const bool explicit_form = config_.inflection == Inflection::EnglishArpabet;
        const auto stem = lookup(word.substr(0, end), explicit_form);
        if (stem && explicit_form) return *stem;
        if (!stem) continue;
        if (spelling) {
            const char last = word[end - 1];
            if (suffix.size() > 1 && (last == 'S' || last == 's')) return *stem + "ɪz";
            return *stem + (last == 'T' || last == 't' ? "s" : "z");
        }
        const auto last = last_codepoint(*stem);
        if (std::u32string_view(U"szʃʒ").find(last) != std::u32string_view::npos) return *stem + "ᵻz";
        return *stem + (std::u32string_view(U"ptkfθ").find(last) != std::u32string_view::npos ? "s" : "z");
    }
    return {};
}

PronunciationLexicon::PronunciationLexicon(LexiconConfig config, LexiconSources sources) : config_(config) {
    switch (config.format) {
    case LexiconFormat::CmuIpa: load_cmu(sources.dictionary); break;
    case LexiconFormat::IpaTsv:
        load_ipa(sources.dictionary);
        if (!sources.overrides.empty()) load_ipa(sources.overrides);
        break;
    case LexiconFormat::ArpabetTsv: load_arpabet(sources.dictionary); break;
    }
    std::istringstream lines{std::string(sources.heteronyms)};
    for (std::string line; std::getline(lines, line);) {
        line = io::trim_ascii_whitespace(std::move(line));
        if (!line.empty()) heteronyms_.insert(fold(line, config.keys));
    }
}

void PronunciationLexicon::load_cmu(std::string_view input) {
    std::unordered_set<std::string> spellings;
    std::istringstream lines{std::string(input)};
    for (std::string line; std::getline(lines, line);) {
        if (line.empty()) continue;
        const auto first = first_codepoint(line);
        if (first != '\'' && !is_unicode_letter(first) && !is_ascii_digit(first)) continue;
        const auto end = line.find_first_of(" \t");
        if (end == line.npos) continue;
        auto word = line.substr(0, end);
        const auto alt = word.rfind('(');
        if (alt != word.npos && alt + 2 < word.size() && word.back() == ')' &&
            std::all_of(word.begin() + alt + 1, word.end() - 1, is_ascii_digit))
            word.resize(alt);
        auto ipa = line.substr(end);
        ipa.erase(std::remove_if(ipa.begin(), ipa.end(), [](char ch) {
            return ch == ' ' || ch == '\t' || ch == '\r';
        }), ipa.end());
        if (ipa.empty()) continue;
        if (config_.keys == Keys::ExactThenUpper) {
            // First variant per original spelling, then assign uppercase aliases
            // in dictionary order. Distinct spellings can share the same alias.
            if (!spellings.insert(word).second) continue;
            auto alias = uppercase_alias(word);
            if (alias != word) exact_[alias] = ipa;
            exact_[word] = std::move(ipa);
        } else {
            folded_.try_emplace(fold(word, config_.keys), std::move(ipa));
        }
    }
}

void PronunciationLexicon::load_ipa(std::string_view input) {
    std::istringstream lines{std::string(input)};
    for (std::string line; std::getline(lines, line);) {
        if (line.empty() || line.front() == '#') continue;
        const auto tab = line.find('\t');
        if (!tab || tab == line.npos) continue;
        auto key = line.substr(0, tab);
        auto ipa = io::trim_ascii_whitespace(line.substr(tab + 1));
        if (key.size() > 2 && key.compare(key.size() - 2, 2, "#v") == 0)
            before_vowel_[key.substr(0, key.size() - 2)] = std::move(ipa);
        else exact_[key] = std::move(ipa);
    }
}

void PronunciationLexicon::load_arpabet(std::string_view input) {
    std::istringstream lines{std::string(input)};
    for (std::string line; std::getline(lines, line);) {
        if (line.empty() || line.front() == '#') continue;
        std::istringstream fields(line);
        std::string name, arpa, mode;
        if (!std::getline(fields, name, '\t') || !std::getline(fields, arpa, '\t') ||
            !std::getline(fields, mode, '\t')) throw std::invalid_argument("Invalid ARPAbet lexicon entry: " + name);
        const bool exact = io::trim_ascii_whitespace(mode) == "exact";
        auto ipa = arpabet_to_ipa(arpa, false);
        auto possessive = config_.inflection == Inflection::EnglishArpabet ? arpabet_to_ipa(arpa, true) : std::string{};
        std::string key;
        for (const auto & word : scan_words(name)) {
            if (!key.empty()) key += ' ';
            auto part = name.substr(word.start, word.end - word.start);
            key += exact ? part : fold(part, config_.keys);
        }
        if (key.empty()) continue;
        const auto gaps = std::count(key.begin(), key.end(), ' ');
        // One spelling can expand into several spoken words. Only a phrase
        // needs one pronunciation group per source word to restore separators.
        if (gaps == 0) {
            std::replace(ipa.begin(), ipa.end(), '\t', ' ');
            std::replace(possessive.begin(), possessive.end(), '\t', ' ');
        } else if (std::count(ipa.begin(), ipa.end(), '\t') != gaps ||
            (!possessive.empty() && std::count(possessive.begin(), possessive.end(), '\t') != gaps))
            throw std::invalid_argument("Mismatched pronunciation groups for " + key);
        longest_ = std::max(longest_, size_t(gaps + 1));
        (exact ? exact_ : folded_)[key] = std::move(ipa);
        if (!possessive.empty())
            (exact ? exact_possessive_ : folded_possessive_)[key] = std::move(possessive);
    }
}

std::vector<PronunciationSpan> PronunciationLexicon::resolve_words(std::string_view input) const {
    const auto chars = codepoint_spans(input);
    std::vector<PronunciationSpan> words;
    size_t start = 0;
    bool number = false;
    for (size_t i = 0; i <= chars.size(); ++i) {
        if (i < chars.size() && !is_unicode_whitespace(chars[i].codepoint)) {
            number |= is_ascii_digit(chars[i].codepoint);
            continue;
        }
        const auto lexical = [](const auto & ch) {
            return is_unicode_letter(ch.codepoint) || is_unicode_number(ch.codepoint) || is_unicode_mark(ch.codepoint);
        };
        size_t first = start, last = i;
        while (first < last && !lexical(chars[first])) ++first;
        while (last > first && !lexical(chars[last - 1])) --last;
        const auto end = i < chars.size() ? chars[i].start : input.size();
        if (start < i) {
            const auto begin = chars[start].start;
            const auto core_end = first == last ? begin : chars[last - 1].end;
            const auto core_begin = number || first == last ? begin : chars[first].start;
            const auto tail = input.substr(core_end, end - core_end);
            const auto suffix = number ? tail.find_first_of(".,!?;:") : 0;
            const auto stop = suffix == tail.npos ? end : core_end + suffix;
            auto & word = words.emplace_back(PronunciationSpan{begin, end,
                number ? Kind::Unresolved : Kind::Literal, std::string(input.substr(core_begin, stop - core_begin))});
            for (char ch : tail)
                if (std::string_view(".,!?;:").find(ch) != input.npos) word.punctuation += ch;
        }
        start = i + 1;
        number = false;
    }
    constexpr std::u32string_view vowels = U"aeiouɑɐɒæɔəɘɚɛɜɝɞɨɪʊʌɤøœɶɯɵʉʏᵻ";
    for (size_t i = 0; i < words.size(); ++i) {
        auto & span = words[i];
        if (span.value.empty() || span.kind == Kind::Unresolved) continue;
        const auto key = fold(span.value, config_.keys);
        auto value = reading(span.value);
        if (auto variant = before_vowel_.find(key); variant != before_vowel_.end() && i + 1 < words.size() &&
            (span.value == key || !exact_.count(span.value)) && span.punctuation.empty()) {
            const auto next = exact_.find(fold(words[i + 1].value, config_.keys));
            if (next != exact_.end()) {
                for (auto cp : decode_codepoints(next->second)) {
                    if (cp == U'ˈ' || cp == U'ˌ') continue;
                    if (vowels.find(cp) != vowels.npos) value = variant->second;
                    break;
                }
            }
        }
        if (value.empty() && key.find('-') != key.npos) {
            for (auto j = key.find_first_not_of('-'); j != key.npos;) {
                const auto end = key.find('-', j);
                const auto part = lookup(key.substr(j, end - j));
                if (!part) { value.clear(); break; }
                if (!value.empty()) value += ' ';
                value += *part;
                j = key.find_first_not_of('-', end);
            }
        }
        span.kind = value.empty() ? Kind::Unresolved : Kind::Reading;
        if (!value.empty()) span.value = std::move(value);
    }
    return words;
}

std::vector<PronunciationSpan> PronunciationLexicon::resolve(std::string_view input) const {
    std::vector<PronunciationSpan> out;
    if (input.empty()) return out;
    if (config_.format == LexiconFormat::ArpabetTsv) {
        const auto words = scan_words(input);
        for (size_t i = 0; i < words.size();) {
            const auto begin = words[i].start;
            size_t next = i + 1;
            std::string key, best;
            for (size_t j = i; j < std::min(words.size(), i + longest_); ++j) {
                if (j > i) {
                    const auto end = words[j - 1].end;
                    const auto gap = input.substr(end, words[j].start - end);
                    if (gap != " " && gap != "-" && gap != "‐") break;
                    key += ' ';
                }
                key += input.substr(words[j].start, words[j].end - words[j].start);
                if (auto hit = reading(key); !hit.empty()) {
                    best = std::move(hit);
                    next = j + 1;
                }
            }
            const auto end = words[next - 1].end;
            if (best.empty()) {
                out.push_back({begin, end, Kind::Unresolved, std::string(input.substr(begin, end - begin))});
            } else {
                size_t pos = 0;
                for (size_t j = i; j < next; ++j) {
                    const auto stop = best.find('\t', pos);
                    out.push_back({words[j].start, words[j].end, Kind::Reading, best.substr(pos, stop - pos)});
                    pos = stop + 1;
                }
            }
            i = next;
        }
        return out;
    }

    if (config_.format == LexiconFormat::IpaTsv) return resolve_words(input);

    const auto pieces = lexical_pieces(input);
    out.reserve(pieces.size());
    for (size_t i = 0; i < pieces.size(); ++i) {
        const auto & piece = pieces[i];
        if (!piece.word) {
            out.push_back({piece.begin, piece.end, Kind::Literal, piece.value});
            continue;
        }
        const bool adjacent = (i >= 2 && pieces[i - 1].value == " " && pieces[i - 2].single) ||
            (i + 2 < pieces.size() && pieces[i + 1].value == " " && pieces[i + 2].single);
        const auto resolve_part = [&](std::string word, size_t begin, size_t end, bool single, bool whole) {
            if (config_.keys == Keys::LatinUpper) word = ipa_dictionary_key(word);
            if (word.find_first_not_of("'-") == word.npos) {
                out.push_back({begin, end, Kind::Literal, word});
                return true;
            }
            char32_t initial;
            if ((single || word.size() != try_decode_first(word, initial)) && !heteronyms_.count(word)) {
                auto value = reading(word);
                if (!value.empty()) {
                    out.push_back({begin, end, Kind::Reading, std::move(value)});
                    return true;
                }
                if (whole && word.find('-') != word.npos) return false;
            }
            out.push_back({begin, end, Kind::Unresolved, word});
            return true;
        };
        if (resolve_part(piece.value, piece.begin, piece.end, piece.single && !adjacent, true)) continue;
        const auto source = input.substr(piece.begin, piece.end - piece.begin);
        for (auto start = source.find_first_not_of('-'); start != source.npos;) {
            const auto end = source.find('-', start);
            auto part = std::string(source.substr(start, end - start));
            for (size_t pos = 0; (pos = part.find("’", pos)) != part.npos;) part.replace(pos, 3, "'");
            if (start && source.find_first_not_of('-') != start)
                out.push_back({piece.begin + start - 1, piece.begin + start, Kind::Literal, "-"});
            resolve_part(part, piece.begin + start, piece.begin + (end == source.npos ? source.size() : end), false, false);
            start = source.find_first_not_of('-', end);
        }
    }
    return out;
}

} // namespace engine::text
