#include "engine/framework/text/codepoints.h"
#include "engine/community_models/inflect_v2/frontend.h"

#include "engine/framework/io/text.h"
#include "engine/framework/text/espeak_phonemizer.h"
#include "engine/framework/text/preparation.h"
#include "engine/framework/text/text_normalization.h"

#include "engine/framework/text/TN/languages.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <memory>
#include <regex>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace engine::models::inflect_v2 {
namespace prep = engine::text::normalization;
namespace {

const prep::PreparationOptions kCollapse{prep::UnicodeForm::Preserve, prep::Whitespace::Collapse};

constexpr audio::EspeakOptions kEspeakOptions{";:,.!?\"¡¿«»—", audio::EspeakIpa::Plain, false};

template <typename Fn>
std::string regex_transform(const std::string & input, const std::regex & pattern, Fn fn) {
    std::string out;
    size_t cursor = 0;
    for (std::sregex_iterator it(input.begin(), input.end(), pattern), end; it != end; ++it) {
        const auto & match = *it;
        const size_t position = static_cast<size_t>(match.position());
        out.append(input, cursor, position - cursor);
        out += fn(match);
        cursor = position + static_cast<size_t>(match.length());
    }
    out.append(input, cursor, std::string::npos);
    return out;
}

// Room and street identifiers use "oh" for internal zeroes.
std::string identifier_digits(std::string_view digits) {
    static const prep::EnglishNumberWords words;
    if (digits.size() == 1) return words.integer(digits);
    return words.integer(digits.substr(0, 1)) + " " + words.digits(digits.substr(1), "oh");
}

const std::unordered_map<char, std::string> & letter_names() {
    static const std::unordered_map<char, std::string> names = {
        {'A', "ay"}, {'B', "bee"}, {'C', "see"}, {'D', "dee"}, {'E', "ee"},
        {'F', "eff"}, {'G', "gee"}, {'H', "aitch"}, {'I', "eye"}, {'J', "jay"},
        {'K', "kay"}, {'L', "ell"}, {'M', "em"}, {'N', "en"}, {'O', "oh"},
        {'P', "pee"}, {'Q', "cue"}, {'R', "ar"}, {'S', "ess"}, {'T', "tee"},
        {'U', "you"}, {'V', "vee"}, {'W', "double you"}, {'X', "ex"},
        {'Y', "why"}, {'Z', "zee"},
    };
    return names;
}

prep::Language english_rules() {
    prep::EnglishOptions options;
    options.numbers.conjunction = prep::CardinalConjunction::And;
    options.date_order = prep::DateOrder::MonthDayYear;
    options.numeric_classes = std::vector<prep::NumericClass>{};
    options.years = prep::EnglishYearReading::Cardinal;
    options.time_patterns = {
        {{{"notation", "clock"}, {"second", ""}, {"minute", "0"}, {"meridiem", ""}}, "{hour_words} o clock"},
        {{{"notation", "clock"}, {"second", ""}, {"minute", "0"}}, "{hour_words} o clock {meridiem_words}"},
        {{}, "{default}"},
    };
    options.date_patterns = {
        {{{"year", "[1-9][0-9]*"}}, "{month_name} {day_words} {year_words}"},
        {{}, "{default}"},
    };
    options.abbreviations.clear();
    options.case_sensitive_abbreviations.clear();
    auto language = prep::english(std::move(options));
    // Inflect recognizes complete words. Attached letters are part of the
    // identifier except for ordinals and explicit model vocabulary.
    language.add_rules({
        {prep::Regex, 90, R"(\$([0-9][0-9,]*)(?:\.([0-9]{1,2}))?)",
            [](const std::cmatch & m, const prep::Context &) -> prep::Value {
                auto amount = m[1].str();
                amount.erase(std::remove(amount.begin(), amount.end(), ','), amount.end());
                return prep::Money{{amount, m[2].str()}, "USD", ""};
            }},
        {prep::Regex, 80, R"(\b([0-9]{1,2})/([0-9]{1,2})/((?:19|20)[0-9]{2})\b)",
            [](const std::cmatch & m, const prep::Context &) -> std::optional<prep::Value> {
                prep::Date date{std::stoi(m[3]), std::stoi(m[1]), std::stoi(m[2])};
                if (!prep::valid_date(date.year, date.month, date.day)) return std::nullopt;
                return date;
            }},
        {prep::Regex, 70, R"(\b([0-9]{1,2})(?::([0-9]{2})(?:\s*([AaPp])\.?\s*[Mm]\.?)?|\s*([AaPp])\.?\s*[Mm]\.?)\b)",
            [](const std::cmatch & m, const prep::Context &) -> prep::Value {
                auto period = io::lowercase_ascii(m[3].str() + m[4].str());
                if (!period.empty()) period += 'm';
                return prep::Time{std::stoi(m[1]), m[2].matched ? std::stoi(m[2]) : 0, {}, period,
                                  m[2].matched ? prep::TimeNotation::Clock : prep::TimeNotation::HourOnly};
            }},
        {prep::Regex, 60, R"(\b([0-9]{3})-([0-9]{4})\b)",
            [](const std::cmatch & m, const prep::Context &) -> prep::Value {
                return prep::Telephone{{m[1].str(), m[2].str()}};
            }},
    });
    return language;
}

prep::Language number_rules(prep::Verbalizer verbalize) {
    // Match only the original standalone number forms, including inside URLs.
    return prep::Language{"en", {
        {prep::Regex, 40, R"(\b[0-9]+(?:\.[0-9]+){2,}\b)",
            [](const std::cmatch & m, const prep::Context &) -> prep::Value {
                prep::Version version;
                const auto value = m.str();
                size_t start = 0;
                for (;;) {
                    const auto dot = value.find('.', start);
                    auto part = value.substr(start, dot - start);
                    const auto significant = part.find_first_not_of('0');
                    version.components.push_back(significant == part.npos ? "0" : part.substr(significant));
                    if (dot == value.npos) return version;
                    start = dot + 1;
                }
            }},
        {prep::Regex, 30, R"(\b([0-9]+)(?:[sS][tT]|[nN][dD]|[rR][dD]|[tT][hH])\b)",
            [](const std::cmatch & m, const prep::Context &) -> prep::Value {
                return prep::Number{m[1].str(), "", false, prep::NumberReading::Ordinal};
            }},
        {prep::Regex, 20, R"(\b([0-9]+(?:,[0-9]{3})*)\.([0-9]+)\b)",
            [](const std::cmatch & m, const prep::Context &) -> prep::Value {
                auto integer = m[1].str();
                integer.erase(std::remove(integer.begin(), integer.end(), ','), integer.end());
                return prep::Number{integer, m[2].str()};
            }},
        {prep::Regex, 10, R"(\b[0-9][0-9,]*\b)",
            [](const std::cmatch & m, const prep::Context &) -> prep::Value {
                auto digits = m.str();
                digits.erase(std::remove(digits.begin(), digits.end(), ','), digits.end());
                const bool identifier = digits.size() >= 5 && digits.compare(0, 2, "20") != 0;
                return prep::Number{digits, "", false, identifier ? prep::NumberReading::Digits : prep::NumberReading::Cardinal};
            }},
    }, std::move(verbalize)};
}

const std::unordered_map<uint32_t, int32_t> & symbol_ids() {
    static const auto ids = [] {
        const std::string symbols =
            "_;:,.!?¡¿—…\"«»“” "
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
            "ɑɐɒæɓʙβɔɕçɗɖðʤəɘɚɛɜɝɞɟʄɡɠɢʛɦɧħɥʜɨɪʝɭɬɫɮʟɱɯɰŋɳɲɴøɵɸθœɶʘɹɺɾɻʀʁɽʂʃʈʧʉʊʋⱱʌɣɤʍχʎʏʑʐʒʔʡʕʢǀǁǂǃˈˌːˑʼʴʰʱʲʷˠˤ˞↓↑→↗↘'̩'ᵻ";
        std::unordered_map<uint32_t, int32_t> result;
        const auto points = text::utf8_to_utf32(symbols);
        for (size_t index = 0; index < points.size(); ++index) {
            result.emplace(points[index], static_cast<int32_t>(index));
        }
        if (points.size() != 178) {
            throw std::runtime_error("Inflect v2 compiled symbol inventory is invalid");
        }
        return result;
    }();
    return ids;
}

}  // namespace

struct InflectV2Frontend::State {
    State(
        const std::filesystem::path & library_path,
        const std::filesystem::path & data_path)
        : espeak(library_path, data_path, {"en-us"}) {}

    audio::EspeakPhonemizer espeak;
};

InflectV2Frontend::InflectV2Frontend(
    std::filesystem::path espeak_library_path,
    std::filesystem::path espeak_data_path)
    : state_(std::make_unique<State>(espeak_library_path, espeak_data_path)) {}

InflectV2Frontend::~InflectV2Frontend() = default;
InflectV2Frontend::InflectV2Frontend(InflectV2Frontend &&) noexcept = default;
InflectV2Frontend & InflectV2Frontend::operator=(InflectV2Frontend &&) noexcept = default;

std::string InflectV2Frontend::normalize(const std::string & input) {
    std::string text = input;
    static constexpr std::pair<const char *, const char *> punctuation[] = {
        {"–", "-"}, {"—", ", "}, {"…", "..."}, {"(", ", "}, {")", ", "},
        {"[", ", "}, {"]", ", "}, {"{", ", "}, {"}", ", "},
    };
    for (const auto & [from, to] : punctuation)
        text = engine::text::replace_all(std::move(text), from, to);
    text = prep::prepare_text(text, {prep::UnicodeForm::Preserve, prep::Whitespace::Collapse,
                                     prep::LetterCase::Preserve, prep::Quotes::Ascii});

    static const prep::Frontend vocabulary(prep::Language{"en", {
        {prep::Literal, 110, "PyTorch", "pie torch"},
        {prep::Literal, 110, "RTX 3060", "ar tee ex thirty sixty"},
        {prep::Literal, 110, "RTX 3090", "ar tee ex thirty ninety"},
        {prep::Literal, 110, "RTX 4090", "ar tee ex forty ninety"},
        {prep::Literal, 110, "RTX 5080", "ar tee ex fifty eighty"},
        {prep::Literal, 110, "RTX 5090", "ar tee ex fifty ninety"},
        {prep::Literal, 110, "SQLite", "ess cue lite"},
        {prep::Literal, 110, "USB-C", "you ess bee see"},
        {prep::Literal, 110, "Qwen3", "Qwen three"},
    }});
    text = vocabulary.normalize(text);

    // Inflect requires only a leading word boundary, even before an attached name.
    if (text.find('.') != text.npos) {
        static const std::regex abbreviation(
            R"(\b(?:dr|mr|mrs|ms|prof|st|vs|etc|e\.g|i\.e)\.)", std::regex::icase);
        static const std::unordered_map<std::string, std::string> readings = {
            {"dr.", "doctor"}, {"mr.", "mister"}, {"mrs.", "missus"}, {"ms.", "miss"},
            {"prof.", "professor"}, {"st.", "saint"}, {"vs.", "versus"}, {"etc.", "et cetera"},
            {"e.g.", "for example"}, {"i.e.", "that is"},
        };
        text = regex_transform(text, abbreviation, [](const std::smatch & match) {
            return readings.at(io::lowercase_ascii(match.str()));
        });
        static const std::regex initials(R"(\b(?:[A-Z]\.){2,})");
        text = regex_transform(text, initials, [](const std::smatch & match) {
            auto letters = match.str();
            letters.pop_back();
            std::replace(letters.begin(), letters.end(), '.', ' ');
            return letters;
        });
    }

    static const std::regex labeled(
        R"(\b(apartment|apt\.?|suite|unit|room|flight|extension|order|invoice|locker|aisle|gate)\s+([A-Za-z]?)([0-9]{1,4})([A-Za-z]?)\b)",
        std::regex::icase);
    text = regex_transform(text, labeled, [](const std::smatch & match) {
        static const prep::EnglishNumberWords words({prep::CompoundWordJoin::Space, prep::ScaleWordJoin::Space,
                                                    prep::CardinalConjunction::And});
        std::string out = match[1].str() + " ";
        if (match[2].length()) out += letter_names().at(std::toupper(*match[2].first)) + " ";
        const auto digits = match[3].str();
        out += digits.size() == 3 || digits.front() == '0' ? identifier_digits(digits) : words.integer(digits);
        if (match[4].length()) out += " " + letter_names().at(std::toupper(*match[4].first));
        return out;
    });
    static const std::regex street(R"(\b([0-9]{3})(\s+(?:North|South|East|West)\b))", std::regex::icase);
    text = regex_transform(text, street, [](const std::smatch & match) {
        return identifier_digits(match[1].str()) + match[2].str();
    });
    static const auto english = english_rules();
    static const prep::Frontend frontend(english);
    static const prep::Frontend numbers(number_rules(english.verbalize));
    text = frontend.normalize(text);
    text = numbers.normalize(text);

    // Original ASCII boundaries also separate acronyms adjacent to non-Latin text.
    static const std::regex acronym(R"(\b[A-Z]{2,}\b)");
    text = regex_transform(text, acronym, [](const std::smatch & match) {
        std::string out;
        for (char letter : match.str()) {
            if (!out.empty()) out += ' ';
            out += letter_names().at(letter);
        }
        return out;
    });
    static const std::regex repeated_commas(",(?:\\s*,)+");
    text = std::regex_replace(text, repeated_commas, ",");
    static const std::regex comma_before_end(",\\s*([.!?])");
    text = std::regex_replace(text, comma_before_end, "$1");
    static const std::regex space_before_mark("\\s+([,;:.!?])");
    text = std::regex_replace(text, space_before_mark, "$1");
    static const std::regex missing_space("([,;:.!?])(?=\\S)");
    text = std::regex_replace(text, missing_space, "$1 ");
    return prep::prepare_text(text, kCollapse);
}

InflectV2FrontendOutput InflectV2Frontend::encode(const std::string & text) const {
    InflectV2FrontendOutput out;
    out.normalized_text = normalize(text);
    if (out.normalized_text.empty()) {
        throw std::runtime_error("Inflect v2 text must not be empty");
    }
    out.phoneme_text = prep::prepare_text(state_->espeak.phonemize(out.normalized_text, kEspeakOptions), kCollapse);
    out.phoneme_text = engine::text::replace_all(std::move(out.phoneme_text), "sˈæskɐtʃˌuːən", "sɐskˈætʃəwən");
    out.phoneme_text = engine::text::replace_all(std::move(out.phoneme_text), "flʊɹɹˈɛsənt", "flʊˈɹɛsənt");
    if (out.phoneme_text.empty()) {
        throw std::runtime_error("Inflect v2 eSpeak-ng produced no phonemes");
    }
    out.token_ids = tokens_from_phonemes(out.phoneme_text);
    return out;
}

std::vector<int32_t> InflectV2Frontend::tokens_from_phonemes(
    const std::string & phoneme_text) {
    if (phoneme_text.empty()) {
        throw std::runtime_error("Inflect v2 phoneme input must not be empty");
    }
    const auto & ids = symbol_ids();
    const auto codepoints = text::utf8_to_utf32(phoneme_text);
    std::vector<int32_t> token_ids;
    token_ids.reserve(codepoints.size() * 2 + 1);
    token_ids.push_back(0);
    for (const uint32_t codepoint : codepoints) {
        const auto found = ids.find(codepoint);
        if (found == ids.end()) {
            throw std::runtime_error(
                "Inflect v2 frontend produced unsupported phoneme codepoint " +
                std::to_string(codepoint));
        }
        token_ids.push_back(found->second);
        token_ids.push_back(0);
    }
    return token_ids;
}

std::vector<std::string> InflectV2Frontend::split_text(
    const std::string & input,
    int64_t limit) {
    if (limit <= 0) {
        throw std::runtime_error("Inflect v2 text_chunk_size must be positive");
    }
    const std::string normalized = prep::prepare_text(input, kCollapse);
    if (normalized.empty()) {
        return {};
    }
    std::vector<std::string> sentences;
    size_t begin = 0;
    for (size_t index = 0; index < normalized.size(); ++index) {
        if ((normalized[index] == '.' || normalized[index] == '!' ||
             normalized[index] == '?' || normalized[index] == ';' ||
             normalized[index] == ':') &&
            index + 1 < normalized.size() &&
            normalized[index + 1] == ' ') {
            sentences.push_back(io::trim_ascii_whitespace(normalized.substr(begin, index + 1 - begin)));
            begin = index + 2;
            index = begin - 1;
        }
    }
    if (begin < normalized.size()) {
        sentences.push_back(io::trim_ascii_whitespace(normalized.substr(begin)));
    }

    std::vector<std::string> chunks;
    const size_t budget = static_cast<size_t>(limit);
    for (const auto & sentence : sentences) {
        if (sentence.size() <= budget) {
            chunks.push_back(sentence);
            continue;
        }
        const auto points = text::utf8_to_utf32(sentence);
        std::u32string_view remaining(points);
        while (remaining.size() > budget) {
            const auto punctuation = remaining.find_last_of(U",;:", budget);
            size_t split_at = punctuation != remaining.npos && punctuation >= budget / 2
                ? punctuation + 1 : remaining.rfind(U' ', budget + 1);
            if (split_at == remaining.npos || split_at < budget / 2) split_at = budget;
            chunks.push_back(io::trim_ascii_whitespace(text::utf32_to_utf8(remaining.substr(0, split_at))));
            remaining.remove_prefix(split_at);
            while (!remaining.empty() && remaining.front() == U' ') remaining.remove_prefix(1);
        }
        if (!remaining.empty()) chunks.push_back(text::utf32_to_utf8(remaining));
    }
    return chunks;
}

double InflectV2Frontend::boundary_pause_seconds(const std::string & chunk) {
    const std::string value = io::trim_ascii_whitespace(chunk);
    if (value.empty()) {
        return 0.08;
    }
    switch (value.back()) {
        case '?': return 0.28;
        case '!': return 0.24;
        case '.': return 0.22;
        case ';': return 0.16;
        case ':': return 0.13;
        case ',': return 0.09;
        default: return 0.08;
    }
}

}  // namespace engine::models::inflect_v2
