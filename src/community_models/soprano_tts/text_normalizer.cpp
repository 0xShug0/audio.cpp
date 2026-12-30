#include "engine/framework/text/transliteration/ascii.h"
#include "engine/framework/text/TN/languages.h"
#include "engine/framework/text/TN/text_rules.h"
#include "engine/framework/text/codepoints.h"
#include "engine/community_models/soprano_tts/text_normalizer.h"

#include "engine/framework/text/text_normalization.h"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <regex>
#include <string>
#include <utility>
#include <vector>

namespace engine::community_models::soprano_tts {
namespace tn = engine::text::normalization;
namespace {

#include "soprano_unidecode_table.inc"

std::string normalize_newlines(const std::string & text) {
    static const tn::PreparationOptions options{
        tn::UnicodeForm::Preserve, tn::Whitespace::Trim, tn::LetterCase::Preserve, tn::Quotes::Preserve,
        tn::TerminalPunctuation{".", {"!", "?"}}};
    std::string out;
    size_t start = 0;
    for (;;) {
        const size_t end = text.find('\n', start);
        const size_t stop = end == std::string::npos ? text.size() : end;
        const auto line = tn::prepare_text(std::string_view(text).substr(start, stop - start), options);
        if (!line.empty()) {
            if (!out.empty()) {
                out.push_back(' ');
            }
            out += line;
        }
        if (end == std::string::npos) {
            break;
        }
        start = end + 1;
    }
    return out;
}

const tn::EnglishNumberWords words({tn::CompoundWordJoin::Hyphen, tn::ScaleWordJoin::Comma});

// Port of _expand_time. Note: the reference h:m:s branch has a Python quirk
// where a bare `{minutes}` inside the f-string renders a one-element set, so
// non-"oh" minute values come out as "{'25'}" (braces + quotes). The braces
// are then turned into commas by the parentheses rule of normalize_special,
// reproducing e.g. "3:25:10" -> "three, 'twenty-five', ten".
std::string expand_time(const std::string & value) {
    std::vector<std::string> parts;
    size_t start = 0;
    for (;;) {
        const size_t colon = value.find(':', start);
        parts.push_back(value.substr(
            start, colon == std::string::npos ? std::string::npos : colon - start));
        if (colon == std::string::npos) {
            break;
        }
        start = colon + 1;
    }

    const auto oh = [](const std::string & unit) {
        return "oh " + unit.substr(1);
    };
    if (parts.size() == 2) {
        const std::string & hours = parts[0];
        const std::string & minutes = parts[1];
        if (minutes == "00") {
            const int hour = std::stoi(hours);
            if (hour == 0) {
                return "0";
            }
            if (hour > 12) {
                return hours + " minutes";
            }
            return hours + " o'clock";
        }
        return hours + " " + (minutes[0] == '0' ? oh(minutes) : minutes);
    }
    const std::string & hours = parts[0];
    const std::string & minutes = parts[1];
    const std::string & seconds = parts[2];
    const auto seconds_part = [&]() -> std::string {
        if (seconds == "00") {
            return "";
        }
        return seconds[0] == '0' ? oh(seconds) : seconds;
    };
    if (std::stoi(hours) != 0) {
        const std::string minute_part = minutes == "00"
            ? "oh oh"
            : (minutes[0] == '0' ? oh(minutes) : "{'" + minutes + "'}");
        return hours + " " + minute_part + " " + seconds_part();
    }
    if (minutes != "00") {
        return minutes + " " + seconds_part();
    }
    return seconds;
}

// Resolve structured inputs before interpreting punctuation as operators.
// The expansions still contain digits for the final year/number reading.
std::string normalize_numbers(const std::string & input) {
    if (input.find_first_of("0123456789") == input.npos) return input;
    static const tn::Frontend quantities(tn::Language{"en", {
        {tn::Regex, 30, R"(#(?=[0-9]))", "number "},
        {tn::Regex, 20, R"(\b([0-9]+)[kK]\b)", "$1 thousand"},
        {tn::Regex, 20, R"(\b([0-9]+)[mM]\b)", "$1 million"},
        {tn::Regex, 20, R"(\b([0-9]+)[bB]\b)", "$1 billion"},
        {tn::Regex, 20, R"(\b([0-9]+)[tT]\b)", "$1 trillion"},
    }});
    // Scale suffixes must see the original word boundaries before comma removal.
    static const tn::Frontend grouping(tn::Language{"en", {
        {tn::Regex, 10, R"([0-9][0-9,]*,[0-9]+)",
            [](const std::cmatch & m, const tn::Context &) -> tn::Value {
                auto digits = m.str();
                digits.erase(std::remove(digits.begin(), digits.end(), ','), digits.end());
                return tn::Expansion{digits};
            }},
    }});
    static const tn::Frontend dates(tn::Language{"en", {
        {tn::Regex, 50, R"((^|[^/])(\d\d?)[/-](\d\d?)[/-](\d\d(?:\d\d)?)($|[^/]))", "$1$2 dash $3 dash $4$5"},
    }});
    static const tn::Frontend phones(tn::Language{"en", {
        {tn::Regex, 40, R"(\(?(\d{3})\)?[-.\s](\d{3})[-.\s]?(\d{4}))",
            [](const std::cmatch & m, const tn::Context &) -> tn::Value {
                std::string grouped;
                for (size_t i = 1; i < m.size(); ++i) {
                    if (i > 1) grouped += ", ";
                    for (auto digit = m[i].first; digit != m[i].second; ++digit) {
                        if (digit != m[i].first) grouped += ' ';
                        grouped += *digit;
                    }
                }
                return tn::Expansion{grouped};
            }},
    }});
    static const tn::Frontend times(tn::Language{"en", {
        {tn::Regex, 30, R"(\d\d?:\d\d(?::\d\d)?)",
            [](const std::cmatch & m, const tn::Context &) -> tn::Value {
                return tn::Expansion{expand_time(m.str())};
            }},
    }});
    static const tn::Frontend money(tn::Language{"en", {
        {tn::Regex, 20, R"(\$([0-9]*)(?:\.([0-9]+))?)",
            [](const std::cmatch & m, const tn::Context &) -> std::optional<tn::Value> {
                if (!m[1].length() && !m[2].length()) return std::nullopt;
                const auto dollars = m[1].length() ? m[1].str() : "0";
                const auto cents = m[2].length() ? m[2].str() : "0";
                const auto major = tn::parse_integer_digits(dollars);
                const auto minor = tn::parse_integer_digits(cents);
                std::string spoken;
                if (major != 0 || minor == 0) spoken = words.integer(dollars) + (major == 1 ? " dollar" : " dollars");
                if (minor != 0) {
                    if (major != 0) spoken += ", ";
                    spoken += words.integer(cents) + (minor == 1 ? " cent" : " cents");
                }
                return tn::Expansion{spoken};
            }},
    }});
    static const tn::Frontend decimals(tn::Language{"en", {
        {tn::Regex, 10, R"(\d+(?:\.\d+)+)",
            [](const std::cmatch & m, const tn::Context &) -> tn::Value {
                const auto digits = m.str();
                const auto dot = digits.find('.');
                auto expanded = digits.substr(0, dot);
                for (size_t i = dot; i < digits.size(); ++i) {
                    if (digits[i] == '.') expanded += " point";
                    else { expanded += ' '; expanded += digits[i]; }
                }
                return tn::Expansion{expanded};
            }},
    }});
    auto out = quantities.normalize(input);
    if (out.find(',') != out.npos) out = grouping.normalize(out);
    if (out.find_first_of("/-") != out.npos) out = dates.normalize(out);
    out = phones.normalize(out);
    if (out.find(':') != out.npos) out = times.normalize(out);
    if (out.find('$') != out.npos) out = money.normalize(out);
    if (out.find('.') != out.npos) out = decimals.normalize(out);
    static const std::regex multiply(R"((\d)\s?\*\s?(\d))");
    static const std::regex divide(R"((\d)\s?/\s?(?=\d))");
    static const std::regex add(R"((\d)\s?\+\s?(\d))");
    static const std::regex subtract(R"((\d)-(?=-\d)|-\s?(?=\d))");
    out = std::regex_replace(out, multiply, "$1 times $2");
    out = std::regex_replace(out, divide, "$1 over ");
    out = std::regex_replace(out, add, "$1 plus $2");
    out = std::regex_replace(out, subtract, "$1 minus ");

    // Ordinals precede letter/digit splitting. Scale suffixes have already
    // been resolved at the original word boundaries.
    static const tn::Frontend ordinals(tn::Language{"en", {
        {tn::Regex, 1, R"((\d+)(?:st|nd|rd|th))",
            [](const std::cmatch & m, const tn::Context &) -> tn::Value {
                const auto digits = m[1].str();
                const auto value = tn::parse_integer_digits(digits);
                if (value && *value >= 100 && *value % 100 == 0 && *value % 1000 != 0)
                    return tn::Expansion{words.integer(std::to_string(*value / 100)) + " hundredth"};
                return tn::Expansion{words.ordinal(digits)};
            }},
    }});
    out = ordinals.normalize(out);
    static const std::regex boundary(R"(([0-9])(?=[A-Za-z])|([A-Za-z])(?=[0-9]))");
    out = std::regex_replace(out, boundary, "$& ");
    static const tn::Frontend numbers(tn::Language{"en", {
        {tn::Regex, 1, R"(\d+)",
            [](const std::cmatch & m, const tn::Context &) -> tn::Value {
                const auto digits = m.str();
                if (digits.size() > 18) return tn::Expansion{words.digits(digits)};
                const auto n = std::stoll(digits);
                return tn::Expansion{n > 1000 && n < 3000 ? words.year(static_cast<int>(n)) : words.integer(digits)};
            }},
    }});
    return numbers.normalize(out);
}

tn::Language lexical_rules() {
    tn::EnglishOptions options;
    options.numeric_classes = std::vector<tn::NumericClass>{};
    options.abbreviations.clear();
    options.case_sensitive_abbreviations.clear();
    // Reference table 1: "\b<abbr>\." (IGNORECASE).
    static const std::pair<const char *, const char *> dot_abbreviations[] = {
        {"mrs", "misess"}, {"ms", "miss"}, {"mr", "mister"}, {"dr", "doctor"},
        {"st", "saint"}, {"co", "company"}, {"jr", "junior"}, {"maj", "major"},
        {"gen", "general"}, {"drs", "doctors"}, {"rev", "reverend"},
        {"lt", "lieutenant"}, {"hon", "honorable"}, {"sgt", "sergeant"},
        {"capt", "captain"}, {"esq", "esquire"}, {"ltd", "limited"},
        {"col", "colonel"}, {"ft", "fort"},
    };
    // Reference table 2: "\b<abbr>\b" (case-sensitive).
    static const std::pair<const char *, const char *> cased_abbreviations[] = {
        {"Hz", "hertz"}, {"kHz", "kilohertz"}, {"KBs", "kilobytes"},
        {"KB", "kilobyte"}, {"MBs", "megabytes"}, {"MB", "megabyte"},
        {"GBs", "gigabytes"}, {"GB", "gigabyte"}, {"TBs", "terabytes"},
        {"TB", "terabyte"}, {"APIs", "a p i's"}, {"API", "a p i"},
        {"CLIs", "c l i's"}, {"CLI", "c l i"}, {"CPUs", "c p u's"},
        {"CPU", "c p u"}, {"GPUs", "g p u's"}, {"GPU", "g p u"},
        {"Ave", "avenue"}, {"etc", "et cetera"}, {"Mon", "monday"},
        {"Tues", "tuesday"}, {"Wed", "wednesday"}, {"Thurs", "thursday"},
        {"Fri", "friday"}, {"Sat", "saturday"}, {"Jan", "january"},
        {"Feb", "february"}, {"Mar", "march"}, {"Apr", "april"},
        {"Aug", "august"}, {"Sept", "september"}, {"Oct", "october"},
        {"Nov", "november"}, {"Dec", "december"}, {"and/or", "and or"},
    };
    for (const auto & [abbr, value] : dot_abbreviations)
        options.abbreviations.emplace_back(std::string(abbr) + ".", value);
    for (const auto & [abbr, value] : cased_abbreviations) {
        options.abbreviations.emplace_back(abbr, value);
        options.case_sensitive_abbreviations.emplace_back(abbr);
    }
    auto language = tn::english(std::move(options));
    language.add_rules({
        {tn::Regex, 20, R"(\b([A-Z]{2,})s\b)", "$1's"},
        tn::capital_words_rule("capitals", 10, tn::CapitalGroups::SplitWithinWords),
    });
    return language;
}

std::string normalize_special(const std::string & text) {
    static const std::regex link_header_re(R"((https?://))");
    static const std::regex dot_re(R"(([a-zA-Z])\.([a-zA-Z]))");
    static const std::regex open_bracket_re(R"([\(\[\{])");
    static const std::regex close_bracket_re(R"([\)\]\}](?=[^$.!?,]|$))");
    auto out = std::regex_replace(text, link_header_re, "h t t p s colon slash slash ");
    out = engine::text::replace_all(std::move(out), " - ", ", ");
    out = std::regex_replace(out, dot_re, "$1 dot $2");
    // Only paired brackets introduce pauses. Preserve adjacent text.
    const auto open = out.find_first_of("([{");
    const auto close = out.find_last_of(")]}");
    if (close == out.npos || open >= close) return out;
    auto group = std::regex_replace(out.substr(open, close - open), open_bracket_re, ", ");
    group = std::regex_replace(group, close_bracket_re, ", ");
    if (close + 1 < out.size() && std::string_view("$.!?,").find(out[close + 1]) == std::string_view::npos)
        group += ", ";
    return out.replace(open, close - open + 1, group);
}

std::string expand_special_characters(const std::string & text) {
    static const tn::Lexicon symbols = {
        {"@", " at "}, {"&", " and "}, {"%", " percent "}, {":", "."}, {";", ","},
        {"+", " plus "}, {"\\", " backslash "}, {"~", " about "},
        {"<=", " less than or equal to "}, {">=", " greater than or equal to "},
        {"<", " less than "}, {">", " greater than "}, {"=", " equals "},
        {"/", " slash "}, {"_", " "}, {"*", " "},
    };
    auto out = text;
    for (const auto & [symbol, reading] : symbols)
        out = engine::text::replace_all(std::move(out), symbol, reading);
    return out;
}

// Net whitelist of the reference `remove_unknown_characters()`: the first
// pass keeps [A-Za-z !$%&'*+,-./0-9<>?_] and the second drops "<>/_+".
// Everything else (brackets, quotes, colon, emoji, non-ASCII diacritics, ...)
// is stripped, exactly like the reference.
bool is_allowed_character(char ch) {
    const auto c = static_cast<unsigned char>(ch);
    return c == ' ' ||
        text::is_ascii_alnum(c) ||
        c == '!' || c == '$' || c == '%' || c == '&' || c == '\'' ||
        c == '*' || c == ',' || c == '-' || c == '.' || c == '?';
}

std::string remove_unknown_characters(const std::string & text) {
    std::string out;
    out.reserve(text.size());
    for (const char ch : text) {
        if (is_allowed_character(ch)) {
            out.push_back(ch);
        }
    }
    return out;
}
}  // namespace

std::string clean_soprano_text(const std::string & text) {
    std::string out = engine::text::replace_all(text, "—", " - ");
    static const text::AsciiTransliteration ascii{text::UnmappedCharacter::Remove, {}, kUnidecodeTable};
    out = text::transliterate_ascii(out, ascii);
    out = normalize_newlines(out);
    out = normalize_numbers(out);
    out = normalize_special(std::move(out));
    static const tn::Frontend lexical(lexical_rules(), {tn::RuleSelection::IncludeHeuristics, {}});
    out = lexical.normalize(out);
    out = expand_special_characters(std::move(out));
    out = tn::prepare_text(remove_unknown_characters(out),
                             {tn::UnicodeForm::Preserve, tn::Whitespace::Collapse, tn::LetterCase::Lower});
    static const tn::Frontend cleanup(tn::Language{"en", {
        tn::punctuation_rule("punctuation", 1, {U",.!?", {{U'.', 3, "..."}}}),
        tn::repetition_rule("letters", 1, text::is_ascii_alnum, 3, 2),
    }});
    return cleanup.normalize(out);
}
}  // namespace engine::community_models::soprano_tts
