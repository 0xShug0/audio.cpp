#if defined(__FreeBSD__)
#include <sys/types.h>
#undef minor
#undef major
#endif
#include "engine/framework/text/TN/rule_builders_internal.h"
#include "engine/framework/text/TN/rules.h"
#include "engine/framework/text/TN/number_words.h"
#include "engine/framework/text/TN/layout.h"
#include "engine/framework/io/text.h"

#include "engine/framework/text/codepoints.h"

#include <utf8proc.h>

#include <algorithm>
#include <array>
#include <iterator>
#include <memory>
#include <map>
#include <stdexcept>
#include <utility>

namespace engine::text::normalization {
Rule::Rule(RuleType type, int priority, std::string pattern, std::string replacement) {
    if (type == Literal) {
        *this = internal::literal_rule({}, priority, std::move(pattern), std::move(replacement));
    } else if (type == Regex) {
        *this = internal::regex_rule({}, priority, std::move(pattern),
            [replacement = std::move(replacement)](const std::cmatch & match, const Context &) -> std::optional<Value> {
                return Expansion{match.format(replacement)};
            });
    } else if (type == Protect) {
        if (!replacement.empty()) throw std::invalid_argument("TN Protect rule does not take a replacement");
        *this = internal::regex_rule({}, priority, std::move(pattern),
            [](const std::cmatch & match, const Context &) -> std::optional<Value> { return Protected{match.str()}; });
        phase = RulePhase::Protect;
    } else throw std::invalid_argument("unsupported TN rule type");
}

Rule::Rule(RuleType type, int priority, std::string pattern, RegexParser parse) {
    if (type != Regex && type != Protect) throw std::invalid_argument("TN regex callbacks require Regex or Protect");
    *this = internal::regex_rule({}, priority, std::move(pattern), std::move(parse));
    if (type == Protect) phase = RulePhase::Protect;
}

Language::Language(std::string tag, std::vector<Rule> rules, Verbalizer verbalize)
    : tag(std::move(tag)), verbalize(std::move(verbalize)) {
    add_rules(std::move(rules));
}

std::vector<Rule> Language::rules() && noexcept { return std::move(rules_); }

void Language::add_rules(std::vector<Rule> rules) {
    const auto begin = rules_.size();
    if (rules_.empty()) rules_ = std::move(rules);
    else rules_.insert(rules_.end(), std::make_move_iterator(rules.begin()), std::make_move_iterator(rules.end()));
    for (size_t i = begin; i < rules_.size(); ++i) {
        if (rules_[i].name.empty()) rules_[i].name = "custom." + std::to_string(i);
    }
}

namespace {

bool word(utf8proc_int32_t cp) {
    if (cp < 0x80) return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z') ||
        (cp >= '0' && cp <= '9') || cp == '_';
    const auto category = utf8proc_category(cp);
    return (category >= UTF8PROC_CATEGORY_LU && category <= UTF8PROC_CATEGORY_NO) || cp == '_';
}
struct Spelling { size_t end; std::string value; };
template<class Table>
std::optional<Spelling> spelling(std::string_view text, size_t pos,
    const Table & table, bool insensitive = false) {
    std::optional<Spelling> result;
    for (const auto & entry : table) {
        const auto candidate = text.substr(pos, entry.first.size());
        const bool matches = insensitive ? engine::io::lowercase_ascii(candidate) == engine::io::lowercase_ascii(entry.first) : candidate == entry.first;
        if (matches && (!result || pos + entry.first.size() > result->end)) result = Spelling{pos + entry.first.size(), std::string(entry.second)};
    }
    return result;
}
// One lexical vocabulary for signs in scalars, fractions and numeric guards.
constexpr std::array<std::pair<std::string_view, std::string_view>, 3> number_signs = {{{"+", "+"}, {"-", "-"}, {"−", "-"}}};
// Numeric punctuation is recognized for whole-token boundaries even when the
// selected language does not interpret that separator as a decimal or grouping.
constexpr std::array<std::pair<std::string_view, std::string_view>, 2> fraction_dividers = {{{"/", "/"}, {"⁄", "/"}}};
constexpr std::array<std::pair<std::string_view, std::string_view>, 5> numeric_marks = {{{".", ""}, {",", ""}, {":", ""}, {"٫", ""}, {"٬", ""}}};
// Ordinary leading bytes cannot continue a numeric token. Derive candidates
// from the shared vocabulary; Unicode decimal/category checks remain separate.
constexpr auto numeric_boundary = [] {
    std::array<bool, 256> allowed{};
    for (auto & entry : allowed) entry = true;
    for (size_t cp = '0'; cp <= '9'; ++cp) allowed[cp] = false;
    allowed['/'] = false;
    for (const auto & entry : numeric_marks) allowed[static_cast<unsigned char>(entry.first.front())] = false;
    for (const auto & entry : number_signs)
        if (entry.second == "-") allowed[static_cast<unsigned char>(entry.first.front())] = false;
    return allowed;
}();

size_t skip_space(std::string_view text, size_t pos) {
    while (pos < text.size()) {
        utf8proc_int32_t cp = 0;
        const auto width = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t *>(text.data() + pos),
            static_cast<utf8proc_ssize_t>(text.size() - pos), &cp);
        if (width < 0) throw std::invalid_argument("invalid UTF-8 in numeric whitespace");
        if (cp != '\t' && utf8proc_category(cp) != UTF8PROC_CATEGORY_ZS) break;
        pos += static_cast<size_t>(width);
    }
    return pos;
}
bool digit(char c) { return c >= '0' && c <= '9'; }
struct DecimalDigit { char value; size_t width; };
std::optional<DecimalDigit> decimal_digit(std::string_view text, size_t pos) {
    if (pos == text.size()) return std::nullopt;
    const auto byte = static_cast<unsigned char>(text[pos]);
    if (byte < 128) {
        if (!digit(text[pos])) return std::nullopt;
        return DecimalDigit{text[pos], 1};
    }
    utf8proc_int32_t cp = 0;
    const auto width = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t *>(text.data() + pos),
        static_cast<utf8proc_ssize_t>(text.size() - pos), &cp);
    if (width < 0) throw std::invalid_argument("invalid UTF-8 in numeric input");
    if (utf8proc_category(cp) != UTF8PROC_CATEGORY_ND) return std::nullopt;
    // Unicode Decimal digits are contiguous ordered 0..9 sets. Adjacent sets
    // (for example mathematical digits) are handled by the remainder.
    auto first = cp;
    while (first > 0 && utf8proc_category(first - 1) == UTF8PROC_CATEGORY_ND) --first;
    return DecimalDigit{static_cast<char>('0' + (cp - first) % 10), static_cast<size_t>(width)};
}
// Shared ASCII DNS-name grammar for email and URI recognition. A loop keeps
// parser stack depth independent of input length; no transport-size limit is
// imposed by text normalization. The final label must contain at least two letters.
std::optional<size_t> domain_end(std::string_view text, size_t start) {
    const auto letter = [](char cp) { return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z'); };
    size_t pos = start;
    size_t labels = 0;
    while (pos < text.size()) {
        const auto begin = pos;
        bool letters = true;
        while (pos < text.size() && (letter(text[pos]) || digit(text[pos]) || text[pos] == '-')) {
            letters = letters && letter(text[pos]);
            ++pos;
        }
        if (pos == begin || text[begin] == '-' || text[pos - 1] == '-') return std::nullopt;
        ++labels;
        if (pos + 1 < text.size() && text[pos] == '.' &&
            (letter(text[pos + 1]) || digit(text[pos + 1]) || text[pos + 1] == '-')) {
            ++pos;
            continue;
        }
        return labels >= 2 && letters && pos - begin >= 2 ? std::optional<size_t>(pos) : std::nullopt;
    }
    return std::nullopt;
}

size_t grouping_width(std::string_view text, size_t pos, const NumericSyntax & syntax) {
    size_t width = 0;
    for (const auto & separator : syntax.groupings)
        if (separator.size() > width && text.substr(pos, separator.size()) == separator) width = separator.size();
    return width;
}

size_t amount_end(std::string_view text, size_t start, const NumericSyntax & syntax) {
    size_t pos = start;
    if (const auto sign = spelling(text, pos, number_signs)) pos = sign->end;
    const size_t begin = pos;
    size_t digits = 0;
    while (const auto d = decimal_digit(text, pos)) { pos += d->width; ++digits; }
    if (pos == begin && (text.substr(pos, syntax.decimal.size()) != syntax.decimal ||
        !decimal_digit(text, pos + syntax.decimal.size()))) return start;
    const auto first_end = pos;
    size_t groups = 0;
    size_t previous_digits = digits;
    bool valid_groups = true;
    while (digits && pos < text.size()) {
        const auto width = grouping_width(text, pos, syntax);
        if (!width) break;
        size_t end = pos + width;
        size_t group_digits = 0;
        while (const auto d = decimal_digit(text, end)) { end += d->width; ++group_digits; }
        if (group_digits == 0) break;
        valid_groups = valid_groups && (groups == 0 ? previous_digits <= syntax.grouping.secondary :
            previous_digits == syntax.grouping.secondary);
        ++groups;
        previous_digits = group_digits;
        pos = end;
    }
    if (groups && (!valid_groups || previous_digits != syntax.grouping.primary))
        return syntax.compounds == NumericCompounds::SplitPunctuation ? first_end : start;
    if (pos + syntax.decimal.size() < text.size() && text.substr(pos, syntax.decimal.size()) == syntax.decimal &&
        decimal_digit(text, pos + syntax.decimal.size())) {
        pos += syntax.decimal.size();
        while (const auto d = decimal_digit(text, pos)) pos += d->width;
    }
    return pos;
}
Number number(std::string raw, const NumericSyntax & syntax, NumberReading reading = NumberReading::Cardinal) {
    if (syntax.decimal.empty()) throw std::invalid_argument("text normalization decimal separator must be nonempty");
    Number result;
    result.reading = reading;
    size_t pos = 0;
    if (const auto sign = spelling(raw, 0, number_signs)) { result.negative = sign->value == "-"; pos = sign->end; }
    bool fraction = false;
    while (pos < raw.size()) {
        if (raw.compare(pos, syntax.decimal.size(), syntax.decimal) == 0) {
            fraction = true;
            pos += syntax.decimal.size();
        } else if (const auto width = grouping_width(raw, pos, syntax)) pos += width;
        else {
            const auto d = decimal_digit(raw, pos);
            if (!d) throw std::invalid_argument("non-decimal character in numeric value");
            (fraction ? result.fraction : result.integer) += d->value;
            pos += d->width;
        }
    }
    if (result.integer.empty()) result.integer = "0";
    return result;
}
bool numeric_start(const Context & context) {
    if (context.offset == 0) return true;
    const auto previous_byte = static_cast<unsigned char>(context.text[context.offset - 1]);
    if (previous_byte < 0x80) {
        // Ellipses separate tokens, including a following signed number.
        if (previous_byte == '.' && context.offset >= 3 && context.text.substr(context.offset - 3, 3) == "..." &&
            (decimal_digit(context.text, context.offset) || spelling(context.text, context.offset, number_signs))) return true;
        return numeric_boundary[previous_byte];
    }
    size_t previous_pos = context.offset - 1;
    while (previous_pos > 0 && (static_cast<unsigned char>(context.text[previous_pos]) & 0xc0U) == 0x80U) --previous_pos;
    utf8proc_int32_t cp = 0;
    if (utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t *>(context.text.data() + previous_pos),
            static_cast<utf8proc_ssize_t>(context.offset - previous_pos), &cp) < 0)
        throw std::invalid_argument("invalid UTF-8 in numeric input");
    if (utf8proc_category(cp) == UTF8PROC_CATEGORY_ND) return false;
    const auto first = static_cast<unsigned char>(context.text[previous_pos]);
    if (numeric_boundary[first]) return true;
    const auto sign = spelling(context.text, previous_pos, number_signs);
    return !spelling(context.text, previous_pos, numeric_marks) && (!sign || sign->value != "-");
}
bool numeric_end(const Context & context, size_t length) {
    const size_t pos = context.offset + length;
    if (pos == context.text.size()) return true;
    const auto first = static_cast<unsigned char>(context.text[pos]);
    if (first < 0x80) {
        if (digit(static_cast<char>(first))) return false;
    } else {
        // A scalar must not consume only part of a Unicode numeric compound.
        utf8proc_int32_t cp = 0;
        if (utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t *>(context.text.data() + pos),
                static_cast<utf8proc_ssize_t>(context.text.size() - pos), &cp) < 0)
            throw std::invalid_argument("invalid UTF-8 in numeric input");
        const auto category = utf8proc_category(cp);
        if (category == UTF8PROC_CATEGORY_ND || category == UTF8PROC_CATEGORY_NL || category == UTF8PROC_CATEGORY_NO) return false;
    }
    if (numeric_boundary[first]) return true;
    if (const auto sign = spelling(context.text, pos, number_signs))
        if (sign->value == "-" && decimal_digit(context.text, sign->end)) return false;
    if (const auto mark = spelling(context.text, pos, numeric_marks))
        if (decimal_digit(context.text, mark->end)) return false;
    if (pos < context.text.size() && context.text[pos] == '/') {
        size_t next = pos + 1;
        if (const auto sign = spelling(context.text, next, number_signs)) next = sign->end;
        if (decimal_digit(context.text, next)) return false;
    }
    return true;
}
bool quantity_end(std::string_view text, size_t pos, QuantityBoundary boundary) {
    if (boundary == QuantityBoundary::None || pos == text.size()) return true;
    if (boundary == QuantityBoundary::UnicodeWord) return word_boundary_after(text, pos);
    const char c = text[pos];
    return !((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || decimal_digit(text, pos) || c == '_');
}

std::optional<Match> recognize_time(const Context & context, const NumericSyntax & syntax, TimeNotation notation) {
    if (notation == TimeNotation::HourOnly ? !word_boundary_before(context.text, context.offset) : !numeric_start(context))
        return std::nullopt;
    size_t pos = context.offset;
    const auto field = [&](size_t minimum, size_t maximum) -> std::optional<int> {
        int value = 0;
        size_t count = 0;
        while (const auto d = decimal_digit(context.text, pos)) {
            if (count == maximum) return std::nullopt;
            value = value * 10 + d->value - '0';
            ++count;
            pos += d->width;
        }
        return count >= minimum ? std::optional<int>(value) : std::nullopt;
    };
    const auto hour = field(1, 2);
    if (!hour) return std::nullopt;
    Time time{*hour, 0, std::nullopt, "", notation};
    if (notation == TimeNotation::Clock && !syntax.clock_units[0].empty() &&
        context.text.substr(pos, syntax.clock_units[0].size()) == syntax.clock_units[0]) {
        time.notation = TimeNotation::HourOnly;
        pos += syntax.clock_units[0].size();
        const auto next = skip_space(context.text, pos);
        if (decimal_digit(context.text, next)) {
            pos = next;
            const auto minute = field(1, 2);
            if (!minute || syntax.clock_units[1].empty() ||
                context.text.substr(pos, syntax.clock_units[1].size()) != syntax.clock_units[1]) return std::nullopt;
            time.minute = *minute;
            time.notation = TimeNotation::Clock;
            pos += syntax.clock_units[1].size();
            const auto seconds = skip_space(context.text, pos);
            if (decimal_digit(context.text, seconds)) {
                pos = seconds;
                time.second = field(1, 2);
                if (!time.second || syntax.clock_units[2].empty() ||
                    context.text.substr(pos, syntax.clock_units[2].size()) != syntax.clock_units[2]) return std::nullopt;
                pos += syntax.clock_units[2].size();
            }
        }
        if (time.notation == TimeNotation::HourOnly && !word_boundary_after(context.text, pos)) return std::nullopt;
    } else if (notation == TimeNotation::Clock) {
        if (pos == context.text.size() || context.text[pos++] != ':') return std::nullopt;
        const auto minute = field(2, 2);
        if (!minute) return std::nullopt;
        time.minute = *minute;
        if (pos + 1 < context.text.size() && context.text[pos] == ':' && decimal_digit(context.text, pos + 1)) {
            ++pos;
            time.second = field(2, 2);
            if (!time.second) return std::nullopt;
        }
    }
    const auto after_space = skip_space(context.text, pos);
    const auto meridiem = engine::io::lowercase_ascii(context.text.substr(after_space, 2));
    if ((meridiem == "am" || meridiem == "pm") && quantity_end(context.text, after_space + 2, syntax.quantity_boundary)) {
        time.meridiem = std::string(context.text.substr(after_space, 2));
        pos = after_space + 2;
    } else if (notation == TimeNotation::HourOnly) return std::nullopt;
    if (time.hour > 23 || time.minute > 59 || (time.second && *time.second > 59) ||
        (!time.meridiem.empty() && (time.hour < 1 || time.hour > 12))) return std::nullopt;
    if (!numeric_end(context, pos - context.offset) || !quantity_end(context.text, pos, syntax.quantity_boundary)) return std::nullopt;
    return Match{pos - context.offset, std::move(time)};
}

std::optional<Match> date_match(const Context & context, size_t end, Date value,
    const Recognizer & year_suffix, QuantityBoundary boundary = QuantityBoundary::UnicodeWord) {
    if (!valid_date(value.year == 0 ? 2000 : value.year, value.month, value.day)) return std::nullopt;
    if (value.year && year_suffix) {
        const auto candidate = skip_space(context.text, end);
        if (const auto suffix = year_suffix({context.text, candidate})) end = candidate + suffix->length;
    }
    if (!numeric_end(context, end - context.offset) || !quantity_end(context.text, end, boundary)) return std::nullopt;
    return Match{end - context.offset, std::move(value)};
}

}  // namespace

bool valid_date(int year, int month, int day) {
    if (year < 1 || month < 1 || month > 12 || day < 1) return false;
    static constexpr int days[] = {31,28,31,30,31,30,31,31,30,31,30,31};
    return day <= days[month - 1] + (month == 2 && year % 4 == 0 && (year % 100 != 0 || year % 400 == 0) ? 1 : 0);
}

bool word_boundary_before(std::string_view text, size_t offset) {
    if (offset == 0) return true;
    size_t pos = offset - 1;
    if (static_cast<unsigned char>(text[pos]) < 0x80) return !word(static_cast<unsigned char>(text[pos]));
    while (pos > 0 && (static_cast<unsigned char>(text[pos]) & 0xc0U) == 0x80U) --pos;
    utf8proc_int32_t cp = 0;
    utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t *>(text.data() + pos),
        static_cast<utf8proc_ssize_t>(offset - pos), &cp);
    return !word(cp);
}
bool word_boundary_after(std::string_view text, size_t offset) {
    if (offset == text.size()) return true;
    if (static_cast<unsigned char>(text[offset]) < 0x80) return !word(static_cast<unsigned char>(text[offset]));
    utf8proc_int32_t cp = 0;
    utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t *>(text.data() + offset),
        static_cast<utf8proc_ssize_t>(text.size() - offset), &cp);
    return !word(cp);
}

bool word_boundary(std::string_view text, size_t offset) {
    if (offset > text.size()) throw std::out_of_range("text normalization boundary offset");
    return word_boundary_before(text, offset) || word_boundary_after(text, offset);
}

Rule internal::regex_rule(std::string name, int priority, std::string pattern, RegexParser parse, std::regex::flag_type flags) {
    if (!parse) throw std::invalid_argument("text normalization regex rule requires a parser");
    const auto expression = std::make_shared<const std::regex>(pattern, flags);
#ifdef _LIBCPP_VERSION
    const auto other_grammars = std::regex::basic | std::regex::extended | std::regex::awk |
        std::regex::grep | std::regex::egrep;
    const auto contextual = pattern.find('^') != std::string::npos && !(flags & other_grammars) &&
        !(flags & std::regex::multiline)
        ? std::make_shared<const std::regex>("[\\s\\S](?:" + pattern + ")", flags) : nullptr;
#endif
    return {std::move(name), priority, [expression,
#ifdef _LIBCPP_VERSION
        contextual,
#endif
        parse = std::move(parse)](const Context & context) -> std::optional<Match> {
        std::cmatch match;
        auto flags = std::regex_constants::match_continuous;
        if (context.offset != 0) flags |= std::regex_constants::match_prev_avail | std::regex_constants::match_not_bol;
#ifdef _LIBCPP_VERSION
        // libc++ ignores match_not_bol with match_prev_avail. For non-multiline
        // ECMAScript anchors, consume a preceding byte to retain real word context.
        if (contextual && context.offset != 0 && !std::regex_search(context.text.data() + context.offset - 1,
                context.text.data() + context.text.size(), match, *contextual, flags)) return std::nullopt;
#endif
        if (!std::regex_search(context.text.data() + context.offset, context.text.data() + context.text.size(), match,
                              *expression, flags)) return std::nullopt;
        auto value = parse(match, context);
        if (!value) return std::nullopt;
        return Match{static_cast<size_t>(match.length()), std::move(*value)};
    }};
}

Rule internal::literal_rule(std::string name, int priority, std::string input, std::string output,
    WordBoundary boundary, CaseMatch letter_case) {
    return internal::lexicon_rule(std::move(name), priority, {{std::move(input), std::move(output)}}, boundary, letter_case);
}

Rule codepoint_rule(std::string name, int priority, CodepointMapping mapping) {
    if (!mapping) throw std::invalid_argument("text normalization codepoint rule requires a mapping");
    return {std::move(name), priority, [mapping = std::move(mapping)](const Context & context) -> std::optional<Match> {
        utf8proc_int32_t cp = 0;
        const auto count = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t *>(context.text.data() + context.offset),
            static_cast<utf8proc_ssize_t>(context.text.size() - context.offset), &cp);
        if (count < 0) throw std::invalid_argument("text normalization codepoint rule received invalid UTF-8");
        auto replacement = mapping(static_cast<uint32_t>(cp));
        if (!replacement) return std::nullopt;
        return Match{static_cast<size_t>(count), Expansion{std::move(*replacement)}};
    }};
}

Rule repetition_rule(std::string name, int priority, CodepointPredicate accepts, size_t minimum, size_t retained) {
    if (!accepts || minimum == 0 || retained > minimum) throw std::invalid_argument("invalid text normalization repetition rule");
    return {std::move(name), priority, [accepts = std::move(accepts), minimum, retained](const Context & context) -> std::optional<Match> {
        utf8proc_int32_t first = 0;
        const auto width = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t *>(context.text.data() + context.offset),
            static_cast<utf8proc_ssize_t>(context.text.size() - context.offset), &first);
        if (width < 0) throw std::invalid_argument("text normalization repetition received invalid UTF-8");
        if (!accepts(static_cast<uint32_t>(first))) return std::nullopt;
        size_t end = context.offset;
        size_t count = 0;
        while (end < context.text.size()) {
            utf8proc_int32_t cp = 0;
            const auto size = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t *>(context.text.data() + end),
                static_cast<utf8proc_ssize_t>(context.text.size() - end), &cp);
            if (size < 0) throw std::invalid_argument("text normalization repetition received invalid UTF-8");
            if (cp != first) break;
            end += static_cast<size_t>(size);
            ++count;
        }
        if (count < minimum) return std::nullopt;
        std::string out;
        for (size_t i = 0; i < retained; ++i) out += context.text.substr(context.offset, static_cast<size_t>(width));
        return Match{end - context.offset, Expansion{std::move(out)}};
    }};
}

Rule delimited_rule(std::string name, std::string opening, std::string closing, DelimiterNesting nesting) {
    if (opening.empty() || closing.empty()) throw std::invalid_argument("text normalization delimiters cannot be empty");
    return {std::move(name), 0, [opening = std::move(opening), closing = std::move(closing), nesting]
        (const Context & context) -> std::optional<Match> {
        if (context.text.substr(context.offset, opening.size()) != opening) return std::nullopt;
        size_t pos = context.offset + opening.size();
        size_t depth = 1;
        while (pos < context.text.size()) {
            if (context.text.substr(pos, closing.size()) == closing) {
                pos += closing.size();
                if (--depth == 0) return Match{pos - context.offset, Protected{std::string(context.text.substr(context.offset, pos - context.offset))}};
            } else if (nesting == DelimiterNesting::Balanced && opening != closing &&
                       context.text.substr(pos, opening.size()) == opening) {
                ++depth; pos += opening.size();
            } else ++pos;
        }
        return std::nullopt;
    }, RulePhase::Protect};
}

std::optional<Match> recognize_number(const Context & c, const NumericSyntax & syntax) {
    if (syntax.grouping.primary == 0 || syntax.grouping.secondary == 0)
        throw std::invalid_argument("text normalization digit grouping sizes must be positive");
    if (c.offset == c.text.size()) return std::nullopt;
    const auto first = static_cast<unsigned char>(c.text[c.offset]);
    if (first < 0x80 && !digit(static_cast<char>(first)) && !syntax.decimal.empty() &&
        first != static_cast<unsigned char>(syntax.decimal.front()) &&
        std::none_of(number_signs.begin(), number_signs.end(), [&](const auto & sign) {
            return first == static_cast<unsigned char>(sign.first.front());
        })) return std::nullopt;
    if (syntax.compounds == NumericCompounds::Preserve && !numeric_start(c)) return std::nullopt;
    // Splitting identifiers permits their digits to be read, but does not
    // turn an attached separator (GPT-5) into a unary numeric sign.
    if (syntax.compounds == NumericCompounds::SplitPunctuation &&
        spelling(c.text, c.offset, number_signs) && !word_boundary_before(c.text, c.offset)) return std::nullopt;
    if (c.offset > 0) {
        size_t previous = c.offset - 1;
        while (previous > 0 && (static_cast<unsigned char>(c.text[previous]) & 0xc0U) == 0x80U) --previous;
        if (decimal_digit(c.text, previous)) return std::nullopt;
    }
    size_t end = amount_end(c.text, c.offset, syntax);
    if (end == c.offset) return std::nullopt;
    if (!numeric_end(c, end - c.offset)) {
        if (syntax.compounds == NumericCompounds::Preserve) return std::nullopt;
        // A malformed grouping run must not partly consume a thousands group.
        if (end < c.text.size() && grouping_width(c.text, end, syntax)) {
            auto first = c.offset;
            while (first < end && !grouping_width(c.text, first, syntax)) ++first;
            if (first < end) end = first;
        }
    }
    return Match{end - c.offset, number(std::string(c.text.substr(c.offset, end - c.offset)), syntax)};
}

Rule number_agreement_rule(std::string name, int priority, NumericSyntax syntax,
    InflectionLexicon following_words, CaseMatch letter_case) {
    if (following_words.empty()) throw std::invalid_argument("number agreement requires lexical context");
    Lexicon words;
    std::map<std::string, Inflection> inflections;
    for (auto & entry : following_words) {
        if (entry.second.empty()) throw std::invalid_argument("number agreement requires explicit inflection data");
        words.emplace_back(entry.first, entry.first);
        inflections.emplace(std::move(entry.first), std::move(entry.second));
    }
    auto context_word = internal::lexicon_rule("agreement.context", 0, std::move(words), WordBoundary::Both, letter_case);
    auto bind = [syntax = std::move(syntax), context_word = std::move(context_word), inflections = std::move(inflections)]
        (UnicodeForm form) -> Recognizer {
        return [syntax, recognize_word = context_word.bind(form), inflections]
        (const Context & context) -> std::optional<Match> {
            if (!word_boundary_before(context.text, context.offset)) return std::nullopt;
            auto matched = recognize_number(context, syntax);
            if (!matched) return std::nullopt;
            const auto number_end = context.offset + matched->length;
            const auto word_begin = skip_space(context.text, number_end);
            if (word_begin == number_end) return std::nullopt;
            const auto next = recognize_word({context.text, word_begin, 0, context.selection});
            if (!next) return std::nullopt;
            auto & value = std::get<Number>(matched->value);
            value.inflection = inflections.at(std::get<Expansion>(next->value).text);
            return matched;
        };
    };
    return {std::move(name), priority, std::move(bind), RulePhase::Recognize, RuleBasis::ContextHeuristic};
}

Rule named_date_rule(std::string name, int priority, NamedDateSyntax syntax) {
    if (syntax.months.empty() || (syntax.order != DateOrder::MonthDayYear && syntax.order != DateOrder::DayMonthYear))
        throw std::invalid_argument("named dates require month spellings and month-day or day-month order");
    Lexicon months;
    for (const auto & month : syntax.months) {
        if (month.second < 1 || month.second > 12) throw std::invalid_argument("named date month must be in 1..12");
        months.emplace_back(month.first, std::to_string(month.second));
    }
    auto month_rule = internal::lexicon_rule("month", 0, std::move(months));
    std::optional<Rule> year_rule;
    if (!syntax.year_suffixes.empty()) {
        Lexicon words;
        for (const auto & word : syntax.year_suffixes) words.emplace_back(word, "");
        year_rule = internal::lexicon_rule("year", 0, std::move(words), WordBoundary::After);
    }
    std::optional<Rule> day_month_rule, year_prefix_rule;
    if (!syntax.day_month_words.empty()) {
        Lexicon words;
        for (const auto & word : syntax.day_month_words) words.emplace_back(word, "");
        day_month_rule = internal::lexicon_rule("day_month", 0, std::move(words));
    }
    if (!syntax.year_prefixes.empty()) {
        Lexicon words;
        for (const auto & word : syntax.year_prefixes) words.emplace_back(word, "");
        year_prefix_rule = internal::lexicon_rule("year_prefix", 0, std::move(words));
    }
    std::array<Rule, 31> suffix_rules;
    if (syntax.ordinal_suffix) for (size_t i = 0; i < suffix_rules.size(); ++i) {
        const auto suffix = syntax.ordinal_suffix(static_cast<int>(i + 1));
        if (!suffix.empty()) suffix_rules[i] = internal::lexicon_rule("suffix", 0, {{suffix, ""}}, WordBoundary::After);
    }
    auto bind = [syntax = std::move(syntax), month_rule = std::move(month_rule),
        suffix_rules = std::move(suffix_rules), year_rule = std::move(year_rule),
        day_month_rule = std::move(day_month_rule), year_prefix_rule = std::move(year_prefix_rule)](UnicodeForm form) -> Recognizer {
        auto recognize_month = month_rule.bind(form);
        Recognizer year_suffix, day_month_word, year_prefix;
        if (day_month_rule) day_month_word = day_month_rule->bind(form);
        if (year_prefix_rule) year_prefix = year_prefix_rule->bind(form);
        if (year_rule) year_suffix = year_rule->bind(form);
        std::array<Recognizer, 31> suffixes;
        for (size_t i = 0; i < suffixes.size(); ++i)
            if (suffix_rules[i].bind) suffixes[i] = suffix_rules[i].bind(form);
        return [syntax, recognize_month = std::move(recognize_month), suffixes = std::move(suffixes), year_suffix = std::move(year_suffix),
            day_month_word = std::move(day_month_word), year_prefix = std::move(year_prefix)]
        (const Context & context) -> std::optional<Match> {
        if (!word_boundary_before(context.text, context.offset)) return std::nullopt;
        const auto field = [&](size_t & pos, size_t minimum, size_t maximum) -> std::optional<int> {
            size_t count = 0;
            int value = 0;
            while (const auto digit = decimal_digit(context.text, pos)) {
                if (++count > maximum) return std::nullopt;
                value = value * 10 + digit->value - '0';
                pos += digit->width;
            }
            return count >= minimum ? std::optional<int>(value) : std::nullopt;
        };
        const auto next_field = [&](size_t pos) -> std::optional<size_t> {
            auto next = skip_space(context.text, pos);
            if (next == pos) return std::nullopt;
            if (day_month_word) {
                if (const auto link = day_month_word({context.text, next})) {
                    const auto end = next + link->length;
                    next = skip_space(context.text, end);
                    if (next == end) return std::nullopt;
                }
            }
            return next;
        };
        size_t pos = context.offset;
        std::optional<Match> month;
        size_t month_end = pos;
        if (syntax.order == DateOrder::MonthDayYear) {
            month = recognize_month({context.text, pos});
            if (!month) return std::nullopt;
            pos += month->length;
            month_end = pos;
            const auto next = next_field(pos);
            if (!next) return std::nullopt;
            pos = *next;
        }
        const auto day = field(pos, 1, 2);
        if (!day || *day < 1 || *day > 31) return std::nullopt;
        if (suffixes[static_cast<size_t>(*day - 1)]) {
            if (const auto suffix = suffixes[static_cast<size_t>(*day - 1)]({context.text, pos})) pos += suffix->length;
        }
        // A shared named month makes a slash-separated pair of days an
        // explicit calendar compound, not an isolated arithmetic fraction.
        std::optional<int> alternate_day;
        if (pos < context.text.size() && context.text[pos] == '/') {
            ++pos;
            alternate_day = field(pos, 1, 2);
            if (!alternate_day || *alternate_day < 1 || *alternate_day > 31) return std::nullopt;
            if (suffixes[static_cast<size_t>(*alternate_day - 1)]) {
                if (const auto suffix = suffixes[static_cast<size_t>(*alternate_day - 1)]({context.text, pos})) pos += suffix->length;
            }
        }
        if (syntax.order == DateOrder::DayMonthYear) {
            const auto next = next_field(pos);
            if (!next) return std::nullopt;
            pos = *next;
            month = recognize_month({context.text, pos});
            if (!month) return std::nullopt;
            pos += month->length;
            month_end = pos;
        }
        std::optional<int> year;
        for (const auto separator : syntax.year_separators) {
            size_t candidate = pos;
            if (separator == DateYearSeparator::Comma) {
                if (candidate == context.text.size() || context.text[candidate++] != ',') continue;
                candidate = skip_space(context.text, candidate);
            } else {
                candidate = skip_space(context.text, candidate);
                if (candidate == pos) continue;
            }
            if (year_prefix) {
                if (const auto prefix = year_prefix({context.text, candidate})) {
                    const auto end = candidate + prefix->length;
                    candidate = skip_space(context.text, end);
                    if (candidate == end) continue;
                }
            }
            if (!decimal_digit(context.text, candidate)) continue;
            year = field(candidate, 4, 4);
            if (!year) return std::nullopt;
            pos = candidate;
            break;
        }
        if (year && *year == 0) return std::nullopt;
        const int month_number = std::stoi(std::get<Expansion>(month->value).text);
        // A final abbreviation dot remains source punctuation when no year
        // follows. The lexicon may inspect it without consuming it as text.
        if (!year && pos == month_end && context.text[pos - 1] == '.') --pos;
        auto matched = date_match(context, pos, Date{year.value_or(0), month_number, *day, DateNotation::MonthName}, year_suffix);
        if (matched && alternate_day) {
            if (!valid_date(year.value_or(2000), month_number, *alternate_day)) return std::nullopt;
            matched->value = Expansion{std::string(context.text.substr(context.offset, matched->length))};
        }
        return matched;
        };
    };
    return {std::move(name), priority, std::move(bind)};
}

Identifier identifier_parts(std::string_view text, NumberReading numbers) {
    Identifier result;
    for (size_t pos = 0; pos < text.size();) {
        const size_t begin = pos;
        if (decimal_digit(text, pos)) {
            while (const auto d = decimal_digit(text, pos)) pos += d->width;
            result.parts.emplace_back(number(std::string(text.substr(begin, pos - begin)), NumericSyntax{}, numbers));
            continue;
        }
        utf8proc_int32_t cp = 0;
        auto width = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t *>(text.data() + pos),
            static_cast<utf8proc_ssize_t>(text.size() - pos), &cp);
        if (width < 0) throw std::invalid_argument("invalid UTF-8 in identifier");
        auto category = utf8proc_category(cp);
        const bool letters = word(cp) && cp != '_' && category != UTF8PROC_CATEGORY_ND;
        pos += static_cast<size_t>(width);
        if (letters) {
            while (pos < text.size()) {
                width = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t *>(text.data() + pos),
                    static_cast<utf8proc_ssize_t>(text.size() - pos), &cp);
                if (width < 0) throw std::invalid_argument("invalid UTF-8 in identifier");
                category = utf8proc_category(cp);
                if (!word(cp) || cp == '_' || category == UTF8PROC_CATEGORY_ND) break;
                pos += static_cast<size_t>(width);
            }
            result.parts.emplace_back(IdentifierWord{std::string(text.substr(begin, pos - begin))});
        } else result.parts.emplace_back(IdentifierSymbol{std::string(text.substr(begin, pos - begin))});
    }
    return result;
}

Rule filename_rule(std::string name, int priority, std::vector<std::string> extensions, NumberReading numbers) {
    if (extensions.empty()) throw std::invalid_argument("filename grammar requires an extension vocabulary");
    Lexicon spellings;
    for (auto & extension : extensions) {
        if (extension.empty() || extension.front() == '.' || extension.back() == '.' ||
            extension.find("..") != std::string::npos || extension.find_first_of(" \t\r\n/\\@") != std::string::npos)
            throw std::invalid_argument("invalid filename extension");
        spellings.emplace_back(extension, extension);
    }
    auto extension_rule = internal::lexicon_rule("filename.extensions", 0, std::move(spellings), WordBoundary::After);
    auto bind = [extension_rule = std::move(extension_rule), numbers](UnicodeForm form) -> Recognizer {
        return [recognize_extension = extension_rule.bind(form), numbers](const Context & c) -> std::optional<Match> {
        if (!word_boundary_before(c.text, c.offset) || c.offset == c.text.size() || c.text[c.offset] == '.') return std::nullopt;
        if (c.offset && std::string_view("._/@-\\").find(c.text[c.offset - 1]) != std::string_view::npos) return std::nullopt;
        size_t pos = c.offset;
        std::vector<size_t> dots;
        while (pos < c.text.size()) {
            utf8proc_int32_t cp = 0;
            const auto width = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t *>(c.text.data() + pos),
                static_cast<utf8proc_ssize_t>(c.text.size() - pos), &cp);
            if (width < 0) throw std::invalid_argument("invalid UTF-8 in filename");
            const auto category = utf8proc_category(cp);
            if (!word(cp) && category != UTF8PROC_CATEGORY_MN && category != UTF8PROC_CATEGORY_MC && category != UTF8PROC_CATEGORY_ME &&
                cp != '-' && cp != '.') break;
            if (cp == '.') dots.push_back(pos);
            pos += static_cast<size_t>(width);
        }
        if (pos < c.text.size() && std::string_view("/@\\").find(c.text[pos]) != std::string_view::npos) return std::nullopt;
        size_t end = pos;
        while (end > c.offset && c.text[end - 1] == '.') --end;
        if (end == c.offset || !word_boundary_after(c.text, end)) return std::nullopt;
        for (const auto dot : dots) {
            if (dot >= end) break;
            if (dot + 1 == end || c.text[dot + 1] == '.') return std::nullopt;
        }
        for (const auto dot : dots) {
            if (dot >= end) break;
            const auto extension = recognize_extension({c.text, dot + 1});
            if (extension && dot + 1 + extension->length == end)
                return Match{end - c.offset, identifier_parts(c.text.substr(c.offset, end - c.offset), numbers)};
        }
        return std::nullopt;
        };
    };
    return {std::move(name), priority, std::move(bind), RulePhase::Recognize, RuleBasis::ContextHeuristic};
}

Rule roman_number_rule(std::string name, int priority, Lexicon labels, NumberReading reading, Inflection inflection) {
    if (labels.empty()) throw std::invalid_argument("Roman numeral inference requires a context vocabulary");
    auto label_rule = internal::lexicon_rule("roman.labels", 0, std::move(labels));
    const Recognizer recognize_roman = [reading, inflection](const Context & context) -> std::optional<Match> {
        size_t end = context.offset;
        while (end < context.text.size() && std::string_view("IVXLCDM").find(context.text[end]) != std::string_view::npos) ++end;
        if (!word_boundary_after(context.text, end)) return std::nullopt;
        if (end < context.text.size()) {
            utf8proc_int32_t cp = 0;
            const auto width = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t *>(context.text.data() + end),
                static_cast<utf8proc_ssize_t>(context.text.size() - end), &cp);
            if (width < 0) throw std::invalid_argument("invalid UTF-8 after Roman numeral");
            const auto kind = classify_codepoint(static_cast<uint32_t>(cp));
            if ((kind == TokenClass::Dash || kind == TokenClass::Connector ||
                 (cp < 128 && std::string_view("./@\\").find(static_cast<char>(cp)) != std::string_view::npos)) &&
                !word_boundary_after(context.text, end + static_cast<size_t>(width))) return std::nullopt;
        }
        const auto value = parse_roman_digits(context.text.substr(context.offset, end - context.offset));
        if (!value) return std::nullopt;
        Number number{std::to_string(*value), "", false, reading};
        number.inflection = inflection;
        return Match{end - context.offset, std::move(number)};
    };
    auto bind = [label_rule = std::move(label_rule), recognize_roman](UnicodeForm form) -> Recognizer {
        return [recognize_label = label_rule.bind(form), recognize_roman](const Context & context) -> std::optional<Match> {
        const auto label = recognize_label(context);
        if (!label) return std::nullopt;
        const size_t label_end = context.offset + label->length;
        const size_t numeral_begin = skip_space(context.text, label_end);
        if (numeral_begin == label_end) return std::nullopt;
        auto numeral = recognize_roman({context.text, numeral_begin});
        if (!numeral) return std::nullopt;
        return Match{numeral_begin + numeral->length - context.offset,
            AffixedNumber{std::get<Expansion>(label->value).text, std::get<Number>(std::move(numeral->value)), ""}};
        };
    };
    return {std::move(name), priority, std::move(bind), RulePhase::Recognize, RuleBasis::ContextHeuristic};
}

Rule expression_rule(std::string name, int priority, Lexicon readings,
    NumericSyntax syntax, ExpressionOperands operands) {
    if (readings.empty()) throw std::invalid_argument("expression grammar requires operators");
    for (const auto & entry : readings) if (entry.first.empty() || entry.second.empty())
        throw std::invalid_argument("expression operators require spellings and readings");
    return {std::move(name), priority,
        [readings = std::move(readings), syntax = std::move(syntax), operands](const Context & context) -> std::optional<Match> {
        if (!word_boundary_before(context.text, context.offset)) return std::nullopt;
        const auto operand = [&](size_t pos) -> std::optional<Match> {
            if (pos == context.text.size()) return std::nullopt;
            auto number = recognize_number({context.text, pos}, syntax);
            if (number && word_boundary_after(context.text, pos + number->length)) return number;
            const char ch = context.text[pos];
            if (operands == ExpressionOperands::SingleLetterVariables &&
                ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z')) &&
                word_boundary_after(context.text, pos + 1))
                return Match{1, Expansion{std::string(1, ch)}};
            return std::nullopt;
        };
        auto first = operand(context.offset);
        if (!first) return std::nullopt;
        Identifier expression;
        if (const auto * number = std::get_if<Number>(&first->value)) expression.parts.push_back(*number);
        else expression.parts.push_back(IdentifierWord{std::get<Expansion>(first->value).text});
        size_t end = context.offset + first->length;
        bool matched_operator = false;
        while (const auto op = spelling(context.text, skip_space(context.text, end), readings)) {
            const size_t begin = skip_space(context.text, op->end);
            auto next = operand(begin);
            if (!next) return std::nullopt;
            expression.parts.push_back(IdentifierWord{op->value});
            if (const auto * number = std::get_if<Number>(&next->value)) expression.parts.push_back(*number);
            else expression.parts.push_back(IdentifierWord{std::get<Expansion>(next->value).text});
            end = begin + next->length;
            matched_operator = true;
        }
        if (!matched_operator) return std::nullopt;
        return Match{end - context.offset, std::move(expression)};
    }};
}

Rule numeric_operator_rule(std::string name, int priority, Lexicon readings, NumericSyntax syntax) {
    const auto expression = expression_rule(name + ".operands", priority, readings, std::move(syntax)).bind(UnicodeForm::Preserve);
    return {std::move(name), priority, [readings = std::move(readings), expression](const Context & context) -> std::optional<Match> {
        const auto op = spelling(context.text, context.offset, readings);
        if (!op) return std::nullopt;
        size_t left = context.offset;
        while (left > 0 && (context.text[left - 1] == ' ' || context.text[left - 1] == '\t')) --left;
        const size_t operand_end = left;
        while (left > 0) {
            size_t previous = left - 1;
            while (previous > 0 && (static_cast<unsigned char>(context.text[previous]) & 0xc0U) == 0x80U) --previous;
            if (!decimal_digit(context.text, previous) && !spelling(context.text, previous, numeric_marks) &&
                !spelling(context.text, previous, number_signs)) break;
            left = previous;
        }
        if (left == operand_end) return std::nullopt;
        const auto complete = expression({context.text, left});
        if (!complete || left + complete->length <= op->end) return std::nullopt;
        std::string spoken;
        if (operand_end == context.offset) spoken += ' ';
        spoken += op->value;
        if (context.text[op->end] != ' ' && context.text[op->end] != '\t') spoken += ' ';
        return Match{op->end - context.offset, Expansion{std::move(spoken)}};
    }};
}

Rule scaled_number_rule(std::string name, int priority, NumericSyntax syntax, Lexicon suffixes, CaseMatch letter_case) {
    for (const auto & entry : suffixes) if (entry.first.empty()) throw std::invalid_argument("empty number scale suffix");
    return {std::move(name), priority, [syntax = std::move(syntax), suffixes = std::move(suffixes), letter_case](const Context & context) -> std::optional<Match> {
        auto matched = recognize_number(context, syntax);
        if (!matched) return std::nullopt;
        auto suffix = spelling(context.text, context.offset + matched->length, suffixes, letter_case == CaseMatch::Insensitive);
        if (!suffix || !quantity_end(context.text, suffix->end, syntax.quantity_boundary)) return std::nullopt;
        return Match{suffix->end - context.offset, AffixedNumber{"", std::get<Number>(matched->value), " " + suffix->value}};
    }, RulePhase::Recognize, RuleBasis::ContextHeuristic};
}

std::vector<Rule> electronic_rules(ElectronicReading reading) {
    Rule email{"electronic.email", 90, [](const Context & context) -> std::optional<Match> {
        if (!word_boundary_before(context.text, context.offset)) return std::nullopt;
        if (context.offset && std::string_view(".!#$%&'*+/=?^_`{|}~@-").find(context.text[context.offset - 1]) != std::string_view::npos)
            return std::nullopt;
        if (context.offset && context.text[context.offset - 1] == ':' && context.text.substr(context.offset, 2) == "//")
            return std::nullopt;
        size_t pos = context.offset;
        bool atom = false;
        while (pos < context.text.size()) {
            const char cp = context.text[pos];
            const bool letter = (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
            if (letter || digit(cp) || std::string_view("!#$%&'*+/=?^_`{|}~-").find(cp) != std::string_view::npos) {
                atom = true;
                ++pos;
            } else if (cp == '.' && atom) {
                atom = false;
                ++pos;
            } else break;
        }
        if (!atom || pos == context.text.size() || context.text[pos] != '@') return std::nullopt;
        const auto at = pos++;
        const auto end = domain_end(context.text, pos);
        if (!end || !word_boundary_after(context.text, *end)) return std::nullopt;
        if (*end < context.text.size() && std::string_view("@_-").find(context.text[*end]) != std::string_view::npos) return std::nullopt;
        if (*end + 1 < context.text.size() && context.text[*end] == '.' &&
            (context.text[*end + 1] == '.' || !word_boundary_after(context.text, *end + 1))) return std::nullopt;
        return Match{*end - context.offset, Email{std::string(context.text.substr(context.offset, at - context.offset)),
            std::string(context.text.substr(pos, *end - pos))}};
    }};
    const auto recognize_url = [](const Context & context) -> std::optional<Match> {
        if (!word_boundary_before(context.text, context.offset)) return std::nullopt;
        if (context.offset && std::string_view("._/@-").find(context.text[context.offset - 1]) != std::string_view::npos)
            return std::nullopt;
        size_t pos = context.offset;
        std::string scheme;
        const auto prefix = engine::io::lowercase_ascii(context.text.substr(pos, 8));
        if (prefix.compare(0, 7, "http://") == 0) { scheme = std::string(context.text.substr(pos, 4)); pos += 7; }
        else if (prefix == "https://") { scheme = std::string(context.text.substr(pos, 5)); pos += 8; }
        const auto host_begin = pos;
        const auto host_end = domain_end(context.text, pos);
        if (!host_end) return std::nullopt;
        pos = *host_end;
        if (pos < context.text.size() && context.text[pos] == ':') {
            const auto begin = ++pos;
            while (pos < context.text.size() && digit(context.text[pos])) ++pos;
            if (pos == begin) return std::nullopt;
        }
        if (pos < context.text.size() && std::string_view("/?#").find(context.text[pos]) != std::string_view::npos) {
            const auto hex = [](char cp) { return (cp >= '0' && cp <= '9') || (cp >= 'a' && cp <= 'f') || (cp >= 'A' && cp <= 'F'); };
            while (pos < context.text.size()) {
                const char cp = context.text[pos];
                const bool letter = (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
                if (!letter && !digit(cp) && std::string_view("._~!$&'()*+,;=:@%/?#-").find(cp) == std::string_view::npos) break;
                if (cp == '%' && (pos + 2 >= context.text.size() || !hex(context.text[pos + 1]) || !hex(context.text[pos + 2])))
                    return std::nullopt;
                ++pos;
            }
        }
        if (!word_boundary_after(context.text, pos)) return std::nullopt;
        if (pos < context.text.size() && std::string_view("@_:-").find(context.text[pos]) != std::string_view::npos) return std::nullopt;
        if (pos + 1 < context.text.size() && context.text[pos] == '.' &&
            (context.text[pos + 1] == '.' || !word_boundary_after(context.text, pos + 1))) return std::nullopt;
        return Match{pos - context.offset, Url{std::move(scheme), std::string(context.text.substr(host_begin, *host_end - host_begin)),
            std::string(context.text.substr(*host_end, pos - *host_end))}};
    };
    Rule bare{"electronic.domain", 85, [recognize_url](const Context & context) -> std::optional<Match> {
        auto match = recognize_url(context);
        if (!match || !std::get<Url>(match->value).scheme.empty()) return std::nullopt;
        return match;
    }, RulePhase::Recognize, RuleBasis::ContextHeuristic};
    Rule url{"electronic.url", 90, [recognize_url](const Context & context) -> std::optional<Match> {
        const auto prefix = engine::io::lowercase_ascii(context.text.substr(context.offset, 8));
        if (prefix.compare(0, 7, "http://") != 0 && prefix != "https://") return std::nullopt;
        auto match = recognize_url(context);
        if (!match || std::get<Url>(match->value).scheme.empty()) return std::nullopt;
        return match;
    }};
    if (reading == ElectronicReading::Preserve) {
        std::vector<Rule> preserved;
        for (auto rule : {std::move(email), std::move(url)}) {
            auto bind = std::move(rule.bind);
            rule.bind = [bind = std::move(bind)](UnicodeForm form) -> Recognizer {
                return [recognize = bind(form)](const Context & context) -> std::optional<Match> {
                    auto match = recognize(context);
                    if (!match) return std::nullopt;
                    return Match{match->length, Protected{std::string(context.text.substr(context.offset, match->length))}};
                };
            };
            const auto name = rule.name;
            rule.name = name + ".raw";
            rule.phase = RulePhase::Protect;
            preserved.push_back(rule);
            rule.name = name + ".prepared";
            rule.phase = RulePhase::ProtectPrepared;
            preserved.push_back(std::move(rule));
        }
        return preserved;
    }
    // Explicit addresses take precedence over word-level abbreviations.
    email.priority = 130;
    url.priority = 130;
    return {std::move(email), std::move(url), std::move(bare)};
}

Rule telephone_rule(std::string name, int priority, std::string pattern) {
    if (pattern.empty()) throw std::invalid_argument("telephone grammar must be nonempty");
    auto rule = internal::regex_rule(std::move(name), priority, std::move(pattern),
        [](const std::cmatch & m, const Context & c) -> std::optional<Value> {
        if (!numeric_start(c) || !numeric_end(c, static_cast<size_t>(m.length()))) return std::nullopt;
        Telephone phone;
        phone.international = !m.str().empty() && m.str().front() == '+';
        std::string group;
        for (const char ch : m.str()) {
            if (ch >= '0' && ch <= '9') group += ch;
            else if (!group.empty()) { phone.groups.push_back(std::move(group)); group.clear(); }
        }
        if (!group.empty()) phone.groups.push_back(std::move(group));
        return phone;
    });
    rule.basis = RuleBasis::ContextHeuristic;
    return rule;
}

std::vector<Rule> numeric_rules(NumericSyntax syntax, std::vector<NumericClass> classes) {
    if (classes.empty()) return {};
    std::vector<Rule> rules;
    const auto shared = std::make_shared<const NumericSyntax>(std::move(syntax));
    if (shared->decimal.empty() || shared->decimal.find('\0') != std::string::npos)
        throw std::invalid_argument("text normalization decimal separator must be nonempty");
    if (shared->grouping.primary == 0 || shared->grouping.secondary == 0)
        throw std::invalid_argument("text normalization digit grouping sizes must be positive");
    for (const auto & separator : shared->groupings)
        if (separator.empty() || separator == shared->decimal || separator.find('\0') != std::string::npos)
            throw std::invalid_argument("text normalization grouping separators must be nonempty and differ from the decimal separator");
    for (const auto * table : {&shared->currencies, &shared->units, &shared->scales, &shared->duration_units}) {
        for (const auto & entry : *table) if (entry.first.empty()) throw std::invalid_argument("text normalization syntax has an empty spelling");
    }
    for (const auto & suffix : shared->ordinal_suffixes) {
        if (suffix.empty()) throw std::invalid_argument("text normalization ordinal suffix cannot be empty");
    }
    std::vector<Recognizer> quantity_readers;
    const auto add = [&](NumericClass kind, Rule rule) {
        if (std::find(classes.begin(), classes.end(), kind) != classes.end()) {
            if (kind == NumericClass::Money || kind == NumericClass::Measurement) quantity_readers.push_back(rule.bind(UnicodeForm::Preserve));
            rules.push_back(std::move(rule));
        }
    };
    const Recognizer scalar = [shared](const Context & c) -> std::optional<Match> {
        auto matched = recognize_number(c, *shared);
        if (matched && shared->compounds == NumericCompounds::Preserve &&
            !quantity_end(c.text, c.offset + matched->length, shared->quantity_boundary)) return std::nullopt;
        return matched;
    };
    add(NumericClass::Number, {"number", 0, scalar});
    add(NumericClass::Integer, {"number.integer", 0, [scalar](const Context & c) -> std::optional<Match> {
        auto matched = scalar(c);
        if (matched && !std::get<Number>(matched->value).fraction.empty()) return std::nullopt;
        return matched;
    }});
    if (shared->compounds == NumericCompounds::Preserve) {
        // Keep unclassified identifiers/scientific notation whole. Typed
        // ordinals, units and other declared quantities have higher priority.
        // Script-adjacent CJK quantities follow their declared boundary policy.
        rules.push_back({"numeric.identifier", 1, [shared](const Context & c) -> std::optional<Match> {
            const auto identifier_width = [&](size_t pos) -> size_t {
                if (pos == c.text.size()) return 0;
                if (const auto d = decimal_digit(c.text, pos)) return d->width;
                const auto byte = static_cast<unsigned char>(c.text[pos]);
                if (byte < 128) return (byte >= 'A' && byte <= 'Z') || (byte >= 'a' && byte <= 'z') || byte == '_' ? 1 : 0;
                utf8proc_int32_t cp = 0;
                const auto width = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t *>(c.text.data() + pos),
                    static_cast<utf8proc_ssize_t>(c.text.size() - pos), &cp);
                if (width < 0) throw std::invalid_argument("invalid UTF-8 in numeric identifier");
                if (!word(cp) || utf8proc_category(cp) >= UTF8PROC_CATEGORY_ND) return 0;
                const auto type = classify_codepoint(static_cast<uint32_t>(cp));
                if (shared->quantity_boundary == QuantityBoundary::AsciiWord &&
                    (type == TokenClass::Han || type == TokenClass::Kana || type == TokenClass::Hangul)) return 0;
                return static_cast<size_t>(width);
            };
            size_t pos = c.offset;
            const auto sign = spelling(c.text, pos, number_signs);
            if (!sign && pos > 0) {
                size_t previous = pos - 1;
                while (previous > 0 && (static_cast<unsigned char>(c.text[previous]) & 0xc0U) == 0x80U) --previous;
                if (identifier_width(previous)) return std::nullopt;
            }
            if (sign) pos = sign->end;
            if (!identifier_width(pos)) return std::nullopt;
            bool has_digit = false, has_letter = false;
            do {
                while (const auto width = identifier_width(pos)) {
                    if (decimal_digit(c.text, pos)) has_digit = true;
                    else has_letter = true;
                    pos += width;
                }
                if (pos == c.text.size()) break;
                const auto separator = spelling(c.text, pos, number_signs);
                const auto mark = spelling(c.text, pos, numeric_marks);
                size_t width = separator ? separator->end - pos : mark ? mark->end - pos : 0;
                if (c.text.substr(pos, shared->decimal.size()) == shared->decimal) width = std::max(width, shared->decimal.size());
                if (const auto group = grouping_width(c.text, pos, *shared)) {
                    utf8proc_int32_t cp = 0;
                    utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t *>(c.text.data() + pos),
                        static_cast<utf8proc_ssize_t>(c.text.size() - pos), &cp);
                    if (!is_extended_whitespace(cp)) width = std::max(width, group);
                }
                if (!width || !identifier_width(pos + width)) break;
                pos += width;
            } while (true);
            if (!has_digit || !has_letter) return std::nullopt;
            return Match{pos - c.offset, Expansion{std::string(c.text.substr(c.offset, pos - c.offset))}};
        }});
    }
    if (std::find(classes.begin(), classes.end(), NumericClass::MixedFraction) != classes.end()) {
        const auto fractions = std::make_shared<const Lexicon>(Lexicon{
            {"¼", "1/4"}, {"½", "1/2"}, {"¾", "3/4"}, {"⅓", "1/3"}, {"⅔", "2/3"},
            {"⅐", "1/7"}, {"⅑", "1/9"}, {"⅒", "1/10"},
            {"⅕", "1/5"}, {"⅖", "2/5"}, {"⅗", "3/5"}, {"⅘", "4/5"},
            {"⅙", "1/6"}, {"⅚", "5/6"},
            {"⅛", "1/8"}, {"⅜", "3/8"}, {"⅝", "5/8"}, {"⅞", "7/8"}
        });
        const bool standalone = std::find(classes.begin(), classes.end(), NumericClass::Fraction) != classes.end();
        Rule vulgar{"fraction.vulgar", 40,
            [fractions, standalone, shared](const Context & context) -> std::optional<Match> {
                // Scan only at token boundaries, never at every digit of a
                // long number. Reuse the language's sign/grouping grammar.
                if (!word_boundary_before(context.text, context.offset)) return std::nullopt;
                const auto sign = spelling(context.text, context.offset, number_signs);
                const size_t whole_end = amount_end(context.text, context.offset, *shared);
                const bool has_whole = whole_end != context.offset;
                if (!has_whole && !standalone) return std::nullopt;
                const size_t pos = has_whole ? skip_space(context.text, whole_end)
                                            : sign ? sign->end : context.offset;
                const auto fraction = spelling(context.text, pos, *fractions);
                if (!fraction || !word_boundary_after(context.text, fraction->end)) return std::nullopt;
                const auto slash = fraction->value.find('/');
                Fraction value{Number{fraction->value.substr(0, slash), ""}, Number{fraction->value.substr(slash + 1), ""}};
                if (!has_whole) {
                    value.numerator.negative = sign && sign->value == "-";
                    return Match{fraction->end - context.offset, std::move(value)};
                }
                auto whole = number(std::string(context.text.substr(context.offset, whole_end - context.offset)), *shared);
                if (!whole.fraction.empty()) return std::nullopt;
                return Match{fraction->end - context.offset, MixedFraction{std::move(whole), std::move(value)}};
            }};
        add(NumericClass::MixedFraction, std::move(vulgar));
        add(NumericClass::MixedFraction, {"fraction.mixed", 25,
            [shared](const Context & context) -> std::optional<Match> {
                if (!word_boundary_before(context.text, context.offset)) return std::nullopt;
                size_t pos = context.offset;
                if (const auto sign = spelling(context.text, pos, number_signs)) pos = sign->end;
                const auto begin = pos;
                while (const auto d = decimal_digit(context.text, pos)) pos += d->width;
                if (pos == begin) return std::nullopt;
                // Whitespace separates whole and numerator, even in languages
                // that also allow whitespace as a thousands separator.
                if (grouping_width(context.text, pos, *shared) && skip_space(context.text, pos) == pos) {
                    pos = amount_end(context.text, context.offset, *shared);
                    if (pos == context.offset) return std::nullopt;
                }
                const size_t whole_end = pos;
                pos = skip_space(context.text, pos);
                if (pos == whole_end) return std::nullopt;
                const auto numerator_begin = pos;
                while (const auto d = decimal_digit(context.text, pos)) pos += d->width;
                const auto divider = spelling(context.text, pos, fraction_dividers);
                if (pos == numerator_begin || !divider) return std::nullopt;
                const auto numerator_end = pos;
                pos = divider->end;
                const auto denominator_begin = pos;
                while (const auto d = decimal_digit(context.text, pos)) pos += d->width;
                if (pos == denominator_begin || !word_boundary_after(context.text, pos) ||
                    !numeric_end(context, pos - context.offset)) return std::nullopt;
                auto numerator = number(std::string(context.text.substr(numerator_begin, numerator_end - numerator_begin)), *shared);
                auto denominator = number(std::string(context.text.substr(denominator_begin, pos - denominator_begin)), *shared);
                const auto first_numerator = numerator.integer.find_first_not_of('0');
                const auto first_denominator = denominator.integer.find_first_not_of('0');
                if (first_numerator == std::string::npos || first_denominator == std::string::npos) return std::nullopt;
                const auto n = std::string_view(numerator.integer).substr(first_numerator);
                const auto d = std::string_view(denominator.integer).substr(first_denominator);
                // Compare exact nonzero magnitudes without a machine-integer
                // conversion. Recognition does not impose a renderer's range.
                if (n.size() > d.size() || (n.size() == d.size() && n >= d)) return std::nullopt;
                auto whole = number(std::string(context.text.substr(context.offset, whole_end - context.offset)), *shared);
                if (!whole.fraction.empty()) return std::nullopt;
                return Match{pos - context.offset, MixedFraction{std::move(whole),
                    {std::move(numerator), std::move(denominator)}}};
            }});
    }
    add(NumericClass::Version, {"version", 40, [](const Context & c) -> std::optional<Match> {
        if (!numeric_start(c)) return std::nullopt;
        Version version;
        size_t begin = c.offset;
        size_t end = begin;
        for (;;) {
            while (end < c.text.size() && digit(c.text[end])) ++end;
            if (end == begin) return std::nullopt;
            version.components.emplace_back(c.text.substr(begin, end - begin));
            if (end + 1 >= c.text.size() || c.text[end] != '.' || !digit(c.text[end + 1])) break;
            begin = ++end;
        }
        if (version.components.size() < 3 || !numeric_end(c, end - c.offset)) return std::nullopt;
        return Match{end - c.offset, std::move(version)};
    }});
    add(NumericClass::Telephone, telephone_rule("telephone", 41, shared->telephone_pattern));
    add(NumericClass::Fraction, {"fraction", 20, [shared](const Context & c) -> std::optional<Match> {
        if (!numeric_start(c)) return std::nullopt;
        const size_t slash = amount_end(c.text, c.offset, *shared);
        const auto divider = spelling(c.text, slash, fraction_dividers);
        if (slash == c.offset || !divider) return std::nullopt;
        const size_t end = amount_end(c.text, divider->end, *shared);
        if (end == divider->end || !numeric_end(c, end - c.offset)) return std::nullopt;
        auto numerator = number(std::string(c.text.substr(c.offset, slash - c.offset)), *shared);
        auto denominator = number(std::string(c.text.substr(divider->end, end - divider->end)), *shared);
        if (!numerator.fraction.empty() || !denominator.fraction.empty() ||
            denominator.integer.find_first_not_of('0') == std::string::npos) return std::nullopt;
        return Match{end - c.offset, Fraction{std::move(numerator), std::move(denominator)}};
    }});
    if (!shared->ordinal_suffixes.empty()) {
        const bool selected = std::find(classes.begin(), classes.end(), NumericClass::Ordinal) != classes.end();
        rules.push_back({selected ? "ordinal" : "ordinal.unclassified", selected ? 20 : 1, [shared, selected](const Context & c) -> std::optional<Match> {
            if (!numeric_start(c) || !word_boundary_before(c.text, c.offset)) return std::nullopt;
            const size_t end = amount_end(c.text, c.offset, *shared);
            if (end == c.offset) return std::nullopt;
            auto parsed = number(std::string(c.text.substr(c.offset, end - c.offset)), *shared, NumberReading::Ordinal);
            if (!parsed.fraction.empty()) return std::nullopt;
            for (const auto & suffix : shared->ordinal_suffixes) {
                if (engine::io::lowercase_ascii(c.text.substr(end, suffix.size())) == engine::io::lowercase_ascii(suffix) &&
                    word_boundary_after(c.text, end + suffix.size()) && numeric_end(c, end + suffix.size() - c.offset)) {
                    if (!selected || (shared->ordinal_suffix &&
                        engine::io::lowercase_ascii(suffix) != shared->ordinal_suffix(parsed.integer)))
                        return Match{end + suffix.size() - c.offset,
                        Expansion{std::string(c.text.substr(c.offset, end + suffix.size() - c.offset))}};
                    return Match{end + suffix.size() - c.offset,
                        std::move(parsed)};
                }
            }
            return std::nullopt;
        }});
    }
    std::optional<Rule> year_rule;
    if (std::find(classes.begin(), classes.end(), NumericClass::Date) != classes.end() && !shared->year_suffixes.empty()) {
        Lexicon words;
        for (const auto & word : shared->year_suffixes) words.emplace_back(word, "");
        year_rule = internal::lexicon_rule("year", 0, std::move(words), WordBoundary::After);
    }
    auto bind_date = [shared, year_rule = std::move(year_rule)](UnicodeForm form) -> Recognizer {
        Recognizer year_suffix;
        if (year_rule) year_suffix = year_rule->bind(form);
        return [shared, year_suffix = std::move(year_suffix)](const Context & c) -> std::optional<Match> {
        if (!numeric_start(c)) return std::nullopt;
        size_t pos = c.offset;
        int values[3] = {};
        size_t widths[3] = {};
        char separator = 0;
        for (size_t i = 0; i < 3; ++i) {
            const size_t maximum = i == 1 ? 2 : 4;
            while (const auto digit = decimal_digit(c.text, pos)) {
                if (widths[i] == maximum) return std::nullopt;
                values[i] = values[i] * 10 + digit->value - '0';
                ++widths[i];
                pos += digit->width;
            }
            if (widths[i] == 0) return std::nullopt;
            if (i != 2) {
                if (pos == c.text.size()) return std::nullopt;
                if (i == 0) separator = c.text[pos];
                if (std::string_view("-/.").find(separator) == std::string_view::npos || c.text[pos++] != separator)
                    return std::nullopt;
            }
        }
        Date date;
        if (widths[0] == 4 && widths[2] <= 2) date = {values[0], values[1], values[2]};
        else if (widths[0] <= 2 && widths[2] == 4 && shared->date_order != DateOrder::ISO)
            date = shared->date_order == DateOrder::MonthDayYear ? Date{values[2], values[0], values[1]} : Date{values[2], values[1], values[0]};
        else return std::nullopt;
        if (date.year == 0) return std::nullopt;
        return date_match(c, pos, std::move(date), year_suffix, shared->quantity_boundary);
        };
    };
    add(NumericClass::Date, {"date", 80, std::move(bind_date)});
    add(NumericClass::Time, {"time", 80, [shared](UnicodeForm form) -> Recognizer {
        auto syntax = *shared;
        for (auto & unit : syntax.clock_units) if (!unit.empty()) unit = normalize_unicode(unit, form);
        return [syntax = std::move(syntax)](const Context & context) {
            return recognize_time(context, syntax, TimeNotation::Clock);
        };
    }});
    add(NumericClass::Time, {"time.hour_meridiem", 80, [shared](const Context & context) {
        return recognize_time(context, *shared, TimeNotation::HourOnly);
    }});
    if (!shared->duration_units.empty()) {
        add(NumericClass::Duration, {"duration", 70, [shared](const Context & c) -> std::optional<Match> {
            if (!numeric_start(c)) return std::nullopt;
            Duration duration;
            size_t pos = c.offset;
            size_t end = pos;
            while (pos < c.text.size()) {
                const size_t amount_finish = amount_end(c.text, pos, *shared);
                if (amount_finish == pos) break;
                const auto unit = spelling(c.text, skip_space(c.text, amount_finish), shared->duration_units);
                if (!unit) break;
                // Repeated quantities are not another component of one
                // compound duration, including aliases of the same unit.
                if (std::any_of(duration.components.begin(), duration.components.end(),
                    [&](const Measurement & component) { return component.unit == unit->value; })) break;
                // A digit may immediately begin the next component (1h30min).
                // A letter belongs to an identifier or a different unit spelling.
                if (!decimal_digit(c.text, unit->end) && !quantity_end(c.text, unit->end, shared->quantity_boundary)) break;
                duration.components.push_back({number(std::string(c.text.substr(pos, amount_finish - pos)), *shared), unit->value});
                end = unit->end;
                pos = skip_space(c.text, end);
            }
            if (duration.components.size() < 2) return std::nullopt;
            return Match{end - c.offset, std::move(duration)};
        }});
    }
    if (!shared->currencies.empty()) {
        add(NumericClass::Money, {"money.prefix", 60, [shared](const Context & c) -> std::optional<Match> {
            if (c.offset) {
                size_t previous = c.offset - 1;
                while (previous && (static_cast<unsigned char>(c.text[previous]) & 0xc0U) == 0x80U) --previous;
                if (!quantity_end(c.text, previous, shared->quantity_boundary)) return std::nullopt;
            }
            auto currency = spelling(c.text, c.offset, shared->currencies, true);
            if (!currency) return std::nullopt;
            const size_t begin = skip_space(c.text, currency->end);
            size_t end = amount_end(c.text, begin, *shared);
            if (end == begin) return std::nullopt;
            auto amount = number(std::string(c.text.substr(begin, end - begin)), *shared);
            auto scale = spelling(c.text, skip_space(c.text, end), shared->scales, true);
            if (!scale) scale = spelling(c.text, skip_space(c.text, end), shared->money_scales);
            if (scale && !word_boundary_after(c.text, scale->end)) scale.reset();
            if (scale) end = scale->end;
            if (!numeric_end(c, end - c.offset) || !quantity_end(c.text, end, shared->quantity_boundary)) {
                // The currency owns this token. Do not let a lower-priority
                // measurement reinterpret its unsupported attached suffix.
                size_t finish = end;
                while (finish < c.text.size()) {
                    utf8proc_int32_t cp = 0;
                    const auto width = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t *>(c.text.data() + finish),
                        static_cast<utf8proc_ssize_t>(c.text.size() - finish), &cp);
                    if (width < 0) throw std::invalid_argument("invalid UTF-8 in money suffix");
                    if (word(cp)) { finish += static_cast<size_t>(width); continue; }
                    const auto next = finish + static_cast<size_t>(width);
                    if ((cp == '/' && next < c.text.size() && !word_boundary_after(c.text, next)) ||
                        ((cp == '.' || cp == ',' || cp == ':' || cp == '-' || cp == U'−') && decimal_digit(c.text, next))) {
                        finish = next;
                        continue;
                    }
                    break;
                }
                return Match{finish - c.offset, Expansion{std::string(c.text.substr(c.offset, finish - c.offset))}};
            }
            return Match{end - c.offset, Money{std::move(amount), currency->value, scale ? scale->value : ""}};
        }});
        add(NumericClass::Money, {"money.suffix", 60, [shared](const Context & c) -> std::optional<Match> {
            if (!numeric_start(c)) return std::nullopt;
            const size_t amount_finish = amount_end(c.text, c.offset, *shared);
            if (amount_finish == c.offset) return std::nullopt;
            size_t pos = skip_space(c.text, amount_finish);
            auto scale = spelling(c.text, pos, shared->scales, true);
            if (!scale) scale = spelling(c.text, pos, shared->money_scales);
            if (scale && word_boundary_after(c.text, scale->end)) pos = skip_space(c.text, scale->end);
            else scale.reset();
            auto currency = spelling(c.text, pos, shared->currencies, true);
            if (!currency || !quantity_end(c.text, currency->end, shared->quantity_boundary)) return std::nullopt;
            return Match{currency->end - c.offset, Money{number(std::string(c.text.substr(c.offset, amount_finish - c.offset)), *shared),
                currency->value, scale ? scale->value : ""}};
        }});
    }
    if (!shared->units.empty()) {
        add(NumericClass::Measurement, {"measurement", 60, [shared](const Context & c) -> std::optional<Match> {
            if (!numeric_start(c)) return std::nullopt;
            const size_t end = amount_end(c.text, c.offset, *shared);
            if (end == c.offset) return std::nullopt;
            const auto unit = spelling(c.text, skip_space(c.text, end), shared->units);
            if (!unit || !quantity_end(c.text, unit->end, shared->quantity_boundary)) return std::nullopt;
            const std::array<std::pair<std::string_view, std::string_view>, 4> operators = {{{"/", ""}, {"*", ""}, {"·", ""}, {"⋅", ""}}};
            if (const auto product = spelling(c.text, unit->end, operators))
                if (product->end < c.text.size() && !decimal_digit(c.text, product->end) &&
                    !word_boundary_after(c.text, product->end)) return std::nullopt;
            return Match{unit->end - c.offset, Measurement{number(std::string(c.text.substr(c.offset, end - c.offset)), *shared), unit->value}};
        }});
    }
    const bool money_enabled = std::find(classes.begin(), classes.end(), NumericClass::Money) != classes.end();
    const bool quantity_enabled = !quantity_readers.empty();
    const Recognizer read_range = [shared, quantity_readers = std::move(quantity_readers), money_enabled](const Context & c) -> std::optional<Match> {
        if (!numeric_start(c) || !word_boundary_before(c.text, c.offset)) return std::nullopt;
        const auto prefix = money_enabled ? spelling(c.text, c.offset, shared->currencies, true) : std::nullopt;
        const size_t first_begin = prefix ? skip_space(c.text, prefix->end) : c.offset;
        const size_t first_end = amount_end(c.text, first_begin, *shared);
        if (first_end == first_begin) return std::nullopt;
        size_t pos = skip_space(c.text, first_end);
        if (c.text.substr(pos, 3) == "–") pos += 3;
        else if (pos < c.text.size() && c.text[pos] == '-') ++pos;
        else return std::nullopt;
        const size_t last_begin = skip_space(c.text, pos);
        Number first = number(std::string(c.text.substr(first_begin, first_end - first_begin)), *shared);
        // The range owns the delimiter; its right operand starts a fresh numeric
        // context. Reuse the selected quantity recognizers instead of copying
        // their amount, suffix, scaling and unit-boundary parsing.
        const Context right{c.text.substr(last_begin), 0};
        for (const auto & read : quantity_readers) {
            auto last = read(right);
            if (!last) continue;
            if (auto * money = std::get_if<Money>(&last->value)) {
                if (prefix && prefix->value != money->currency) return std::nullopt;
                return Match{last_begin + last->length - c.offset, QuantityRange{std::move(first), std::move(*money)}};
            }
            if (auto * measurement = std::get_if<Measurement>(&last->value)) {
                if (prefix) return std::nullopt;
                return Match{last_begin + last->length - c.offset, QuantityRange{std::move(first), std::move(*measurement)}};
            }
        }
        size_t end = amount_end(c.text, last_begin, *shared);
        if (end == last_begin || !numeric_end(c, end - c.offset)) return std::nullopt;
        Number last = number(std::string(c.text.substr(last_begin, end - last_begin)), *shared);
        if (prefix) {
            auto scale = spelling(c.text, skip_space(c.text, end), shared->scales, true);
            if (!scale) scale = spelling(c.text, skip_space(c.text, end), shared->money_scales);
            if (scale && !word_boundary_after(c.text, scale->end)) scale.reset();
            if (scale) end = scale->end;
            if (!word_boundary_after(c.text, end)) return std::nullopt;
            return Match{end - c.offset, QuantityRange{std::move(first), Money{std::move(last), prefix->value, scale ? scale->value : ""}}};
        }
        if (!word_boundary_after(c.text, end)) return std::nullopt;
        return Match{end - c.offset, NumberRange{std::move(first), std::move(last)}};
    };
    // A quantity range must outrank the single amount at its left edge. Bare
    // numeric ranges keep their existing priority below telephone recognition.
    if (quantity_enabled) add(NumericClass::Range, {"quantity.range", 70, [read_range](const Context & c) {
        auto match = read_range(c);
        return match && std::holds_alternative<QuantityRange>(match->value) ? match : std::nullopt;
    }, RulePhase::Recognize, RuleBasis::ContextHeuristic});
    add(NumericClass::Range, {"number.range", 30, [read_range](const Context & c) {
        auto match = read_range(c);
        return match && std::holds_alternative<NumberRange>(match->value) ? match : std::nullopt;
    }, RulePhase::Recognize, RuleBasis::ContextHeuristic});
    rules.push_back({"numeric.unclassified", -1, [shared](const Context & c) -> std::optional<Match> {
        if (!numeric_start(c)) return std::nullopt;
        size_t pos = c.offset;
        while (const auto d = decimal_digit(c.text, pos)) pos += d->width;
        if (pos == c.offset) return std::nullopt;
        size_t components = 1;
        while (pos < c.text.size()) {
            const auto mark = spelling(c.text, pos, numeric_marks);
            size_t width = mark ? mark->end - pos : c.text[pos] == '/' ? 1 : 0;
            if (const auto sign = spelling(c.text, pos, number_signs))
                if (sign->value == "-") width = sign->end - pos;
            width = std::max(width, grouping_width(c.text, pos, *shared));
            if (c.text.substr(pos, shared->decimal.size()) == shared->decimal) width = std::max(width, shared->decimal.size());
            if (!width || !decimal_digit(c.text, pos + width)) break;
            ++components;
            pos += width;
            while (const auto d = decimal_digit(c.text, pos)) pos += d->width;
        }
        if (components == 1) return std::nullopt;
        return Match{pos - c.offset, Expansion{std::string(c.text.substr(c.offset, pos - c.offset))}};
    }});
    for (auto & rule : rules) {
        if (rule.name == "version" || rule.name == "telephone") rule.basis = RuleBasis::ContextHeuristic;
    }
    return rules;
}

std::vector<Rule> syntax_rules(NumericSyntax numbers, std::optional<std::vector<NumericClass>> classes,
    ElectronicReading electronic) {
    auto rules = classes ? numeric_rules(std::move(numbers), std::move(*classes)) : numeric_rules(std::move(numbers));
    auto addresses = electronic_rules(electronic);
    for (auto & rule : addresses) rules.push_back(std::move(rule));
    return rules;
}

}  // namespace engine::text::normalization
