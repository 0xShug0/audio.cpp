#include "engine/framework/text/TN/languages.h"
#include "engine/framework/io/text.h"

#include <utf8proc.h>

#include <algorithm>
#include <array>
#include <map>
#include <cstdlib>
#include <memory>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace engine::text::normalization {
namespace {

constexpr const char * digits[] = {"零", "一", "二", "三", "四", "五", "六", "七", "八", "九"};
std::string japanese_integer(uint64_t n) {
    if (n < 10) return digits[n];
    static constexpr std::array<std::pair<uint64_t, const char *>, 7> scales = {{{10000000000000000ULL,"京"},
        {1000000000000ULL,"兆"},{100000000ULL,"億"},{10000ULL,"万"},{1000ULL,"千"},{100ULL,"百"},{10ULL,"十"}}};
    for (const auto & entry : scales) if (n >= entry.first) {
        const auto head = n / entry.first;
        return (head == 1 && entry.first < 10000 ? "" : japanese_integer(head)) + std::string(entry.second) +
            (n % entry.first ? japanese_integer(n % entry.first) : "");
    }
    throw std::logic_error("Japanese numeral scale is incomplete");
}
std::string digit_reading(std::string_view raw) {
    std::string out;
    for (const char c : raw) {
        if (c < '0' || c > '9') throw std::invalid_argument("CJK number contains a non-digit");
        out += digits[c - '0'];
    }
    return out;
}
std::string ja_number(const Number & number) {
    if (!number.inflection.empty()) throw std::invalid_argument("Japanese number grammar has no inflected reading");
    std::string result = number.negative ? "マイナス" : "";
    if (number.reading == NumberReading::Ordinal) result += "第";
    if (number.reading == NumberReading::Digits) result += digit_reading(number.integer);
    else {
        uint64_t value = 0;
        for (const char c : number.integer) {
            if (c < '0' || c > '9') throw std::invalid_argument("Japanese number contains a non-digit");
            const auto digit = static_cast<uint64_t>(c - '0');
            if (value > (std::numeric_limits<uint64_t>::max() - digit) / 10) {
                throw std::out_of_range("Japanese cardinal exceeds the supported 64-bit numeral range; select digit reading");
            }
            value = value * 10 + digit;
        }
        result += japanese_integer(value);
    }
    if (!number.fraction.empty()) result += "点" + digit_reading(number.fraction);
    return result;
}
std::string chinese_integer(uint64_t value, bool initial = true) {
    if (value == 0) return "零";
    if (value >= 10000) {
        const uint64_t scale = value >= 100000000 ? 100000000 : 10000;
        const auto head = value / scale;
        auto out = (head == 2 ? std::string("两") : chinese_integer(head, initial)) + (scale == 10000 ? "万" : "亿");
        const auto remainder = value % scale;
        if (remainder) out += (remainder < scale / 10 ? std::string("零") : "") + chinese_integer(remainder, false);
        return out;
    }
    static constexpr const char * units[] = {"", "十", "百", "千"};
    std::string out;
    bool zero = false;
    uint64_t divisor = 1000;
    for (int place = 3; place >= 0; --place, divisor /= 10) {
        const auto digit = value / divisor;
        value %= divisor;
        if (digit == 0) {
            zero = !out.empty() && value != 0;
            continue;
        }
        if (zero) out += "零";
        zero = false;
        if (!(initial && out.empty() && place == 1 && digit == 1)) out += digit == 2 && place >= 2 ? "两" : digits[digit];
        out += units[place];
    }
    return out;
}

std::string zh_number(const Number & number) {
    if (!number.inflection.empty()) throw std::invalid_argument("Chinese number grammar has no inflected reading");
    if (number.reading == NumberReading::Digits) return (number.negative ? "负" : "") + digit_reading(number.integer) +
        (number.fraction.empty() ? "" : "点" + digit_reading(number.fraction));
    const auto value = parse_integer_digits(number.integer);
    if (!value || *value >= 10000000000000000ULL)
        throw std::out_of_range("Chinese cardinal exceeds the supported range below 10^16; select digit reading");
    return std::string(number.negative ? "负" : "") + (number.reading == NumberReading::Ordinal ? "第" : "") + chinese_integer(*value) +
        (number.fraction.empty() ? "" : "点" + digit_reading(number.fraction));
}

struct CjkWords {
    std::string year, month, day, hour, minute, second, divide, point;
    NumberReading calendar_year = NumberReading::Cardinal;
    std::map<std::string, std::pair<std::string, std::string>> units = {};
    std::vector<std::string> classifiers = {};
    std::string counted_two = {};
    std::string minus = {};
    std::map<std::string, std::pair<std::string, std::string>> currencies = {};
    std::string telephone_separator = " ";
};

Language make_cjk(std::string tag, std::function<std::string(const Number &)> reader,
    CjkWords words, NumericSyntax syntax = {}, std::optional<std::vector<NumericClass>> classes = std::nullopt,
    std::vector<RenderingAlternative> time_patterns = {}) {
    auto rules = syntax_rules(std::move(syntax), std::move(classes));
    return {std::move(tag), std::move(rules), [reader = std::move(reader), words = std::move(words), time_rules = RenderingRules(time_patterns)](const Value & value, const Context & context) {
        return std::visit([&](const auto & v) -> std::string {
            using T = std::decay_t<decltype(v)>;
            if constexpr (std::is_same_v<T, Number>) {
                auto number = v;
                if (!number.inflection.empty()) throw std::invalid_argument("CJK number grammar has no inflected reading");
                if (number.reading == NumberReading::Cardinal && number.fraction.empty() && number.integer.size() == 4 &&
                    context.text.substr(context.offset + context.length, words.year.size()) == words.year) {
                    number.reading = words.calendar_year;
                }
                if (number.reading == NumberReading::Cardinal && number.integer == "2" && number.fraction.empty()) {
                    for (const auto & classifier : words.classifiers) {
                        if (context.text.substr(context.offset + context.length, classifier.size()) == classifier) return (number.negative ? words.minus : "") + words.counted_two;
                    }
                }
                return reader(number);
            }
            else if constexpr (std::is_same_v<T, AffixedNumber>) return v.prefix + reader(v.number) + v.suffix;
            else if constexpr (std::is_same_v<T, Identifier>) {
                std::string out;
                for (const auto & part : v.parts) {
                    if (!out.empty()) out += ' ';
                    if (const auto * numeric = std::get_if<Number>(&part)) out += reader(*numeric);
                    else if (const auto * word = std::get_if<IdentifierWord>(&part)) out += word->text;
                    else throw std::invalid_argument("CJK identifier requires an explicit symbol reading");
                }
                return out;
            }
            else if constexpr (std::is_same_v<T, Expansion> || std::is_same_v<T, Protected>) return v.text;
            else if constexpr (std::is_same_v<T, Fraction>) {
                auto numerator = v.numerator;
                auto denominator = v.denominator;
                const bool negative = numerator.negative != denominator.negative;
                numerator.negative = denominator.negative = false;
                const auto denominator_integer = parse_integer_digits(denominator.integer);
                if (denominator_integer && *denominator_integer == 0 &&
                    denominator.fraction.find_first_not_of('0') == std::string::npos)
                    throw std::invalid_argument("CJK fraction denominator cannot be zero");
                return (negative ? words.minus : "") + reader(denominator) + words.divide + reader(numerator);
            }
            else if constexpr (std::is_same_v<T, Money>) {
                const auto currency = words.currencies.find(v.currency);
                if (currency == words.currencies.end() || !v.scale.empty()) throw std::invalid_argument("CJK normalization has no reading for currency/scale " + v.currency);
                return currency->second.first + reader(v.amount) + currency->second.second;
            }
            else if constexpr (std::is_same_v<T, Measurement>) {
                const auto unit = words.units.find(v.unit);
                if (unit == words.units.end()) throw std::invalid_argument("CJK normalization has no reading for unit " + v.unit);
                return unit->second.first + reader(v.amount) + unit->second.second;
            }
            else if constexpr (std::is_same_v<T, Date>) return reader({std::to_string(v.year), "", false, words.calendar_year}) + words.year +
                reader({std::to_string(v.month), ""}) + words.month + reader({std::to_string(v.day), ""}) + words.day;
            else if constexpr (std::is_same_v<T, Time>) {
                const auto default_time = [&] {
                    return reader({std::to_string(v.hour), ""}) + words.hour +
                        (v.notation == TimeNotation::Clock ? reader({std::to_string(v.minute), ""}) + words.minute : "") +
                        (v.second ? reader({std::to_string(*v.second), ""}) + words.second : "") +
                        (v.meridiem.empty() ? "" : " " + v.meridiem);
                };
                if (time_rules.empty()) return default_time();
                return time_rules.render([&](std::string_view field) -> std::string {
                    if (field == "default") return default_time();
                    if (field == "hour") return std::to_string(v.hour);
                    if (field == "minute") return std::to_string(v.minute);
                    if (field == "second") return v.second ? std::to_string(*v.second) : "";
                    if (field == "notation") return v.notation == TimeNotation::HourOnly ? "hour" : "clock";
                    if (field == "meridiem") return v.meridiem;
                    if (field == "hour_words") return reader({std::to_string(v.hour), ""});
                    if (field == "minute_words") return reader({std::to_string(v.minute), ""});
                    if (field == "second_words") return v.second ? reader({std::to_string(*v.second), ""}) : "";
                    if (field == "hour_unit") return words.hour;
                    if (field == "minute_unit") return words.minute;
                    if (field == "second_unit") return words.second;
                    throw std::invalid_argument("unknown CJK time rendering field: " + std::string(field));
                }, context);
            }
            else if constexpr (std::is_same_v<T, Version>) {
                std::string out;
                for (const auto & part : v.components) { if (!out.empty()) out += words.point; out += reader({part, ""}); }
                return out;
            } else if constexpr (std::is_same_v<T, Telephone>) {
                std::string out;
                for (const auto & group : v.groups) { if (!out.empty()) out += words.telephone_separator; out += reader({group, "", false, NumberReading::Digits}); }
                return out;
            } else throw std::invalid_argument("CJK language has no renderer for the requested semantic class");
        }, value);
    }};
}

}  // namespace
Language japanese(JapaneseOptions options) {
    NumericSyntax syntax;
    syntax.quantity_boundary = QuantityBoundary::AsciiWord;
    CjkWords words{"年", "月", "日", "時", "分", "秒", "分の", "点"};
    words.minus = "マイナス";
    auto language = make_cjk("ja", ja_number, std::move(words), std::move(syntax), options.numeric_classes, std::move(options.time_patterns));
    if (options.script == JapaneseScript::Katakana) {
        language.rules.push_back({"script.katakana", 10, [](const Context & context) -> std::optional<Match> {
            utf8proc_int32_t cp = 0;
            const auto count = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t *>(context.text.data() + context.offset),
                static_cast<utf8proc_ssize_t>(context.text.size() - context.offset), &cp);
            if ((cp >= 0x3041 && cp <= 0x3096) || cp == 0x309d || cp == 0x309e) {
                utf8proc_uint8_t bytes[4];
                const auto size = utf8proc_encode_char(cp + 0x60, bytes);
                return Match{static_cast<size_t>(count), Expansion{std::string(reinterpret_cast<const char *>(bytes), static_cast<size_t>(size))}};
            }
            if (cp < 0xff66 || cp > 0xff9f) return std::nullopt;
            size_t length = static_cast<size_t>(count);
            if (context.offset + length < context.text.size()) {
                utf8proc_int32_t next = 0;
                const auto n = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t *>(context.text.data() + context.offset + length),
                    static_cast<utf8proc_ssize_t>(context.text.size() - context.offset - length), &next);
                if (next == 0xff9e || next == 0xff9f) length += static_cast<size_t>(n);
            }
            utf8proc_uint8_t * raw = nullptr;
            const auto size = utf8proc_map(reinterpret_cast<const utf8proc_uint8_t *>(context.text.data() + context.offset),
                static_cast<utf8proc_ssize_t>(length), &raw, static_cast<utf8proc_option_t>(UTF8PROC_STABLE | UTF8PROC_COMPOSE | UTF8PROC_COMPAT));
            const std::unique_ptr<utf8proc_uint8_t, decltype(&std::free)> owner(raw, &std::free);
            if (size < 0) throw std::runtime_error(utf8proc_errmsg(size));
            return Match{length, Expansion{std::string(reinterpret_cast<const char *>(raw), static_cast<size_t>(size))}};
        }});
    }
    if (options.punctuation == PunctuationStyle::Speech) {
        const std::pair<const char *, const char *> punctuation[] = {{"！","!"},{"？","?"},{"，","、"},{"．","。"},
            {"｡","。"},{"､","、"},{"｢","「"},{"｣","」"},{"……","…"},{"...","…"},{"..","…"}};
        for (size_t i = 0; i < sizeof(punctuation) / sizeof(punctuation[0]); ++i) language.rules.push_back(literal_rule(
            "punctuation." + std::to_string(i), 10, punctuation[i].first, punctuation[i].second, WordBoundary::None));
    }
    return language;
}
Language chinese(ChineseOptions options) {
    NumericSyntax syntax;
    syntax.compounds = options.compounds;
    syntax.quantity_boundary = QuantityBoundary::AsciiWord;
    syntax.units = {{"%", "%"}, {"km/h", "km/h"}, {"°C", "°C"}, {"℃", "°C"}, {"°F", "°F"}, {"℉", "°F"}};
    syntax.currencies = {{"$", "USD"}};
    CjkWords words{"年", "月", "日", "点", "分", "秒", "分之", "点", NumberReading::Digits,
        {{"%", {"百分之", ""}}, {"km/h", {"每小时", "公里"}}, {"°C", {"摄氏", "度"}}, {"°F", {"华氏", "度"}}},
        {"个","位","只","条","张","本","件","次","台","辆","块","颗","杯","瓶","碗","套","把","支","根","座","间","群","双","对","种","类","项","层","栋","扇","面","盏","袋","箱","包","桶"}, "两", "负", {{"USD", {"", "美元"}}}};
    // Grouping is language data, not a separate telephone recognizer. As with
    // all telephone inference, these written groups require heuristic opt-in.
    syntax.telephone_pattern = "[0-9]{3}-[0-9]{4}-[0-9]{4}|" + syntax.telephone_pattern;
    words.telephone_separator.clear();
    // Shared quantity syntax owns number parsing and boundaries. These entries
    // supply only the Chinese readings, not another number/unit recognizer.
    const std::pair<const char *, const char *> unit_readings[] = {
        {"kg", "千克"}, {"g", "克"}, {"km", "千米"}, {"m", "米"},
        {"cm", "厘米"}, {"mm", "毫米"}, {"L", "升"}, {"mL", "毫升"},
        {"B", "字节"}, {"kB", "千字节"}, {"MB", "兆字节"},
        {"GB", "千兆字节"}, {"TB", "太字节"}
    };
    for (const auto & unit : unit_readings) {
        syntax.units.emplace_back(unit.first, unit.first);
        words.units.emplace(unit.first, std::pair<std::string, std::string>{"", unit.second});
    }
    auto language = make_cjk("zh", zh_number, std::move(words), std::move(syntax), options.numeric_classes, std::move(options.time_patterns));
    // Pinyin is a grammar: a valid initial/final followed by one tone digit.
    // Numeric text after the tone is a separate semantic quantity, not part of
    // the protected pronunciation. Capture it as an affixed number in one span.
    language.rules.push_back({"pronunciation.pinyin", 100,
        [style = options.pinyin, read_numbers = !options.numeric_classes || std::find(options.numeric_classes->begin(), options.numeric_classes->end(), NumericClass::Number) != options.numeric_classes->end()](const Context & context) -> std::optional<Match> {
            const auto alpha = [](char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); };
            if (context.offset > 0 && alpha(context.text[context.offset - 1])) return std::nullopt;
            size_t end = context.offset;
            while (end < context.text.size() && alpha(context.text[end]) && end - context.offset < 7) ++end;
            if (end == context.offset || end - context.offset > 6 || end == context.text.size() || context.text[end] < '1' || context.text[end] > '5') return std::nullopt;
            static const std::vector<std::string> initials = {"zh","ch","sh","b","p","m","f","d","t","n","l","g","k","h","j","q","x","z","c","s","r","y","w"};
            static const std::vector<std::string> finals = {"a","ai","an","ang","ao","e","ei","en","eng","er","i","ia","ian","iang","iao","ie","in","ing","iong","iu","o","ong","ou","u","ua","uai","uan","uang","ue","ui","un","uo","v","van","ve","vn","ng"};
            const auto body = engine::io::lowercase_ascii(context.text.substr(context.offset, end - context.offset));
            auto final = body;
            for (const auto & initial : initials) if (body.rfind(initial, 0) == 0) { final = body.substr(initial.size()); break; }
            if (std::find(finals.begin(), finals.end(), final) == finals.end()) return std::nullopt;
            auto spelling = std::string(context.text.substr(context.offset, end - context.offset));
            if (style == PinyinStyle::CanonicalV && spelling.size() > 1 && (body[0] == 'j' || body[0] == 'q' || body[0] == 'x')) {
                if (body[1] == 'u') spelling[1] = 'v';
                std::transform(spelling.begin(), spelling.end(), spelling.begin(), [](char c) { return c >= 'a' && c <= 'z' ? static_cast<char>(c - ('a' - 'A')) : c; });
            }
            spelling += context.text[end++];
            const size_t suffix = end;
            while (end < context.text.size() && context.text[end] >= '0' && context.text[end] <= '9') ++end;
            if (suffix == end) return Match{end - context.offset, Expansion{std::move(spelling)}};
            if (!read_numbers) return Match{end - context.offset, Expansion{spelling + std::string(context.text.substr(suffix, end - suffix))}};
            return Match{end - context.offset, AffixedNumber{std::move(spelling), Number{std::string(context.text.substr(suffix, end - suffix)), ""}, ""}};
        }, RulePhase::Recognize, RuleBasis::ContextHeuristic});
    if (options.punctuation == PunctuationStyle::Speech) {
        const std::pair<const char *, const char *> punctuation[] = {{"。","."},{"，",","},{"·","-"},{"—","-"},{"！","!"},{"？","?"},{"：",","},{"；",","},{"、",","}};
        for (size_t i = 0; i < sizeof(punctuation) / sizeof(punctuation[0]); ++i) language.rules.push_back(literal_rule(
            "punctuation." + std::to_string(i), 10, punctuation[i].first, punctuation[i].second, WordBoundary::None));
    }
    return language;
}
}  // namespace engine::text::normalization
