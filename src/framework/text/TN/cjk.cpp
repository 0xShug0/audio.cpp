#include "engine/framework/text/TN/rule_builders_internal.h"
#include "engine/framework/text/TN/languages.h"
#include "engine/framework/io/text.h"
#include "engine/framework/text/codepoints.h"

#include <utf8proc.h>

#include <algorithm>
#include <array>
#include <map>
#include <memory>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace engine::text::normalization {
namespace {

constexpr const char * digits[] = {"零", "一", "二", "三", "四", "五", "六", "七", "八", "九"};
class CjkPack : public LanguagePack {
protected:
    CjkPack(std::string negative, std::string fraction_separator, NumberReading calendar_year)
        : negative_(std::move(negative)), fraction_separator_(std::move(fraction_separator)), calendar_year_(calendar_year) {}
    static std::string digit_reading(std::string_view raw) {
        std::string out;
        for (const char c : raw) {
            if (c < '0' || c > '9') throw std::invalid_argument("CJK number contains a non-digit");
            out += digits[c - '0'];
        }
        return out;
    }
    NumberGrammar number_grammar() const override {
        NumberGrammar grammar;
        for (size_t i = 0; i < 10; ++i) grammar.digits[i] = digits[i];
        grammar.digit_separator = "";
        grammar.negative = negative_;
        grammar.decimal = "点";
        grammar.cardinal = [this](uint64_t value) { return read_scalar({std::to_string(value), ""}); };
        return grammar;
    }
    std::optional<DateVocabulary> dates() const override {
        DateVocabulary vocabulary;
        vocabulary.year = calendar_year_;
        vocabulary.patterns = {{{}, "{year_words}年{month_words}月{day_words}日"}};
        return vocabulary;
    }
    std::optional<FractionVocabulary> fractions() const override {
        return FractionVocabulary{fraction_separator_, negative_, FractionOrder::DenominatorFirst};
    }
    std::optional<std::string> version_separator() const override { return "点"; }
    static std::vector<NumericClass> default_classes() {
        return {NumericClass::Number, NumericClass::Ordinal, NumericClass::Fraction,
            NumericClass::Date, NumericClass::Time, NumericClass::Duration,
            NumericClass::Money, NumericClass::Measurement, NumericClass::Telephone, NumericClass::Version};
    }
private:
    std::string negative_, fraction_separator_;
    NumberReading calendar_year_;
};

class JapanesePack final : public CjkPack {
public:
    explicit JapanesePack(JapaneseOptions options) : CjkPack("マイナス", "分の", NumberReading::Cardinal), options_(std::move(options)) {}
protected:
    std::string_view tag() const override { return "ja"; }
    std::map<std::string, UnitAffixes> units() const override { return options_.units; }
    std::string read_scalar(const Number & number) const override { return ja_number(number); }
    NumericSyntax numeric_syntax() const override {
        NumericSyntax syntax;
        syntax.quantity_boundary = QuantityBoundary::AsciiWord;
        return syntax;
    }
    std::optional<std::vector<NumericClass>> numeric_classes() const override {
        return options_.numeric_classes.value_or(default_classes());
    }
    std::optional<TimeVocabulary> times() const override { return TimeVocabulary{"時", "分", "秒", options_.time_patterns}; }
    std::optional<TelephoneVocabulary> telephones() const override { return TelephoneVocabulary{" ", "プラス "}; }
    void add_rules(std::vector<Rule> & rules) const override {
        if (options_.script == JapaneseScript::Katakana) {
            rules.push_back({"script.katakana", 10, [](const Context & context) -> std::optional<Match> {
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
                return Match{length, Expansion{normalize_unicode(
                    context.text.substr(context.offset, length), UnicodeForm::NFKC)}};
            }});
        }
        if (options_.punctuation == PunctuationStyle::Speech) {
            const std::pair<const char *, const char *> punctuation[] = {{"！","!"},{"？","?"},{"，","、"},{"．","。"},
                {"｡","。"},{"､","、"},{"｢","「"},{"｣","」"},{"……","…"},{"...","…"},{"..","…"}};
            for (size_t i = 0; i < sizeof(punctuation) / sizeof(punctuation[0]); ++i) rules.push_back(internal::literal_rule(
                "punctuation." + std::to_string(i), 10, punctuation[i].first, punctuation[i].second, WordBoundary::None));
        }
    }
private:
    static std::string japanese_integer(uint64_t n) {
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
    static std::string ja_number(const Number & number) {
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

    JapaneseOptions options_;
};

// Chinese TN and spoken Mandarin use different classifier vocabularies.
constexpr std::u32string_view standard_classifiers = U"个位只条张本件次台辆块颗杯瓶碗套把支根座间群双对种类项层栋扇面盏袋箱包桶";
// MandarinG2P _ChineseNumbers.counters
constexpr std::u32string_view spoken_classifiers =
    U"个位次天种名只条张件岁人倍年家周秒分点块本支辆架艘座所间场项类国口头匹颗"
    U"套把台部份对双道门片篇首幅栋枚层吨米克升";

bool use_liang(const Number & number, std::string_view suffix, std::u32string_view classifiers) {
    return number.integer == "2" && number.fraction.empty() && !suffix.empty() &&
        classifiers.find(first_codepoint(suffix)) != classifiers.npos;
}

class ChinesePack final : public CjkPack {
public:
    explicit ChinesePack(ChineseOptions options) : CjkPack("负", "分之", NumberReading::Digits), options_(std::move(options)) {}
protected:
    std::string_view tag() const override { return "zh"; }
    std::string read_scalar(const Number & number) const override {
        if (!number.inflection.empty()) throw std::invalid_argument("Chinese number grammar has no inflected reading");
        const bool identifier = options_.numerals == ChineseNumerals::Spoken && number.reading == NumberReading::Cardinal &&
            (number.integer.size() > 16 || (number.integer.size() > 1 && number.integer.front() == '0'));
        if (identifier || number.reading == NumberReading::Digits) return (number.negative ? "负" : "") + digit_reading(number.integer) +
            (number.fraction.empty() ? "" : "点" + digit_reading(number.fraction));
        const auto value = parse_integer_digits(number.integer);
        if (!value || *value >= 10000000000000000ULL)
            throw std::out_of_range("Chinese cardinal exceeds the supported range below 10^16; select digit reading");
        return std::string(number.negative ? "负" : "") + (number.reading == NumberReading::Ordinal ? "第" : "") + chinese_integer(*value) +
            (number.fraction.empty() ? "" : "点" + digit_reading(number.fraction));
    }
    std::string read_measurement(const Measurement & value, const Context & context) const override {
        if (options_.numerals == ChineseNumerals::Spoken && value.amount.negative) {
            auto positive = value;
            positive.amount.negative = false;
            return "负" + LanguagePack::read_measurement(positive, context);
        }
        return LanguagePack::read_measurement(value, context);
    }
    std::string read_number(const Number & value, const Context & context) const override {
        auto number = value;
        if (!number.inflection.empty()) throw std::invalid_argument("CJK number grammar has no inflected reading");
        if (number.reading == NumberReading::Cardinal && number.fraction.empty()) {
            auto suffix = context.text.substr(context.offset + context.length);
            const bool spoken = options_.numerals == ChineseNumerals::Spoken;
            if (spoken) {
                while (!suffix.empty() && suffix.front() == ' ') suffix.remove_prefix(1);
            }
            if (number.integer.size() == 4 && !suffix.empty() && first_codepoint(suffix) == U'年' &&
                (!spoken || number.integer.front() == '1' || number.integer.front() == '2'))
                number.reading = NumberReading::Digits;
            if (use_liang(number, suffix, spoken ? spoken_classifiers : standard_classifiers)) {
                const bool grade = spoken && (suffix.substr(0, sizeof("年级") - 1) == "年级" ||
                                              suffix.substr(0, sizeof("年級") - 1) == "年級");
                if (!grade) return number.negative ? "负两" : "两";
            }
        }
        return read_scalar(number);
    }
    std::string read_money(const Money & value, const Context & context) const override {
        if (value.currency == "CNY" && value.scale.empty()) {
            // The following text already supplies the unit or scale (¥100万元, ¥1000日元).
            auto suffix = context.text.substr(context.offset + context.length);
            while (!suffix.empty() && suffix.front() == ' ') suffix.remove_prefix(1);
            for (const std::string_view unit : {"元", "圆", "圓", "日元", "日圆", "日圓", "人民币", "人民幣", "万", "萬", "亿", "億"})
                if (suffix.substr(0, unit.size()) == unit) return read_scalar(value.amount);
        }
        return LanguagePack::read_money(value, context);
    }
    std::string read_time(const Time & value, const Context & context) const override {
        // H:MM is also ratio notation. Read it as a ratio only when written exactly
        // that way (no seconds, meridiem or leading zero) next to a ratio word.
        const auto first = std::to_string(value.hour), second = std::to_string(value.minute);
        if (context.text.substr(context.offset, context.length) == first + ":" + second && ratio_context(context))
            return read_scalar({first, ""}) + "比" + read_scalar({second, ""});
        return CjkPack::read_time(value, context);
    }
    std::optional<std::vector<NumericClass>> numeric_classes() const override { return options_.numeric_classes.value_or(default_classes()); }
    std::optional<TimeVocabulary> times() const override { return TimeVocabulary{"点", "分", "秒", options_.time_patterns}; }
    std::optional<TelephoneVocabulary> telephones() const override { return TelephoneVocabulary{"", "加"}; }
    std::map<std::string, UnitAffixes> units() const override { return options_.units; }
    std::map<std::string, CurrencyVocabulary> currencies() const override {
        return {{"USD", {"", "美元", {"$", "US$"}}},
                {"CNY", {"", "元", {"¥", "￥"}}}};
    }
    NumericSyntax numeric_syntax() const override {
        NumericSyntax syntax;
        syntax.compounds = options_.compounds;
        syntax.quantity_boundary = QuantityBoundary::AsciiWord;
        for (const auto & alias : {std::pair<const char *, const char *>{"℃", "°C"}, {"℉", "°F"}})
            if (!options_.units.count(alias.first) && options_.units.count(alias.second)) syntax.units.emplace_back(alias.first, alias.second);
        return syntax;
    }
    void add_rules(std::vector<Rule> & rules) const override {
        // Pinyin is a grammar: a valid initial/final followed by one tone digit.
        // Numeric text after the tone is a separate semantic quantity, not part of
        // the protected pronunciation. Capture it as an affixed number in one span.
        rules.push_back({"pronunciation.pinyin", 100,
            [style = options_.pinyin, read_numbers = !options_.numeric_classes || std::find(options_.numeric_classes->begin(), options_.numeric_classes->end(), NumericClass::Number) != options_.numeric_classes->end()](const Context & context) -> std::optional<Match> {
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
        if (options_.punctuation == PunctuationStyle::Speech) {
            const std::pair<const char *, const char *> punctuation[] = {{"。","."},{"，",","},{"·","-"},{"—","-"},{"！","!"},{"？","?"},{"：",","},{"；",","},{"、",","}};
            for (size_t i = 0; i < sizeof(punctuation) / sizeof(punctuation[0]); ++i) rules.push_back(internal::literal_rule(
                "punctuation." + std::to_string(i), 10, punctuation[i].first, punctuation[i].second, WordBoundary::None));
        }
    }
private:
    static bool ratio_context(const Context & context) {
        auto before = context.text.substr(0, context.offset);
        auto after = context.text.substr(context.offset + context.length);
        const auto trim = [&] { while (!before.empty() && before.back() == ' ') before.remove_suffix(1); };
        const auto ends_with = [&](std::string_view word) {
            return before.size() >= word.size() && before.substr(before.size() - word.size()) == word;
        };
        trim();
        while (!after.empty() && after.front() == ' ') after.remove_prefix(1);
        // 可以8:15混合, 所以8:15混合: 以 is part of another word here, not a ratio marker.
        if (ends_with("可以") || ends_with("所以")) return false;
        // 按3:20配, 以3:20的比例: both sides are required, since 按20:45配送 is a clock.
        if (ends_with("按") || ends_with("按照") || ends_with("以")) {
            for (const std::string_view word : {"的比例", "的配比", "比例", "配比", "配制", "配成", "调配", "混合", "稀释"})
                if (after.substr(0, word.size()) == word) return true;
            constexpr std::string_view mix = "配";
            return after.substr(0, mix.size()) == mix && word_boundary_after(after, mix.size());
        }
        for (const std::string_view link : {"是", "为", "：", ":"}) if (ends_with(link)) {
            before.remove_suffix(link.size());
            trim();
            break;
        }
        return ends_with("比例") || ends_with("配比") || ends_with("比分");
    }
    std::string chinese_integer(uint64_t value, bool initial = true) const {
        if (value == 0) return "零";
        if (value >= 10000) {
            const uint64_t scale = options_.numerals == ChineseNumerals::Spoken && value >= 1000000000000ULL ? 1000000000000ULL :
                                   value >= 100000000 ? 100000000 : 10000;
            const auto head = value / scale;
            auto out = (head == 2 ? std::string("两") : chinese_integer(head, initial)) +
                (scale == 10000 ? "万" : scale == 100000000 ? "亿" : "兆");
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
            const bool liang = digit == 2 && (place == 3 || (place == 2 && options_.numerals == ChineseNumerals::Standard));
            if (!(initial && out.empty() && place == 1 && digit == 1)) out += liang ? "两" : digits[digit];
            out += units[place];
        }
        return out;
    }

    ChineseOptions options_;
};
}  // namespace
Language japanese(JapaneseOptions options) { return LanguagePack::build(std::make_unique<JapanesePack>(std::move(options))); }
Language chinese(ChineseOptions options) { return LanguagePack::build(std::make_unique<ChinesePack>(std::move(options))); }
}  // namespace engine::text::normalization
