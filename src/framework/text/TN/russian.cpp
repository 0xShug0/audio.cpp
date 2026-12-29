#include "engine/framework/text/TN/languages.h"
#include "engine/framework/text/codepoints.h"
#include "russian_counted_nouns.h"

#include <utf8proc.h>

#include <algorithm>
#include <array>
#include <initializer_list>
#include <stdexcept>
#include <set>

namespace engine::text::normalization {
namespace {
class RussianPack final : public LanguagePack {
public:
    explicit RussianPack(RussianOptions options) : options_(std::move(options)),
        units_(std::begin(measurement_units), std::end(measurement_units)) {
        std::set<std::string> symbols;
        for (const auto & unit : units_) symbols.insert(unit.symbol);
        for (auto & unit : options_.extra_units) {
            if (unit.symbol.empty() || !symbols.insert(unit.symbol).second ||
                unit.forms[0].empty() || unit.forms[1].empty() || unit.forms[2].empty())
                throw std::invalid_argument("Russian extra units require unique symbols and three nonempty noun forms");
            units_.push_back({std::move(unit.symbol), {std::move(unit.forms), unit.gender}});
        }
    }

protected:
    std::string_view tag() const override { return "ru"; }
    NumericSyntax numeric_syntax() const override {
        NumericSyntax syntax;
        syntax.decimal = ",";
        syntax.date_order = DateOrder::DayMonthYear;
        syntax.year_suffixes = {"года", "год", "г"};
        syntax.groupings = {" ", "\u00a0", "\u202f"};
        // Written decimal fractions use their own agreement, not a nominative
        // integer followed by a generic decimal-separator word.
        for (const auto & unit : units_) syntax.units.emplace_back(unit.symbol, unit.symbol);
        syntax.duration_units = {{"ч", "ч"}, {"мин", "мин"}, {"сек", "сек"}, {"с", "сек"}};
        // Bare с is also a preposition, and г can mean year/city. Their expansion
        // requires context; neither is guessed as a unit in the explicit grammar.
        return syntax;
    }
    std::optional<std::vector<NumericClass>> numeric_classes() const override {
        return std::vector<NumericClass>{NumericClass::Number, NumericClass::Money, NumericClass::Measurement,
            NumericClass::Duration, NumericClass::Date, NumericClass::Time};
    }
    NumberGrammar number_grammar() const override {
        NumberGrammar grammar;
        grammar.cardinal = [](uint64_t value) { return cardinal(value, {}); };
        grammar.inflected_cardinal = [](uint64_t value, const Inflection & form) { return cardinal(value, form); };
        grammar.ordinal = [](uint64_t value) { return ordinal(value, {}); };
        grammar.inflected_ordinal = ordinal;
        grammar.decimal_cardinal = decimal_cardinal;
        grammar.default_inflection = options_.inflection;
        for (size_t i = 0; i < grammar.digits.size(); ++i) grammar.digits[i] = cardinal(i, {});
        grammar.negative = "минус";
        grammar.decimal = "запятая";
        return grammar;
    }
    LargeNumberReading large_numbers() const override { return options_.large; }
    AbbreviationVocabulary abbreviations() const override {
        return {{{"г-н", "господин"}, {"г-жа", "госпожа"}, {"д-р", "доктор"},
            {"т. е.", "то есть"}, {"т.е.", "то есть"}, {"т. д.", "так далее"}, {"т.д.", "так далее"},
            {"т. п.", "тому подобное"}, {"т.п.", "тому подобное"}}};
    }
    std::optional<DateVocabulary> dates() const override {
        DateVocabulary vocabulary;
        std::copy(month_names.begin(), month_names.end(), vocabulary.months.begin());
        vocabulary.recognition.order = DateOrder::DayMonthYear;
        vocabulary.recognition.year_suffixes = {"года", "год", "г"};
        vocabulary.recognition.year_separators = {DateYearSeparator::Whitespace, DateYearSeparator::Comma};
        vocabulary.recognition.months = {{"янв.", 1}, {"февр.", 2}, {"мар.", 3}, {"апр.", 4},
            {"июн.", 6}, {"июл.", 7}, {"авг.", 8}, {"сент.", 9}, {"окт.", 10}, {"нояб.", 11}, {"дек.", 12}};
        vocabulary.day = vocabulary.year = NumberReading::Ordinal;
        vocabulary.day_inflection = vocabulary.year_inflection = {GrammaticalCase::Genitive, GrammaticalGender::Masculine};
        vocabulary.patterns = {{{{"year", "0"}}, "{day_words} {month_name}"},
            {{}, "{day_words} {month_name} {year_words} года"}};
        return vocabulary;
    }
    std::map<std::string, CurrencyVocabulary> currencies() const override {
        struct Currency { const char * code; CountedNoun major; CountedNoun minor; std::vector<std::string> aliases; };
        static const Currency currencies[] = {
            {"RUB", {{"рубль", "рубля", "рублей"}, GrammaticalGender::Masculine},
                {{"копейка", "копейки", "копеек"}, GrammaticalGender::Feminine}, {"руб", "₽", "RUB"}},
            {"USD", {{"доллар", "доллара", "долларов"}, GrammaticalGender::Masculine},
                {{"цент", "цента", "центов"}, GrammaticalGender::Masculine}, {"$", "US$", "USD"}},
            {"EUR", {{"евро", "евро", "евро"}, GrammaticalGender::Masculine},
                {{"цент", "цента", "центов"}, GrammaticalGender::Masculine}, {"€", "EUR"}}
        };
        std::map<std::string, CurrencyVocabulary> vocabulary;
        for (const auto & currency : currencies) {
            CurrencyVocabulary entry;
            entry.aliases = currency.aliases;
            entry.patterns = {{{{"amount_format", "decimal"}}, "{amount_words}"},
                {{{"precision", "0"}}, "{major_words}"}, {{}, "{major_words}, {minor_words}"}};
            entry.read = [currency, defaults = options_.inflection](const Number & value, CurrencyPart part, const NumberWords & words) {
                return quantity(value, part == CurrencyPart::Minor ? currency.minor : currency.major,
                    words, part == CurrencyPart::Minor ? Inflection{} : defaults);
            };
            vocabulary.emplace(currency.code, std::move(entry));
        }
        return vocabulary;
    }
    void add_rules(std::vector<Rule> & rules) const override {
        // The number is parsed by the shared grammar, so grouping and digit
        // scripts match every other class.
        rules.push_back({"ordinal.written_ending", 65, [syntax = numeric_syntax()](const Context & context) {
            return recognize_written_ending(context, syntax);
        }});
        rules.push_back({"ratio", 85, [syntax = numeric_syntax()](const Context & context) {
            return recognize_ratio(context, syntax);
        }});
        rules.push_back({"date.year_label", 65, [syntax = numeric_syntax()](const Context & context) {
            return recognize_year_label(context, syntax);
        }});
    }
    std::string read_number(const Number & value, const Context & context) const override {
        if (has_requested_case(value)) return read_scalar(value);
        auto number = value;
        const auto count = parse_integer_digits(value.integer);
        if (count && value.fraction.empty() && !value.negative) {
            auto form = year_inflection(*count, context);
            if (!form) form = day_inflection(*count, context);
            if (form) {
                number.reading = NumberReading::Ordinal;
                number.inflection = *form;
                return read_scalar(number);
            }
        }
        if (const auto form = governed_inflection(count.value_or(0), context)) {
            number.inflection.grammatical_case = form->grammatical_case;
            if (!number.inflection.gender && value.fraction.empty()) number.inflection.gender = form->gender;
        } else if (count && value.fraction.empty() && !number.inflection.gender && !options_.inflection.gender) {
            if (const auto agreed = noun_agreement(*count, context)) number.inflection = *agreed;
        }
        return read_scalar(number);
    }
    // A preposition can govern a named or numeric date: к пятому мая, по пятое мая.
    std::string read_date(const Date & value, const Context & context) const override {
        auto out = LanguagePack::read_date(value, context);
        const auto form = date_case(date_governor(context.text, context.offset));
        if (form) {
            const auto day = static_cast<uint64_t>(value.day);
            const auto written = ordinal(day, {GrammaticalCase::Genitive, GrammaticalGender::Neuter});
            out.replace(0, written.size(), ordinal(day, {*form, GrammaticalGender::Neuter}));
        }
        return out;
    }
    std::string read_time(const Time & value, const Context & context) const override {
        const auto hour = static_cast<uint64_t>(value.meridiem.empty() ? value.hour
            : value.hour % 12 + ((value.meridiem.front() | 0x20) == 'p' ? 12 : 0));
        const auto minute = static_cast<uint64_t>(value.minute);
        const auto governed = governed_inflection(hour, context, "");
        const Inflection form{governed ? governed->grammatical_case : options_.inflection.grammatical_case, std::nullopt};
        if (value.second || value.notation == TimeNotation::HourOnly) {
            const auto part = [&](uint64_t count, const char * unit) {
                return quantity({std::to_string(count), "", false, NumberReading::Cardinal, form}, unit_noun(unit), numbers(), {});
            };
            auto out = part(hour, "ч");
            if (value.second) out += " " + part(minute, "мин") + " " + part(static_cast<uint64_t>(*value.second), "сек");
            return out;
        }
        // 9:05 is девять ноль пять and 9:00 is девять ноль ноль.
        auto out = cardinal(hour, form);
        if (minute < 10) out += " ноль";
        return out + " " + (minute == 0 ? std::string("ноль") : cardinal(minute, form));
    }
    std::string read_money(const Money & value, const Context & context) const override {
        auto money = value;
        if (value.scale.empty()) govern(money.amount, context, "");
        if (!money.amount.inflection.grammatical_case) money.amount.inflection.grammatical_case = options_.inflection.grammatical_case;
        return LanguagePack::read_money(money, context);
    }
    std::string read_measurement(const Measurement & value, const Context & context) const override {
        for (const auto & unit : units_) if (value.unit == unit.symbol) {
            auto amount = value.amount;
            // Extra units whose declension is unknown keep the nominative reading.
            if (declines(unit.noun)) govern(amount, context, unit.symbol);
            return quantity(amount, unit.noun, numbers(), options_.inflection);
        }
        throw std::invalid_argument("Russian measurement grammar does not define " + value.unit);
    }
    std::string read_duration(const Duration & value, const Context & context) const override {
        std::string out;
        for (const auto & component : value.components) {
            if (!out.empty()) out += ' ';
            out += read_measurement(component, context);
        }
        return out;
    }

private:

    using Forms = std::array<const char *, 6>;
    inline static constexpr Forms zero = {"ноль", "нуля", "нулю", "ноль", "нулём", "нуле"};
    inline static constexpr std::array<Forms, 3> one = {{{"один", "одного", "одному", "один", "одним", "одном"},
        {"одна", "одной", "одной", "одну", "одной", "одной"}, {"одно", "одного", "одному", "одно", "одним", "одном"}}};
    inline static constexpr Forms feminine_two = {"две", "двух", "двум", "две", "двумя", "двух"};
    inline static constexpr std::array<Forms, 20> units = {{{}, {},
        {"два", "двух", "двум", "два", "двумя", "двух"},
        {"три", "трёх", "трём", "три", "тремя", "трёх"},
        {"четыре", "четырёх", "четырём", "четыре", "четырьмя", "четырёх"},
        {"пять", "пяти", "пяти", "пять", "пятью", "пяти"},
        {"шесть", "шести", "шести", "шесть", "шестью", "шести"},
        {"семь", "семи", "семи", "семь", "семью", "семи"},
        {"восемь", "восьми", "восьми", "восемь", "восемью", "восьми"},
        {"девять", "девяти", "девяти", "девять", "девятью", "девяти"},
        {"десять", "десяти", "десяти", "десять", "десятью", "десяти"},
        {"одиннадцать", "одиннадцати", "одиннадцати", "одиннадцать", "одиннадцатью", "одиннадцати"},
        {"двенадцать", "двенадцати", "двенадцати", "двенадцать", "двенадцатью", "двенадцати"},
        {"тринадцать", "тринадцати", "тринадцати", "тринадцать", "тринадцатью", "тринадцати"},
        {"четырнадцать", "четырнадцати", "четырнадцати", "четырнадцать", "четырнадцатью", "четырнадцати"},
        {"пятнадцать", "пятнадцати", "пятнадцати", "пятнадцать", "пятнадцатью", "пятнадцати"},
        {"шестнадцать", "шестнадцати", "шестнадцати", "шестнадцать", "шестнадцатью", "шестнадцати"},
        {"семнадцать", "семнадцати", "семнадцати", "семнадцать", "семнадцатью", "семнадцати"},
        {"восемнадцать", "восемнадцати", "восемнадцати", "восемнадцать", "восемнадцатью", "восемнадцати"},
        {"девятнадцать", "девятнадцати", "девятнадцати", "девятнадцать", "девятнадцатью", "девятнадцати"}}};
    inline static constexpr std::array<Forms, 10> tens = {{{}, {},
        {"двадцать", "двадцати", "двадцати", "двадцать", "двадцатью", "двадцати"},
        {"тридцать", "тридцати", "тридцати", "тридцать", "тридцатью", "тридцати"},
        {"сорок", "сорока", "сорока", "сорок", "сорока", "сорока"},
        {"пятьдесят", "пятидесяти", "пятидесяти", "пятьдесят", "пятьюдесятью", "пятидесяти"},
        {"шестьдесят", "шестидесяти", "шестидесяти", "шестьдесят", "шестьюдесятью", "шестидесяти"},
        {"семьдесят", "семидесяти", "семидесяти", "семьдесят", "семьюдесятью", "семидесяти"},
        {"восемьдесят", "восьмидесяти", "восьмидесяти", "восемьдесят", "восемьюдесятью", "восьмидесяти"},
        {"девяносто", "девяноста", "девяноста", "девяносто", "девяноста", "девяноста"}}};
    inline static constexpr std::array<Forms, 10> hundreds = {{{},
        {"сто", "ста", "ста", "сто", "ста", "ста"},
        {"двести", "двухсот", "двумстам", "двести", "двумястами", "двухстах"},
        {"триста", "трёхсот", "трёмстам", "триста", "тремястами", "трёхстах"},
        {"четыреста", "четырёхсот", "четырёмстам", "четыреста", "четырьмястами", "четырёхстах"},
        {"пятьсот", "пятисот", "пятистам", "пятьсот", "пятьюстами", "пятистах"},
        {"шестьсот", "шестисот", "шестистам", "шестьсот", "шестьюстами", "шестистах"},
        {"семьсот", "семисот", "семистам", "семьсот", "семьюстами", "семистах"},
        {"восемьсот", "восьмисот", "восьмистам", "восемьсот", "восемьюстами", "восьмистах"},
        {"девятьсот", "девятисот", "девятистам", "девятьсот", "девятьюстами", "девятистах"}}};
    inline static constexpr Forms thousand_singular = {"тысяча", "тысячи", "тысяче", "тысячу", "тысячей", "тысяче"};
    inline static constexpr Forms thousand_plural = {"тысячи", "тысяч", "тысячам", "тысячи", "тысячами", "тысячах"};
    inline static constexpr Forms scale_singular = {"", "а", "у", "", "ом", "е"};
    inline static constexpr Forms scale_plural = {"ы", "ов", "ам", "ы", "ами", "ах"};

    enum class CardinalRole { Counting, OrdinalPrefix };

    static std::string cardinal(uint64_t value, const Inflection & form, CardinalRole role = CardinalRole::Counting) {
        const auto grammatical_case = form.grammatical_case.value_or(GrammaticalCase::Nominative);
        const auto grammatical_gender = form.gender.value_or(GrammaticalGender::Masculine);
        const auto c = static_cast<size_t>(grammatical_case);
        const auto gender = static_cast<size_t>(grammatical_gender);
        if (c >= zero.size() || gender >= one.size()) throw std::invalid_argument("unsupported Russian inflection");
        if (value == 0) return zero[c];
        if (value == 1) return one[gender][c];
        if (value == 2 && grammatical_gender == GrammaticalGender::Feminine) return feminine_two[c];
        if (value < 20) return units[value][c];
        if (value < 100) return std::string(tens[value / 10][c]) + (value % 10 ? " " + cardinal(value % 10, form) : "");
        if (value < 1000) return std::string(hundreds[value / 100][c]) + (value % 100 ? " " + cardinal(value % 100, form) : "");
        constexpr std::array<std::pair<uint64_t, const char *>, 6> scales = {{{1000000000000000000ULL, "квинтиллион"},
            {1000000000000000ULL, "квадриллион"}, {1000000000000ULL, "триллион"}, {1000000000ULL, "миллиард"},
            {1000000ULL, "миллион"}, {1000ULL, ""}}};
        for (const auto & scale : scales) if (value >= scale.first) {
            const auto count = value / scale.first;
            const bool singular = count % 10 == 1 && count % 100 != 11;
            const bool few = count % 10 >= 2 && count % 10 <= 4 && !(count % 100 >= 12 && count % 100 <= 14);
            const bool direct = grammatical_case == GrammaticalCase::Nominative || grammatical_case == GrammaticalCase::Accusative;
            const auto head = role == CardinalRole::OrdinalPrefix && count == 1 ? std::string() :
                cardinal(count, {grammatical_case, scale.first == 1000 ? GrammaticalGender::Feminine : GrammaticalGender::Masculine});
            std::string noun;
            if (scale.first == 1000) noun = singular ? thousand_singular[c] : direct ? (few ? thousand_singular[1] : thousand_plural[1]) : thousand_plural[c];
            else noun = std::string(scale.second) + (singular ? scale_singular[c] : direct ? (few ? scale_singular[1] : scale_plural[1]) : scale_plural[c]);
            return (head.empty() ? noun : head + " " + noun) +
                (value % scale.first ? " " + cardinal(value % scale.first, form, role) : "");
        }
        throw std::logic_error("Russian numeral scale table is incomplete");
    }

    enum class OrdinalEnding { Hard, Stressed, Third };

    // Column of an adjective table: the three genders, then the plural.
    static constexpr size_t plural_column = 3;
    struct AdjectiveForm { size_t grammatical_case; size_t column; };

    static std::string ordinal_adjective(std::string stem, OrdinalEnding kind, AdjectiveForm form) {
        static constexpr std::array<Forms, 4> hard = {{{"ый", "ого", "ому", "ый", "ым", "ом"},
            {"ая", "ой", "ой", "ую", "ой", "ой"}, {"ое", "ого", "ому", "ое", "ым", "ом"},
            {"ые", "ых", "ым", "ые", "ыми", "ых"}}};
        static constexpr std::array<Forms, 4> third = {{{"ий", "ьего", "ьему", "ий", "ьим", "ьем"},
            {"ья", "ьей", "ьей", "ью", "ьей", "ьей"}, {"ье", "ьего", "ьему", "ье", "ьим", "ьем"},
            {"ьи", "ьих", "ьим", "ьи", "ьими", "ьих"}}};
        const auto c = form.grammatical_case;
        const auto g = form.column;
        if (c >= hard[0].size() || g >= hard.size()) throw std::invalid_argument("unsupported Russian ordinal inflection");
        const char * ending = kind == OrdinalEnding::Third ? third[g][c] : hard[g][c];
        if (kind == OrdinalEnding::Stressed && g == 0 && (c == 0 || c == 3)) ending = "ой";
        return stem + ending;
    }

    // The coefficient of a compound scale adjective has lexical combining forms:
    // одно-, двух-, сто-, etc. It is not a cardinal string with spaces removed.
    static std::string ordinal_coefficient(unsigned value) {
        static constexpr const char * small[] = {"", "одно", "двух", "трёх", "четырёх", "пяти", "шести", "семи", "восьми", "девяти",
            "десяти", "одиннадцати", "двенадцати", "тринадцати", "четырнадцати", "пятнадцати", "шестнадцати", "семнадцати", "восемнадцати", "девятнадцати"};
        static constexpr const char * tens_prefix[] = {"", "", "двадцати", "тридцати", "сорока", "пятидесяти", "шестидесяти", "семидесяти", "восьмидесяти", "девяносто"};
        static constexpr const char * hundreds_prefix[] = {"", "сто", "двухсот", "трёхсот", "четырёхсот", "пятисот", "шестисот", "семисот", "восьмисот", "девятисот"};
        if (value < 20) return small[value];
        if (value < 100) return std::string(tens_prefix[value / 10]) + small[value % 10];
        return std::string(hundreds_prefix[value / 100]) + ordinal_coefficient(value % 100);
    }

    static std::string ordinal(uint64_t value, const Inflection & form) {
        return ordinal_form(value, AdjectiveForm{static_cast<size_t>(form.grammatical_case.value_or(GrammaticalCase::Nominative)),
            static_cast<size_t>(form.gender.value_or(GrammaticalGender::Masculine))});
    }

    static std::string ordinal_form(uint64_t value, AdjectiveForm form) {
        struct Stem { const char * text; OrdinalEnding kind = OrdinalEnding::Hard; };
        static constexpr Stem small[] = {{"нулев", OrdinalEnding::Stressed}, {"перв"}, {"втор", OrdinalEnding::Stressed},
            {"трет", OrdinalEnding::Third}, {"четвёрт"}, {"пят"}, {"шест", OrdinalEnding::Stressed},
            {"седьм", OrdinalEnding::Stressed}, {"восьм", OrdinalEnding::Stressed}, {"девят"}, {"десят"},
            {"одиннадцат"}, {"двенадцат"}, {"тринадцат"}, {"четырнадцат"}, {"пятнадцат"}, {"шестнадцат"},
            {"семнадцат"}, {"восемнадцат"}, {"девятнадцат"}};
        static constexpr const char * tens_stems[] = {"", "", "двадцат", "тридцат", "сороков", "пятидесят", "шестидесят", "семидесят", "восьмидесят", "девяност"};
        static constexpr const char * hundred_stems[] = {"", "сот", "двухсот", "трёхсот", "четырёхсот", "пятисот", "шестисот", "семисот", "восьмисот", "девятисот"};
        if (value < 20) return ordinal_adjective(small[value].text, small[value].kind, form);
        if (value < 100 && value % 10 == 0)
            return ordinal_adjective(tens_stems[value / 10], value == 40 ? OrdinalEnding::Stressed : OrdinalEnding::Hard, form);
        if (value < 1000 && value % 100 == 0) return ordinal_adjective(hundred_stems[value / 100], OrdinalEnding::Hard, form);
        if (value < 1000) {
            const auto tail = value % (value < 100 ? 10 : 100);
            return cardinal(value - tail, {}) + " " + ordinal_form(tail, form);
        }
        static constexpr std::array<std::pair<uint64_t, const char *>, 6> scales = {{{1000000000000000000ULL, "квинтиллионн"},
            {1000000000000000ULL, "квадриллионн"}, {1000000000000ULL, "триллионн"}, {1000000000ULL, "миллиардн"},
            {1000000ULL, "миллионн"}, {1000ULL, "тысячн"}}};
        for (const auto & scale : scales) if (value >= scale.first) {
            const auto tail = value % scale.first;
            if (tail) return cardinal(value - tail, {}, CardinalRole::OrdinalPrefix) + " " + ordinal_form(tail, form);
            const auto count = static_cast<unsigned>(value / scale.first);
            const auto coefficient = count == 1 ? std::string() : ordinal_coefficient(count);
            return ordinal_adjective(coefficient + scale.second, OrdinalEnding::Hard, form);
        }
        throw std::logic_error("Russian ordinal scale table is incomplete");
    }

    static std::string decimal_cardinal(uint64_t whole, std::string_view fraction, const Inflection & form) {
        const auto grammatical_case = form.grammatical_case.value_or(GrammaticalCase::Nominative);
        const auto c = static_cast<size_t>(grammatical_case);
        if (c >= zero.size()) throw std::invalid_argument("unsupported Russian inflection");
        if (form.gender && form.gender != GrammaticalGender::Feminine)
            throw std::invalid_argument("Russian decimal cardinal agreement requires feminine forms");
        // Written precision chooses the denominator: .1 and .10 have the same
        // magnitude but are respectively tenths and hundredths.
        static constexpr const char * stems[] = {"", "десят", "сот", "тысячн", "десятитысячн", "стотысячн",
            "миллионн", "десятимиллионн", "стомиллионн", "миллиардн", "десятимиллиардн", "стомиллиардн",
            "триллионн", "десятитриллионн", "стотриллионн", "квадриллионн", "десятиквадриллионн",
            "стоквадриллионн", "квинтиллионн"};
        if (fraction.size() >= std::size(stems))
            throw std::out_of_range("Russian fractional cardinal grammar supports at most 18 decimal places; use an explicit digit reading for greater precision");
        const auto numerator = parse_integer_digits(fraction);
        if (!numerator) throw std::out_of_range("Russian fractional numerator exceeds uint64");
        // целая/целых and десятая/десятых: one agrees as an adjective, other
        // counts take the genitive plural in the direct cases.
        static constexpr Forms one_part = {"ая", "ой", "ой", "ую", "ой", "ой"};
        static constexpr Forms parts = {"ых", "ых", "ым", "ых", "ыми", "ых"};
        const auto ending = [&](uint64_t value) { return (ends_with_one(value) ? one_part : parts)[c]; };
        const Inflection feminine{grammatical_case, GrammaticalGender::Feminine};
        return cardinal(whole, feminine) + " цел" + ending(whole) + " " +
            cardinal(*numerator, feminine) + " " + stems[fraction.size()] + ending(*numerator);
    }

    static bool ends_with_one(uint64_t value) { return value % 10 == 1 && value % 100 != 11; }

    struct CountedNoun {
        std::array<std::string, 3> forms; // singular, genitive singular, genitive plural
        GrammaticalGender gender;
    };

    static std::string quantity(const Number & value, const CountedNoun & noun,
        const NumberWords & numbers, const Inflection & defaults) {
        const auto grammatical_case = value.inflection.grammatical_case.value_or(
            defaults.grammatical_case.value_or(GrammaticalCase::Nominative));
        if (value.inflection.gender && value.inflection.gender != noun.gender)
            throw std::invalid_argument("Russian counted-quantity coefficient gender disagrees with its unit noun");
        if (value.reading != NumberReading::Cardinal)
            throw std::invalid_argument("Russian counted-quantity grammar requires a cardinal amount");
        const auto count = parse_integer_digits(value.integer);
        if (!count) throw std::out_of_range("Russian counted-quantity magnitude exceeds uint64");
        Number amount = value;
        // Fractions agree with целая; an integral coefficient agrees with the unit.
        amount.inflection = {grammatical_case,
            amount.fraction.empty() ? noun.gender : GrammaticalGender::Feminine};
        // A fraction governs the genitive singular in every case.
        return numbers.number(amount) + " " + (amount.fraction.empty() ? counted_noun(noun, *count, grammatical_case) : noun.forms[1]);
    }

    static bool ends_with(std::string_view text, std::string_view ending) {
        return text.size() >= ending.size() && text.substr(text.size() - ending.size()) == ending;
    }

    // Case endings of a noun whose three supplied forms follow a regular
    // declension: километр, рубль, минута. Words after the noun do not change.
    struct Declension { std::string stem; Forms singular; Forms plural; std::string tail; };
    static std::optional<Declension> declension(const CountedNoun & noun) {
        const auto space = noun.forms[0].find(' ');
        const auto tail = space == std::string::npos ? std::string() : noun.forms[0].substr(space);
        const auto word = noun.forms[0].substr(0, space);
        if (noun.forms[0] == noun.forms[1] && noun.forms[1] == noun.forms[2])
            return Declension{word, {"", "", "", "", "", ""}, {"", "", "", "", "", ""}, tail};
        Declension out{word, {"", "а", "у", "", "ом", "е"}, {"ы", nullptr, "ам", "ы", "ами", "ах"}, tail};
        if (noun.gender == GrammaticalGender::Feminine) {
            if (!ends_with(word, "а")) return std::nullopt;
            out.stem = word.substr(0, word.size() - std::string_view("а").size());
            const bool velar = ends_with(out.stem, "к") || ends_with(out.stem, "г") || ends_with(out.stem, "х");
            out.singular = {"а", velar ? "и" : "ы", "е", "у", "ой", "е"};
            out.plural[0] = out.plural[3] = velar ? "и" : "ы";
        } else if (noun.gender != GrammaticalGender::Masculine) {
            return std::nullopt;
        } else if (ends_with(word, "ь")) {
            out.stem = word.substr(0, word.size() - std::string_view("ь").size());
            out.singular = {"ь", "я", "ю", "ь", "ём", "е"};
            out.plural = {"и", nullptr, "ям", "и", "ями", "ях"};
        }
        // An irregular stem (день, дня) is not guessed.
        if (out.stem + out.singular[1] + tail != noun.forms[1]) return std::nullopt;
        return out;
    }
    static bool declines(const CountedNoun & noun) { return declension(noun).has_value(); }

    static std::string counted_noun(const CountedNoun & noun, uint64_t count, GrammaticalCase grammatical_case) {
        const bool direct = grammatical_case == GrammaticalCase::Nominative || grammatical_case == GrammaticalCase::Accusative;
        const auto last = count % 10;
        const bool teen = count % 100 >= 11 && count % 100 <= 14;
        const bool one = last == 1 && !teen;
        // тысяча, миллион and larger scales are nouns: к тысяче километров.
        if (count % 1000 == 0) return noun.forms[2];
        if (grammatical_case == GrammaticalCase::Nominative && one) return noun.forms[0];
        if (grammatical_case == GrammaticalCase::Genitive) return noun.forms[one ? 1 : 2];
        if (direct && !one) return noun.forms[last >= 2 && last <= 4 && !teen ? 1 : 2];
        const auto forms = declension(noun);
        if (!forms) throw std::invalid_argument("Russian counted-quantity grammar cannot decline " + noun.forms[0]);
        return forms->stem + (one ? forms->singular : forms->plural)[static_cast<size_t>(grammatical_case)] + forms->tail;
    }

    // Neighbouring words. A numeral takes its case from the preposition before
    // it, and that preposition is part of the written text, not a guess about it.
    struct Word { std::string text; size_t begin; size_t end; };

    static bool one_of(std::string_view word, std::initializer_list<std::string_view> words) {
        return std::find(words.begin(), words.end(), word) != words.end();
    }
    static std::string lowercase(std::string_view text) {
        std::string out;
        for (const auto cp : decode_codepoints(normalize_unicode(text, UnicodeForm::NFC))) {
            utf8proc_uint8_t bytes[4];
            const auto width = utf8proc_encode_char(utf8proc_tolower(static_cast<utf8proc_int32_t>(cp)), bytes);
            out.append(reinterpret_cast<const char *>(bytes), static_cast<size_t>(width));
        }
        return out;
    }
    static std::optional<std::pair<utf8proc_int32_t, size_t>> codepoint_at(std::string_view text, size_t pos) {
        if (pos >= text.size()) return std::nullopt;
        utf8proc_int32_t cp = 0;
        const auto width = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t *>(text.data() + pos),
            static_cast<utf8proc_ssize_t>(text.size() - pos), &cp);
        if (width <= 0) return std::nullopt;
        return std::pair{cp, static_cast<size_t>(width)};
    }
    static size_t previous_codepoint(std::string_view text, size_t pos) {
        --pos;
        while (pos > 0 && (static_cast<unsigned char>(text[pos]) & 0xc0U) == 0x80U) --pos;
        return pos;
    }
    static bool horizontal_space(utf8proc_int32_t cp) { return cp == ' ' || cp == '\t' || cp == 0xa0 || cp == 0x202f; }
    static bool word_part(utf8proc_int32_t cp) {
        const auto category = utf8proc_category(cp);
        return cp == '-' || (category >= UTF8PROC_CATEGORY_LU && category <= UTF8PROC_CATEGORY_MN);
    }
    static size_t skip_spaces(std::string_view text, size_t pos) {
        for (auto next = codepoint_at(text, pos); next && horizontal_space(next->first); next = codepoint_at(text, pos)) pos += next->second;
        return pos;
    }
    // The word separated from pos by horizontal space only; empty otherwise.
    static Word word_before(std::string_view text, size_t pos) {
        size_t end = pos;
        while (end > 0) {
            const auto previous = previous_codepoint(text, end);
            const auto cp = codepoint_at(text, previous);
            if (!cp || !horizontal_space(cp->first)) break;
            end = previous;
        }
        size_t begin = end;
        while (end != pos && begin > 0) {
            const auto previous = previous_codepoint(text, begin);
            const auto cp = codepoint_at(text, previous);
            if (!cp || !word_part(cp->first)) break;
            begin = previous;
        }
        if (begin > 0 && begin != end && !word_boundary_before(text, begin)) begin = end;
        return {lowercase(text.substr(begin, end - begin)), begin, end};
    }
    static Word word_after(std::string_view text, size_t pos) {
        const auto begin = skip_spaces(text, pos);
        size_t end = begin;
        for (auto next = codepoint_at(text, end); begin != pos && next && word_part(next->first); next = codepoint_at(text, end)) end += next->second;
        return {lowercase(text.substr(begin, end - begin)), begin, end};
    }
    // Plain digits, optionally with a written ending: 5, 2026, 5-й.
    static std::optional<Word> number_after(std::string_view text, size_t pos) {
        const auto begin = skip_spaces(text, pos);
        size_t end = begin;
        while (end < text.size() && text[end] >= '0' && text[end] <= '9') ++end;
        if (end == begin) return std::nullopt;
        const size_t digits = end;
        for (auto next = codepoint_at(text, end); next && word_part(next->first); next = codepoint_at(text, end)) end += next->second;
        return Word{std::string(text.substr(begin, digits - begin)), begin, end};
    }
    static std::optional<size_t> number_before(std::string_view text, size_t pos) {
        size_t begin = pos;
        while (begin > 0) {
            const auto previous = previous_codepoint(text, begin);
            const auto cp = codepoint_at(text, previous);
            if (!cp || !horizontal_space(cp->first)) break;
            begin = previous;
        }
        if (begin > 0 && text[begin - 1] == '%') --begin;
        while (begin > 0) {
            const auto previous = previous_codepoint(text, begin);
            const auto cp = codepoint_at(text, previous);
            if (!cp || !(word_part(cp->first) || (cp->first >= '0' && cp->first <= '9'))) break;
            begin = previous;
        }
        if (begin == pos || text[begin] < '0' || text[begin] > '9') return std::nullopt;
        return begin;
    }
    // Coordinated numerals looked through at most: a list, not a table of numbers.
    static constexpr int max_coordinated = 8;
    // The start of the numeral joined to pos by an attached dash: 5–10.
    static std::optional<size_t> range_start(std::string_view text, size_t pos) {
        if (pos == 0) return std::nullopt;
        const auto dash = previous_codepoint(text, pos);
        const auto cp = codepoint_at(text, dash);
        if (!cp || (cp->first != 0x2013 && cp->first != 0x2014) || dash == 0 || text[dash - 1] < '0' || text[dash - 1] > '9')
            return std::nullopt;
        return number_before(text, dash);
    }
    // между 2 и 3, в 5-м или 6-м, от 5–10: these numerals share the preposition.
    static std::string governor(std::string_view text, size_t pos) {
        if (const auto first = range_start(text, pos)) pos = *first;
        auto word = word_before(text, pos);
        for (int count = 0; count < max_coordinated && one_of(word.text, {"и", "или"}); ++count) {
            const auto number = number_before(text, word.begin);
            if (!number) break;
            word = word_before(text, *number);
        }
        const bool capital = word.text != normalize_unicode(text.substr(word.begin, word.end - word.begin), UnicodeForm::NFC);
        // витамин С, пункт К: a capital letter after a lower-case word is a label.
        if (capital && word.text.size() == std::string_view("с").size()) {
            const auto previous = word_before(text, word.begin);
            if (!previous.text.empty() && utf8proc_category(codepoint_at(text, previous_codepoint(text, previous.end))->first) ==
                    UTF8PROC_CATEGORY_LL) return {};
        }
        // Ниже 5 советов: an adverb that opens the sentence.
        if (capital && one_of(word.text, {"ниже", "выше"})) return {};
        return word.text;
    }
    // The word after a numeral and after the numerals coordinated with it.
    static Word following(std::string_view text, size_t pos) {
        if (const auto dash = codepoint_at(text, pos); dash && (dash->first == 0x2013 || dash->first == 0x2014)) {
            const auto last = number_after(text, pos + dash->second);
            if (last && last->begin == pos + dash->second) pos = last->end;
        }
        auto word = word_after(text, pos);
        for (int count = 0; count < max_coordinated && one_of(word.text, {"и", "или"}); ++count) {
            const auto number = number_after(text, word.end);
            if (!number) break;
            word = word_after(text, number->end);
        }
        return word;
    }
    static size_t month_index(std::string_view word) {
        return static_cast<size_t>(std::find(month_names.begin(), month_names.end(), word) - month_names.begin());
    }
    static bool is_month(std::string_view word) { return month_index(word) < month_names.size(); }

    bool has_requested_case(const Number & value) const {
        return value.reading != NumberReading::Cardinal || value.inflection.grammatical_case || options_.inflection.grammatical_case;
    }
    void govern(Number & amount, const Context & context, std::string_view unit) const {
        if (has_requested_case(amount)) return;
        if (const auto form = governed_inflection(parse_integer_digits(amount.integer).value_or(0), context, unit))
            amount.inflection.grammatical_case = form->grammatical_case;
    }

    // с 5 до 10, со 100 рублей по 200: the closing bound of the same clause.
    static bool has_closing_bound(std::string_view text, size_t pos) {
        for (int words = 0; words < 4; ++words) {
            const auto word = word_after(text, pos);
            if (word.text.empty()) return false;
            if (one_of(word.text, {"до", "по"})) return number_after(text, word.end).has_value();
            pos = word.end;
        }
        return false;
    }

    // Case required by the written preposition, with the gender of a following
    // singular noun when its ending shows it. Prepositions with several
    // readings are resolved only by the written ending of the noun.
    // A quantity passes its unit, or an empty one, since its noun is not written.
    static std::optional<Inflection> governed_inflection(uint64_t count, const Context & context,
        std::optional<std::string_view> unit = std::nullopt) {
        const auto text = context.text;
        const auto end = std::min(text.size(), context.offset + context.length);
        const auto before = governor(text, context.offset);
        if (before.empty()) return std::nullopt;
        auto noun = unit ? Word{"", end, end} : following(text, end);
        for (int adjectives = 0; adjectives < 2; ++adjectives) {
            const auto & word = noun.text;
            if (!ends_with(word, "ых") && !ends_with(word, "их") && !ends_with(word, "ыми") && !ends_with(word, "ими") &&
                !one_of(word, {"его", "её", "ее"})) break;
            auto next = word_after(text, noun.end);
            if (next.text.empty()) break;
            noun = std::move(next);
        }
        const bool instrumental_noun = ends_with(noun.text, "ми");
        const bool one = ends_with_one(count);
        const auto form = [&](GrammaticalCase grammatical_case) {
            Inflection out{grammatical_case, std::nullopt};
            const auto ends = [&](std::initializer_list<std::string_view> endings) {
                return std::any_of(endings.begin(), endings.end(), [&](std::string_view ending) { return ends_with(noun.text, ending); });
            };
            // Conjunctions are shorter than any noun checked here, and a few
            // masculine nouns have the same endings.
            const bool shown = noun.text.size() >= std::string_view("зоны").size() &&
                !one_of(noun.text, {"такси", "более", "мужчины", "мужчине", "юноши", "юноше", "судьи", "судье"});
            bool feminine = false;
            if (!shown) return out;
            if (grammatical_case == GrammaticalCase::Genitive) feminine = one && ends({"ы", "и"}) && !ends({"мени", "пути"});
            else if (grammatical_case == GrammaticalCase::Dative) feminine = one && ends({"е", "и"});
            else if (grammatical_case == GrammaticalCase::Instrumental) feminine = one && ends({"ой", "ей", "ью"});
            else if (grammatical_case == GrammaticalCase::Accusative)
                feminine = (one && ends({"у", "ю"})) || (count % 10 == 2 && count % 100 != 12 && ends({"ы", "и"}));
            if (feminine) out.gender = GrammaticalGender::Feminine;
            return out;
        };
        if (one_of(before, {"без", "для", "до", "из", "из-за", "из-под", "около", "от", "после", "кроме", "вместо", "против",
                "среди", "у", "более", "менее", "больше", "меньше", "свыше", "выше", "ниже", "старше", "младше", "порядка",
                "течение", "продолжение", "протяжении", "размере", "возрасте"})) return form(GrammaticalCase::Genitive);
        if (one_of(before, {"к", "ко", "благодаря", "вопреки"})) return form(GrammaticalCase::Dative);
        if (one_of(before, {"над", "между", "перед"})) return form(GrammaticalCase::Instrumental);
        if (one_of(before, {"при", "о", "об"})) return form(GrammaticalCase::Prepositional);
        if (one_of(before, {"через", "спустя"})) return form(GrammaticalCase::Accusative);
        if (before == "за") return form(instrumental_noun ? GrammaticalCase::Instrumental : GrammaticalCase::Accusative);
        if (before == "под" && instrumental_noun) return form(GrammaticalCase::Instrumental);
        if (one_of(before, {"в", "во", "на"})) {
            if (ends_with(noun.text, "ах") || ends_with(noun.text, "ях")) return form(GrammaticalCase::Prepositional);
            // в 5 км от города, but в 5% от суммы and в 10:30 от вокзала have no fixed case.
            if (unit && before != "на" && one_of(*unit, {"км", "м", "см", "мм"}) && word_after(text, end).text == "от") return form(GrammaticalCase::Prepositional);
        }
        if (one_of(before, {"с", "со"})) {
            if (instrumental_noun) return form(GrammaticalCase::Instrumental);
            if (one && (ends_with(noun.text, "ом") || ends_with(noun.text, "ем") || ends_with(noun.text, "ём") ||
                    ends_with(noun.text, "ой") || ends_with(noun.text, "ей") || ends_with(noun.text, "ью")))
                return form(GrammaticalCase::Instrumental);
            if (has_closing_bound(text, end)) return form(GrammaticalCase::Genitive);
            // с 8 утра, с 2 сторон: any other noun form follows only the genitive.
            // After a whole thousand the noun is genitive in every case.
            const bool verb = ends_with(noun.text, "ил") || ends_with(noun.text, "ал") || ends_with(noun.text, "ла") ||
                ends_with(noun.text, "ли") || ends_with(noun.text, "ло") || ends_with(noun.text, "ть") || ends_with(noun.text, "ся");
            if (!unit && count % 1000 != 0 && !verb && noun.text.size() >= std::string_view("лет").size() &&
                    !one_of(noun.text, {"или", "без", "для", "при", "под", "над"}))
                return form(GrammaticalCase::Genitive);
        }
        return std::nullopt;
    }

    // пункт 2 статьи, ч. 2 статьи, пункты 1 и 2 статьи, № 2, DirectX 2: such a
    // number names something and does not count the noun after it.
    static bool names_something(std::string_view text, size_t pos) {
        for (int count = 0; count < max_coordinated; ++count) {
            const auto conjunction = word_before(text, pos);
            const auto previous = one_of(conjunction.text, {"и", "или"}) ? number_before(text, conjunction.begin) : std::nullopt;
            if (!previous) break;
            pos = *previous;
        }
        const auto word = word_before(text, pos).text;
        while (pos > 0) {
            const auto previous = previous_codepoint(text, pos);
            const auto cp = codepoint_at(text, previous);
            if (!cp || !horizontal_space(cp->first)) break;
            pos = previous;
        }
        if (pos == 0) return false;
        const auto last = previous_codepoint(text, pos);
        const auto cp = codepoint_at(text, last);
        if (!cp || cp->first == 0x2116 || cp->first == '#') return true;
        if (cp->first == ',') return number_before(text, last).has_value();
        if (cp->first == '.') {
            size_t begin = last;
            while (begin > 0) {
                const auto letter = codepoint_at(text, previous_codepoint(text, begin));
                if (!letter || !word_part(letter->first)) break;
                begin = previous_codepoint(text, begin);
            }
            return one_of(lowercase(text.substr(begin, last - begin)), {"ч", "п", "пп", "подп", "ст", "гл", "разд", "абз", "стр", "с", "рис", "табл", "т", "д", "кв", "корп", "стб"});
        }
        if (cp->first < 0x80 && word_part(cp->first)) return true;
        static constexpr std::string_view names[] = {"пункт", "подпункт", "част", "глав", "стать", "раздел", "том", "параграф", "абзац", "рисун", "таблиц", "приложени",
            "верси", "номер", "вариант", "задани", "задач", "билет", "урок", "лекци", "этап", "уров", "сезон", "сери", "команд", "групп", "категори", "класс", "корпус",
            "кабинет", "экран", "вопрос", "канал", "лот", "игрок", "объект", "страниц", "строк", "столб", "книг", "акт", "тест", "дот"};
        return std::any_of(std::begin(names), std::end(names), [&](std::string_view name) { return std::string_view(word).substr(0, name.size()) == name; });
    }
    // 1 минута, 2 недели, 1 или 2 минуты, на 1 ночь: the numeral agrees with a
    // known noun where no preposition has decided the case.
    static std::optional<Inflection> noun_agreement(uint64_t count, const Context & context) {
        const bool one = ends_with_one(count), two = count % 10 == 2 && count % 100 != 12;
        const auto text = context.text;
        const auto end = std::min(text.size(), context.offset + context.length);
        if (!one && !two) return std::nullopt;
        const auto before = word_before(text, context.offset);
        // в 2021 компания: a year without its noun
        if (count >= 1900 && count <= 2100 && one_of(before.text, {"в", "с", "к", "до", "от", "по", "за", "после"})) return std::nullopt;
        // 1 на 1, 3 в 1
        if (one_of(before.text, {"на", "в"}) && number_before(text, before.begin)) return std::nullopt;
        if (names_something(text, context.offset)) return std::nullopt;
        auto noun = following(text, end);
        // The noun agrees with the last numeral of a series: 1 или 2 минуты.
        const bool plural = two || noun.begin != word_after(text, end).begin;
        for (int adjectives = 0; adjectives < 2; ++adjectives) {
            const auto & word = noun.text;
            if (plural ? !ends_with(word, "ые") && !ends_with(word, "ие") && !ends_with(word, "ых") && !ends_with(word, "их")
                       : !ends_with(word, "ая") && !ends_with(word, "ую") && !ends_with(word, "ой") && !ends_with(word, "ое") && !ends_with(word, "ом")) break;
            noun = word_after(text, noun.end);
        }
        std::string word = noun.text;
        for (size_t yo = word.find("ё"); yo != std::string::npos; yo = word.find("ё", yo)) word.replace(yo, std::string_view("ё").size(), "е");
        const auto counted = counted_word(word);
        const auto is = [&](std::initializer_list<std::string_view> endings) { return one_of(counted->ending, endings); };
        // по 1 запросу
        if (!counted && !plural && before.text == "по" && (ends_with(word, "у") || ends_with(word, "ю")))
            return Inflection{GrammaticalCase::Dative, GrammaticalGender::Masculine};
        // уже 2 ночи is a clock time.
        if (!counted || (word == "ночи" && before.text != "на")) return std::nullopt;
        const bool feminine = counted->gender == GrammaticalGender::Feminine;
        const bool moves = one_of(before.text, {"в", "во", "на", "за", "через", "про"});
        const auto agreed = [&](GrammaticalCase grammatical_case) { return Inflection{grammatical_case, counted->gender}; };
        if (plural) {
            if (!feminine || !is({"ы", "и"})) return std::nullopt;
            return agreed(GrammaticalCase::Nominative);
        }
        if (feminine && is({"у", "ю"})) return agreed(GrammaticalCase::Accusative);
        if (is({"а", "я", "ь"})) return agreed(moves && is({"ь"}) ? GrammaticalCase::Accusative : GrammaticalCase::Nominative);
        // в 1 строке, в 1 сообщении
        if (one_of(before.text, {"в", "во", "на"}) && is({"и", "е"})) return agreed(GrammaticalCase::Prepositional);
        if (is({"о"})) return agreed(GrammaticalCase::Nominative);
        return std::nullopt;
    }
    static std::optional<GrammaticalCase> year_case(std::string_view noun, std::string_view before) {
        if (one_of(noun, {"год", "годы"})) return GrammaticalCase::Nominative;
        if (one_of(noun, {"года", "годов"})) return GrammaticalCase::Genitive;
        if (one_of(noun, {"годом", "годами"})) return GrammaticalCase::Instrumental;
        if (noun == "годам") return GrammaticalCase::Dative;
        if (noun == "годах") return GrammaticalCase::Prepositional;
        if (noun == "году") return one_of(before, {"к", "ко", "по", "благодаря", "вопреки"})
            ? GrammaticalCase::Dative : GrammaticalCase::Prepositional;
        return std::nullopt;
    }
    // A calendar year is an ordinal: в 2026 году, с 1995 по 2000 год. A count
    // of years has other forms: 5 лет, 2 года, в 5 годах.
    static std::optional<Inflection> year_inflection(uint64_t count, const Context & context) {
        const auto text = context.text;
        const auto end = std::min(text.size(), context.offset + context.length);
        const auto source = text.substr(std::min(text.size(), context.offset), context.length);
        const bool four_digits = count >= 1000 && count <= 9999 && source.find_first_of(" \t") == std::string_view::npos &&
            source.find("\u00a0") == std::string_view::npos && source.find("\u202f") == std::string_view::npos;
        const auto before = governor(text, context.offset);
        const auto noun = following(text, end);
        if (const auto grammatical_case = year_case(noun.text, before)) {
            // за 22 год, в 41 году and с 22 года are calendar years: a count
            // takes other forms, за 22 года and в 22 годах.
            const bool oblique = one_of(noun.text, {"году", "годом"}) && count > 1;
            const bool singular = oblique || (!ends_with_one(count) && count != 0 && (noun.text == "год" ||
                (noun.text == "года" && (one_of(before, {"с", "со", "до", "от", "из", "после", "около"}) || month_word(before)))));
            if (four_digits || singular) return Inflection{*grammatical_case, GrammaticalGender::Masculine};
        }
        if (four_digits && one_of(before, {"с", "со", "от"}) && one_of(noun.text, {"по", "до"})) {
            const auto last = number_after(text, noun.end);
            if (last && last->text.size() == 4 && one_of(word_after(text, last->end).text, {"год", "года", "годы", "годов", "г", "гг"}))
                return Inflection{GrammaticalCase::Genitive, GrammaticalGender::Masculine};
        }
        return std::nullopt;
    }
    static std::optional<GrammaticalCase> date_case(std::string_view before) {
        if (one_of(before, {"к", "ко"})) return GrammaticalCase::Dative;
        if (one_of(before, {"по", "на", "за"})) return GrammaticalCase::Accusative;
        if (one_of(before, {"перед", "между"})) return GrammaticalCase::Instrumental;
        if (one_of(before, {"о", "об"})) return GrammaticalCase::Prepositional;
        return std::nullopt;
    }
    // между 5 мая и 6 мая: the second date shares the preposition.
    static std::string date_governor(std::string_view text, size_t pos) {
        const auto word = word_before(text, pos);
        if (one_of(word.text, {"и", "или"})) {
            const auto month = word_before(text, word.begin);
            if (is_month(month.text)) if (const auto day = number_before(text, month.begin)) return governor(text, *day);
        }
        return governor(text, pos);
    }
    // с 5 по 10 мая, 5 и 6 мая: a day whose month is written after the last
    // one. 5 мая 26 года has no four-digit year, so it is not a shared date.
    static std::optional<Inflection> day_inflection(uint64_t count, const Context & context) {
        if (count < 1 || count > 31) return std::nullopt;
        const auto text = context.text;
        const auto next = word_after(text, std::min(text.size(), context.offset + context.length));
        const auto before = date_governor(text, context.offset);
        const Inflection day{date_case(before).value_or(GrammaticalCase::Genitive), GrammaticalGender::Neuter};
        if (is_month(next.text)) return day;
        const bool range = one_of(next.text, {"по", "до"}) && one_of(before, {"с", "со", "от"});
        if (!range && !one_of(next.text, {"и", "или"})) return std::nullopt;
        const auto last = number_after(text, next.end);
        if (!last || last->text.size() > 2 || !is_month(word_after(text, last->end).text)) return std::nullopt;
        return day;
    }
    // в соотношении 1:2. Without such a word 1:2 stays written and 21:15 is a clock.
    static std::optional<Match> recognize_ratio(const Context & context, const NumericSyntax & syntax) {
        const auto text = context.text;
        if (context.offset >= text.size() || text[context.offset] < '0' || text[context.offset] > '9') return std::nullopt;
        const auto first = number_after(text, context.offset);
        if (!first || first->text.size() != first->end - first->begin || text.substr(first->end, 1) != ":") return std::nullopt;
        if (!one_of(word_before(text, context.offset).text, {"соотношение", "соотношении", "соотношением", "пропорция", "пропорции",
                "пропорцией", "отношение", "отношении", "масштаб", "масштабе", "масштаба"})) return std::nullopt;
        // The second term starts its own numeric context: 1:50 000.
        const auto rest = text.substr(first->end + 1);
        const auto last = recognize_number({rest, 0}, syntax);
        if (!last || rest.front() < '0' || rest.front() > '9' || !word_boundary_after(rest, last->length) ||
            rest.substr(last->length, 1) == ":") return std::nullopt;
        const auto & term = std::get<Number>(last->value);
        const auto antecedent = parse_integer_digits(first->text), consequent = parse_integer_digits(term.integer);
        if (!antecedent || !consequent || !term.fraction.empty()) return std::nullopt;
        return Match{first->end + 1 + last->length - context.offset, Expansion{cardinal(*antecedent, {}) + " к " +
            cardinal(*consequent, {GrammaticalCase::Dative, std::nullopt})}};
    }

    // 5-й, 2-я, 90-х, 5-ти: the ending after the hyphen selects the form. When
    // two forms share it, the preposition or the next word decides.
    static std::optional<std::string> written_ending(uint64_t value, const std::string & ending, std::string_view text, size_t begin, size_t end) {
        constexpr size_t nominative = 0, genitive = 1, dative = 2, accusative = 3, instrumental = 4, prepositional = 5;
        constexpr size_t masculine = 0, feminine = 1, neuter = 2;
        const auto last = value % 10;
        const bool teen = value % 100 >= 11 && value % 100 <= 19;
        const auto accept = [&](std::string form) -> std::optional<std::string> {
            return ends_with(form, ending) ? std::optional<std::string>(std::move(form)) : std::nullopt;
        };
        if (one_of(ending, {"ти", "и", "ух", "ёх", "ех", "мя", "ью", "ум", "ём"}) ||
            (ending == "х" && last >= 2 && last <= 4 && !teen) || (ending == "ми" && (last == 7 || last == 8) && !teen)) {
            // 3-ех is written without the dots of трёх.
            const auto spelled = ending == "ех" ? std::string("ёх") : ending;
            for (const auto grammatical_case : {GrammaticalCase::Genitive, GrammaticalCase::Dative, GrammaticalCase::Instrumental}) {
                auto form = cardinal(value, {grammatical_case, std::nullopt});
                if (ends_with(form, spelled)) return form;
            }
        }
        const auto before = governor(text, begin);
        const auto next = word_after(text, end);
        const auto noun = following(text, end);
        const auto read = [&](size_t grammatical_case, size_t column) { return accept(ordinal_form(value, AdjectiveForm{grammatical_case, column})); };
        if (one_of(ending, {"й", "ый", "ий", "ой"})) {
            const auto first = read(nominative, masculine), second = read(genitive, feminine);
            if (!first || !second) return first ? first : second;
            bool oblique = one_of(before, {"к", "ко", "до", "от", "из", "у", "о", "об", "при", "для", "после", "без", "около", "с", "со", "перед", "между", "над"});
            if (!oblique) {
                auto word = noun.text == "же" ? word_after(text, noun.end) : noun;
                const auto feminine_like = [](std::string_view candidate) {
                    return (ends_with(candidate, "ой") || ends_with(candidate, "ей")) &&
                        !one_of(candidate, {"бой", "слой", "герой", "музей", "строй", "лицей", "юбилей", "ручей"});
                };
                for (int words = 0; words < 3 && feminine_like(word.text); ++words) {
                    auto next_word = word_after(text, word.end);
                    if (next_word.text.empty()) break;
                    word = std::move(next_word);
                }
                const auto ends = [&](std::initializer_list<std::string_view> endings) {
                    return word.text.size() >= std::string_view("зоны").size() &&
                        std::any_of(endings.begin(), endings.end(), [&](std::string_view candidate) { return ends_with(word.text, candidate); });
                };
                if (before == "за") oblique = ends({"ой", "ей", "ью"});
                else if (one_of(before, {"в", "во", "на", "по"})) oblique = ends({"е", "и", "ю", "ах", "ях"});
                // ученик 5-й школы, but 5-й и 6-й этажи
                else oblique = ends({"ы", "и"}) && !one_of(word.text, {"этажи", "классы", "курсы", "туры", "разделы", "сезоны", "подъезды", "уровни"});
            }
            return oblique ? second : first;
        }
        if (one_of(ending, {"я", "ая", "ья"})) return read(nominative, feminine);
        if (ending == "ю" && ends_with(noun.text, "ми")) return accept(cardinal(value, {GrammaticalCase::Instrumental, std::nullopt}));
        if (one_of(ending, {"ю", "ую", "ью"})) return read(accusative, feminine);
        if (one_of(ending, {"го", "ого", "его"})) return read(genitive, masculine);
        if (one_of(ending, {"му", "ому", "ему"})) return read(dative, masculine);
        if (one_of(ending, {"м", "ым", "им", "ом", "ем"})) {
            const auto first = read(prepositional, masculine), second = read(instrumental, masculine);
            if (!first || !second) return first ? first : second;
            // в том самом 18-м году, в 5-м; стал 5-м, перед 5-м домом.
            const bool locative_noun = noun.text.size() >= std::string_view("году").size() &&
                (ends_with(noun.text, "е") || ends_with(noun.text, "у")) && !one_of(before, {"с", "со", "перед", "над", "под", "между"});
            return locative_noun || one_of(before, {"в", "во", "на", "о", "об", "при"}) ? first : second;
        }
        if (one_of(ending, {"х", "ых", "их"})) return read(genitive, plural_column);
        if (one_of(ending, {"ми", "ыми", "ими"})) return read(instrumental, plural_column);
        if (one_of(ending, {"и", "ьи"})) return read(nominative, plural_column);
        if (one_of(ending, {"е", "ое", "ье", "ые"})) {
            const auto first = read(nominative, neuter), second = read(nominative, plural_column);
            if (!first || !second) return first ? first : second;
            // 90-е and 2000-е are decades, 20-е мая and 20-е число are not.
            const bool decade = value % 10 == 0 && ((value >= 20 && value <= 90) || value >= 1000);
            const bool neuter_noun = noun.text.size() >= std::string_view("место").size() && ends_with(noun.text, "о") && !ends_with(noun.text, "го");
            const bool single = is_month(noun.text) || neuter_noun || ends_with(noun.text, "ние") || ends_with(noun.text, "ье") || noun.text == "шоссе";
            const bool several = ends_with(noun.text, "ы") || one_of(noun.text, {"числа", "дни"}) ||
                (noun.text.size() >= std::string_view("зоны").size() && ends_with(noun.text, "и"));
            return several || (decade && !single) ? second : first;
        }
        return std::nullopt;
    }
    // 5%-й, 5%-ный, 50%-ная: the adjective ending; empty for any other word.
    static std::string percent_ending(std::string ending) {
        static constexpr std::string_view n = "н";
        if (ending.size() > n.size() && std::string_view(ending).substr(0, n.size()) == n) ending.erase(0, n.size());
        if (one_of(ending, {"ый", "ая", "ое", "ые", "ого", "ой", "ому", "ую", "ым", "ом", "ых", "ыми"})) return ending;
        static constexpr std::pair<std::string_view, std::string_view> shortened[] = {{"й", "ый"}, {"я", "ая"}, {"е", "ое"},
            {"го", "ого"}, {"му", "ому"}, {"ю", "ую"}, {"м", "ым"}, {"х", "ых"}, {"ми", "ыми"}};
        for (const auto & entry : shortened) if (ending == entry.first) return std::string(entry.second);
        return {};
    }
    static std::optional<Match> recognize_written_ending(const Context & context, const NumericSyntax & syntax) {
        const auto text = context.text;
        if (!word_boundary_before(text, context.offset)) return std::nullopt;
        const auto number = recognize_number(context, syntax);
        if (!number) return std::nullopt;
        const auto & value = std::get<Number>(number->value);
        const auto source = text.substr(context.offset, number->length);
        auto hyphen = context.offset + number->length;
        const bool percent = text.substr(hyphen, 1) == "%";
        if (percent) ++hyphen;
        const auto mark = codepoint_at(text, hyphen);
        if (!mark || (mark->first != '-' && mark->first != 0x2010 && mark->first != 0x2011)) return std::nullopt;
        const size_t begin = hyphen + mark->second;
        size_t end = begin;
        for (auto next = codepoint_at(text, end); next && word_part(next->first); next = codepoint_at(text, end)) end += next->second;
        if (percent) {
            // An ending joined to the sign must not follow a counted noun:
            // without an integer adjective the source stays as written.
            const auto adjective = percent_ending(lowercase(text.substr(begin, end - begin)));
            if (adjective.empty()) return std::nullopt;
            const auto count = value.fraction.empty() && !value.negative ? parse_integer_digits(value.integer) : std::nullopt;
            return Match{end - context.offset, Expansion{count && *count > 0 && *count < 1000
                ? ordinal_coefficient(static_cast<unsigned>(*count)) + "процентн" + adjective
                : std::string(text.substr(context.offset, end - context.offset))}};
        }
        if (!value.fraction.empty() || value.negative || source.front() == '+') return std::nullopt;
        // The longest endings have three letters: 5-ого, 5-ыми.
        if (end == begin || !word_boundary_after(text, end)) return std::nullopt;
        const auto ending = lowercase(text.substr(begin, end - begin));
        if (ending.size() > std::string_view("ого").size()) return std::nullopt;
        // Longer digit strings are identifiers rather than ordinals.
        if (value.integer.size() > 9) return std::nullopt;
        const auto count = parse_integer_digits(value.integer);
        if (!count) return std::nullopt;
        auto form = written_ending(*count, ending, text, context.offset, end);
        if (!form) return std::nullopt;
        return Match{end - context.offset, Expansion{std::move(*form)}};
    }

    // в 2026 г., в январе 2026 г.: г. is the year only next to a word that
    // cannot introduce a city. A bare 2026 г. keeps its written label.
    static std::optional<Match> recognize_year_label(const Context & context, const NumericSyntax & syntax) {
        const auto text = context.text;
        if (!word_boundary_before(text, context.offset)) return std::nullopt;
        const auto number = recognize_number(context, syntax);
        if (!number) return std::nullopt;
        const auto & value = std::get<Number>(number->value);
        if (value.integer.size() != 4 || value.integer.front() == '0' || !value.fraction.empty() || value.negative) return std::nullopt;
        size_t end = skip_spaces(text, context.offset + number->length);
        constexpr std::string_view label = "г.";
        if (text.substr(end, label.size()) != label) return std::nullopt;
        end += label.size();
        // г.р. and г.в. are other abbreviations.
        if (!word_boundary_after(text, end)) return std::nullopt;
        const auto preposition = word_before(text, context.offset);
        const auto & before = preposition.text;
        // весом до 1500 г. муки
        if (value.integer > "2100" || one_of(word_before(text, preposition.begin).text, {"вес", "весом", "веса", "весит", "масса", "массой", "массы"}))
            return std::nullopt;
        GrammaticalCase grammatical_case;
        if (one_of(before, {"в", "во", "о", "об"})) grammatical_case = GrammaticalCase::Prepositional;
        else if (one_of(before, {"к", "ко"})) grammatical_case = GrammaticalCase::Dative;
        else if (one_of(before, {"за", "на", "по"})) grammatical_case = GrammaticalCase::Accusative;
        else if (one_of(before, {"с", "со", "от", "до", "после", "из", "около", "конца", "конце", "начала", "начале", "середины",
                "середине", "весной", "летом", "осенью", "зимой"}) || month_word(before)) grammatical_case = GrammaticalCase::Genitive;
        else return std::nullopt;
        static constexpr Forms year = {"год", "года", "году", "год", "годом", "году"};
        // The period also ends the sentence unless the text goes on in lower case.
        const auto next = codepoint_at(text, skip_spaces(text, end));
        const bool continues = next && (utf8proc_category(next->first) == UTF8PROC_CATEGORY_LL || next->first == ',' ||
            next->first == ';' || next->first == ':' || next->first == ')');
        if (!continues) --end;
        return Match{end - context.offset, Expansion{ordinal(*parse_integer_digits(value.integer),
            {grammatical_case, GrammaticalGender::Masculine}) + " " + year[static_cast<size_t>(grammatical_case)]}};
    }
    // январь, января, январе and the other forms of a month name.
    static bool month_word(std::string_view word) {
        static constexpr const char * stems[] = {"январ", "феврал", "март", "апрел", "июн", "июл", "август",
            "сентябр", "октябр", "ноябр", "декабр"};
        if (one_of(word, {"май", "мая", "маю", "маем", "мае"})) return true;
        return std::any_of(std::begin(stems), std::end(stems), [&](std::string_view stem) {
            return word.substr(0, stem.size()) == stem && word.size() <= stem.size() + std::string_view("ём").size();
        });
    }

    const CountedNoun & unit_noun(std::string_view symbol) const {
        return std::find_if(units_.begin(), units_.end(), [&](const auto & unit) { return unit.symbol == symbol; })->noun;
    }

    inline static constexpr std::array<std::string_view, 12> month_names = {"января", "февраля", "марта", "апреля", "мая", "июня",
        "июля", "августа", "сентября", "октября", "ноября", "декабря"};

    struct Unit { std::string symbol; CountedNoun noun; };
    inline static const Unit measurement_units[] = {
        {"Ω", {{"ом", "ома", "омов"}, GrammaticalGender::Masculine}},
        {"Ом", {{"ом", "ома", "омов"}, GrammaticalGender::Masculine}},
        {"kΩ", {{"килоом", "килоома", "килоомов"}, GrammaticalGender::Masculine}},
        {"кОм", {{"килоом", "килоома", "килоомов"}, GrammaticalGender::Masculine}},
        {"MΩ", {{"мегаом", "мегаома", "мегаомов"}, GrammaticalGender::Masculine}},
        {"МОм", {{"мегаом", "мегаома", "мегаомов"}, GrammaticalGender::Masculine}},
        {"км/ч", {{"километр в час", "километра в час", "километров в час"}, GrammaticalGender::Masculine}},
        {"м/с", {{"метр в секунду", "метра в секунду", "метров в секунду"}, GrammaticalGender::Masculine}},
        {"км", {{"километр", "километра", "километров"}, GrammaticalGender::Masculine}},
        {"м", {{"метр", "метра", "метров"}, GrammaticalGender::Masculine}},
        {"см", {{"сантиметр", "сантиметра", "сантиметров"}, GrammaticalGender::Masculine}},
        {"мм", {{"миллиметр", "миллиметра", "миллиметров"}, GrammaticalGender::Masculine}},
        {"кг", {{"килограмм", "килограмма", "килограммов"}, GrammaticalGender::Masculine}},
        {"л", {{"литр", "литра", "литров"}, GrammaticalGender::Masculine}},
        {"мл", {{"миллилитр", "миллилитра", "миллилитров"}, GrammaticalGender::Masculine}},
        {"мин", {{"минута", "минуты", "минут"}, GrammaticalGender::Feminine}},
        {"сек", {{"секунда", "секунды", "секунд"}, GrammaticalGender::Feminine}},
        {"ч", {{"час", "часа", "часов"}, GrammaticalGender::Masculine}},
        {"%", {{"процент", "процента", "процентов"}, GrammaticalGender::Masculine}},
        {"°C", {{"градус Цельсия", "градуса Цельсия", "градусов Цельсия"}, GrammaticalGender::Masculine}},
        {"°F", {{"градус Фаренгейта", "градуса Фаренгейта", "градусов Фаренгейта"}, GrammaticalGender::Masculine}}
    };

    RussianOptions options_;
    std::vector<Unit> units_;
};
}  // namespace

Language russian(RussianOptions options) {
    return LanguagePack::build(std::make_unique<RussianPack>(std::move(options)));
}

}  // namespace engine::text::normalization
