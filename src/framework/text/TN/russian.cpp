#include "engine/framework/text/TN/languages.h"

#include <array>
#include <stdexcept>
#include <set>

namespace engine::text::normalization {
namespace {
constexpr const char * months[] = {"января", "февраля", "марта", "апреля", "мая", "июня",
    "июля", "августа", "сентября", "октября", "ноября", "декабря"};
using Forms = std::array<const char *, 6>;
constexpr Forms zero = {"ноль", "нуля", "нулю", "ноль", "нулём", "нуле"};
constexpr std::array<Forms, 3> one = {{{"один", "одного", "одному", "один", "одним", "одном"},
    {"одна", "одной", "одной", "одну", "одной", "одной"}, {"одно", "одного", "одному", "одно", "одним", "одном"}}};
constexpr Forms feminine_two = {"две", "двух", "двум", "две", "двумя", "двух"};
constexpr std::array<Forms, 20> units = {{{}, {},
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
constexpr std::array<Forms, 10> tens = {{{}, {},
    {"двадцать", "двадцати", "двадцати", "двадцать", "двадцатью", "двадцати"},
    {"тридцать", "тридцати", "тридцати", "тридцать", "тридцатью", "тридцати"},
    {"сорок", "сорока", "сорока", "сорок", "сорока", "сорока"},
    {"пятьдесят", "пятидесяти", "пятидесяти", "пятьдесят", "пятьюдесятью", "пятидесяти"},
    {"шестьдесят", "шестидесяти", "шестидесяти", "шестьдесят", "шестьюдесятью", "шестидесяти"},
    {"семьдесят", "семидесяти", "семидесяти", "семьдесят", "семьюдесятью", "семидесяти"},
    {"восемьдесят", "восьмидесяти", "восьмидесяти", "восемьдесят", "восемьюдесятью", "восьмидесяти"},
    {"девяносто", "девяноста", "девяноста", "девяносто", "девяноста", "девяноста"}}};
constexpr std::array<Forms, 10> hundreds = {{{},
    {"сто", "ста", "ста", "сто", "ста", "ста"},
    {"двести", "двухсот", "двумстам", "двести", "двумястами", "двухстах"},
    {"триста", "трёхсот", "трёмстам", "триста", "тремястами", "трёхстах"},
    {"четыреста", "четырёхсот", "четырёмстам", "четыреста", "четырьмястами", "четырёхстах"},
    {"пятьсот", "пятисот", "пятистам", "пятьсот", "пятьюстами", "пятистах"},
    {"шестьсот", "шестисот", "шестистам", "шестьсот", "шестьюстами", "шестистах"},
    {"семьсот", "семисот", "семистам", "семьсот", "семьюстами", "семистах"},
    {"восемьсот", "восьмисот", "восьмистам", "восемьсот", "восемьюстами", "восьмистах"},
    {"девятьсот", "девятисот", "девятистам", "девятьсот", "девятьюстами", "девятистах"}}};
constexpr Forms thousand_singular = {"тысяча", "тысячи", "тысяче", "тысячу", "тысячей", "тысяче"};
constexpr Forms thousand_plural = {"тысячи", "тысяч", "тысячам", "тысячи", "тысячами", "тысячах"};
constexpr Forms scale_singular = {"", "а", "у", "", "ом", "е"};
constexpr Forms scale_plural = {"ы", "ов", "ам", "ы", "ами", "ах"};

enum class CardinalRole { Counting, OrdinalPrefix };

std::string cardinal(uint64_t value, const Inflection & form, CardinalRole role = CardinalRole::Counting) {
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

std::string ordinal_adjective(std::string stem, OrdinalEnding kind, const Inflection & form) {
    static constexpr std::array<Forms, 3> hard = {{{"ый", "ого", "ому", "ый", "ым", "ом"},
        {"ая", "ой", "ой", "ую", "ой", "ой"}, {"ое", "ого", "ому", "ое", "ым", "ом"}}};
    static constexpr std::array<Forms, 3> third = {{{"ий", "ьего", "ьему", "ий", "ьим", "ьем"},
        {"ья", "ьей", "ьей", "ью", "ьей", "ьей"}, {"ье", "ьего", "ьему", "ье", "ьим", "ьем"}}};
    const auto c = static_cast<size_t>(form.grammatical_case.value_or(GrammaticalCase::Nominative));
    const auto g = static_cast<size_t>(form.gender.value_or(GrammaticalGender::Masculine));
    if (c >= 6 || g >= 3) throw std::invalid_argument("unsupported Russian ordinal inflection");
    const char * ending = kind == OrdinalEnding::Third ? third[g][c] : hard[g][c];
    if (kind == OrdinalEnding::Stressed && g == 0 && (c == 0 || c == 3)) ending = "ой";
    return stem + ending;
}

// The coefficient of a compound scale adjective has lexical combining forms:
// одно-, двух-, сто-, etc. It is not a cardinal string with spaces removed.
std::string ordinal_coefficient(unsigned value) {
    static constexpr const char * small[] = {"", "одно", "двух", "трёх", "четырёх", "пяти", "шести", "семи", "восьми", "девяти",
        "десяти", "одиннадцати", "двенадцати", "тринадцати", "четырнадцати", "пятнадцати", "шестнадцати", "семнадцати", "восемнадцати", "девятнадцати"};
    static constexpr const char * tens_prefix[] = {"", "", "двадцати", "тридцати", "сорока", "пятидесяти", "шестидесяти", "семидесяти", "восьмидесяти", "девяносто"};
    static constexpr const char * hundreds_prefix[] = {"", "сто", "двухсот", "трёхсот", "четырёхсот", "пятисот", "шестисот", "семисот", "восьмисот", "девятисот"};
    if (value < 20) return small[value];
    if (value < 100) return std::string(tens_prefix[value / 10]) + small[value % 10];
    return std::string(hundreds_prefix[value / 100]) + ordinal_coefficient(value % 100);
}

std::string ordinal(uint64_t value, const Inflection & form) {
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
        return cardinal(value - tail, {}) + " " + ordinal(tail, form);
    }
    static constexpr std::array<std::pair<uint64_t, const char *>, 6> scales = {{{1000000000000000000ULL, "квинтиллионн"},
        {1000000000000000ULL, "квадриллионн"}, {1000000000000ULL, "триллионн"}, {1000000000ULL, "миллиардн"},
        {1000000ULL, "миллионн"}, {1000ULL, "тысячн"}}};
    for (const auto & scale : scales) if (value >= scale.first) {
        const auto tail = value % scale.first;
        if (tail) return cardinal(value - tail, {}, CardinalRole::OrdinalPrefix) + " " + ordinal(tail, form);
        const auto count = static_cast<unsigned>(value / scale.first);
        const auto coefficient = count == 1 ? std::string() : ordinal_coefficient(count);
        return ordinal_adjective(coefficient + scale.second, OrdinalEnding::Hard, form);
    }
    throw std::logic_error("Russian ordinal scale table is incomplete");
}

std::string decimal_cardinal(uint64_t whole, std::string_view fraction, const Inflection & form) {
    if (form.grammatical_case && form.grammatical_case != GrammaticalCase::Nominative)
        throw std::invalid_argument("Russian decimal cardinal grammar currently supports nominative case only");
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
    const auto singular = [](uint64_t value) { return value % 10 == 1 && value % 100 != 11; };
    const Inflection feminine{GrammaticalCase::Nominative, GrammaticalGender::Feminine};
    return cardinal(whole, feminine) + (singular(whole) ? " целая " : " целых ") +
        cardinal(*numerator, feminine) + " " + stems[fraction.size()] + (singular(*numerator) ? "ая" : "ых");
}


struct CountedNoun {
    std::array<std::string, 3> forms; // singular, genitive singular, genitive plural
    GrammaticalGender gender;
};

std::string quantity(const Number & value, const CountedNoun & noun,
    const NumberWords & numbers, const Inflection & defaults) {
    const auto grammatical_case = value.inflection.grammatical_case.value_or(
        defaults.grammatical_case.value_or(GrammaticalCase::Nominative));
    if (grammatical_case != GrammaticalCase::Nominative)
        throw std::invalid_argument("Russian counted-quantity grammar currently supports nominative case only");
    if (value.inflection.gender && value.inflection.gender != noun.gender)
        throw std::invalid_argument("Russian counted-quantity coefficient gender disagrees with its unit noun");
    if (value.reading != NumberReading::Cardinal)
        throw std::invalid_argument("Russian counted-quantity grammar requires a cardinal amount");
    const auto count = parse_integer_digits(value.integer);
    if (!count) throw std::out_of_range("Russian counted-quantity magnitude exceeds uint64");
    Number amount = value;
    // Fractions agree with целая; an integral coefficient agrees with the unit.
    amount.inflection = {GrammaticalCase::Nominative,
        amount.fraction.empty() ? noun.gender : GrammaticalGender::Feminine};
    size_t form = 1;
    if (amount.fraction.empty()) {
        const bool teen = *count % 100 >= 11 && *count % 100 <= 14;
        form = !teen && *count % 10 == 1 ? 0 : !teen && *count % 10 >= 2 && *count % 10 <= 4 ? 1 : 2;
    }
    return numbers.number(amount) + " " + noun.forms[form];
}

struct Unit { std::string symbol; CountedNoun noun; };
const Unit measurement_units[] = {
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
    {"°C", {{"градус Цельсия", "градуса Цельсия", "градусов Цельсия"}, GrammaticalGender::Masculine}},
    {"°F", {{"градус Фаренгейта", "градуса Фаренгейта", "градусов Фаренгейта"}, GrammaticalGender::Masculine}}
};

std::string money(const Money & value, const NumberWords & numbers, const Inflection & defaults) {
    struct Currency { const char * code; CountedNoun major; CountedNoun minor; };
    static const Currency currencies[] = {
        {"RUB", {{"рубль", "рубля", "рублей"}, GrammaticalGender::Masculine},
            {{"копейка", "копейки", "копеек"}, GrammaticalGender::Feminine}},
        {"USD", {{"доллар", "доллара", "долларов"}, GrammaticalGender::Masculine},
            {{"цент", "цента", "центов"}, GrammaticalGender::Masculine}},
        {"EUR", {{"евро", "евро", "евро"}, GrammaticalGender::Masculine},
            {{"цент", "цента", "центов"}, GrammaticalGender::Masculine}}
    };
    const Currency * currency = nullptr;
    for (const auto & entry : currencies) if (value.currency == entry.code) currency = &entry;
    if (!currency) throw std::invalid_argument("Russian currency grammar does not define " + value.currency);
    if (!value.scale.empty()) throw std::invalid_argument("Russian currency grammar requires an unscaled amount");
    Number amount = value.amount;
    if (amount.fraction.size() > 2) return quantity(amount, currency->major, numbers, defaults);
    const auto fraction = amount.fraction;
    amount.fraction.clear();
    auto out = quantity(amount, currency->major, numbers, defaults);
    if (!fraction.empty()) {
        Number minor{fraction.size() == 1 ? fraction + "0" : fraction, ""};
        out += ", " + quantity(minor, currency->minor, numbers, {});
    }
    return out;
}

}

Language russian(RussianOptions options) {
    std::vector<Unit> units(std::begin(measurement_units), std::end(measurement_units));
    std::set<std::string> symbols;
    for (const auto & unit : units) symbols.insert(unit.symbol);
    for (auto & unit : options.extra_units) {
        if (unit.symbol.empty() || !symbols.insert(unit.symbol).second ||
            unit.forms[0].empty() || unit.forms[1].empty() || unit.forms[2].empty())
            throw std::invalid_argument("Russian extra units require unique symbols and three nonempty noun forms");
        units.push_back({std::move(unit.symbol), {std::move(unit.forms), unit.gender}});
    }
    NumericSyntax syntax;
    syntax.decimal = ",";
    syntax.date_order = DateOrder::DayMonthYear;
    syntax.year_suffixes = {"года", "год", "г"};
    syntax.groupings = {" ", "\u00a0", "\u202f"};
    // Written decimal fractions use their own agreement, not a nominative
    // integer followed by a generic decimal-separator word.
    syntax.currencies = {{"руб", "RUB"}, {"₽", "RUB"}, {"RUB", "RUB"},
        {"$", "USD"}, {"USD", "USD"}, {"€", "EUR"}, {"EUR", "EUR"}};
    for (const auto & unit : units) syntax.units.emplace_back(unit.symbol, unit.symbol);
    syntax.duration_units = {{"ч", "ч"}, {"мин", "мин"}, {"сек", "сек"}, {"с", "сек"}};
    // Bare с is also a preposition, and г can mean year/city. Their expansion
    // requires context; neither is guessed as a unit in the explicit grammar.
    auto rules = syntax_rules(syntax, std::vector<NumericClass>{NumericClass::Number, NumericClass::Money, NumericClass::Measurement, NumericClass::Duration, NumericClass::Date});
    NamedDateSyntax dates;
    dates.order = DateOrder::DayMonthYear;
    dates.year_suffixes = syntax.year_suffixes;
    dates.year_separators = {DateYearSeparator::Whitespace, DateYearSeparator::Comma};
    for (size_t i = 0; i < std::size(months); ++i) dates.months.emplace_back(months[i], static_cast<int>(i + 1));
    const std::pair<const char *, int> abbreviated[] = {{"янв.", 1}, {"февр.", 2}, {"мар.", 3}, {"апр.", 4},
        {"июн.", 6}, {"июл.", 7}, {"авг.", 8}, {"сент.", 9}, {"окт.", 10}, {"нояб.", 11}, {"дек.", 12}};
    for (const auto & month : abbreviated) dates.months.emplace_back(month.first, month.second);
    rules.push_back(named_date_rule("date.month_name", 80, std::move(dates)));
    // Canonical written forms, not XTTS's Latin pronunciation spellings.
    // Nominative contractions retain their explicit endings. Ambiguous г.,
    // см. and context-dependent title inflection are not guessed here.
    rules.push_back(lexicon_rule("abbreviations", 100, {
        {"г-н", "господин"}, {"г-жа", "госпожа"}, {"д-р", "доктор"},
        {"т. е.", "то есть"}, {"т.е.", "то есть"},
        {"т. д.", "так далее"}, {"т.д.", "так далее"},
        {"т. п.", "тому подобное"}, {"т.п.", "тому подобное"}
    }));
    NumberGrammar grammar;
    grammar.language = "ru";
    grammar.cardinal = [](uint64_t value) { return cardinal(value, {}); };
    grammar.inflected_cardinal = [](uint64_t value, const Inflection & form) { return cardinal(value, form); };
    grammar.ordinal = [](uint64_t value) { return ordinal(value, {}); };
    grammar.inflected_ordinal = ordinal;
    grammar.decimal_cardinal = decimal_cardinal;
    grammar.default_inflection = options.inflection;
    for (size_t i = 0; i < grammar.digits.size(); ++i) grammar.digits[i] = cardinal(i, {});
    grammar.negative = "минус";
    grammar.decimal = "запятая";
    return {"ru", std::move(rules), [numbers = NumberWords(std::move(grammar), options.large), defaults = options.inflection, units = std::move(units)]
        (const Value & value, const Context & context) {
            if (const auto * date = std::get_if<Date>(&value)) {
                if (!valid_date(date->year == 0 ? 2000 : date->year, date->month, date->day))
                    throw std::invalid_argument("invalid Russian calendar date");
                const auto dated = [&](int number) {
                    Number ordinal_number{std::to_string(number), "", false, NumberReading::Ordinal};
                    ordinal_number.inflection = {GrammaticalCase::Genitive, GrammaticalGender::Masculine};
                    return numbers.number(ordinal_number);
                };
                auto out = dated(date->day) + " " + months[date->month - 1];
                if (date->year) out += " " + dated(date->year) + " года";
                return out;
            }
            if (const auto * currency = std::get_if<Money>(&value)) return money(*currency, numbers, defaults);
            const auto measurement_text = [&](const Measurement & measurement) {
                for (const auto & unit : units) if (measurement.unit == unit.symbol)
                    return quantity(measurement.amount, unit.noun, numbers, defaults);
                throw std::invalid_argument("Russian measurement grammar does not define " + measurement.unit);
            };
            if (const auto * measurement = std::get_if<Measurement>(&value)) return measurement_text(*measurement);
            if (const auto * duration = std::get_if<Duration>(&value)) {
                std::string out;
                for (const auto & component : duration->components) {
                    if (!out.empty()) out += ' ';
                    out += measurement_text(component);
                }
                return out;
            }
            return numbers(value, context);
        }};
}
}  // namespace engine::text::normalization
