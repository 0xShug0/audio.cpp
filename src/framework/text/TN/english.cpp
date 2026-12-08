#include "engine/framework/text/TN/languages.h"
#include "engine/framework/io/text.h"

#include <utf8proc.h>

#include <algorithm>
#include <array>
#include <limits>
#include <set>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace engine::text::normalization {
namespace {

constexpr std::array<const char *, 12> months = {{"January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December"}};

bool one(const Number & number) {
    return number.integer.find_first_not_of('0') != std::string::npos &&
        number.integer.substr(number.integer.find_first_not_of('0')) == "1" &&
        number.fraction.find_first_not_of('0') == std::string::npos;
}

class EnglishReader {
public:
    explicit EnglishReader(EnglishOptions options) : options_(std::move(options)), words_(options_.numbers),
        number_rules_(options_.number_patterns), time_rules_(options_.time_patterns),
        date_rules_(options_.date_patterns), money_rules_(options_.money_patterns) {}
    std::string render(const Value & value, const Context & context) const {
        return std::visit([&](const auto & v) {
            using T = std::decay_t<decltype(v)>;
            if constexpr (std::is_same_v<T, AffixedNumber>) {
                return v.prefix + render(Value{v.number}, context) + v.suffix;
            } else if constexpr (std::is_same_v<T, Identifier>) {
                return verbalize(v, context);
            } else if constexpr (std::is_same_v<T, Email>) {
                return verbalize(identifier_parts(v.local + "@" + v.domain), context);
            } else if constexpr (std::is_same_v<T, Url>) {
                return verbalize(identifier_parts((v.scheme.empty() ? "" : v.scheme + "://") + v.host + v.tail), context);
            } else {
            if constexpr (std::is_same_v<T, Number> || std::is_same_v<T, Time> || std::is_same_v<T, Date> || std::is_same_v<T, Money>) {
                const RenderingRules * rules = nullptr;
                if constexpr (std::is_same_v<T, Number>) rules = &number_rules_;
                if constexpr (std::is_same_v<T, Time>) rules = &time_rules_;
                if constexpr (std::is_same_v<T, Date>) rules = &date_rules_;
                if constexpr (std::is_same_v<T, Money>) rules = &money_rules_;
                if (!rules->empty()) return rules->render([&](std::string_view name) {
                    if (name == "default") return verbalize(v);
                    return field(v, name);
                }, context);
            }
            return verbalize(v);
            }
        }, value);
    }

private:
    std::string verbalize(const Number & value) const { return words_.number(value); }
    std::string verbalize(const NumberRange & value) const { return words_.number(value.first) + " to " + words_.number(value.last); }
    std::string verbalize(const QuantityRange & value) const {
        return words_.number(value.first) + " to " + std::visit([&](const auto & quantity) { return verbalize(quantity); }, value.last);
    }
    std::string verbalize(const Expansion & value) const { return value.text; }
    std::string verbalize(const Protected & value) const { return value.text; }
    std::string verbalize(const Fraction & value) const { return words_.fraction(value); }
    std::string verbalize(const MixedFraction & value) const {
        auto part = words_.fraction(value.fraction);
        if (options_.numbers.fractions != FractionReading::Over && part.compare(0, 4, "one ") == 0) part.replace(0, 4, "a ");
        return words_.number(value.whole) + " and " + part;
    }
    std::string verbalize(const Identifier & value, const Context & context) const {
        std::string out;
        for (const auto & part : value.parts) {
            auto spoken = std::visit([&](const auto & token) -> std::string {
                using T = std::decay_t<decltype(token)>;
                if constexpr (std::is_same_v<T, Number>) return render(Value{token}, context);
                else if constexpr (std::is_same_v<T, IdentifierWord>) {
                    const auto key = engine::io::lowercase_ascii(token.text);
                    for (const auto & entry : options_.address_words)
                        if (engine::io::lowercase_ascii(entry.first) == key) return entry.second;
                    return token.text;
                } else {
                    for (const auto & entry : options_.address_symbols) if (entry.first == token.text) return entry.second;
                    throw std::invalid_argument("English identifier has no reading for symbol " + token.text);
                }
            }, part);
            if (!spoken.empty()) {
                if (!out.empty()) out += ' ';
                out += spoken;
            }
        }
        return out;
    }

    std::string currency_name(const std::string & currency) const {
        static const std::array<std::pair<std::string_view, std::string_view>, 5> names = {{{"USD","dollar"},{"EUR","euro"},{"GBP","pound"},{"JPY","yen"},{"CNY","yuan"}}};
        std::string name;
        for (const auto & entry : names) if (entry.first == currency) name = entry.second;
        if (name.empty()) throw std::invalid_argument("English normalization: unsupported currency " + currency);
        return name;
    }

    std::string verbalize(const Money & value) const {
        const auto name = currency_name(value.currency);
        const bool invariant = value.currency == "JPY" || value.currency == "CNY";
        const auto major = [&](const Number & n) { return words_.number(n) + " " + name + (!invariant && (!one(n) || !value.scale.empty()) ? "s" : ""); };
        if (!value.scale.empty()) return words_.number(value.amount) + " " + value.scale + " " + name + (invariant ? "" : "s");
        if (options_.money == EnglishMoneyReading::Decimal || value.amount.fraction.empty() || value.amount.fraction.size() > 2 || invariant) return major(value.amount);
        Number whole = value.amount;
        whole.fraction.clear();
        Number minor{value.amount.fraction.size() == 1 ? value.amount.fraction + "0" : value.amount.fraction, ""};
        std::string out = major(whole);
        if (minor.integer.find_first_not_of('0') != std::string::npos) out += " and " + words_.number(minor) + " " +
            (value.currency == "GBP" ? (one(minor) ? "penny" : "pence") : (one(minor) ? "cent" : "cents"));
        return out;
    }

    std::string verbalize(const Measurement & value) const {
        for (const auto & unit : options_.units) if (value.unit == unit.symbol)
            return words_.number(value.amount) + " " + (one(value.amount) ? unit.singular : unit.plural);
        throw std::invalid_argument("English normalization: unsupported unit " + value.unit);
    }

    std::string verbalize(const Duration & value) const {
        std::string out;
        for (size_t i = 0; i < value.components.size(); ++i) {
            if (i != 0) out += options_.duration == EnglishDurationReading::Components ? " " :
                i + 1 == value.components.size() ? " and " : ", ";
            out += verbalize(value.components[i]);
        }
        return out;
    }
    std::string verbalize(const Version & value) const {
        std::string out;
        for (const auto & part : value.components) {
            const bool trailing = !out.empty();
            if (trailing) out += " point ";
            out += (trailing && options_.versions == VersionReading::DigitsAfterFirst) || (part.size() > 1 && part.front() == '0')
                ? words_.digits(part) : words_.integer(part);
        }
        return out;
    }
    std::string verbalize(const Telephone & value) const {
        std::string out;
        for (const auto & group : value.groups) { if (!out.empty()) out += ", "; out += words_.digits(group); }
        return out;
    }
    std::string verbalize(const Date & value) const {
        if (!valid_date(value.year == 0 ? 2000 : value.year, value.month, value.day))
            throw std::invalid_argument("invalid English calendar date");
        const auto month = value.notation == DateNotation::MonthName ? std::string(months[value.month - 1]) : engine::io::lowercase_ascii(months[value.month - 1]);
        const auto year = options_.years == EnglishYearReading::Cardinal ? words_.integer(std::to_string(value.year)) : words_.year(value.year);
        return (value.notation == DateNotation::MonthName ? month + " " + words_.ordinal(std::to_string(value.day)) : "the " + words_.ordinal(std::to_string(value.day)) + " of " + month) +
            (value.year ? " " + year : "");
    }
    std::string verbalize(const Time & value) const {
        std::string out = words_.integer(std::to_string(value.hour));
        if (value.notation == TimeNotation::Clock) {
            if (value.minute == 0 && !value.second) out += " o'clock";
            else out += " " + (value.minute < 10 ? std::string("oh ") : "") + words_.integer(std::to_string(value.minute));
        }
        if (value.second) out += " and " + words_.integer(std::to_string(*value.second)) + (*value.second == 1 ? " second" : " seconds");
        if (!value.meridiem.empty()) out += value.meridiem[0] == 'a' || value.meridiem[0] == 'A' ? " a m" : " p m";
        return out;
    }

    std::string field(const Number & value, std::string_view name) const {
        if (name == "integer") return value.integer;
        if (name == "fraction") return value.fraction;
        if (name == "reading") return value.reading == NumberReading::Cardinal ? "cardinal" : value.reading == NumberReading::Ordinal ? "ordinal" : "digits";
        if (name == "negative") return value.negative ? "true" : "false";
        if (name == "integer_words") return words_.integer(value.integer);
        if (name == "integer_year" || name == "integer_year_pairs") {
            const auto year = parse_integer_digits(value.integer);
            if (!year || *year > static_cast<uint64_t>(std::numeric_limits<int>::max()))
                throw std::out_of_range("English calendar field exceeds the supported integer range");
            return name == "integer_year" ? words_.year(static_cast<int>(*year)) : words_.year_pairs(static_cast<int>(*year));
        }
        throw std::invalid_argument("unknown number rendering field: " + std::string(name));
    }
    std::string field(const Time & value, std::string_view name) const {
        if (name == "hour") return std::to_string(value.hour);
        if (name == "minute") return std::to_string(value.minute);
        if (name == "second") return value.second ? std::to_string(*value.second) : "";
        if (name == "meridiem") return value.meridiem;
        if (name == "notation") return value.notation == TimeNotation::HourOnly ? "hour" : "clock";
        if (name == "meridiem_words") return value.meridiem.empty() ? "" : value.meridiem[0] == 'a' || value.meridiem[0] == 'A' ? "a m" : "p m";
        if (name == "hour_words") return words_.integer(std::to_string(value.hour));
        if (name == "minute_words") return words_.integer(std::to_string(value.minute));
        if (name == "minute_padded_words") return (value.minute < 10 ? std::string("oh ") : "") + words_.integer(std::to_string(value.minute));
        if (name == "second_words") return value.second ? words_.integer(std::to_string(*value.second)) : "";
        if (name == "second_nonzero_padded_words") return value.second && *value.second != 0 ? (*value.second < 10 ? std::string("oh ") : "") + words_.integer(std::to_string(*value.second)) : "";
        throw std::invalid_argument("unknown time rendering field: " + std::string(name));
    }
    std::string field(const Date & value, std::string_view name) const {
        if (name == "year") return std::to_string(value.year);
        if (name == "month") return std::to_string(value.month);
        if (name == "day") return std::to_string(value.day);
        if (name == "month_name") return months[value.month - 1];
        if (name == "month_lower") return engine::io::lowercase_ascii(months[value.month - 1]);
        if (name == "day_words") return words_.ordinal(std::to_string(value.day));
        if (name == "year_words") return options_.years == EnglishYearReading::Cardinal ? words_.integer(std::to_string(value.year)) : words_.year(value.year);
        throw std::invalid_argument("unknown date rendering field: " + std::string(name));
    }
    std::string field(const Money & value, std::string_view name) const {
        Number whole = value.amount;
        whole.fraction.clear();
        Number minor{value.amount.fraction.empty() ? "0" : value.amount.fraction.size() == 1 ? value.amount.fraction + "0" : value.amount.fraction, ""};
        if (name == "integer") return value.amount.integer;
        if (name == "fraction") return value.amount.fraction;
        if (name == "currency") return value.currency;
        if (name == "negative") return value.amount.negative ? "true" : "false";
        if (name == "scale") return value.scale;
        if (name == "major_words") return words_.number(whole);
        if (name == "minor_words") return words_.number(minor);
        if (name == "major_unit") return currency_name(value.currency) + (value.currency == "JPY" || value.currency == "CNY" || one(whole) ? "" : "s");
        if (name == "minor_unit") return value.currency == "GBP" ? (one(minor) ? "penny" : "pence") : (one(minor) ? "cent" : "cents");
        throw std::invalid_argument("unknown money rendering field: " + std::string(name));
    }

    EnglishOptions options_;
    EnglishNumberWords words_;
    RenderingRules number_rules_, time_rules_, date_rules_, money_rules_;
};

}  // namespace

Language english(EnglishOptions options) {
    NumericSyntax syntax;
    syntax.date_order = options.date_order;
    syntax.compounds = options.compounds;
    syntax.currencies = {{"$", "USD"}, {"USD", "USD"}, {"€", "EUR"}, {"EUR", "EUR"}, {"£", "GBP"}, {"GBP", "GBP"}, {"¥", "JPY"}, {"JPY", "JPY"}, {"CNY", "CNY"}};
    std::set<std::string> symbols;
    for (const auto & unit : options.units) {
        if (unit.symbol.empty() || unit.singular.empty() || unit.plural.empty() || !symbols.insert(unit.symbol).second)
            throw std::invalid_argument("English unit readings require unique symbols and nonempty singular/plural forms");
        syntax.units.emplace_back(unit.symbol, unit.symbol);
    }
    syntax.scales = {{"thousand","thousand"},{"million","million"},{"billion","billion"},{"trillion","trillion"}};
    syntax.ordinal_suffixes = {"st", "nd", "rd", "th"};
    syntax.duration_units = {{"h", "h"}, {"m", "min"}, {"min", "min"}, {"s", "s"}};
    // Supported semantic classes belong to the language pack. Mixed fractions
    // are explicit quantities, not context inference, so English reads them in
    // its full grammar as well as through a caller-supplied class selection.
    const auto classes = options.numeric_classes.value_or(std::vector<NumericClass>{
        NumericClass::Number, NumericClass::Ordinal, NumericClass::Fraction,
        NumericClass::MixedFraction, NumericClass::Date, NumericClass::Time,
        NumericClass::Duration, NumericClass::Money, NumericClass::Measurement,
        NumericClass::Telephone, NumericClass::Version});
    const auto enabled = [&](NumericClass kind) {
        return std::find(classes.begin(), classes.end(), kind) != classes.end();
    };
    const auto suffix_rule = scaled_number_rule("number.scale_suffix", 65, syntax, options.scale_suffixes, CaseMatch::Insensitive);
    Language language{"en", syntax_rules(syntax, classes, options.electronic), [reader = EnglishReader(options)](const Value & v, const Context & context) {
        auto out = reader.render(v, context);
        if (std::holds_alternative<Number>(v)) {
            const auto letter = [](char ch) { return (ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z'); };
            if (context.offset > 0 && letter(context.text[context.offset - 1])) out.insert(0, " ");
            if (context.offset + context.length < context.text.size() && letter(context.text[context.offset + context.length])) out += ' ';
        }
        return out;
    }};
    for (const auto * table : {&options.address_words, &options.address_symbols}) {
        std::set<std::string> keys;
        for (const auto & entry : *table) if (entry.first.empty() || !keys.insert(engine::io::lowercase_ascii(entry.first)).second)
            throw std::invalid_argument("English identifier readings require unique nonempty keys");
    }
    for (const auto & entry : options.address_symbols) {
        utf8proc_int32_t cp = 0;
        const auto width = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t *>(entry.first.data()),
            static_cast<utf8proc_ssize_t>(entry.first.size()), &cp);
        if (width < 0 || static_cast<size_t>(width) != entry.first.size())
            throw std::invalid_argument("English identifier symbols require single Unicode characters");
    }
    if (enabled(NumericClass::Number) && !options.scale_suffixes.empty()) language.rules.push_back(suffix_rule);
    if (enabled(NumericClass::Date)) {
        NamedDateSyntax dates;
        for (size_t i = 0; i < months.size(); ++i) dates.months.emplace_back(months[i], static_cast<int>(i + 1));
        // CLDR 48 technical forms plus prose spellings with a period.
        const std::pair<const char *, int> abbreviated[] = {{"Jan", 1}, {"Jan.", 1}, {"Feb", 2}, {"Feb.", 2},
            {"Mar", 3}, {"Mar.", 3}, {"Apr", 4}, {"Apr.", 4}, {"Jun", 6}, {"Jul", 7}, {"Aug", 8}, {"Aug.", 8},
            {"Sep", 9}, {"Sept", 9}, {"Sept.", 9}, {"Oct", 10}, {"Oct.", 10}, {"Nov", 11}, {"Nov.", 11}, {"Dec", 12}, {"Dec.", 12}};
        for (const auto & month : abbreviated) dates.months.emplace_back(month.first, month.second);
        dates.ordinal_suffix = [](int day) {
            return std::string(day >= 11 && day <= 13 ? "th" : day % 10 == 1 ? "st" : day % 10 == 2 ? "nd" : day % 10 == 3 ? "rd" : "th");
        };
        language.rules.push_back(named_date_rule("date.month_name", 80, std::move(dates)));
    }
    // A labeled version is explicit grammar. Reading an unlabeled dotted
    // sequence as a version remains a separately declared heuristic.
    if (enabled(NumericClass::Version)) {
        const auto base_version = std::find_if(language.rules.begin(), language.rules.end(), [](const Rule & rule) {
            return rule.name == "version";
        })->bind(UnicodeForm::Preserve);
        language.rules.push_back({"version.labeled", 50, [base_version](const Context & context) -> std::optional<Match> {
            size_t end = context.offset;
            while (end > 0 && (context.text[end - 1] == ' ' || context.text[end - 1] == '\t')) --end;
            size_t begin = end;
            while (begin > 0 && ((context.text[begin - 1] >= 'a' && context.text[begin - 1] <= 'z') ||
                (context.text[begin - 1] >= 'A' && context.text[begin - 1] <= 'Z'))) --begin;
            std::string label(context.text.substr(begin, end - begin));
            std::transform(label.begin(), label.end(), label.begin(), [](char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c + ('a' - 'A')) : c; });
            if (label != "version" && label != "ver" && label != "v") return std::nullopt;
            return base_version(context);
        }});
    }
    // Preserve ambiguous plural calendar periods rather than asserting a
    // seconds reading. A separated unit remains explicit; the opt-in calendar
    // interpretation below has higher priority than this preservation rule.
    if (enabled(NumericClass::Number)) language.rules.push_back({"number.calendar_period.preserve", 61,
        [syntax = NumericSyntax{}](const Context & context) -> std::optional<Match> {
            if (!word_boundary_before(context.text, context.offset)) return std::nullopt;
            const auto matched = recognize_number(context, syntax);
            if (!matched) return std::nullopt;
            const auto & number = std::get<Number>(matched->value);
            const auto end = context.offset + matched->length;
            if (number.integer.size() != 4 || number.integer.front() == '0' || number.integer.back() != '0' ||
                number.negative || !number.fraction.empty() ||
                context.text.substr(context.offset, matched->length).find_first_of("+-.,") != std::string_view::npos ||
                end == context.text.size() || context.text[end] != 's' || !word_boundary_after(context.text, end + 1)) return std::nullopt;
            return Match{matched->length + 1, Expansion{std::string(context.text.substr(context.offset, matched->length + 1))}};
        }});
    if (enabled(NumericClass::Number)) {
        language.rules.push_back(numeric_operator_rule("expression.comparison", 70,
            {{"<=", "is less than or equal to"}, {">=", "is greater than or equal to"},
             {"!=", "does not equal"}, {"=", "equals"}, {"<", "is less than"}, {">", "is greater than"}}, syntax));
        auto heart = regex_rule("emoticon.heart", 100, "<3", [comparison = language.rules.back().bind(UnicodeForm::Preserve)](const std::cmatch & match, const Context & context) -> std::optional<Value> {
            if (comparison(context)) return std::nullopt;
            const auto end = context.offset + static_cast<size_t>(match.length());
            if (!word_boundary_before(context.text, context.offset) || !word_boundary_after(context.text, end)) return std::nullopt;
            const auto number = recognize_number({context.text, context.offset + 1});
            if (!number || number->length != 1) return std::nullopt;
            return Protected{match.str()};
        });
        heart.phase = RulePhase::Protect;
        language.rules.push_back(std::move(heart));
    }
    // An attached s can mean seconds or a plural calendar period. The article
    // is contextual evidence, not proof: keep this outside explicit-only mode.
    if (enabled(NumericClass::Number)) language.rules.push_back({"number.calendar_period", 75,
        [words = EnglishNumberWords(options.numbers), syntax = NumericSyntax{}](const Context & context) -> std::optional<Match> {
            size_t before = context.offset;
            while (before > 0 && (context.text[before - 1] == ' ' || context.text[before - 1] == '\t')) --before;
            if (before == context.offset || before < 3 || !word_boundary_before(context.text, before - 3) ||
                engine::io::lowercase_ascii(context.text.substr(before - 3, 3)) != "the") return std::nullopt;
            const auto matched = recognize_number(context, syntax);
            if (!matched) return std::nullopt;
            const auto & year = std::get<Number>(matched->value);
            const auto end = context.offset + matched->length;
            if (year.integer.size() != 4 || !year.fraction.empty() || year.negative ||
                year.integer.front() == '0' || year.integer.back() != '0' ||
                context.text.substr(context.offset, matched->length).find_first_of("+-.,") != std::string_view::npos ||
                end == context.text.size() || context.text[end] != 's' || !word_boundary_after(context.text, end + 1)) return std::nullopt;
            auto reading = words.year(std::stoi(year.integer));
            if (reading.back() == 'y') reading.replace(reading.size() - 1, 1, "ies");
            else reading += 's';
            return Match{end + 1 - context.offset, Expansion{std::move(reading)}};
        }, RulePhase::Recognize, RuleBasis::ContextHeuristic});
    if (!options.abbreviations.empty()) language.rules.push_back(lexicon_rule("abbreviations", 100, options.abbreviations));
    if (options.contractions == ContractionReading::Expand) {
        auto contraction = regex_rule("contraction.is", 100,
            R"((what|where|who|which|how|t?here|it|s?he|that|this)'s)",
            [](const std::cmatch & m, const Context & context) -> std::optional<Value> {
                if (!word_boundary_before(context.text, context.offset) ||
                    !word_boundary_after(context.text, context.offset + static_cast<size_t>(m.length()))) return std::nullopt;
                return Expansion{m[1].str() + " is"};
            }, std::regex::ECMAScript | std::regex::icase);
        // Apostrophe-s can also mean has or mark possession. This is an
        // explicitly selected interpretation, not deterministic syntax.
        contraction.basis = RuleBasis::ContextHeuristic;
        language.rules.push_back(std::move(contraction));
    }
    if (options.symbols == SymbolReading::Verbalize) {
        const std::pair<const char *, const char *> symbols[] = {{"_"," underscore "},{"+"," plus "},{"="," equal sign "},
            {"*"," asterisk "},{"&"," and "},{"#"," hash "},{"%"," percent "},{"|"," vertical bar "},{"~"," tilde "}};
        for (const auto & entry : symbols) language.rules.push_back(literal_rule(std::string("symbol.") + entry.first, -10, entry.first, entry.second, WordBoundary::None));
    }
    if (options.punctuation == PunctuationStyle::Speech) {
        const std::pair<const char *, const char *> punctuation[] = {
            {"：",","},{"；",","},{";",","},{"，",","},{"。","."},{"！","!"},{"？","?"},{"·","-"},{"、",","},
            {"...","…"},{",,,","…"},{"，，，","…"},{"……","…"},{"“","'"},{"”","'"},{"\"","'"},{"‘","'"},{"’","'"},
            {"（","'"},{"）","'"},{"(","'"},{")","'"},{"《","'"},{"》","'"},{"【","'"},{"】","'"},{"[","'"},{"]","'"},
            {"—","-"},{"～","-"},{"~","-"},{"「","'"},{"」","'"},{":",","}};
        for (size_t i = 0; i < sizeof(punctuation) / sizeof(punctuation[0]); ++i) {
            language.rules.push_back(literal_rule("punctuation." + std::to_string(i), 10, punctuation[i].first, punctuation[i].second, WordBoundary::None));
        }
    }
    return language;
}

}  // namespace engine::text::normalization
