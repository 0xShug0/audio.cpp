#include "engine/framework/text/TN/rule_builders_internal.h"
#include "engine/framework/text/TN/language_pack.h"
#include "engine/framework/io/text.h"

#include <algorithm>
#include <stdexcept>
#include <type_traits>

namespace engine::text::normalization {
namespace {
struct FractionParts {
    Number numerator, denominator;
    std::optional<uint64_t> denominator_value;
    bool negative;
};
FractionParts fraction_parts(const Fraction & value) {
    FractionParts parts{value.numerator, value.denominator,
        parse_integer_digits(value.denominator.integer), value.numerator.negative != value.denominator.negative};
    parts.numerator.negative = parts.denominator.negative = false;
    if (parts.denominator_value && *parts.denominator_value == 0 &&
        parts.denominator.fraction.find_first_not_of('0') == std::string::npos)
        throw std::invalid_argument("fraction denominator cannot be zero");
    return parts;
}
}  // namespace

Language LanguagePack::build(std::unique_ptr<LanguagePack> pack) {
    auto grammar = pack->number_grammar();
    grammar.language = std::string(pack->tag());
    pack->numbers_.emplace(std::move(grammar), pack->large_numbers(), pack->fractional_zeros());
    pack->dates_ = pack->dates();
    if (pack->dates_ && !pack->dates_->patterns.empty()) pack->date_patterns_.emplace(pack->dates_->patterns);
    pack->times_ = pack->times();
    if (pack->times_) {
        pack->time_patterns_.emplace(pack->times_->patterns);
        pack->minute_patterns_.emplace(pack->times_->minute_patterns);
        pack->second_patterns_.emplace(pack->times_->second_patterns);
    }
    pack->fractions_ = pack->fractions();
    if (pack->fractions_ && !pack->fractions_->mixed_patterns.empty())
        pack->mixed_fraction_patterns_.emplace(pack->fractions_->mixed_patterns);
    pack->telephones_ = pack->telephones();
    pack->version_separator_ = pack->version_separator();
    pack->units_ = pack->units();
    pack->currencies_ = pack->currencies();
    auto syntax = pack->numeric_syntax();
    for (const auto & currency : pack->currencies_) {
        for (const auto & alias : currency.second.aliases)
            syntax.currencies.emplace_back(alias, currency.first);
        if (!currency.second.patterns.empty()) {
            if (!currency.second.read) throw std::invalid_argument("currency patterns require a native agreement reader");
            pack->money_patterns_.emplace(currency.first, RenderingRules(currency.second.patterns));
        }
    }
    for (const auto & unit : pack->units_) {
        if (unit.first.empty() || (unit.second.prefix.empty() && unit.second.suffix.empty()))
            throw std::invalid_argument("language unit vocabulary requires symbols and spoken affixes");
        if (std::none_of(syntax.units.begin(), syntax.units.end(), [&](const auto & entry) { return entry.first == unit.first; }))
            syntax.units.emplace_back(unit.first, unit.first);
    }
    auto classes = pack->numeric_classes();
    if (!classes) {
        classes = std::vector<NumericClass>{NumericClass::Number};
        if (pack->dates_) classes->push_back(NumericClass::Date);
        if (pack->times_) classes->push_back(NumericClass::Time);
        if (pack->fractions_) classes->push_back(NumericClass::Fraction);
        if (pack->mixed_fraction_patterns_) classes->push_back(NumericClass::MixedFraction);
        if (pack->telephones_) classes->push_back(NumericClass::Telephone);
        if (pack->version_separator_) classes->push_back(NumericClass::Version);
        if (!pack->units_.empty()) classes->push_back(NumericClass::Measurement);
        if (!pack->currencies_.empty()) classes->push_back(NumericClass::Money);
    }
    auto rules = syntax_rules(std::move(syntax), classes, pack->electronic_reading());
    auto abbreviations = pack->abbreviations();
    if (!abbreviations.entries.empty()) rules.push_back(internal::lexicon_rule("abbreviations", 100,
        std::move(abbreviations.entries), WordBoundary::Both, abbreviations.letter_case));
    if (!abbreviations.exact_entries.empty()) rules.push_back(internal::lexicon_rule("abbreviations.exact", 100,
        std::move(abbreviations.exact_entries), WordBoundary::Both, CaseMatch::Exact));
    if (pack->dates_ && std::find(classes->begin(), classes->end(), NumericClass::Date) != classes->end()) {
        auto recognition = pack->dates_->recognition;
        for (size_t i = 0; i < pack->dates_->months.size(); ++i)
            if (!pack->dates_->months[i].empty()) recognition.months.emplace_back(pack->dates_->months[i], static_cast<int>(i + 1));
        if (!recognition.months.empty()) rules.push_back(named_date_rule("date.month_name", 80, std::move(recognition)));
    }
    pack->add_rules(rules);
    const auto language_tag = std::string(pack->tag());
    std::shared_ptr<const LanguagePack> owned(std::move(pack));
    return {language_tag, std::move(rules), [owned = std::move(owned)](const Value & value, const Context & context) {
        return owned->format_output(value, owned->render(value, context), context);
    }};
}

NumericSyntax LanguagePack::numeric_syntax() const { return {}; }
std::optional<std::vector<NumericClass>> LanguagePack::numeric_classes() const { return std::nullopt; }
LargeNumberReading LanguagePack::large_numbers() const { return LargeNumberReading::Digits; }
FractionalZeros LanguagePack::fractional_zeros() const { return FractionalZeros::Preserve; }
ElectronicReading LanguagePack::electronic_reading() const { return ElectronicReading::Preserve; }
AbbreviationVocabulary LanguagePack::abbreviations() const { return {}; }
std::optional<DateVocabulary> LanguagePack::dates() const { return std::nullopt; }
std::optional<TimeVocabulary> LanguagePack::times() const { return std::nullopt; }
std::optional<FractionVocabulary> LanguagePack::fractions() const { return std::nullopt; }
std::optional<TelephoneVocabulary> LanguagePack::telephones() const { return std::nullopt; }
std::optional<std::string> LanguagePack::version_separator() const { return std::nullopt; }
std::map<std::string, UnitAffixes> LanguagePack::units() const { return {}; }
std::map<std::string, CurrencyVocabulary> LanguagePack::currencies() const { return {}; }
void LanguagePack::add_rules(std::vector<Rule> &) const {}
const NumberWords & LanguagePack::numbers() const { return *numbers_; }
std::string LanguagePack::format_output(const Value &, std::string output, const Context &) const { return output; }

std::string LanguagePack::render(const Value & value, const Context & context) const {
    return std::visit([&](const auto & item) -> std::string {
        using T = std::decay_t<decltype(item)>;
        if constexpr (std::is_same_v<T, Number>) return read_number(item, context);
        else if constexpr (std::is_same_v<T, AffixedNumber>) return read_affixed_number(item, context);
        else if constexpr (std::is_same_v<T, Identifier>) return read_identifier(item, context);
        else if constexpr (std::is_same_v<T, NumberRange>) return read_number_range(item, context);
        else if constexpr (std::is_same_v<T, QuantityRange>) return read_quantity_range(item, context);
        else if constexpr (std::is_same_v<T, Fraction>) return read_fraction(item, context);
        else if constexpr (std::is_same_v<T, MixedFraction>) return read_mixed_fraction(item, context);
        else if constexpr (std::is_same_v<T, Date>) return read_date(item, context);
        else if constexpr (std::is_same_v<T, Time>) return read_time(item, context);
        else if constexpr (std::is_same_v<T, Money>) return read_money(item, context);
        else if constexpr (std::is_same_v<T, Measurement>) return read_measurement(item, context);
        else if constexpr (std::is_same_v<T, Duration>) return read_duration(item, context);
        else if constexpr (std::is_same_v<T, Telephone>) return read_telephone(item, context);
        else if constexpr (std::is_same_v<T, Version>) return read_version(item, context);
        else if constexpr (std::is_same_v<T, Email>) return read_email(item, context);
        else if constexpr (std::is_same_v<T, Url>) return read_url(item, context);
        else return item.text;
    }, value);
}

std::string LanguagePack::read_scalar(const Number & value) const { return numbers().number(value); }
std::string LanguagePack::read_number(const Number & value, const Context &) const { return read_scalar(value); }
std::string LanguagePack::read_affixed_number(const AffixedNumber & value, const Context &) const { return value.prefix + read_scalar(value.number) + value.suffix; }
std::string LanguagePack::read_identifier(const Identifier & value, const Context &) const {
    std::string out;
    for (const auto & part : value.parts) {
        if (!out.empty()) out += ' ';
        if (const auto * number = std::get_if<Number>(&part)) out += read_scalar(*number);
        else if (const auto * word = std::get_if<IdentifierWord>(&part)) out += word->text;
        else throw std::invalid_argument("identifier requires an explicit symbol reading for " + std::string(tag()));
    }
    return out;
}
std::string LanguagePack::read_number_range(const NumberRange & value, const Context & context) const { return numbers()(value, context); }
std::string LanguagePack::read_quantity_range(const QuantityRange & value, const Context & context) const { return numbers()(value, context); }
std::string LanguagePack::read_fraction(const Fraction & value, const Context & context) const {
    if (!fractions_) return numbers()(value, context);
    auto parts = fraction_parts(value);
    const auto sign = parts.negative ? fractions_->negative_prefix : "";
    if (fractions_->denominator_noun && parts.denominator_value &&
        parts.numerator.fraction.empty() && parts.denominator.fraction.empty()) {
        if (const auto noun = fractions_->denominator_noun(*parts.denominator_value, parts.numerator)) {
            const auto & inflection = fractions_->numerator_inflection;
            if (inflection.grammatical_case) parts.numerator.inflection.grammatical_case = inflection.grammatical_case;
            if (inflection.gender) parts.numerator.inflection.gender = inflection.gender;
            if (inflection.use) parts.numerator.inflection.use = inflection.use;
            return sign + read_scalar(parts.numerator) + " " + *noun;
        }
    }
    const auto & first = fractions_->order == FractionOrder::DenominatorFirst ? parts.denominator : parts.numerator;
    const auto & last = fractions_->order == FractionOrder::DenominatorFirst ? parts.numerator : parts.denominator;
    return sign + read_scalar(first) + fractions_->separator + read_scalar(last);
}
std::string LanguagePack::read_mixed_fraction(const MixedFraction & value, const Context & context) const {
    if (!mixed_fraction_patterns_) return numbers()(value, context);
    fraction_parts(value.fraction);
    return mixed_fraction_patterns_->render([&](std::string_view field) -> std::string {
        if (field == "whole_words") return read_scalar(value.whole);
        if (field == "fraction_words") return read_fraction(value.fraction, context);
        throw std::invalid_argument("unknown mixed-fraction field: " + std::string(field));
    }, context);
}
std::string LanguagePack::read_time(const Time & value, const Context & context) const {
    if (!times_) return numbers()(value, context);
    const auto period = engine::io::lowercase_ascii(value.meridiem);
    int hour = value.hour;
    if (times_->hour_cycle == ClockHourCycle::TwentyFourHour && !period.empty()) {
        if (period != "am" && period != "pm") throw std::invalid_argument("unsupported clock period");
        hour = hour % 12 + (period == "pm" ? 12 : 0);
    }
    const auto numeral = [&](int number, const NumeralVocabulary & vocabulary) {
        const auto key = std::to_string(number);
        for (const auto & form : vocabulary.forms) if (form.first == key) return form.second;
        return read_scalar({key, "", false, vocabulary.reading, vocabulary.inflection});
    };
    RenderField field;
    const auto default_time = [&] {
        return numeral(hour, times_->hours) + times_->hour +
            field("minute_part") + field("second_part") +
            (value.meridiem.empty() || times_->hour_cycle == ClockHourCycle::TwentyFourHour ? "" : " " + value.meridiem);
    };
    field = [&](std::string_view name) -> std::string {
        if (name == "default") return default_time();
        if (name == "hour") return std::to_string(hour);
        if (name == "minute") return std::to_string(value.minute);
        if (name == "second") return value.second ? std::to_string(*value.second) : "";
        if (name == "notation") return value.notation == TimeNotation::HourOnly ? "hour" : "clock";
        if (name == "meridiem") return value.meridiem;
        if (name == "meridiem_words") {
            if (period.empty()) return "";
            for (const auto & entry : times_->periods) if (entry.first == period) return entry.second;
            throw std::invalid_argument("clock vocabulary has no period reading: " + value.meridiem);
        }
        if (name == "hour_words") return numeral(hour, times_->hours);
        if (name == "minute_words") return numeral(value.minute, times_->minutes);
        if (name == "second_words") return value.second ? numeral(*value.second, times_->seconds) : "";
        if (name == "hour_unit") return times_->hour;
        if (name == "minute_unit") return times_->minute;
        if (name == "second_unit") return times_->second;
        if (name == "minute_part") return !minute_patterns_->empty() ? minute_patterns_->render(field, context) :
            value.notation == TimeNotation::Clock ? numeral(value.minute, times_->minutes) + times_->minute : "";
        if (name == "second_part") return !second_patterns_->empty() ? second_patterns_->render(field, context) :
            value.second ? numeral(*value.second, times_->seconds) + times_->second : "";
        throw std::invalid_argument("unknown language-pack time field: " + std::string(name));
    };
    return time_patterns_->empty() ? default_time() : time_patterns_->render(field, context);
}
std::string LanguagePack::read_duration(const Duration & value, const Context & context) const { return numbers()(value, context); }
std::string LanguagePack::read_telephone(const Telephone & value, const Context & context) const {
    if (!telephones_) return numbers()(value, context);
    std::string out;
    for (const auto & group : value.groups) {
        if (!out.empty()) out += telephones_->separator;
        out += read_scalar({group, "", false, NumberReading::Digits});
    }
    if (value.international) out.insert(0, telephones_->international_prefix);
    return out;
}
std::string LanguagePack::read_version(const Version & value, const Context & context) const {
    if (!version_separator_) return numbers()(value, context);
    std::string out;
    for (const auto & part : value.components) {
        if (!out.empty()) out += *version_separator_;
        out += read_scalar({part, ""});
    }
    return out;
}
std::string LanguagePack::read_email(const Email & value, const Context & context) const { return numbers()(value, context); }
std::string LanguagePack::read_url(const Url & value, const Context & context) const { return numbers()(value, context); }

std::string LanguagePack::read_date(const Date & value, const Context & context) const {
    if (!dates_) return numbers()(value, context);
    if (!date_patterns_) throw std::logic_error("date vocabulary without patterns requires read_date override");
    if (!valid_date(value.year == 0 ? 2000 : value.year, value.month, value.day))
        throw std::invalid_argument("invalid calendar date for " + std::string(tag()));
    return date_patterns_->render([&](std::string_view field) -> std::string {
        if (field == "year") return std::to_string(value.year);
        if (field == "month") return std::to_string(value.month);
        if (field == "day") return std::to_string(value.day);
        if (field == "month_name") {
            const auto & name = dates_->months[static_cast<size_t>(value.month - 1)];
            if (name.empty()) throw std::invalid_argument("date vocabulary has no month name");
            return name;
        }
        Number number;
        if (field == "day_words") {
            for (const auto & entry : dates_->day_overrides) if (entry.first == std::to_string(value.day)) return entry.second;
            number = {std::to_string(value.day), "", false, dates_->day, dates_->day_inflection};
        } else if (field == "year_words") number = {std::to_string(value.year), "", false, dates_->year, dates_->year_inflection};
        else if (field == "month_words") number = {std::to_string(value.month), ""};
        else throw std::invalid_argument("unknown language-pack date field: " + std::string(field));
        return read_scalar(number);
    }, context);
}

std::string LanguagePack::read_measurement(const Measurement & value, const Context & context) const {
    const auto unit = units_.find(value.unit);
    if (unit == units_.end()) return numbers()(value, context);
    return unit->second.prefix + read_scalar(value.amount) + unit->second.suffix;
}
std::string LanguagePack::read_money(const Money & value, const Context & context) const {
    const auto currency = currencies_.find(value.currency);
    if (currency == currencies_.end() || !value.scale.empty()) return numbers()(value, context);
    const auto pattern = money_patterns_.find(value.currency);
    if (pattern == money_patterns_.end()) return currency->second.prefix + read_scalar(value.amount) + currency->second.suffix;
    const auto & vocabulary = currency->second;
    auto major = value.amount;
    major.fraction.clear();
    const auto read_minor = [&] {
        if (value.amount.fraction.size() > vocabulary.minor_digits)
            throw std::invalid_argument("currency minor-unit precision exceeded");
        Number number{value.amount.fraction, ""};
        number.integer.append(vocabulary.minor_digits - number.integer.size(), '0');
        // Both parts of one amount stand in the same case.
        number.inflection.grammatical_case = value.amount.inflection.grammatical_case;
        return number;
    };
    return pattern->second.render([&](std::string_view field) -> std::string {
        if (field == "amount_format") return value.amount.fraction.size() <= vocabulary.minor_digits ? "major_minor" : "decimal";
        if (field == "precision") return std::to_string(value.amount.fraction.size());
        if (field == "major") return major.integer;
        if (field == "minor") return read_minor().integer;
        if (field == "amount_words") return vocabulary.read(value.amount, CurrencyPart::Amount, numbers());
        if (field == "major_words") return vocabulary.read(major, CurrencyPart::Major, numbers());
        if (field == "minor_words") return vocabulary.read(read_minor(), CurrencyPart::Minor, numbers());
        throw std::invalid_argument("unknown currency field: " + std::string(field));
    }, context);
}

}  // namespace engine::text::normalization
