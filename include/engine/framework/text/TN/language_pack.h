#pragma once

#include "engine/framework/text/TN/number_words.h"
#include "engine/framework/text/TN/rendering.h"
#include "engine/framework/text/TN/rules.h"

#include <map>
#include <memory>

namespace engine::text::normalization {

struct UnitAffixes { std::string prefix; std::string suffix; };
struct AbbreviationVocabulary {
    Lexicon entries;
    CaseMatch letter_case = CaseMatch::Insensitive;
    Lexicon exact_entries = {};
};
struct DateVocabulary {
    std::array<std::string, 12> months;
    NamedDateSyntax recognition;
    NumberReading day = NumberReading::Cardinal;
    NumberReading year = NumberReading::Cardinal;
    Inflection day_inflection;
    Inflection year_inflection;
    Lexicon day_overrides;
    // Empty when the pack supplies its own read_date implementation.
    // Recognition vocabulary remains available without a generic renderer.
    std::vector<RenderingAlternative> patterns = {
        {{{"year", "0"}}, "{day_words} {month_name}"},
        {{}, "{day_words} {month_name} {year_words}"}
    };
};

struct TelephoneVocabulary {
    std::string separator;
    std::string international_prefix;
};

struct NumeralVocabulary {
    NumberReading reading = NumberReading::Cardinal;
    Inflection inflection = {};
    Lexicon forms = {};
};
enum class ClockHourCycle { Written, TwentyFourHour };
struct TimeVocabulary {
    std::string hour, minute, second;
    std::vector<RenderingAlternative> patterns;
    ClockHourCycle hour_cycle = ClockHourCycle::Written;
    NumeralVocabulary hours = {}, minutes = {}, seconds = {};
    Lexicon periods = {};
    std::vector<RenderingAlternative> minute_patterns = {}, second_patterns = {};
};
enum class FractionOrder { NumeratorFirst, DenominatorFirst };
struct FractionVocabulary {
    std::string separator;
    std::string negative_prefix;
    FractionOrder order = FractionOrder::NumeratorFirst;
    Inflection numerator_inflection = {};
    // A native noun, or no noun when the analytical reading is appropriate.
    std::function<std::optional<std::string>(uint64_t, const Number &)> denominator_noun = {};
    std::vector<RenderingAlternative> mixed_patterns = {};
};

enum class CurrencyPart { Amount, Major, Minor };
struct CurrencyVocabulary {
    std::string prefix, suffix;
    std::vector<std::string> aliases = {};
    unsigned minor_digits = 2;
    // Native number/noun agreement; component splitting stays shared.
    std::function<std::string(const Number &, CurrencyPart, const NumberWords &)> read = {};
    std::vector<RenderingAlternative> patterns = {};
};

// Implement the vocabulary/grammar hooks in a derived pack. build() owns the
// completed pack and assembles its rules and immutable readers once. No callback
// may outlive its pack, and normalization never rebuilds language data.
class LanguagePack {
public:
    virtual ~LanguagePack() = default;
    static Language build(std::unique_ptr<LanguagePack> pack);

protected:
    virtual std::string_view tag() const = 0;
    virtual NumberGrammar number_grammar() const = 0;
    virtual NumericSyntax numeric_syntax() const;
    // Absent infers numbers plus dates/units/currencies supplied as vocabulary.
    // An explicit list, including an empty list, selects exactly that grammar.
    virtual std::optional<std::vector<NumericClass>> numeric_classes() const;
    virtual LargeNumberReading large_numbers() const;
    virtual FractionalZeros fractional_zeros() const;
    virtual ElectronicReading electronic_reading() const;
    virtual AbbreviationVocabulary abbreviations() const;
    virtual std::optional<DateVocabulary> dates() const;
    virtual std::optional<TimeVocabulary> times() const;
    virtual std::optional<FractionVocabulary> fractions() const;
    virtual std::optional<TelephoneVocabulary> telephones() const;
    virtual std::optional<std::string> version_separator() const;
    virtual std::map<std::string, UnitAffixes> units() const;
    virtual std::map<std::string, CurrencyVocabulary> currencies() const;
    // Advanced native grammars only; common rules are already assembled.
    virtual void add_rules(std::vector<Rule> & rules) const;

    const NumberWords & numbers() const;
    // Scalar reading never infers surrounding context. read_number may add
    // native contextual interpretations, such as calendar years/classifiers.
    virtual std::string read_scalar(const Number &) const;
    virtual std::string read_number(const Number &, const Context &) const;
    virtual std::string read_affixed_number(const AffixedNumber &, const Context &) const;
    virtual std::string read_identifier(const Identifier &, const Context &) const;
    virtual std::string read_number_range(const NumberRange &, const Context &) const;
    virtual std::string read_quantity_range(const QuantityRange &, const Context &) const;
    virtual std::string read_fraction(const Fraction &, const Context &) const;
    virtual std::string read_mixed_fraction(const MixedFraction &, const Context &) const;
    virtual std::string read_date(const Date &, const Context &) const;
    virtual std::string read_time(const Time &, const Context &) const;
    virtual std::string read_money(const Money &, const Context &) const;
    virtual std::string read_measurement(const Measurement &, const Context &) const;
    virtual std::string read_duration(const Duration &, const Context &) const;
    virtual std::string read_telephone(const Telephone &, const Context &) const;
    virtual std::string read_version(const Version &, const Context &) const;
    virtual std::string read_email(const Email &, const Context &) const;
    virtual std::string read_url(const Url &, const Context &) const;
    virtual std::string format_output(const Value &, std::string output, const Context &) const;

private:
    std::string render(const Value &, const Context &) const;
    std::optional<NumberWords> numbers_;
    std::optional<DateVocabulary> dates_;
    std::optional<RenderingRules> date_patterns_;
    std::optional<TimeVocabulary> times_;
    std::optional<RenderingRules> time_patterns_;
    std::optional<RenderingRules> minute_patterns_, second_patterns_;
    std::optional<FractionVocabulary> fractions_;
    std::optional<RenderingRules> mixed_fraction_patterns_;
    std::optional<TelephoneVocabulary> telephones_;
    std::optional<std::string> version_separator_;
    std::map<std::string, UnitAffixes> units_;
    std::map<std::string, CurrencyVocabulary> currencies_;
    std::map<std::string, RenderingRules> money_patterns_;
};

}  // namespace engine::text::normalization
