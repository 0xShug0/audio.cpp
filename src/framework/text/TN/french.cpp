#if defined(__FreeBSD__)
#include <sys/types.h>
#undef minor
#undef major
#endif
#include "engine/framework/text/TN/rule_builders_internal.h"
#include "engine/framework/text/TN/languages.h"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace engine::text::normalization {
namespace {
class FrenchPack final : public LanguagePack {
public:
    explicit FrenchPack(FrenchOptions options) : options_(std::move(options)) {}

protected:
    std::string_view tag() const override { return "fr"; }
    NumericSyntax numeric_syntax() const override {
        NumericSyntax syntax;
        syntax.decimal = ",";
        syntax.groupings = {" ", "\u00a0", "\u202f"};
        syntax.ordinal_suffixes = {"e"};
        syntax.date_order = options_.date_order;
        return syntax;
    }
    std::optional<std::vector<NumericClass>> numeric_classes() const override {
        return options_.numeric_classes.value_or(
            std::vector<NumericClass>{NumericClass::Number, NumericClass::Ordinal, NumericClass::Date, NumericClass::Fraction, NumericClass::MixedFraction});
    }
    NumberGrammar number_grammar() const override {
        NumberGrammar grammar;
        grammar.cardinal = [](uint64_t value) { return cardinal(value); };
        grammar.ordinal = [](uint64_t value) { return ordinal(value); };
        grammar.inflected_cardinal = [](uint64_t value, const Inflection & form) { return inflected_number(value, form, NumberReading::Cardinal); };
        grammar.inflected_ordinal = [](uint64_t value, const Inflection & form) { return inflected_number(value, form, NumberReading::Ordinal); };
        for (size_t i = 0; i < grammar.digits.size(); ++i) grammar.digits[i] = cardinal(i);
        grammar.negative = "moins";
        grammar.decimal = "virgule";
        return grammar;
    }
    std::optional<FractionVocabulary> fractions() const override {
        FractionVocabulary vocabulary{" sur ", "moins "};
        vocabulary.denominator_noun = [](uint64_t denominator, const Number & numerator) -> std::optional<std::string> {
            const auto count = parse_integer_digits(numerator.integer);
            const bool plural = !count || *count > 1;
            std::string noun;
            switch (denominator) {
                case 1: noun = "entier"; break;
                case 2: noun = "demi"; break;
                case 3: noun = "tiers"; break;
                case 4: noun = "quart"; break;
                default: noun = ordinal(denominator); break;
            }
            if (plural && denominator != 3) noun += 's';
            return noun;
        };
        vocabulary.mixed_patterns = {{{}, "{whole_words} et {fraction_words}"}};
        return vocabulary;
    }
    LargeNumberReading large_numbers() const override { return options_.large; }
    AbbreviationVocabulary abbreviations() const override {
        return {{{"M.", "monsieur"}, {"Mme", "madame"}, {"Mme.", "madame"},
            {"Mlle", "mademoiselle"}, {"Mlle.", "mademoiselle"}, {"Mmes", "mesdames"},
            {"Mlles", "mesdemoiselles"}}, CaseMatch::Exact};
    }
    std::optional<DateVocabulary> dates() const override {
        DateVocabulary vocabulary;
        vocabulary.months = {"janvier", "février", "mars", "avril", "mai", "juin",
    "juillet", "août", "septembre", "octobre", "novembre", "décembre"};
        vocabulary.recognition.order = DateOrder::DayMonthYear;
        vocabulary.recognition.year_separators = {DateYearSeparator::Whitespace, DateYearSeparator::Comma};
        vocabulary.recognition.months = {{"janv.", 1}, {"févr.", 2}, {"avr.", 4}, {"juil.", 7},
            {"juill.", 7}, {"sept.", 9}, {"oct.", 10}, {"nov.", 11}, {"déc.", 12}};
        vocabulary.recognition.ordinal_suffix = [](int day) { return day == 1 ? std::string("er") : std::string(); };
        vocabulary.day_overrides = {{"1", "premier"}};
        return vocabulary;
    }
    void add_rules(std::vector<Rule> & rules) const override {
        const auto classes = *numeric_classes();
        if (std::find(classes.begin(), classes.end(), NumericClass::Ordinal) != classes.end())
            rules.push_back(internal::lexicon_rule("ordinal.irregular", 30,
                {{"1er", "premier"}, {"1re", "première"}, {"2d", "second"}, {"2de", "seconde"}}));
    }

private:
    const FrenchOptions options_;
    // Metropolitan French, traditional hyphenation. Vingt/cent lose their plural
    // before mille, but not before the nouns million, milliard, etc.
    // References: Academie francaise, Questions de langue / Nombres; dictionnaire
    // entry quatre-vingts. Language-specific morphology stays out of recognition.
    enum class Position { Final, BeforeThousand };

    inline static constexpr const char * small[] = {"zéro", "un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf", "dix", "onze", "douze", "treize", "quatorze", "quinze", "seize"};
    inline static constexpr std::array<std::pair<uint64_t, const char *>, 6> scales = {{{1000000000000000000ULL, "trillion"},
        {1000000000000000ULL, "billiard"}, {1000000000000ULL, "billion"}, {1000000000ULL, "milliard"}, {1000000ULL, "million"}, {1000ULL, "mille"}}};
    static std::string cardinal(uint64_t n, Position position = Position::Final) {
        if (n < 17) return small[n];
        if (n < 20) return "dix-" + std::string(small[n - 10]);
        if (n < 70) {
            static constexpr const char * tens[] = {"", "", "vingt", "trente", "quarante", "cinquante", "soixante"};
            return std::string(tens[n / 10]) + (n % 10 == 0 ? "" : n % 10 == 1 ? " et un" : "-" + cardinal(n % 10));
        }
        if (n < 80) return std::string("soixante") + (n == 71 ? " et " : "-") + cardinal(n - 60);
        if (n == 80) return position == Position::Final ? "quatre-vingts" : "quatre-vingt";
        if (n < 100) return "quatre-vingt-" + cardinal(n - 80);
        if (n < 1000) {
            std::string out = n / 100 == 1 ? "cent" : cardinal(n / 100) + " cent";
            if (n % 100) out += " " + cardinal(n % 100, position);
            else if (n / 100 > 1 && position == Position::Final) out += 's';
            return out;
        }
        for (const auto & scale : scales) if (n >= scale.first) {
            const auto count = n / scale.first;
            std::string out;
            if (scale.first == 1000) out = count == 1 ? "mille" : cardinal(count, Position::BeforeThousand) + " mille";
            else out = cardinal(count) + " " + scale.second + (count > 1 ? "s" : "");
            if (n % scale.first) out += " " + cardinal(n % scale.first, position);
            return out;
        }
        throw std::logic_error("French numeral scale table is incomplete");
    }

    static std::string ordinal(uint64_t n, bool standalone = true) {
        if (n == 1) return standalone ? "premier" : "unième";
        for (const auto & scale : scales) if (n >= scale.first) {
            const auto remainder = n % scale.first;
            if (remainder) return cardinal(n - remainder) + " " + ordinal(remainder, false);
            auto name = std::string(scale.second);
            if (name.back() == 'e') name.pop_back();
            return (scale.first == 1000 && n == 1000 ? "" : cardinal(n / scale.first, Position::BeforeThousand) + " ") + name + "ième";
        }
        auto stem = cardinal(n);
        // Only the final component changes; the lexical s in trois is retained.
        if (stem.back() == 's' && (n % 100 == 80 || n % 100 == 0)) stem.pop_back();
        if (stem.back() == 'e') stem.pop_back();
        else if (stem.back() == 'f') stem.back() = 'v';
        else if (stem.back() == 'q') stem += 'u';
        return stem + "ième";
    }
    static std::string inflected_number(uint64_t value, const Inflection & form, NumberReading reading) {
        if (form.grammatical_case && form.grammatical_case != GrammaticalCase::Nominative)
            throw std::invalid_argument("French numerals do not define the requested grammatical case");
        if (form.gender && form.gender != GrammaticalGender::Masculine && form.gender != GrammaticalGender::Feminine)
            throw std::invalid_argument("French numerals require masculine or feminine gender");
        const bool feminine = form.gender == GrammaticalGender::Feminine;
        if (reading == NumberReading::Ordinal)
            return feminine && value == 1 ? "première" : ordinal(value);
        auto out = cardinal(value);
        // Only the terminal un agrees with the counted noun. Coefficients before
        // mille/million remain masculine: vingt et un mille, not vingt et une mille.
        if (feminine && value % 10 == 1 && value % 100 != 11 && out.size() >= 2 &&
            out.compare(out.size() - 2, 2, "un") == 0) out += 'e';
        return out;
    }
};
}  // namespace

Language french(FrenchOptions options) {
    return LanguagePack::build(std::make_unique<FrenchPack>(std::move(options)));
}

}  // namespace engine::text::normalization
