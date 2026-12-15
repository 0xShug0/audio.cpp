#if defined(__FreeBSD__)
#include <sys/types.h>
#undef minor
#undef major
#endif
#include "engine/framework/text/TN/languages.h"

#include <array>
#include <stdexcept>

namespace engine::text::normalization {
namespace {
class SpanishPack final : public LanguagePack {
public:
    explicit SpanishPack(SpanishOptions options) : options_(std::move(options)) {}

protected:
    std::string_view tag() const override { return "es"; }
    NumericSyntax numeric_syntax() const override {
        NumericSyntax syntax;
        syntax.decimal = ",";
        syntax.date_order = DateOrder::DayMonthYear;
        syntax.groupings = {".", " ", "\u00a0", "\u202f"};
        return syntax;
    }
    std::optional<std::vector<NumericClass>> numeric_classes() const override {
        return options_.numeric_classes.value_or(std::vector<NumericClass>{NumericClass::Number, NumericClass::Date, NumericClass::Money, NumericClass::Time, NumericClass::Fraction, NumericClass::MixedFraction});
    }
    std::optional<DateVocabulary> dates() const override {
        DateVocabulary vocabulary;
        vocabulary.months = {"enero", "febrero", "marzo", "abril", "mayo", "junio",
            "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre"};
        vocabulary.recognition.order = DateOrder::DayMonthYear;
        vocabulary.recognition.day_month_words = {"de"};
        vocabulary.recognition.year_prefixes = {"de", "del"};
        vocabulary.recognition.year_separators = {DateYearSeparator::Whitespace};
        vocabulary.patterns = {{{{"year", "0"}}, "{day_words} de {month_name}"},
            {{}, "{day_words} de {month_name} de {year_words}"}};
        return vocabulary;
    }
    NumberGrammar number_grammar() const override {
        NumberGrammar grammar;
        grammar.cardinal = [](uint64_t value) { return cardinal(value); };
        grammar.inflected_cardinal = [](uint64_t value, const Inflection & form) {
            if (form.grammatical_case && *form.grammatical_case != GrammaticalCase::Nominative)
                throw std::invalid_argument("Spanish cardinal grammar has no case inflection");
            if (form.gender == GrammaticalGender::Neuter)
                throw std::invalid_argument("Spanish counted nouns require masculine or feminine gender");
            return cardinal(value, form.gender == GrammaticalGender::Feminine ? CountForm::Feminine :
                form.use == NumeralUse::Attributive ? CountForm::Masculine : CountForm::Standalone);
        };
        for (size_t i = 0; i < grammar.digits.size(); ++i) grammar.digits[i] = cardinal(i);
        grammar.negative = "menos";
        grammar.decimal = "coma";
        return grammar;
    }
    LargeNumberReading large_numbers() const override { return options_.large; }
    AbbreviationVocabulary abbreviations() const override {
        return {{{"Sr.", "señor"}, {"Sra.", "señora"}, {"Srta.", "señorita"},
        {"Dr.", "doctor"}, {"Dra.", "doctora"}}, CaseMatch::Exact};
    }

    std::optional<FractionVocabulary> fractions() const override {
        FractionVocabulary vocabulary{" sobre ", "menos "};
        vocabulary.numerator_inflection = {std::nullopt, GrammaticalGender::Masculine, NumeralUse::Attributive};
        vocabulary.denominator_noun = [](uint64_t denominator, const Number & numerator) -> std::optional<std::string> {
            static constexpr std::array<const char *, 9> nouns = {"medio", "tercio", "cuarto", "quinto", "sexto", "séptimo", "octavo", "noveno", "décimo"};
            if (denominator < 2 || denominator - 2 >= nouns.size()) return std::nullopt;
            return std::string(nouns[denominator - 2]) + (is_one(numerator) ? "" : "s");
        };
        vocabulary.mixed_patterns = {{{{"fraction_words", "un medio"}}, "{whole_words} y medio"},
            {{}, "{whole_words} y {fraction_words}"}};
        return vocabulary;
    }
    std::optional<TimeVocabulary> times() const override {
        TimeVocabulary vocabulary;
        vocabulary.hour_cycle = ClockHourCycle::TwentyFourHour;
        vocabulary.hours.inflection.gender = GrammaticalGender::Feminine;
        vocabulary.minutes.forms = {{"15", "cuarto"}, {"30", "media"}};
        vocabulary.patterns = {{{}, "{hour_words}{minute_part}{second_part}"}};
        vocabulary.minute_patterns = {{{{"minute", "0"}}, ""}, {{}, " y {minute_words}"}};
        vocabulary.second_patterns = {{{{"second", "|0"}}, ""},
            {{{"second", "1"}}, " y un segundo"}, {{}, " y {second_words} segundos"}};
        return vocabulary;
    }
    std::map<std::string, CurrencyVocabulary> currencies() const override {
        std::map<std::string, CurrencyVocabulary> vocabulary;
        for (const auto & currency : currencies_) {
            CurrencyVocabulary entry;
            entry.aliases = {currency.symbol, currency.code};
            if (std::string(currency.code) == "USD") entry.aliases.push_back("US$");
            entry.patterns = {{{{"amount_format", "decimal"}}, "{amount_words}"},
                {{{"minor", ".*[1-9].*"}}, "{major_words} con {minor_words}"}, {{}, "{major_words}"}};
            entry.read = [currency](const Number & value, CurrencyPart part, const NumberWords & words) {
                auto amount = value;
                if (part != CurrencyPart::Amount) {
                    amount.inflection.gender = part == CurrencyPart::Minor ? GrammaticalGender::Masculine : currency.gender;
                    amount.inflection.use = NumeralUse::Attributive;
                }
                const auto integer = parse_integer_digits(amount.integer);
                const bool scale_noun = part == CurrencyPart::Major && integer && *integer >= 1000000 && *integer % 1000000 == 0;
                const auto name = part == CurrencyPart::Minor ?
                    (is_one(amount) ? currency.minor_singular : currency.minor_plural) :
                    (is_one(amount) ? currency.singular : currency.plural);
                return words.number(amount) + (scale_noun ? " de " : " ") + name;
            };
            vocabulary.emplace(currency.code, std::move(entry));
        }
        return vocabulary;
    }

private:
    const SpanishOptions options_;
    enum class CountForm { Standalone, Masculine, Feminine };
    struct Currency {
        const char * symbol; const char * code;
        const char * singular; const char * plural;
        const char * minor_singular; const char * minor_plural;
        GrammaticalGender gender;
    };
    inline static constexpr Currency currencies_[] = {
        {"€", "EUR", "euro", "euros", "céntimo", "céntimos", GrammaticalGender::Masculine},
        {"$", "USD", "dólar", "dólares", "centavo", "centavos", GrammaticalGender::Masculine},
        {"£", "GBP", "libra", "libras", "penique", "peniques", GrammaticalGender::Feminine}
    };
    static bool is_one(const Number & value) {
        const auto integer = parse_integer_digits(value.integer);
        return integer && *integer == 1 && value.fraction.find_first_not_of('0') == std::string::npos;
    }
    inline static constexpr const char * small[] = {"cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve", "diez", "once", "doce", "trece", "catorce", "quince", "dieciséis", "diecisiete", "dieciocho", "diecinueve", "veinte", "veintiuno", "veintidós", "veintitrés", "veinticuatro", "veinticinco", "veintiséis", "veintisiete", "veintiocho", "veintinueve"};
    static std::string cardinal(uint64_t n, CountForm form = CountForm::Standalone) {
        if (form != CountForm::Standalone && n == 1) return form == CountForm::Feminine ? "una" : "un";
        if (form != CountForm::Standalone && n == 21) return form == CountForm::Feminine ? "veintiuna" : "veintiún";
        if (n < 30) return small[n];
        if (n < 100) {
            static constexpr const char * tens[] = {"", "", "", "treinta", "cuarenta", "cincuenta", "sesenta", "setenta", "ochenta", "noventa"};
            return std::string(tens[n / 10]) + (n % 10 ? " y " + cardinal(n % 10, form) : "");
        }
        if (n == 100) return "cien";
        if (n < 1000) {
            static constexpr const char * hundreds[] = {"", "ciento", "doscientos", "trescientos", "cuatrocientos", "quinientos", "seiscientos", "setecientos", "ochocientos", "novecientos"};
            static constexpr const char * feminine[] = {"", "ciento", "doscientas", "trescientas", "cuatrocientas", "quinientas", "seiscientas", "setecientas", "ochocientas", "novecientas"};
            return std::string((form == CountForm::Feminine ? feminine : hundreds)[n / 100]) + (n % 100 ? " " + cardinal(n % 100, form) : "");
        }
        if (n < 1000000) return (n / 1000 == 1 ? std::string("mil") : cardinal(n / 1000, form == CountForm::Feminine ? CountForm::Feminine : CountForm::Masculine) + " mil") +
            (n % 1000 ? " " + cardinal(n % 1000, form) : "");
        struct Scale { uint64_t value; const char * singular; const char * plural; };
        static constexpr std::array<Scale, 3> scales = {{{1000000000000000000ULL, "trillón", "trillones"},
            {1000000000000ULL, "billón", "billones"}, {1000000ULL, "millón", "millones"}}};
        for (const auto & scale : scales) if (n >= scale.value) {
            const auto count = n / scale.value;
            auto out = cardinal(count, CountForm::Masculine) + " " + (count == 1 ? scale.singular : scale.plural);
            if (n % scale.value) out += " " + cardinal(n % scale.value, form);
            return out;
        }
        throw std::logic_error("Spanish numeral scale table is incomplete");
    }
};
}  // namespace

Language spanish(SpanishOptions options) {
    return LanguagePack::build(std::make_unique<SpanishPack>(std::move(options)));
}

}  // namespace engine::text::normalization
