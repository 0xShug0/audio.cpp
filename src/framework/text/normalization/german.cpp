#include "engine/framework/text/normalization/languages.h"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace engine::text::normalization {
namespace {
enum class OneForm { Standalone, Compound, Feminine };
constexpr const char * small[] = {"null", "eins", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun", "zehn", "elf", "zwölf", "dreizehn", "vierzehn", "fünfzehn", "sechzehn", "siebzehn", "achtzehn", "neunzehn"};
std::string cardinal(uint64_t n, OneForm one = OneForm::Standalone) {
    if (n == 1) return one == OneForm::Compound ? "ein" : one == OneForm::Feminine ? "eine" : "eins";
    if (n < 20) return small[n];
    if (n < 100) {
        static constexpr const char * tens[] = {"", "", "zwanzig", "dreißig", "vierzig", "fünfzig", "sechzig", "siebzig", "achtzig", "neunzig"};
        return (n % 10 ? cardinal(n % 10, OneForm::Compound) + "und" : "") + tens[n / 10];
    }
    if (n < 1000) return cardinal(n / 100, OneForm::Compound) + "hundert" + (n % 100 ? cardinal(n % 100, one) : "");
    if (n < 1000000) return cardinal(n / 1000, OneForm::Compound) + "tausend" + (n % 1000 ? cardinal(n % 1000, one) : "");
    struct Scale { uint64_t value; const char * singular; const char * plural; };
    static constexpr std::array<Scale, 5> scales = {{{1000000000000000000ULL, "Trillion", "Trillionen"},
        {1000000000000000ULL, "Billiarde", "Billiarden"}, {1000000000000ULL, "Billion", "Billionen"},
        {1000000000ULL, "Milliarde", "Milliarden"}, {1000000ULL, "Million", "Millionen"}}};
    for (const auto & scale : scales) if (n >= scale.value) {
        const auto count = n / scale.value;
        auto out = cardinal(count, OneForm::Feminine) + " " + (count == 1 ? scale.singular : scale.plural);
        if (n % scale.value) out += " " + cardinal(n % scale.value, one);
        return out;
    }
    throw std::logic_error("German numeral scale table is incomplete");
}
}  // namespace

Language german(GermanOptions options) {
    NumericSyntax syntax;
    syntax.decimal = ",";
    syntax.groupings = {"."};
    auto rules = syntax_rules(syntax, std::vector<NumericClass>{NumericClass::Number});
    // Standard written forms, not a model's phonetic/transliterated table.
    // Duden: Doktor, Professor and und so weiter. Fr./St. remain ambiguous.
    rules.push_back(lexicon_rule("abbreviations", 100, {
        {"Dr.", "Doktor"}, {"Prof.", "Professor"}, {"usw.", "und so weiter"}
    }));
    NumberGrammar grammar;
    grammar.language = "de";
    grammar.cardinal = [](uint64_t value) { return cardinal(value); };
    grammar.inflected_cardinal = [](uint64_t value, const Inflection & form) {
        if (form.grammatical_case && *form.grammatical_case != GrammaticalCase::Nominative)
            throw std::invalid_argument("German numeral grammar currently supports nominative forms only");
        if (form.use.value_or(NumeralUse::Standalone) == NumeralUse::Standalone) {
            if (form.gender) throw std::invalid_argument("German numeral gender requires attributive use");
            return cardinal(value);
        }
        return cardinal(value, form.gender.value_or(GrammaticalGender::Masculine) == GrammaticalGender::Feminine ?
            OneForm::Feminine : OneForm::Compound);
    };
    grammar.default_inflection = options.inflection;
    for (size_t i = 0; i < grammar.digits.size(); ++i) grammar.digits[i] = cardinal(i);
    grammar.negative = "minus";
    grammar.decimal = "Komma";
    return {"de", std::move(rules), NumberWords(std::move(grammar), options.large)};
}
}  // namespace engine::text::normalization
