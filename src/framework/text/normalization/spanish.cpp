#include "engine/framework/text/normalization/languages.h"

#include <array>
#include <stdexcept>

namespace engine::text::normalization {
namespace {
enum class OneForm { Standalone, BeforeScale };
constexpr const char * small[] = {"cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve", "diez", "once", "doce", "trece", "catorce", "quince", "dieciséis", "diecisiete", "dieciocho", "diecinueve", "veinte", "veintiuno", "veintidós", "veintitrés", "veinticuatro", "veinticinco", "veintiséis", "veintisiete", "veintiocho", "veintinueve"};
std::string cardinal(uint64_t n, OneForm one = OneForm::Standalone) {
    if (one == OneForm::BeforeScale && n == 1) return "un";
    if (one == OneForm::BeforeScale && n == 21) return "veintiún";
    if (n < 30) return small[n];
    if (n < 100) {
        static constexpr const char * tens[] = {"", "", "", "treinta", "cuarenta", "cincuenta", "sesenta", "setenta", "ochenta", "noventa"};
        return std::string(tens[n / 10]) + (n % 10 ? " y " + cardinal(n % 10, one) : "");
    }
    if (n == 100) return "cien";
    if (n < 1000) {
        static constexpr const char * hundreds[] = {"", "ciento", "doscientos", "trescientos", "cuatrocientos", "quinientos", "seiscientos", "setecientos", "ochocientos", "novecientos"};
        return std::string(hundreds[n / 100]) + (n % 100 ? " " + cardinal(n % 100, one) : "");
    }
    if (n < 1000000) return (n / 1000 == 1 ? std::string("mil") : cardinal(n / 1000, OneForm::BeforeScale) + " mil") +
        (n % 1000 ? " " + cardinal(n % 1000, one) : "");
    struct Scale { uint64_t value; const char * singular; const char * plural; };
    static constexpr std::array<Scale, 3> scales = {{{1000000000000000000ULL, "trillón", "trillones"},
        {1000000000000ULL, "billón", "billones"}, {1000000ULL, "millón", "millones"}}};
    for (const auto & scale : scales) if (n >= scale.value) {
        const auto count = n / scale.value;
        auto out = cardinal(count, OneForm::BeforeScale) + " " + (count == 1 ? scale.singular : scale.plural);
        if (n % scale.value) out += " " + cardinal(n % scale.value, one);
        return out;
    }
    throw std::logic_error("Spanish numeral scale table is incomplete");
}
}

Language spanish(SpanishOptions options) {
    NumericSyntax syntax;
    syntax.decimal = ",";
    syntax.groupings = {"."};
    auto rules = syntax_rules(syntax, std::vector<NumericClass>{NumericClass::Number});
    rules.push_back(lexicon_rule("abbreviations", 100, {{"Sr.", "señor"}, {"Sra.", "señora"}, {"Srta.", "señorita"},
        {"Dr.", "doctor"}, {"Dra.", "doctora"}}, WordBoundary::Both, CaseMatch::Exact));
    NumberGrammar grammar;
    grammar.language = "es";
    grammar.cardinal = [](uint64_t value) { return cardinal(value); };
    for (size_t i = 0; i < grammar.digits.size(); ++i) grammar.digits[i] = cardinal(i);
    grammar.negative = "menos";
    grammar.decimal = "coma";
    return {"es", std::move(rules), NumberWords(std::move(grammar), options.large)};
}
}  // namespace engine::text::normalization
