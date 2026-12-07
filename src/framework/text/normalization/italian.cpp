#include "engine/framework/text/normalization/languages.h"

#include <stdexcept>

namespace engine::text::normalization {
namespace {
std::string cardinal(uint64_t value) {
    static constexpr const char * small[] = {"zero", "uno", "due", "tre", "quattro", "cinque", "sei", "sette", "otto", "nove",
        "dieci", "undici", "dodici", "tredici", "quattordici", "quindici", "sedici", "diciassette", "diciotto", "diciannove"};
    if (value < 20) return small[value];
    if (value < 100) {
        static constexpr const char * tens[] = {"", "", "venti", "trenta", "quaranta", "cinquanta", "sessanta", "settanta", "ottanta", "novanta"};
        std::string out = tens[value / 10];
        const auto unit = value % 10;
        if (unit == 1 || unit == 8) out.pop_back();
        return out + (unit == 3 ? "tré" : unit ? small[unit] : "");
    }
    if (value < 1000) {
        std::string out = (value / 100 == 1 ? std::string() : cardinal(value / 100)) + "cento";
        const auto remainder = value % 100;
        if (remainder == 8 || remainder / 10 == 8) out.pop_back();
        return out + (remainder == 3 ? "tré" : remainder ? cardinal(remainder) : "");
    }
    if (value < 1000000) {
        auto head = cardinal(value / 1000);
        // The accent belongs to a final tre, not an internal syllable.
        if (head.size() >= 4 && head.compare(head.size() - 4, 4, "tré") == 0) head.replace(head.size() - 4, 4, "tre");
        auto out = value / 1000 == 1 ? std::string("mille") : head + "mila";
        const auto remainder = value % 1000;
        return out + (remainder == 3 ? "tré" : remainder ? cardinal(remainder) : "");
    }
    // Use million and milliard throughout instead of ambiguous higher-scale names.
    const uint64_t scale = value >= 1000000000ULL ? 1000000000ULL : 1000000ULL;
    const auto count = value / scale;
    auto out = count == 1 ? std::string("un") : cardinal(count);
    out += scale == 1000000ULL ? (count == 1 ? " milione" : " milioni") : (count == 1 ? " miliardo" : " miliardi");
    if (value % scale) out += " e " + cardinal(value % scale);
    return out;
}
}

Language italian(ItalianOptions options) {
    NumericSyntax syntax;
    syntax.decimal = ",";
    syntax.groupings = {"."};
    auto rules = syntax_rules(syntax, std::vector<NumericClass>{NumericClass::Number});
    // Treccani's standard contracted/feminine forms. sig.ra has no extra
    // trailing dot; do not inherit the model converter's sig.ra. spelling.
    rules.push_back(lexicon_rule("abbreviations", 100, {
        {"sig.ra", "signora"}, {"sig.na", "signorina"},
        {"dott.ssa", "dottoressa"}, {"prof.ssa", "professoressa"},
        {"ecc.", "eccetera"}
    }));
    NumberGrammar grammar;
    grammar.language = "it";
    grammar.cardinal = cardinal;
    for (size_t i = 0; i < grammar.digits.size(); ++i) grammar.digits[i] = cardinal(i);
    grammar.negative = "meno";
    grammar.decimal = "virgola";
    return {"it", std::move(rules), NumberWords(std::move(grammar), options.large)};
}
}  // namespace engine::text::normalization
