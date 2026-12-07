#include "engine/framework/text/normalization/languages.h"

#include <array>
#include <stdexcept>

namespace engine::text::normalization {
namespace {

// Nominative, separated-word forms. Bare counting uses jedna/dva;
// an explicitly supplied noun gender chooses jeden/jedna/jedno and dva/dvě.
std::string cardinal(uint64_t value, std::optional<GrammaticalGender> gender = std::nullopt) {
    static constexpr const char * small[] = {"nula", "jedna", "dva", "tři", "čtyři", "pět", "šest", "sedm", "osm", "devět",
        "deset", "jedenáct", "dvanáct", "třináct", "čtrnáct", "patnáct", "šestnáct", "sedmnáct", "osmnáct", "devatenáct"};
    if (value == 1 && gender) return *gender == GrammaticalGender::Masculine ? "jeden" : *gender == GrammaticalGender::Neuter ? "jedno" : "jedna";
    if (value == 2 && gender && *gender != GrammaticalGender::Masculine) return "dvě";
    if (value < 20) return small[value];
    if (value < 100) {
        static constexpr const char * tens[] = {"", "", "dvacet", "třicet", "čtyřicet", "padesát", "šedesát", "sedmdesát", "osmdesát", "devadesát"};
        return std::string(tens[value / 10]) + (value % 10 ? " " + cardinal(value % 10, gender) : "");
    }
    if (value < 1000) {
        static constexpr const char * hundreds[] = {"", "sto", "dvě stě", "tři sta", "čtyři sta", "pět set", "šest set", "sedm set", "osm set", "devět set"};
        return std::string(hundreds[value / 100]) + (value % 100 ? " " + cardinal(value % 100, gender) : "");
    }
    struct Scale { uint64_t value; GrammaticalGender gender; const char * singular; const char * few; const char * plural; };
    static constexpr std::array<Scale, 6> scales = {{{1000000000000000000ULL, GrammaticalGender::Masculine, "trilion", "triliony", "trilionů"},
        {1000000000000000ULL, GrammaticalGender::Feminine, "biliarda", "biliardy", "biliard"},
        {1000000000000ULL, GrammaticalGender::Masculine, "bilion", "biliony", "bilionů"},
        {1000000000ULL, GrammaticalGender::Feminine, "miliarda", "miliardy", "miliard"},
        {1000000ULL, GrammaticalGender::Masculine, "milion", "miliony", "milionů"},
        {1000ULL, GrammaticalGender::Masculine, "tisíc", "tisíce", "tisíc"}}};
    for (const auto & scale : scales) if (value >= scale.value) {
        const auto count = value / scale.value;
        const auto noun = count == 1 ? scale.singular : count <= 4 ? scale.few : scale.plural;
        const auto head = count == 1 && scale.value == 1000 ? std::string() :
            cardinal(count, count <= 4 ? std::optional<GrammaticalGender>(scale.gender) : std::nullopt) + " ";
        return head + noun + (value % scale.value ? " " + cardinal(value % scale.value, gender) : "");
    }
    throw std::logic_error("Czech numeral scale table is incomplete");
}

}  // namespace

Language czech(CzechOptions options) {
    NumericSyntax syntax;
    syntax.decimal = ",";
    syntax.groupings = {" ", "\u00a0", "\u202f"};
    // A trailing period can mark an ordinal or end a sentence. Until that
    // context is supplied, do not silently reinterpret it as a cardinal.
    syntax.ordinal_suffixes = {"."};
    auto rules = syntax_rules(syntax, std::vector<NumericClass>{NumericClass::Integer});
    // UJC's standard prose abbreviations retain native spelling/diacritics.
    // Do not infer a personal title or grammatical gender from p./Ing.
    rules.push_back(lexicon_rule("abbreviations", 100, {
        {"např.", "například"}, {"atd.", "a tak dále"}, {"apod.", "a podobně"},
        {"tj.", "to jest"}, {"tzn.", "to znamená"}
    }));
    NumberGrammar grammar;
    grammar.language = "cs";
    grammar.cardinal = [](uint64_t value) { return cardinal(value); };
    grammar.inflected_cardinal = [](uint64_t value, const Inflection & form) {
        if (form.grammatical_case && *form.grammatical_case != GrammaticalCase::Nominative)
            throw std::invalid_argument("Czech numeral grammar currently supports nominative forms only");
        auto gender = form.gender;
        if (!gender && form.use == NumeralUse::Attributive) gender = GrammaticalGender::Masculine;
        return cardinal(value, gender);
    };
    grammar.default_inflection = options.inflection;
    for (size_t i = 0; i < grammar.digits.size(); ++i) grammar.digits[i] = cardinal(i);
    grammar.negative = "minus";
    grammar.decimal = "čárka";
    return {"cs", std::move(rules), NumberWords(std::move(grammar), options.large)};
}

}  // namespace engine::text::normalization
