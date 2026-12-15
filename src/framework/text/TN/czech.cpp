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
class CzechPack final : public LanguagePack {
public:
    explicit CzechPack(CzechOptions options) : options_(std::move(options)) {}

protected:
    std::string_view tag() const override { return "cs"; }
    NumericSyntax numeric_syntax() const override {
        NumericSyntax syntax;
        syntax.decimal = ",";
        syntax.groupings = {" ", "\u00a0", "\u202f"};
        // A trailing period can mark an ordinal or end a sentence. Until that
        // context is supplied, do not silently reinterpret it as a cardinal.
        syntax.ordinal_suffixes = {"."};
        return syntax;
    }
    std::optional<std::vector<NumericClass>> numeric_classes() const override { return std::vector<NumericClass>{NumericClass::Integer}; }
    NumberGrammar number_grammar() const override {
        NumberGrammar grammar;
        grammar.cardinal = [](uint64_t value) { return cardinal(value); };
        grammar.inflected_cardinal = [](uint64_t value, const Inflection & form) {
            if (form.grammatical_case && *form.grammatical_case != GrammaticalCase::Nominative)
                throw std::invalid_argument("Czech numeral grammar currently supports nominative forms only");
            auto gender = form.gender;
            if (!gender && form.use == NumeralUse::Attributive) gender = GrammaticalGender::Masculine;
            return cardinal(value, gender);
        };
        grammar.default_inflection = options_.inflection;
        for (size_t i = 0; i < grammar.digits.size(); ++i) grammar.digits[i] = cardinal(i);
        grammar.negative = "minus";
        grammar.decimal = "čárka";
        return grammar;
    }
    LargeNumberReading large_numbers() const override { return options_.large; }
    AbbreviationVocabulary abbreviations() const override {
        return {{
        {"např.", "například"}, {"atd.", "a tak dále"}, {"apod.", "a podobně"},
        {"tj.", "to jest"}, {"tzn.", "to znamená"}
    }, CaseMatch::Insensitive};
    }

private:
    const CzechOptions options_;
    // Nominative, separated-word forms. Bare counting uses jedna/dva;
    // an explicitly supplied noun gender chooses jeden/jedna/jedno and dva/dvě.
    static std::string cardinal(uint64_t value, std::optional<GrammaticalGender> gender = std::nullopt) {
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
};
}  // namespace

Language czech(CzechOptions options) {
    return LanguagePack::build(std::make_unique<CzechPack>(std::move(options)));
}

}  // namespace engine::text::normalization
