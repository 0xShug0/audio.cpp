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
class DutchPack final : public LanguagePack {
public:
    explicit DutchPack(DutchOptions options) : options_(std::move(options)) {}

protected:
    std::string_view tag() const override { return "nl"; }
    NumericSyntax numeric_syntax() const override {
        NumericSyntax syntax;
        syntax.decimal = ",";
        syntax.groupings = {".", " ", "\u00a0", "\u202f"};
        return syntax;
    }
    NumberGrammar number_grammar() const override {
        NumberGrammar grammar;
        grammar.cardinal = cardinal;
        for (size_t i = 0; i < grammar.digits.size(); ++i) grammar.digits[i] = cardinal(i);
        grammar.negative = "min";
        grammar.decimal = "komma";
        return grammar;
    }
    LargeNumberReading large_numbers() const override { return options_.large; }
    AbbreviationVocabulary abbreviations() const override {
        return {{{"dhr.", "de heer"}, {"mevr.", "mevrouw"}, {"mw.", "mevrouw"}}, CaseMatch::Insensitive};
    }

private:
    const DutchOptions options_;
    static std::string cardinal(uint64_t value) {
        static constexpr const char * small[] = {"nul", "een", "twee", "drie", "vier", "vijf", "zes", "zeven", "acht", "negen",
            "tien", "elf", "twaalf", "dertien", "veertien", "vijftien", "zestien", "zeventien", "achttien", "negentien"};
        if (value < 20) return small[value];
        if (value < 100) {
            static constexpr const char * tens[] = {"", "", "twintig", "dertig", "veertig", "vijftig", "zestig", "zeventig", "tachtig", "negentig"};
            const auto unit = value % 10;
            return (unit ? std::string(small[unit]) + (unit == 2 || unit == 3 ? "ën" : "en") : "") + tens[value / 10];
        }
        if (value < 1000) return (value / 100 == 1 ? std::string("honderd") : cardinal(value / 100) + "honderd") +
            (value % 100 ? cardinal(value % 100) : "");
        if (value < 1000000) return (value / 1000 == 1 ? std::string("duizend") : cardinal(value / 1000) + "duizend") +
            (value % 1000 ? " " + cardinal(value % 1000) : "");
        static constexpr std::array<std::pair<uint64_t, const char *>, 5> scales = {{{1000000000000000000ULL, "triljoen"},
            {1000000000000000ULL, "biljard"}, {1000000000000ULL, "biljoen"}, {1000000000ULL, "miljard"}, {1000000ULL, "miljoen"}}};
        for (const auto & scale : scales) if (value >= scale.first) {
            auto out = cardinal(value / scale.first) + " " + scale.second;
            if (value % scale.first) out += " " + cardinal(value % scale.first);
            return out;
        }
        throw std::logic_error("Dutch numeral scale table is incomplete");
    }
};
}  // namespace

Language dutch(DutchOptions options) {
    return LanguagePack::build(std::make_unique<DutchPack>(std::move(options)));
}

}  // namespace engine::text::normalization
