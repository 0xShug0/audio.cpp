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
class HungarianPack final : public LanguagePack {
public:
    explicit HungarianPack(HungarianOptions options) : options_(std::move(options)) {}

protected:
    std::string_view tag() const override { return "hu"; }
    NumericSyntax numeric_syntax() const override {
        NumericSyntax syntax;
        syntax.decimal = ",";
        syntax.groupings = {" ", "\u00a0", "\u202f"};
        return syntax;
    }
    NumberGrammar number_grammar() const override {
        NumberGrammar grammar;
        grammar.cardinal = [](uint64_t value) { return cardinal(value); };
        grammar.inflected_cardinal = [](uint64_t value, const Inflection & form) {
            if (form.gender || (form.grammatical_case && *form.grammatical_case != GrammaticalCase::Nominative))
                throw std::invalid_argument("Hungarian numeral grammar supports nominative use, not gender or case inflection");
            return cardinal(value, form.use.value_or(NumeralUse::Standalone) == NumeralUse::Attributive);
        };
        grammar.default_inflection = options_.inflection;
        for (size_t i = 0; i < grammar.digits.size(); ++i) grammar.digits[i] = cardinal(i);
        grammar.negative = "mínusz";
        grammar.decimal = "vessző";
        return grammar;
    }
    LargeNumberReading large_numbers() const override { return options_.large; }

private:
    const HungarianOptions options_;
    // AkH. 12, 291: join through 2000; above that, separate nonzero
    // three-digit groups. Coefficients use két, terminal numerals use kettő.
    static std::string cardinal(uint64_t value, bool attributive = false) {
        static constexpr const char * small[] = {"nulla", "egy", "kettő", "három", "négy", "öt", "hat", "hét", "nyolc", "kilenc"};
        if (value < 10) return value == 2 && attributive ? "két" : small[value];
        if (value == 10) return "tíz";
        if (value < 20) return "tizen" + cardinal(value - 10, attributive);
        if (value == 20) return "húsz";
        if (value < 30) return "huszon" + cardinal(value - 20, attributive);
        if (value < 100) {
            static constexpr const char * tens[] = {"", "", "", "harminc", "negyven", "ötven", "hatvan", "hetven", "nyolcvan", "kilencven"};
            return std::string(tens[value / 10]) + (value % 10 ? cardinal(value % 10, attributive) : "");
        }
        if (value < 1000) return (value / 100 == 1 ? "" : cardinal(value / 100, true)) + std::string("száz") +
            (value % 100 ? cardinal(value % 100, attributive) : "");

        static constexpr std::array<std::pair<uint64_t, const char *>, 6> scales = {{{1000000000000000000ULL, "trillió"},
            {1000000000000000ULL, "billiárd"}, {1000000000000ULL, "billió"},
            {1000000000ULL, "milliárd"}, {1000000ULL, "millió"}, {1000ULL, "ezer"}}};
        const std::string separator = value > 2000 ? "-" : "";
        std::string out;
        for (const auto & scale : scales) if (value >= scale.first) {
            if (!out.empty()) out += separator;
            const auto count = value / scale.first;
            if (count != 1 || scale.first != 1000) out += cardinal(count, true);
            out += scale.second;
            value %= scale.first;
        }
        if (value) out += separator + cardinal(value, attributive);
        return out;
    }
};
}  // namespace

Language hungarian(HungarianOptions options) {
    return LanguagePack::build(std::make_unique<HungarianPack>(std::move(options)));
}

}  // namespace engine::text::normalization
