#if defined(__FreeBSD__)
#include <sys/types.h>
#undef minor
#undef major
#endif
#include "engine/framework/text/TN/languages.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace engine::text::normalization {
namespace {
class DanishPack final : public LanguagePack {
protected:
    std::string_view tag() const override { return "da"; }
    NumericSyntax numeric_syntax() const override {
        NumericSyntax syntax; syntax.decimal = ","; syntax.groupings = {".", " ", "\u00a0", "\u202f"}; syntax.date_order = DateOrder::DayMonthYear;
        return syntax;
    }
    NumberGrammar number_grammar() const override {
        NumberGrammar grammar;
        grammar.cardinal = [](uint64_t value) { return cardinal(value); };
        for (size_t i = 0; i < grammar.digits.size(); ++i) grammar.digits[i] = cardinal(i);
        grammar.negative = "minus";
        grammar.decimal = "komma";
        return grammar;
    }
    LargeNumberReading large_numbers() const override { return LargeNumberReading::Error; }
    FractionalZeros fractional_zeros() const override { return FractionalZeros::TrimTrailing; }

private:
    // Units and inverted tens form compounds; larger groups have explicit scale
    // boundaries. Scale agreement must not depend on the spelling of a sub-group.
    static std::string cardinal(uint64_t n) {
        static constexpr const char * units[] = {"nul", "et", "to", "tre", "fire", "fem", "seks", "syv", "otte", "ni", "ti", "elleve", "tolv", "tretten", "fjorten", "femten", "seksten", "sytten", "atten", "nitten"};
        static constexpr const char * tens[] = {"", "", "tyve", "tredive", "fyrre", "halvtreds", "tres", "halvfjerds", "firs", "halvfems"};
        if (n < 20) return units[n];
        if (n < 100) return (n % 10 ? std::string(n % 10 == 1 ? "en" : units[n % 10]) + "og" : "") + tens[n / 10];
        if (n < 1000) return cardinal(n / 100) + " hundrede" + (n % 100 ? " og " + cardinal(n % 100) : "");
        if (n < 1000000) {
            auto out = cardinal(n / 1000) + " tusind";
            if (n % 1000) out += (n % 1000 < 100 ? " og " : " ") + cardinal(n % 1000);
            return out;
        }
        struct Scale { uint64_t value; const char * singular; const char * plural; };
        static constexpr std::array<Scale, 5> scales = {{{1000000000000000000ULL, "trillion", "trillioner"},
            {1000000000000000ULL, "billiard", "billiarder"}, {1000000000000ULL, "billion", "billioner"},
            {1000000000ULL, "milliard", "milliarder"}, {1000000ULL, "million", "millioner"}}};
        for (const auto & entry : scales) if (n >= entry.value) {
            const auto count = n / entry.value;
            return (count == 1 ? "en" : cardinal(count)) + std::string(" ") + (count == 1 ? entry.singular : entry.plural) +
                (n % entry.value ? (n % entry.value < 100 ? " og " : " ") + cardinal(n % entry.value) : "");
        }
        throw std::logic_error("Danish numeral scale is incomplete");
    }
};
}  // namespace

Language danish() {
    return LanguagePack::build(std::make_unique<DanishPack>());
}

}  // namespace engine::text::normalization
