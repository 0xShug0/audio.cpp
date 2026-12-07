#pragma once

#include "engine/framework/text/normalization/frontend.h"

#include <array>
#include <cstdint>
#include <optional>

namespace engine::text::normalization {

// Validates every digit even after overflow. nullopt denotes a valid integer
// outside uint64, allowing the language to apply its declared large-number policy.
std::optional<uint64_t> parse_integer_digits(std::string_view text);
// Canonical Latin uppercase Roman notation, values 1..3999. No inference about
// surrounding prose; noncanonical/unsupported notation returns nullopt.
std::optional<uint64_t> parse_roman_digits(std::string_view text);

enum class CompoundWordJoin { Space, Hyphen };
enum class ScaleWordJoin { Space, Comma };
enum class CardinalConjunction { None, And };
enum class FractionReading { OrdinalDenominator, CommonDenominator, Over };
enum class LargeNumberReading { Digits, Error };

enum class FractionalZeros { Preserve, TrimTrailing };
struct NumberGrammar {
    std::string language;
    std::array<std::string, 10> digits;
    std::string digit_separator = " ";
    std::function<std::string(uint64_t)> cardinal;
    std::function<std::string(uint64_t)> ordinal;
    // Optional magnitude reading for decimal cardinal morphology. Fractional
    // digits are validated and retain their declared precision; sign handling
    // stays shared. Without this callback, decimal separator + digits is used.
    std::function<std::string(uint64_t, std::string_view, const Inflection &)> decimal_cardinal;
    std::function<std::string(uint64_t, const Inflection &)> inflected_cardinal;
    std::function<std::string(uint64_t, const Inflection &)> inflected_ordinal;
    // Per-value dimensions override these defaults; digit readings do not
    // inherit grammatical context from cardinal/ordinal profiles.
    Inflection default_inflection;
    std::string negative;
    std::string decimal;
};

// Shared semantic reading. A language supplies morphology and digit words;
// sign, decimal precision, validation and range policies are handled here.
class NumberWords {
public:
    explicit NumberWords(NumberGrammar grammar, LargeNumberReading large = LargeNumberReading::Digits,
        FractionalZeros zeros = FractionalZeros::Preserve);
    std::string number(const Number & value) const;
    std::string digits(std::string_view text) const;
    // Usable directly as a Language verbalizer. Unsupported semantic classes
    // fail here; language packs do not duplicate this dispatch or reinterpret them.
    std::string operator()(const Value & value, const Context & context) const;
private:
    NumberGrammar grammar_;
    LargeNumberReading large_;
    FractionalZeros zeros_;
};

struct EnglishNumberFormat {
    CompoundWordJoin compounds = CompoundWordJoin::Space;
    ScaleWordJoin scales = ScaleWordJoin::Space;
    CardinalConjunction conjunction = CardinalConjunction::None;
    FractionReading fractions = FractionReading::OrdinalDenominator;
    LargeNumberReading large = LargeNumberReading::Digits;
};

// A pure numeral renderer. It consumes already-recognized digit strings, never
// runs text-normalization regexes, and never converts a quantity through float.
class EnglishNumberWords {
public:
    explicit EnglishNumberWords(EnglishNumberFormat format = {});
    std::string integer(std::string_view digits) const;
    std::string ordinal(std::string_view digits) const;
    std::string digits(std::string_view digits, std::string_view zero = "zero") const;
    std::string number(const Number & value) const;
    std::string fraction(const Fraction & value) const;
    std::string year(int value) const;
    std::string year_pairs(int value) const;

private:
    std::string cardinal(uint64_t value) const;
    std::string ordinal(uint64_t value) const;
    EnglishNumberFormat format_;
};

}  // namespace engine::text::normalization
