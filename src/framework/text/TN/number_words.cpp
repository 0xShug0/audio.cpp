#if defined(__FreeBSD__)
#include <sys/types.h>
#undef minor
#undef major
#endif
#include "engine/framework/text/TN/number_words.h"

#include <array>
#include <limits>
#include <stdexcept>

namespace engine::text::normalization {
namespace {
constexpr const char * small[] = {"zero","one","two","three","four","five","six","seven","eight","nine",
    "ten","eleven","twelve","thirteen","fourteen","fifteen","sixteen","seventeen","eighteen","nineteen"};
constexpr const char * tens[] = {"","","twenty","thirty","forty","fifty","sixty","seventy","eighty","ninety"};
constexpr std::array<std::pair<uint64_t, const char *>, 6> scales = {{{1000000000000000000ULL,"quintillion"},
    {1000000000000000ULL,"quadrillion"},{1000000000000ULL,"trillion"},{1000000000ULL,"billion"},{1000000ULL,"million"},{1000ULL,"thousand"}}};
constexpr const char * ordinals[] = {"zeroth","first","second","third","fourth","fifth","sixth","seventh","eighth","ninth",
    "tenth","eleventh","twelfth","thirteenth","fourteenth","fifteenth","sixteenth","seventeenth","eighteenth","nineteenth"};
constexpr const char * ordinal_tens[] = {"","","twentieth","thirtieth","fortieth","fiftieth","sixtieth","seventieth","eightieth","ninetieth"};
}  // namespace

EnglishNumberWords::EnglishNumberWords(EnglishNumberFormat format) : format_(format) {}

std::optional<uint64_t> parse_integer_digits(std::string_view text) {
    if (text.empty()) throw std::invalid_argument("numeral cannot be empty");
    uint64_t result = 0;
    bool overflow = false;
    for (const char c : text) {
        if (c < '0' || c > '9') throw std::invalid_argument("numeral contains a non-digit");
        const auto d = static_cast<uint64_t>(c - '0');
        if (overflow || result > (std::numeric_limits<uint64_t>::max() - d) / 10) overflow = true;
        else result = result * 10 + d;
    }
    return overflow ? std::nullopt : std::optional<uint64_t>(result);
}

std::optional<uint64_t> parse_roman_digits(std::string_view text) {
    if (text.empty() || text.size() > 15) return std::nullopt;
    uint64_t value = 0;
    size_t pos = 0;
    for (size_t count = 0; count < 3 && pos < text.size() && text[pos] == 'M'; ++count, ++pos) value += 1000;
    struct Place { char one; char five; char ten; uint64_t value; };
    constexpr std::array<Place, 3> places = {{{'C', 'D', 'M', 100}, {'X', 'L', 'C', 10}, {'I', 'V', 'X', 1}}};
    for (const auto & place : places) {
        if (pos == text.size()) break;
        if (pos + 1 < text.size() && text[pos] == place.one && (text[pos + 1] == place.five || text[pos + 1] == place.ten)) {
            value += (text[pos + 1] == place.five ? 4 : 9) * place.value;
            pos += 2;
            continue;
        }
        if (text[pos] == place.five) { value += 5 * place.value; ++pos; }
        for (size_t count = 0; count < 3 && pos < text.size() && text[pos] == place.one; ++count, ++pos) value += place.value;
    }
    return pos == text.size() ? std::optional<uint64_t>(value) : std::nullopt;
}

NumberWords::NumberWords(NumberGrammar grammar, LargeNumberReading large, FractionalZeros zeros)
    : grammar_(std::move(grammar)), large_(large), zeros_(zeros) {
    if (grammar_.language.empty() || !grammar_.cardinal || grammar_.negative.empty() || grammar_.decimal.empty())
        throw std::invalid_argument("number grammar requires language, cardinal, sign and decimal readings");
    for (const auto & digit : grammar_.digits) if (digit.empty()) throw std::invalid_argument("number grammar requires ten digit readings");
}

std::string NumberWords::digits(std::string_view text) const {
    if (text.empty()) throw std::invalid_argument("empty digit sequence for " + grammar_.language);
    std::string out;
    for (const char c : text) {
        if (c < '0' || c > '9') throw std::invalid_argument("invalid digit sequence for " + grammar_.language);
        if (!out.empty()) out += grammar_.digit_separator;
        out += grammar_.digits[static_cast<size_t>(c - '0')];
    }
    return out;
}

std::string NumberWords::number(const Number & value) const {
    if (value.reading == NumberReading::Ordinal && !value.fraction.empty())
        throw std::invalid_argument("ordinal reading requires an integer for " + grammar_.language);
    if (!value.fraction.empty()) parse_integer_digits(value.fraction);
    std::string_view fraction = value.fraction;
    if (zeros_ == FractionalZeros::TrimTrailing)
        while (!fraction.empty() && fraction.back() == '0') fraction.remove_suffix(1);
    const auto integer = parse_integer_digits(value.integer);
    auto form = value.reading == NumberReading::Digits ? Inflection{} : grammar_.default_inflection;
    if (value.inflection.grammatical_case) form.grammatical_case = value.inflection.grammatical_case;
    if (value.inflection.gender) form.gender = value.inflection.gender;
    if (value.inflection.use) form.use = value.inflection.use;
    if (value.reading == NumberReading::Cardinal && integer && !fraction.empty() && grammar_.decimal_cardinal)
        return (value.negative ? grammar_.negative + " " : "") + grammar_.decimal_cardinal(*integer, fraction, form);
    if (!form.empty()) {
        if (value.reading == NumberReading::Digits || !value.fraction.empty()) throw std::invalid_argument("inflection requires an integer reading for " + grammar_.language);
        const auto & render = value.reading == NumberReading::Ordinal ? grammar_.inflected_ordinal : grammar_.inflected_cardinal;
        if (!render) throw std::invalid_argument("inflected reading is not defined for " + grammar_.language);
        if (!integer) throw std::out_of_range("inflected integer exceeds uint64 for " + grammar_.language);
        return (value.negative ? grammar_.negative + " " : "") + render(*integer, form);
    }
    if (value.reading == NumberReading::Ordinal && !grammar_.ordinal)
        throw std::invalid_argument("ordinal reading is not defined for " + grammar_.language);
    std::string out = value.negative ? grammar_.negative + " " : "";
    if (value.reading == NumberReading::Digits) out += digits(value.integer);
    else if (integer) out += value.reading == NumberReading::Ordinal ? grammar_.ordinal(*integer) : grammar_.cardinal(*integer);
    else if (large_ == LargeNumberReading::Digits) out += digits(value.integer);
    else throw std::out_of_range("cardinal exceeds uint64 for " + grammar_.language);
    if (!fraction.empty()) out += " " + grammar_.decimal + " " + digits(fraction);
    return out;
}

std::string NumberWords::operator()(const Value & value, const Context &) const {
    if (const auto * number_value = std::get_if<Number>(&value)) return number(*number_value);
    if (const auto * affixed = std::get_if<AffixedNumber>(&value)) return affixed->prefix + number(affixed->number) + affixed->suffix;
    if (const auto * identifier = std::get_if<Identifier>(&value)) {
        std::string out;
        for (const auto & part : identifier->parts) {
            if (!out.empty()) out += ' ';
            if (const auto * numeric = std::get_if<Number>(&part)) out += number(*numeric);
            else if (const auto * word = std::get_if<IdentifierWord>(&part)) out += word->text;
            else throw std::invalid_argument("number grammar for " + grammar_.language + " requires an explicit identifier symbol reading");
        }
        return out;
    }
    if (const auto * expansion = std::get_if<Expansion>(&value)) return expansion->text;
    throw std::invalid_argument("number grammar for " + grammar_.language + " has no renderer for the requested semantic class");
}

std::string EnglishNumberWords::digits(std::string_view text, std::string_view zero) const {
    std::string out;
    for (const char c : text) {
        if (c < '0' || c > '9') throw std::invalid_argument("English digit reading contains a non-digit");
        if (!out.empty()) out += ' ';
        out += c == '0' ? std::string(zero) : small[c - '0'];
    }
    return out;
}

std::string EnglishNumberWords::cardinal(uint64_t n) const {
    if (n < 20) return small[n];
    if (n < 100) return std::string(tens[n / 10]) + (n % 10 ? (format_.compounds == CompoundWordJoin::Hyphen ? "-" : " ") + cardinal(n % 10) : "");
    if (n < 1000) return cardinal(n / 100) + " hundred" + (n % 100 ? (format_.conjunction == CardinalConjunction::And ? " and " : " ") + cardinal(n % 100) : "");
    for (const auto & scale : scales) if (n >= scale.first) {
        const auto remainder = n % scale.first;
        std::string out = cardinal(n / scale.first) + " " + scale.second;
        if (remainder) {
            out += format_.conjunction == CardinalConjunction::And && remainder < 100 ? " and " : format_.scales == ScaleWordJoin::Comma ? ", " : " ";
            out += cardinal(remainder);
        }
        return out;
    }
    throw std::logic_error("English cardinal scale table is incomplete");
}

std::string EnglishNumberWords::integer(std::string_view text) const {
    const auto value = parse_integer_digits(text);
    if (value) return cardinal(*value);
    if (format_.large == LargeNumberReading::Error) throw std::out_of_range("English cardinal exceeds uint64 range");
    return digits(text);
}

std::string EnglishNumberWords::ordinal(uint64_t n) const {
    if (n < 20) return ordinals[n];
    if (n < 100) return n % 10 == 0 ? std::string(ordinal_tens[n / 10]) : std::string(tens[n / 10]) +
        (format_.compounds == CompoundWordJoin::Hyphen ? "-" : " ") + ordinal(n % 10);
    if (n % 100 == 0) return cardinal(n) + "th";
    return cardinal(n - n % 100) + (format_.conjunction == CardinalConjunction::And ? " and " : " ") + ordinal(n % 100);
}

std::string EnglishNumberWords::ordinal(std::string_view text) const {
    const auto value = parse_integer_digits(text);
    if (value) return ordinal(*value);
    if (format_.large == LargeNumberReading::Error) throw std::out_of_range("English ordinal exceeds uint64 range");
    return digits(text);
}

std::string EnglishNumberWords::number(const Number & n) const {
    if (n.reading == NumberReading::Ordinal && !n.fraction.empty())
        throw std::invalid_argument("English ordinal reading requires an integer");
    if (!n.inflection.empty()) throw std::invalid_argument("English number grammar has no inflected reading");
    std::string out = n.negative ? "minus " : "";
    if (n.reading == NumberReading::Digits) out += digits(n.integer);
    else if (n.reading == NumberReading::Ordinal) out += ordinal(n.integer);
    else out += integer(n.integer);
    if (!n.fraction.empty()) out += " point " + digits(n.fraction);
    return out;
}

std::string EnglishNumberWords::fraction(const Fraction & f) const {
    const auto numerator = parse_integer_digits(f.numerator.integer);
    const auto denominator = parse_integer_digits(f.denominator.integer);
    if (denominator && *denominator == 0) throw std::invalid_argument("fraction denominator cannot be zero");
    if (!numerator || !denominator) {
        if (format_.large == LargeNumberReading::Error) throw std::out_of_range("English fraction exceeds uint64 range");
        auto numerator_digits = f.numerator;
        auto denominator_digits = f.denominator;
        numerator_digits.reading = denominator_digits.reading = NumberReading::Digits;
        return number(numerator_digits) + " over " + number(denominator_digits);
    }
    if (format_.fractions == FractionReading::Over) return number(f.numerator) + " over " + number(f.denominator);
    auto signed_numerator = f.numerator;
    signed_numerator.negative = f.numerator.negative != f.denominator.negative;
    if (*denominator == 2) return number(signed_numerator) + (*numerator == 1 ? " half" : " halves");
    if (format_.fractions == FractionReading::CommonDenominator && *denominator == 4) return number(signed_numerator) + (*numerator == 1 ? " quarter" : " quarters");
    return number(signed_numerator) + " " + ordinal(*denominator) + (*numerator == 1 ? "" : "s");
}

std::string EnglishNumberWords::year(int value) const {
    if (value < 0) throw std::invalid_argument("calendar year cannot be negative");
    if (value > 2000 && value < 2010) return "two thousand " + cardinal(static_cast<uint64_t>(value - 2000));
    if (value < 1000 || value > 2999 || value % 1000 == 0) return cardinal(static_cast<uint64_t>(value));
    return year_pairs(value);
}

std::string EnglishNumberWords::year_pairs(int value) const {
    if (value < 0 || value > 9999) throw std::out_of_range("paired year must be between 0 and 9999");
    const int high = value / 100;
    const int remainder = value % 100;
    if (value < 100 || (remainder == 0 && (high < 10 || high % 10 == 0))) return cardinal(static_cast<uint64_t>(value));
    return cardinal(static_cast<uint64_t>(high)) + (remainder == 0 ? " hundred" : remainder < 10 ? " oh " + cardinal(static_cast<uint64_t>(remainder)) : " " + cardinal(static_cast<uint64_t>(remainder)));
}

}  // namespace engine::text::normalization
