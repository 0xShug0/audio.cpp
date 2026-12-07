#include "engine/framework/text/normalization/languages.h"

#include <array>
#include <stdexcept>

namespace engine::text::normalization {
namespace {
constexpr const char * small[] = {"영", "일", "이", "삼", "사", "오", "육", "칠", "팔", "구"};
// Sino-Korean counts use four-digit groups. Omit initial il before ten,
// hundred, thousand and ten-thousand; retain it before eok and larger groups.
// Native counter-dependent readings are a different grammar, not inferred here.
std::string cardinal(uint64_t n) {
    if (n < 10) return small[n];
    static constexpr std::array<std::pair<uint64_t, const char *>, 7> scales = {{{10000000000000000ULL, "경"},
        {1000000000000ULL, "조"}, {100000000ULL, "억"}, {10000ULL, "만"}, {1000ULL, "천"}, {100ULL, "백"}, {10ULL, "십"}}};
    for (const auto & scale : scales) if (n >= scale.first) {
        const auto head = n / scale.first;
        auto out = (head == 1 && scale.first <= 10000 ? std::string() : cardinal(head)) + scale.second;
        if (n % scale.first) out += (scale.first >= 10000 ? " " : "") + cardinal(n % scale.first);
        return out;
    }
    throw std::logic_error("Korean numeral scale table is incomplete");
}
}

Language korean(KoreanOptions options) {
    NumericSyntax syntax;
    syntax.quantity_boundary = QuantityBoundary::AsciiWord;
    auto rules = syntax_rules(std::move(syntax), std::vector<NumericClass>{NumericClass::Number});
    NumberGrammar grammar;
    grammar.language = "ko";
    grammar.cardinal = cardinal;
    for (size_t i = 0; i < grammar.digits.size(); ++i) grammar.digits[i] = small[i];
    grammar.digit_separator = "";
    grammar.negative = "마이너스";
    grammar.decimal = "점";
    return {"ko", std::move(rules), NumberWords(std::move(grammar), options.large)};
}
}  // namespace engine::text::normalization
