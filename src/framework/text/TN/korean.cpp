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
class KoreanPack final : public LanguagePack {
public:
    explicit KoreanPack(KoreanOptions options) : options_(std::move(options)) {}

protected:
    std::string_view tag() const override { return "ko"; }
    NumericSyntax numeric_syntax() const override {
        NumericSyntax syntax;
        syntax.quantity_boundary = QuantityBoundary::AsciiWord;
        syntax.clock_units = {"시", "분", "초"};
        return syntax;
    }
    std::optional<std::vector<NumericClass>> numeric_classes() const override {
        return options_.numeric_classes.value_or(std::vector<NumericClass>{NumericClass::Number, NumericClass::Time});
    }
    std::optional<TimeVocabulary> times() const override {
        TimeVocabulary vocabulary;
        static constexpr std::array<const char *, 13> hours = {"영", "한", "두", "세", "네", "다섯", "여섯", "일곱", "여덟", "아홉", "열", "열한", "열두"};
        for (size_t i = 0; i < hours.size(); ++i) vocabulary.hours.forms.emplace_back(std::to_string(i), hours[i]);
        vocabulary.periods = {{"am", "오전 "}, {"pm", "오후 "}};
        vocabulary.patterns = {{{}, "{meridiem_words}{hour_words}시{minute_part}{second_part}"}};
        vocabulary.minute_patterns = {{{{"minute", "0"}}, ""}, {{}, " {minute_words}분"}};
        vocabulary.second_patterns = {{{{"second", "|0"}}, ""}, {{}, " {second_words}초"}};
        return vocabulary;
    }
    NumberGrammar number_grammar() const override {
        NumberGrammar grammar;
        grammar.cardinal = cardinal;
        for (size_t i = 0; i < grammar.digits.size(); ++i) grammar.digits[i] = small[i];
        grammar.digit_separator = "";
        grammar.negative = "마이너스";
        grammar.decimal = "점";
        return grammar;
    }
    LargeNumberReading large_numbers() const override { return options_.large; }

private:
    const KoreanOptions options_;
    inline static constexpr const char * small[] = {"영", "일", "이", "삼", "사", "오", "육", "칠", "팔", "구"};
    // Sino-Korean counts use four-digit groups. Omit initial il before ten,
    // hundred, thousand and ten-thousand; retain it before eok and larger groups.
    // Native counter-dependent readings are a different grammar, not inferred here.
    static std::string cardinal(uint64_t n) {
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
};
}  // namespace

Language korean(KoreanOptions options) {
    return LanguagePack::build(std::make_unique<KoreanPack>(std::move(options)));
}

}  // namespace engine::text::normalization
