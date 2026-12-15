#if defined(__FreeBSD__)
#include <sys/types.h>
#undef minor
#undef major
#endif
#include "engine/framework/text/TN/languages.h"

#include <stdexcept>

namespace engine::text::normalization {
namespace {
class VietnamesePack final : public LanguagePack {
public:
    explicit VietnamesePack(VietnameseOptions options) : options_(std::move(options)) {}

protected:
    std::string_view tag() const override { return "vi"; }
    NumericSyntax numeric_syntax() const override {
        NumericSyntax syntax;
        syntax.decimal = ",";
        syntax.groupings = {"."};
        return syntax;
    }
    NumberGrammar number_grammar() const override {
        NumberGrammar grammar;
        grammar.cardinal = cardinal;
        grammar.ordinal = [](uint64_t value) {
            if (value == 1) return std::string("thứ nhất");
            if (value == 2) return std::string("thứ nhì");
            if (value == 4) return std::string("thứ tư");
            return "thứ " + cardinal(value);
        };
        for (size_t i = 0; i < grammar.digits.size(); ++i) grammar.digits[i] = digits[i];
        grammar.negative = "âm";
        grammar.decimal = "phẩy";
        return grammar;
    }
    LargeNumberReading large_numbers() const override { return options_.large; }

private:
    const VietnameseOptions options_;
    // CLDR 48 vi spellout-cardinal: mốt/tư/lăm depend on the numeric
    // component, not on neighboring prose. The explicit CLDR limit is 10^18.
    // https://github.com/unicode-org/cldr/blob/release-48/common/rbnf/vi.xml
    inline static constexpr const char * digits[] = {"không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"};
    static std::string cardinal(uint64_t value) {
        if (value >= 1000000000000000000ULL)
            throw std::out_of_range("Vietnamese cardinal grammar requires a value below 10^18; use an explicit digit reading for larger values");
        if (value < 10) return digits[value];
        if (value < 100) {
            const auto remainder = value % 10;
            std::string out = value < 20 ? "mười" : cardinal(value / 10) + " mươi";
            if (remainder) {
                const auto tail = remainder == 5 ? "lăm" : value >= 20 && remainder == 1 ? "mốt" :
                    value >= 20 && remainder == 4 ? "tư" : digits[remainder];
                out += " " + std::string(tail);
            }
            return out;
        }
        if (value < 1000) {
            auto out = cardinal(value / 100) + " trăm";
            if (value % 100) out += (value % 100 < 10 ? " lẻ " : " ") + cardinal(value % 100);
            return out;
        }
        const auto scale = value < 1000000 ? 1000ULL : value < 1000000000 ? 1000000ULL : 1000000000ULL;
        auto out = cardinal(value / scale) + (scale == 1000 ? " nghìn" : scale == 1000000 ? " triệu" : " tỷ");
        const auto remainder = value % scale;
        if (remainder) {
            if (scale == 1000 && remainder < 100) out += " không trăm";
            out += (remainder < 10 ? " lẻ " : " ") + cardinal(remainder);
        }
        return out;
    }
};
}  // namespace

Language vietnamese(VietnameseOptions options) {
    return LanguagePack::build(std::make_unique<VietnamesePack>(std::move(options)));
}

}  // namespace engine::text::normalization
