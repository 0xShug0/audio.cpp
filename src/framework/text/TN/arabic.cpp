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
class ArabicPack final : public LanguagePack {
public:
    explicit ArabicPack(ArabicOptions options) : options_(std::move(options)) {}

protected:
    std::string_view tag() const override { return "ar"; }
    NumericSyntax numeric_syntax() const override {
        NumericSyntax syntax;
        syntax.decimal = "٫";
        syntax.groupings = {"٬"};
        return syntax;
    }
    NumberGrammar number_grammar() const override {
        NumberGrammar grammar;
        grammar.cardinal = [](uint64_t value) { return cardinal(value, {}); };
        grammar.inflected_cardinal = cardinal;
        grammar.default_inflection = options_.inflection;
        for (size_t i = 0; i < grammar.digits.size(); ++i) grammar.digits[i] = masculine[i];
        grammar.negative = "سالب";
        grammar.decimal = "فاصلة";
        return grammar;
    }
    LargeNumberReading large_numbers() const override { return options_.large; }

private:
    const ArabicOptions options_;
    inline static constexpr const char * masculine[] = {"صفر", "واحد", "اثنان", "ثلاثة", "أربعة", "خمسة", "ستة", "سبعة", "ثمانية", "تسعة", "عشرة"};
    inline static constexpr const char * feminine[] = {"صفر", "واحدة", "اثنتان", "ثلاث", "أربع", "خمس", "ست", "سبع", "ثمان", "تسع", "عشر"};

    // The supplied gender belongs to the counted noun, not the written digit.
    // Scale nouns are masculine; only the final units group takes the caller's gender.
    static std::string below_hundred(unsigned value, bool female, bool oblique) {
        const auto & words = female ? feminine : masculine;
        if (value == 2 && oblique) return female ? "اثنتين" : "اثنين";
        if (value <= 10) return words[value];
        if (value < 20) {
            const auto first = value == 11 ? (female ? "إحدى" : "أحد") : value == 12 ?
                (female ? (oblique ? "اثنتي" : "اثنتا") : (oblique ? "اثني" : "اثنا")) : words[value - 10];
            return std::string(first) + (female ? " عشرة" : " عشر");
        }
        const auto tens = std::string(value / 10 == 2 ? "عشر" : feminine[value / 10]) + (oblique ? "ين" : "ون");
        if (value % 10 == 0) return tens;
        const auto units = female && value % 10 == 1 ? std::string("إحدى") : below_hundred(value % 10, female, oblique);
        return units + " و" + tens;
    }

    static std::string hundreds(unsigned value, bool construct, bool oblique) {
        if (value == 1) return "مائة";
        if (value == 2) return construct ? (oblique ? "مائتي" : "مائتا") : (oblique ? "مائتين" : "مائتان");
        return std::string(feminine[value]) + "مائة";
    }

    static std::string cardinal(uint64_t value, const Inflection & form) {
        if (value >= 1000000000000000000ULL)
            throw std::out_of_range("Arabic cardinal grammar requires a value below 10^18; use an explicit digit reading for larger values");
        if (form.gender == GrammaticalGender::Neuter)
            throw std::invalid_argument("Arabic numeral grammar has masculine and feminine forms only");
        if (form.grammatical_case && *form.grammatical_case != GrammaticalCase::Nominative &&
            *form.grammatical_case != GrammaticalCase::Accusative && *form.grammatical_case != GrammaticalCase::Genitive)
            throw std::invalid_argument("Arabic numeral grammar supports nominative, accusative and genitive cases only");
        if (form.use == NumeralUse::Attributive)
            throw std::invalid_argument("Arabic attributive numeral reading requires counted-noun morphology, which is not supplied by Inflection");
        const bool oblique = form.grammatical_case && *form.grammatical_case != GrammaticalCase::Nominative;
        const bool female = form.gender == GrammaticalGender::Feminine;
        if (!value) return masculine[0];
        struct Scale { uint64_t value; const char * singular; const char * plural; };
        static constexpr std::array<Scale, 6> scales = {{{1000000000000000ULL, "كوادرليون", "كوادرليونات"},
            {1000000000000ULL, "ترليون", "ترليونات"}, {1000000000ULL, "مليار", "مليارات"},
            {1000000ULL, "مليون", "ملايين"}, {1000ULL, "ألف", "آلاف"}, {1, "", ""}}};
        std::string result;
        for (const auto & scale : scales) {
            const auto group = static_cast<unsigned>(value / scale.value);
            value %= scale.value;
            if (!group) continue;
            const unsigned rest = group % 100;
            std::string part;
            if (group >= 100) part = hundreds(group / 100, scale.value != 1 && !rest, oblique);
            if (scale.value == 1) {
                if (rest) part += (part.empty() ? "" : " و") + below_hundred(rest, female, oblique);
            } else if (rest <= 2 && rest != 0) {
                if (!part.empty()) part += " و";
                part += scale.singular;
                if (rest == 2) part += oblique ? "ين" : "ان";
            } else {
                if (rest) part += (part.empty() ? "" : " و") + below_hundred(rest, false, oblique);
                part += " ";
                part += rest >= 3 && rest <= 10 ? scale.plural : scale.singular;
                if (rest > 10) part += "ًا";
            }
            if (!result.empty()) result += " و";
            result += part;
        }
        return result;
    }
};
}  // namespace

Language arabic(ArabicOptions options) {
    return LanguagePack::build(std::make_unique<ArabicPack>(std::move(options)));
}

}  // namespace engine::text::normalization
