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
class HindiPack final : public LanguagePack {
public:
    explicit HindiPack(HindiOptions options) : options_(std::move(options)) {}

protected:
    std::string_view tag() const override { return "hi"; }
    NumericSyntax numeric_syntax() const override {
        NumericSyntax syntax;
        syntax.grouping = {3, 2};
        return syntax;
    }
    NumberGrammar number_grammar() const override {
        NumberGrammar grammar;
        grammar.cardinal = cardinal;
        for (size_t i = 0; i < grammar.digits.size(); ++i) grammar.digits[i] = small[i];
        grammar.negative = "ऋण";
        grammar.decimal = "दशमलव";
        return grammar;
    }
    LargeNumberReading large_numbers() const override { return options_.large; }

private:
    const HindiOptions options_;
    // Lexical data: CLDR 48 hi spellout-cardinal, Copyright 1991-2025 Unicode, Inc.
    // Unicode-DFS-2016: https://www.unicode.org/copyright.html
    // https://github.com/unicode-org/cldr/blob/release-48/common/rbnf/hi.xml
    // Hindi's lexical 0..99 forms are not constructed from English tens.
    inline static constexpr const char * small[] = {
        "शून्य", "एक", "दो", "तीन", "चार", "पाँच", "छह", "सात", "आठ", "नौ",
        "दस", "ग्यारह", "बारह", "तेरह", "चौदह", "पन्द्रह", "सोलह", "सत्रह", "अठारह", "उन्नीस",
        "बीस", "इक्कीस", "बाईस", "तेईस", "चौबीस", "पच्चीस", "छब्बीस", "सत्ताईस", "अट्ठाईस", "उनतीस",
        "तीस", "इकतीस", "बत्तीस", "तैंतीस", "चौंतीस", "पैंतीस", "छत्तीस", "सैंतीस", "अड़तीस", "उनतालीस",
        "चालीस", "इकतालीस", "बयालीस", "तैंतालीस", "चौवालीस", "पैंतालीस", "छियालीस", "सैंतालीस", "अड़तालीस", "उनचास",
        "पचास", "इक्यावन", "बावन", "तिरेपन", "चौवन", "पचपन", "छप्पन", "सत्तावन", "अट्ठावन", "उनसठ",
        "साठ", "इकसठ", "बासठ", "तिरेसठ", "चौंसठ", "पैंसठ", "छियासठ", "सड़सठ", "अड़सठ", "उनहत्तर",
        "सत्तर", "इकहत्तर", "बहत्तर", "तिहत्तर", "चौहत्तर", "पचहत्तर", "छिहत्तर", "सतहत्तर", "अठहत्तर", "उनासी",
        "अस्सी", "इक्यासी", "बयासी", "तिरासी", "चौरासी", "पचासी", "छियासी", "सत्तासी", "अट्ठासी", "नवासी",
        "नब्बे", "इक्यानबे", "बानबे", "तिरानबे", "चौरानबे", "पंचानबे", "छियानबे", "सत्तानबे", "अट्ठानबे", "निन्यानबे",
    };
    static std::string cardinal(uint64_t value) {
        if (value >= 1000000000000000000ULL)
            throw std::out_of_range("Hindi cardinal grammar requires a value below 10^18; use an explicit digit reading for larger values");
        if (value < 100) return small[value];
        static constexpr std::array<std::pair<uint64_t, const char *>, 6> scales = {{{100000000000ULL, "खरब"},
            {1000000000ULL, "अरब"}, {10000000ULL, "करोड़"}, {100000ULL, "लाख"}, {1000ULL, "हज़ार"}, {100ULL, "सौ"}}};
        for (const auto & scale : scales) if (value >= scale.first)
            return cardinal(value / scale.first) + " " + scale.second +
                (value % scale.first ? " " + cardinal(value % scale.first) : "");
        throw std::logic_error("Hindi numeral scale table is incomplete");
    }
};
}  // namespace

Language hindi(HindiOptions options) {
    return LanguagePack::build(std::make_unique<HindiPack>(std::move(options)));
}

}  // namespace engine::text::normalization
