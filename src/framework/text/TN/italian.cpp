#if defined(__FreeBSD__)
#include <sys/types.h>
#undef minor
#undef major
#endif
#include "engine/framework/text/TN/languages.h"

#include <stdexcept>

namespace engine::text::normalization {
namespace {
class ItalianPack final : public LanguagePack {
public:
    explicit ItalianPack(ItalianOptions options) : options_(std::move(options)) {}

protected:
    std::string_view tag() const override { return "it"; }
    NumericSyntax numeric_syntax() const override {
        NumericSyntax syntax;
        syntax.decimal = ",";
        syntax.groupings = {"."};
        return syntax;
    }
    std::optional<std::vector<NumericClass>> numeric_classes() const override {
        return options_.numeric_classes.value_or(std::vector<NumericClass>{NumericClass::Number, NumericClass::Time});
    }
    std::optional<TimeVocabulary> times() const override {
        TimeVocabulary vocabulary;
        vocabulary.hour_cycle = ClockHourCycle::TwentyFourHour;
        vocabulary.hours.forms = {{"1", "una"}};
        vocabulary.minutes.forms = {{"15", "un quarto"}, {"30", "mezza"}, {"45", "tre quarti"}};
        vocabulary.patterns = {{{}, "{hour_words}{minute_part}{second_part}"}};
        vocabulary.minute_patterns = {{{{"minute", "0"}}, ""}, {{}, " e {minute_words}"}};
        vocabulary.second_patterns = {{{{"second", "|0"}}, ""},
            {{{"second", "1"}}, " e un secondo"}, {{}, " e {second_words} secondi"}};
        return vocabulary;
    }
    NumberGrammar number_grammar() const override {
        NumberGrammar grammar;
        grammar.cardinal = cardinal;
        for (size_t i = 0; i < grammar.digits.size(); ++i) grammar.digits[i] = cardinal(i);
        grammar.negative = "meno";
        grammar.decimal = "virgola";
        return grammar;
    }
    LargeNumberReading large_numbers() const override { return options_.large; }
    AbbreviationVocabulary abbreviations() const override {
        return {{
        {"sig.ra", "signora"}, {"sig.na", "signorina"},
        {"dott.ssa", "dottoressa"}, {"prof.ssa", "professoressa"},
        {"ecc.", "eccetera"}
    }, CaseMatch::Insensitive};
    }

private:
    const ItalianOptions options_;
    static std::string cardinal(uint64_t value) {
        static constexpr const char * small[] = {"zero", "uno", "due", "tre", "quattro", "cinque", "sei", "sette", "otto", "nove",
            "dieci", "undici", "dodici", "tredici", "quattordici", "quindici", "sedici", "diciassette", "diciotto", "diciannove"};
        if (value < 20) return small[value];
        if (value < 100) {
            static constexpr const char * tens[] = {"", "", "venti", "trenta", "quaranta", "cinquanta", "sessanta", "settanta", "ottanta", "novanta"};
            std::string out = tens[value / 10];
            const auto unit = value % 10;
            if (unit == 1 || unit == 8) out.pop_back();
            return out + (unit == 3 ? "tré" : unit ? small[unit] : "");
        }
        if (value < 1000) {
            std::string out = (value / 100 == 1 ? std::string() : cardinal(value / 100)) + "cento";
            const auto remainder = value % 100;
            if (remainder == 8 || remainder / 10 == 8) out.pop_back();
            return out + (remainder == 3 ? "tré" : remainder ? cardinal(remainder) : "");
        }
        if (value < 1000000) {
            auto head = cardinal(value / 1000);
            // The accent belongs to a final tre, not an internal syllable.
            if (head.size() >= 4 && head.compare(head.size() - 4, 4, "tré") == 0) head.replace(head.size() - 4, 4, "tre");
            auto out = value / 1000 == 1 ? std::string("mille") : head + "mila";
            const auto remainder = value % 1000;
            return out + (remainder == 3 ? "tré" : remainder ? cardinal(remainder) : "");
        }
        // Use million and milliard throughout instead of ambiguous higher-scale names.
        const uint64_t scale = value >= 1000000000ULL ? 1000000000ULL : 1000000ULL;
        const auto count = value / scale;
        auto out = count == 1 ? std::string("un") : cardinal(count);
        out += scale == 1000000ULL ? (count == 1 ? " milione" : " milioni") : (count == 1 ? " miliardo" : " miliardi");
        if (value % scale) out += " e " + cardinal(value % scale);
        return out;
    }
};
}  // namespace

Language italian(ItalianOptions options) {
    return LanguagePack::build(std::make_unique<ItalianPack>(std::move(options)));
}

}  // namespace engine::text::normalization
