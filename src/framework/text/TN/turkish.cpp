#include "engine/framework/text/TN/languages.h"

#include <array>
#include <stdexcept>

namespace engine::text::normalization {
namespace {
class TurkishPack final : public LanguagePack {
public:
    explicit TurkishPack(TurkishOptions options) : options_(std::move(options)) {}

protected:
    std::string_view tag() const override { return "tr"; }
    NumericSyntax numeric_syntax() const override {
        NumericSyntax syntax;
        syntax.decimal = ",";
        syntax.groupings = {"."};
        return syntax;
    }
    NumberGrammar number_grammar() const override {
        NumberGrammar grammar;
        grammar.cardinal = cardinal;
        for (size_t i = 0; i < grammar.digits.size(); ++i) grammar.digits[i] = cardinal(i);
        grammar.negative = "eksi";
        grammar.decimal = "virgül";
        return grammar;
    }
    LargeNumberReading large_numbers() const override { return options_.large; }
    AbbreviationVocabulary abbreviations() const override {
        return {{{"Dr.", "doktor"}, {"Prof.", "profesör"}, {"Av.", "avukat"}}, CaseMatch::Exact};
    }

private:
    const TurkishOptions options_;
    static std::string cardinal(uint64_t value) {
        static constexpr const char * units[] = {"sıfır", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz"};
        static constexpr const char * tens[] = {"", "on", "yirmi", "otuz", "kırk", "elli", "altmış", "yetmiş", "seksen", "doksan"};
        if (value < 10) return units[value];
        if (value < 100) return std::string(tens[value / 10]) + (value % 10 ? " " + cardinal(value % 10) : "");
        if (value < 1000) return (value / 100 == 1 ? std::string("yüz") : cardinal(value / 100) + " yüz") +
            (value % 100 ? " " + cardinal(value % 100) : "");
        static constexpr std::array<std::pair<uint64_t, const char *>, 6> scales = {{{1000000000000000000ULL, "kentilyon"},
            {1000000000000000ULL, "katrilyon"}, {1000000000000ULL, "trilyon"}, {1000000000ULL, "milyar"},
            {1000000ULL, "milyon"}, {1000ULL, "bin"}}};
        for (const auto & scale : scales) if (value >= scale.first) {
            const auto count = value / scale.first;
            auto out = scale.first == 1000 && count == 1 ? std::string("bin") : cardinal(count) + " " + scale.second;
            if (value % scale.first) out += " " + cardinal(value % scale.first);
            return out;
        }
        throw std::logic_error("Turkish numeral scale table is incomplete");
    }
};
}  // namespace

Language turkish(TurkishOptions options) {
    return LanguagePack::build(std::make_unique<TurkishPack>(std::move(options)));
}

}  // namespace engine::text::normalization
