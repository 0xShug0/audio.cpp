#if defined(__FreeBSD__)
#include <sys/types.h>
#undef minor
#undef major
#endif
#include "engine/framework/text/TN/rule_builders_internal.h"
#include "engine/framework/text/TN/languages.h"

#include <array>
#include <stdexcept>
#include <map>
#include <utf8proc.h>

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
        syntax.groupings = {".", " ", "\u00a0", "\u202f"};
        return syntax;
    }
    NumberGrammar number_grammar() const override {
        NumberGrammar grammar;
        grammar.cardinal = cardinal;
        grammar.ordinal = [](uint64_t value) { return inflect(cardinal(value), Suffix::Ordinal).second; };
        for (size_t i = 0; i < grammar.digits.size(); ++i) grammar.digits[i] = cardinal(i);
        grammar.negative = "eksi";
        grammar.decimal = "virgül";
        return grammar;
    }
    LargeNumberReading large_numbers() const override { return options_.large; }
    AbbreviationVocabulary abbreviations() const override {
        return {{{"Dr.", "doktor"}, {"Prof.", "profesör"}, {"Av.", "avukat"}}, CaseMatch::Exact};
    }

    void add_rules(std::vector<Rule> & rules) const override {
        // Enumerate phonological allomorphs, never numeral-specific outputs.
        std::map<std::string, Suffix> spellings;
        for (const auto vowel : {U'a', U'e', U'ı', U'i', U'o', U'ö', U'u', U'ü'})
            for (const auto final : {vowel, U'r', U't'})
                for (const auto form : {Suffix::Dative, Suffix::Accusative, Suffix::Genitive,
                    Suffix::Locative, Suffix::Ablative, Suffix::Instrumental,
                    Suffix::Ordinal, Suffix::Plural, Suffix::PluralLocative})
                    spellings.emplace(suffix(form, vowel, final), form);
        Lexicon entries;
        for (const auto & entry : spellings) {
            entries.emplace_back("'" + entry.first, entry.first);
            entries.emplace_back("’" + entry.first, entry.first);
        }
        const auto lexical = internal::lexicon_rule("suffix", 0, std::move(entries), WordBoundary::After, CaseMatch::Exact);
        rules.push_back({"number.case_suffix", 25,
            [words = numbers(), syntax = numeric_syntax(), lexical, spellings = std::move(spellings)](UnicodeForm form) -> Recognizer {
                auto recognize_suffix = lexical.bind(form);
                return [words, syntax, recognize_suffix = std::move(recognize_suffix), spellings]
                    (const Context & context) -> std::optional<Match> {
                    if (!word_boundary_before(context.text, context.offset)) return std::nullopt;
                    const auto numeric = recognize_number(context, syntax);
                    if (!numeric) return std::nullopt;
                    const auto & value = std::get<Number>(numeric->value);
                    const auto ending = recognize_suffix({context.text, context.offset + numeric->length});
                    if (!ending) return std::nullopt;
                    const size_t length = numeric->length + ending->length;
                    const auto & written = std::get<Expansion>(ending->value).text;
                    if (!value.fraction.empty()) return Match{length, Expansion{std::string(context.text.substr(context.offset, length))}};
                    const auto reading = inflect(words.number(value), spellings.at(written));
                    // A known suffix with the wrong harmony is malformed, not
                    // a request to silently repair its written form.
                    return Match{length, Expansion{reading.first == written ? reading.second : std::string(context.text.substr(context.offset, length))}};
                };
            }});
    }

private:
    enum class Suffix { Dative, Accusative, Genitive, Locative, Ablative, Instrumental, Ordinal, Plural, PluralLocative };
    static bool vowel(char32_t cp) {
        return cp == U'a' || cp == U'e' || cp == U'ı' || cp == U'i' || cp == U'o' || cp == U'ö' || cp == U'u' || cp == U'ü';
    }
    static std::string suffix(Suffix form, char32_t last_vowel, char32_t final) {
        const bool front = last_vowel == U'e' || last_vowel == U'i' || last_vowel == U'ö' || last_vowel == U'ü';
        const bool rounded = last_vowel == U'o' || last_vowel == U'ö' || last_vowel == U'u' || last_vowel == U'ü';
        const std::string a = front ? "e" : "a";
        const std::string i = rounded ? (front ? "ü" : "u") : (front ? "i" : "ı");
        const bool ends_vowel = vowel(final);
        const bool voiceless = final == U'f' || final == U'h' || final == U's' || final == U'ş' ||
            final == U'p' || final == U'ç' || final == U't' || final == U'k';
        switch (form) {
            case Suffix::Dative: return (ends_vowel ? "y" : "") + a;
            case Suffix::Accusative: return (ends_vowel ? "y" : "") + i;
            case Suffix::Genitive: return (ends_vowel ? "n" : "") + i + "n";
            case Suffix::Locative: return (voiceless ? "t" : "d") + a;
            case Suffix::Ablative: return (voiceless ? "t" : "d") + a + "n";
            case Suffix::Instrumental: return (ends_vowel ? "yl" : "l") + a;
            case Suffix::Ordinal: return (ends_vowel ? "" : i) + "nc" + i;
            case Suffix::Plural: return "l" + a + "r";
            case Suffix::PluralLocative: return "l" + a + "rd" + a;
        }
        throw std::logic_error("unknown Turkish numeral suffix");
    }
    static std::pair<std::string, std::string> inflect(std::string stem, Suffix form) {
        char32_t last_vowel = 0, final = 0;
        for (size_t pos = 0; pos < stem.size();) {
            utf8proc_int32_t cp = 0;
            const auto width = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t *>(stem.data() + pos),
                static_cast<utf8proc_ssize_t>(stem.size() - pos), &cp);
            if (width <= 0) throw std::logic_error("invalid Turkish numeral word");
            final = static_cast<char32_t>(cp);
            if (vowel(final)) last_vowel = final;
            pos += static_cast<size_t>(width);
        }
        if (!last_vowel) throw std::logic_error("Turkish numeral word has no vowel");
        auto written = suffix(form, last_vowel, final);
        // Dört is the numeral stem that voices its final t before a vowel.
        const bool vowel_initial = form == Suffix::Dative || form == Suffix::Accusative ||
            form == Suffix::Genitive || form == Suffix::Ordinal;
        if (vowel_initial && stem.size() >= 5 && stem.compare(stem.size() - 5, 5, "dört") == 0) stem.back() = 'd';
        return {written, stem + written};
    }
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
