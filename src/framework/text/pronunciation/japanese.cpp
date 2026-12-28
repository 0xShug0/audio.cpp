#include "engine/framework/text/pronunciation/japanese.h"

#include "engine/framework/text/codepoints.h"
#include "engine/framework/text/transliteration/japanese_kana.h"

#include "engine/framework/runtime/errors.h"

#include <algorithm>
#include <stdexcept>
#include <unordered_set>

namespace engine::text {

namespace {
struct JapaneseWord {
    std::string surface;
    std::u32string reading;
};

enum class Script { Katakana, Hiragana };

std::vector<JapaneseWord> japanese_readings(const std::vector<JapaneseToken> & tokens, Script script) {
    std::vector<JapaneseWord> words;
    words.reserve(tokens.size());
    for (size_t i = 0; i < tokens.size(); ++i) {
        const auto & token = tokens[i];
        if (i && token.surface == "う" && tokens[i - 1].inflection_form == "未然ウ接続") {
            words.back().reading += U'ー';
            words.back().surface += token.surface;
            continue;
        }
        const auto & unit = token.pronunciation.empty() || token.pronunciation == "*"
            ? token.surface : token.pronunciation;
        const bool hira = script == Script::Hiragana;
        auto kana = utf8_to_utf32(hira ? to_hiragana(unit, {true, false, false})
                                      : to_katakana(unit, {true, false, false}));
        if (token.surface == "七" && i + 1 < tokens.size() && tokens[i + 1].surface == "時")
            kana = hira ? U"しち" : U"シチ";
        constexpr std::u32string_view e_row = U"えけげせぜてでねへべぺめれぇエケゲセゼテデネヘベペメレェ";
        for (size_t j = 1; j < kana.size(); ++j)
            if ((kana[j] == U'い' || kana[j] == U'イ') && e_row.find(kana[j - 1]) != e_row.npos) kana[j] = U'ー';
        words.push_back({token.surface, std::move(kana)});
    }
    return words;
}
} // namespace

std::string japanese_spoken_kana(const std::vector<JapaneseToken> & tokens) {
    std::string result;
    for (const auto & word : japanese_readings(tokens, Script::Hiragana)) {
        if (!result.empty() && word.reading != U"ー") result += ' ';
        result += word.surface == "という" ? "と いう" : utf32_to_utf8(word.reading);
    }
    return result;
}

namespace {
using Phones = std::vector<std::string>;
using Inventory = std::unordered_map<std::u32string, Phones>;

Inventory narrow_ipa() {
    Inventory kana{
        {U"シ", {"ɕ", "i"}},
        {U"ジ", {"dʑ", "i"}},
        {U"チ", {"tɕ", "i"}},
        {U"ヂ", {"dʑ", "i"}},
        {U"ツ", {"ts", "ɯ"}},
        {U"ヅ", {"z", "ɯ"}},
        {U"ニ", {"ɲ", "i"}},
        {U"ヒ", {"ç", "i"}},
        {U"フ", {"ɸ", "ɯ"}},
        {U"ヤ", {"j", "a"}},
        {U"ユ", {"j", "ɯ"}},
        {U"ヨ", {"j", "o"}},
        {U"ワ", {"w", "a"}},
        {U"ヰ", {"i"}},
        {U"ヱ", {"e"}},
        {U"ヲ", {"o"}},
        {U"ン", {"ɴ"}},
        {U"ヴ", {"b", "ɯ"}},
        {U"ヮ", {"w", "a"}},
        {U"ャ", {"j", "a"}},
        {U"ュ", {"j", "ɯ"}},
        {U"ョ", {"j", "o"}},
        {U"クヮ", {"k", "w", "a"}},
        {U"グヮ", {"ɡ", "w", "a"}}
    };
    const std::string vowels[]{"a", "i", "ɯ", "e", "o"};
    const std::pair<std::string, std::u32string_view> rows[]{
        {"k", U"カキクケコ"},
        {"ɡ", U"ガギグゲゴ"},
        {"s", U"サシスセソ"},
        {"z", U"ザジズゼゾ"},
        {"t", U"タチツテト"},
        {"d", U"ダヂヅデド"},
        {"n", U"ナニヌネノ"},
        {"h", U"ハヒフヘホ"},
        {"b", U"バビブベボ"},
        {"p", U"パピプペポ"},
        {"m", U"マミムメモ"},
        {"ɾ", U"ラリルレロ"},
        {"", U"アイウエオ"},
        {"", U"ァィゥェォ"}
    };
    for (const auto & [onset, row] : rows) {
        for (size_t i = 0; i < row.size(); ++i) {
            Phones phones;
            if (!onset.empty()) phones.push_back(onset);
            phones.push_back(vowels[i]);
            kana.try_emplace(std::u32string(1, row[i]), std::move(phones));
        }
    }
    const std::pair<std::u32string, Phones> palatal[]{
        {U"キ", {"kʲ"}},
        {U"ギ", {"ɡʲ"}},
        {U"シ", {"ɕ"}},
        {U"ジ", {"dʑ"}},
        {U"チ", {"tɕ"}},
        {U"ヂ", {"dʑ"}},
        {U"ニ", {"ɲ"}},
        {U"ヒ", {"ç"}},
        {U"ビ", {"bʲ"}},
        {U"ピ", {"pʲ"}},
        {U"ミ", {"mʲ"}},
        {U"リ", {"ɾʲ"}},
        {U"テ", {"tʲ"}},
        {U"デ", {"dʲ"}},
        {U"フ", {"ɸʲ"}},
        {U"ヴ", {"bʲ"}}
    };
    constexpr std::u32string_view small = U"ャュョェ";
    const std::string palatal_vowels[]{"a", "ɯ", "o", "e"};
    for (const auto & [base, onset] : palatal)
        for (size_t i = 0; i < small.size(); ++i)
            kana.emplace(base + small[i], Phones{onset.front(), palatal_vowels[i]});

    const std::pair<std::u32string, Phones> loans[]{
        {U"フ", {"ɸ"}},
        {U"ヴ", {"b"}},
        {U"ツ", {"ts"}},
        {U"ウ", {"w"}},
        {U"ク", {"k", "w"}},
        {U"グ", {"ɡ", "w"}},
        {U"ス", {"s"}},
        {U"ズ", {"z"}},
        {U"テ", {"t"}},
        {U"デ", {"d"}},
        {U"ト", {"t"}},
        {U"ド", {"d"}},
        {U"イ", {"j"}}
    };
    constexpr std::u32string_view small_vowels = U"ァィゥェォ";
    for (const auto & [base, onset] : loans) {
        for (size_t i = 0; i < small_vowels.size(); ++i) {
            auto phones = onset;
            phones.push_back(vowels[i]);
            kana.try_emplace(base + small_vowels[i], std::move(phones));
        }
    }
    return kana;
}

// IPAdic has no pitch accent or Open JTalk devoicing annotations. Apply
// the context rules inferable from the mora sequence, including across words.
bool devoice(std::u32string_view mora, char32_t next) {
    static const std::unordered_set<std::u32string_view> candidates{
        U"キュ", U"シュ", U"チュ", U"ツィ", U"ヒュ", U"ピュ", U"テュ", U"トゥ", U"ティ",
        U"キ", U"ク", U"シ", U"チ", U"ツ", U"ピ", U"プ", U"スィ", U"ス", U"フィ", U"ヒ", U"フ"};
    if (!candidates.count(mora)) return false;
    if (std::u32string_view(U"サシスセソ").find(next) != std::u32string_view::npos)
        return mora != U"ス" && mora != U"スィ";
    if (std::u32string_view(U"ハヒフヘホ").find(next) != std::u32string_view::npos)
        return mora != U"フィ" && mora != U"ヒ" && mora != U"フ";
    return std::u32string_view(U"カキクケコタチツテトパピプペポ").find(next) != std::u32string_view::npos;
}

// Both inventories use longest available morae. Preserve the surrounding
// kana for contextual voicing, assimilation and unlisted small vowels.
template<class Inventory, class Render>
void render_morae(const Inventory & inventory, const std::u32string & chars, Render render) {
    for (size_t i = 0; i < chars.size();) {
        const auto start = i;
        auto found = inventory.end();
        if (i + 1 < chars.size()) found = inventory.find(chars.substr(i, 2));
        if (found != inventory.end()) i += 2;
        else found = inventory.find(chars.substr(i++, 1));
        render(std::u32string_view(chars).substr(start, i - start), found, i);
    }
}
} // namespace

std::vector<SpeechWord> japanese_ipa_words(const std::vector<JapaneseToken> & tokens) {
    static const auto kana = narrow_ipa();
    auto words = japanese_readings(tokens, Script::Katakana);
    std::vector<SpeechWord> output;
    output.reserve(words.size());
    bool geminate = false;
    bool previous_devoiced = false;
    for (size_t n = 0; n < words.size(); ++n) {
        const auto & chars = words[n].reading;
        auto & word = output.emplace_back();
        word.form = std::move(words[n].surface);
        if (!word.form.empty() && word.form.find_first_not_of(".,?!") == std::string::npos) {
            const char mark = word.form.front();
            output.pop_back();
            if (!output.empty()) output.back().mark = mark;
            geminate = previous_devoiced = false;
            continue;
        }
        render_morae(kana, chars, [&](std::u32string_view syllable, auto found, size_t i) {
            const auto current = syllable.front();
            const auto following = i < chars.size() ? chars[i] :
                n + 1 < words.size() && !words[n + 1].reading.empty() ? words[n + 1].reading.front() : U' ';
            if (found != kana.end()) {
                auto mora = found->second;
                if (geminate) {
                    if (mora[0] == "a" || mora[0] == "i" || mora[0] == "ɯ" || mora[0] == "e" || mora[0] == "o" || mora[0] == "ɴ")
                        word.phones.push_back("ʔ");
                    else mora[0] += "ː";
                    geminate = false;
                }
                const bool polite = i == chars.size() && (chars == U"デス" || chars == U"マス") &&
                    following != U'?' && following != U'ー';
                previous_devoiced = polite || (!previous_devoiced && devoice(syllable, following));
                if (previous_devoiced) mora.back() += "̥";
                // IPAdic stores orthographic おう/えい where Open JTalk's NJD
                // pronunciation stage emits a long vowel.
                if (mora.size() == 1 && !word.phones.empty() &&
                    ((mora[0] == "ɯ" && word.phones.back() == "o") ||
                     (mora[0] == "i" && word.phones.back() == "e"))) word.phones.back() += "ː";
                else word.phones.insert(word.phones.end(), mora.begin(), mora.end());
            } else if (is_cjk_unified_ideograph(current)) {
                throw runtime::InvalidRequestError("Japanese dictionary has no reading for " + utf32_to_utf8(syllable));
            } else if (current == U'ッ') geminate = true;
            else if (current == U'ー') {
                if (!word.phones.empty()) {
                    auto & last = word.phones.back();
                    if (std::u32string_view(U"aiɯeo").find(first_codepoint(last)) != std::u32string_view::npos &&
                        last.find("ː") == last.npos) last += "ː";
                }
            }
        });
        if (geminate && (n + 1 == words.size() || words[n + 1].surface.find_first_not_of(".,?!") == std::string::npos)) {
            word.phones.push_back("ʔ");
            geminate = false;
        }
        // Silent kana and symbols must not be read by the foreign voice.
        if (word.phones.empty() && (word.form.empty() ||
            !std::all_of(word.form.begin(), word.form.end(), is_ascii_alpha)))
            output.pop_back();
    }
    return output;
}

std::string japanese_ipa_text(std::vector<MecabReader::Token> tokens, const JapaneseLexicon & lexicon) {
    const auto & kana = lexicon.kana;
    // Skip missing UniDic readings before finding longest same-class compounds.
    tokens.erase(std::remove_if(tokens.begin(), tokens.end(), [](const auto & token) {
        return token.reading.empty();
    }), tokens.end());
    const auto type = [](const auto & token) {
        return !token.unknown || token.character_type == 7 ? 6 : token.character_type;
    };
    std::u32string output;
    for (size_t start = 0; start < tokens.size();) {
        auto & w = tokens[start];
        const auto kind = type(w);
        size_t end = start + 1;
        std::string combined = w.surface;
        for (size_t j = end; j < tokens.size() && type(tokens[j]) == kind; ++j) {
            combined += tokens[j].surface;
            const auto at = lexicon.compounds.lower_bound(combined);
            if (at == lexicon.compounds.end() || at->compare(0, combined.size(), combined)) break;
            if (*at == combined) end = j + 1;
        }
        for (++start; start < end; ++start) {
            w.surface += tokens[start].surface;
            w.reading += tokens[start].reading;
        }
        std::u32string phonemes;
        if (std::all_of(w.surface.begin(), w.surface.end(), [](unsigned char c) { return c < 128; }))
            phonemes = utf8_to_utf32(w.surface);
        else if (kind != 6 && kind != 3) continue;
        else render_morae(kana, w.reading, [&](std::u32string_view mora, auto found, size_t i) {
            const auto c = mora.front();
            if (mora.size() == 2) {
                phonemes += found->second;
                return;
            }
            constexpr std::u32string_view small = U"ゃゅょぁぃぅぇぉ";
            if (i < w.reading.size() && small.find(w.reading[i]) != small.npos) {
                // Misaki replaces the final vowel for an unlisted digraph.
                if (c == U'っ') return;
                const auto vowel = kana.find(w.reading.substr(i, 1));
                if (found != kana.end() && vowel != kana.end()) {
                    phonemes.append(found->second, 0, found->second.size() - 1);
                    phonemes += vowel->second;
                    return;
                }
            }
            if (c == U'ー') { phonemes += U"ː"; return; }
            if (c == U'っ') { phonemes += U"ʔ"; return; }
            if (c == U'ん') {
                const auto following = kana.find(w.reading.substr(i, 1));
                const auto onset = following == kana.end() || following->second.empty() ? U'\0' : following->second.front();
                switch (onset) {
                    case U'm': case U'p': case U'b': phonemes += U'm'; break;
                    case U'k': case U'ɡ': phonemes += U'ŋ'; break;
                    case U'ɲ': case U'ʨ': case U'ʥ': phonemes += U'ɲ'; break;
                    case U'n': case U't': case U'd': case U'ɾ': case U'z': phonemes += U'n'; break;
                    default: phonemes += U'ɴ';
                }
                return;
            }
            if (small.find(c) != small.npos) return;
            const auto ps = found == kana.end() ? std::u32string_view{} : std::u32string_view(found->second);
            if (ps.empty() && c != U' ' && c != 0x3099 && c != 0x309a)
                throw std::runtime_error("Japanese pronunciation missing for: " + utf32_to_utf8(mora));
            phonemes += ps;
        });
        if (phonemes.empty()) continue;
        if (phonemes.size() == 1 && std::u32string_view(U"]).,?!:").find(phonemes[0]) != std::u32string_view::npos)
            while (!output.empty() && output.back() == U' ') output.pop_back();
        output += phonemes;
        if (phonemes.size() != 1 || std::u32string_view(U"([“").find(phonemes[0]) == std::u32string_view::npos)
            output += U' ';
    }
    if (!output.empty() && output.back() == U' ') output.pop_back();
    return utf32_to_utf8(output);
}

} // namespace engine::text
