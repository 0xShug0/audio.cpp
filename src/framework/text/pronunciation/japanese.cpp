#include "engine/framework/text/pronunciation/japanese.h"

#include "engine/framework/text/codepoints.h"
#include "engine/framework/text/transliteration/japanese_kana.h"

#include "engine/framework/runtime/errors.h"

#include <algorithm>
#include <stdexcept>
#include <unordered_set>

namespace engine::text {

namespace {
using WordClass = JapaneseToken::WordClass;

struct JapaneseWord {
    std::string surface;
    std::u32string reading;
    WordClass category;
    size_t offset;
};

enum class Script { Katakana, Hiragana };

// Open JTalk njd_set_digit classes 1b–1e, 1k and irregular day counters.
namespace counters {
struct Counter {
    std::string_view surface, four, seven, nine;
};
static constexpr Counter forms[] = {
    {"年", "ヨ", {}, {}}, {"円", "ヨ", {}, {}}, {"年間", "ヨ", {}, {}},
    {"年生", "ヨ", {}, {}}, {"年代", "ヨ", {}, {}}, {"年度", "ヨ", {}, {}},
    {"年版", "ヨ", {}, {}}, {"年余", "ヨ", {}, {}}, {"年来", "ヨ", {}, {}}, {"えん", "ヨ", {}, {}},
    {"人", "ヨ", "シチ", {}}, {"人月", "ヨ", "シチ", {}},
    {"人前", "ヨ", "シチ", {}}, {"人組", "ヨ", "シチ", {}},
    {"時", "ヨ", "シチ", "ク"}, {"時間", "ヨ", "シチ", "ク"},
    {"時限", "ヨ", "シチ", "ク"}, {"時半", "ヨ", "シチ", "ク"},
    {"日", {}, "シチ", "ク"}, {"日間", {}, "シチ", "ク"}, {"月", "シ", "シチ", "ク"},
};
// Class 1k changes 十 on lexical membership, regardless of onset.
static constexpr std::string_view geminating_ten[] = {
    "房", "柱", "％", "%", "ポンド", "ｐａ", "ｐｐｍ", "パーセント", "パーミル",
    "パスカル", "パック", "パット", "ピーピーエム", "ピコ", "ページ", "頁", "ペア",
    "ペセタ", "ペソ", "ペニー", "ペニヒ", "ペンス", "ポイント", "振り", "針", "袋",
    "張り", "平米", "平方キロ", "平方キロメートル", "平方センチメートル", "平方メートル",
};
static constexpr std::pair<std::string_view, std::string_view> days[] = {
    {"一", "イチニチ"}, {"二", "フツカ"}, {"三", "ミッカ"}, {"四", "ヨッカ"},
    {"五", "イツカ"}, {"六", "ムイカ"}, {"七", "ナノカ"}, {"八", "ヨーカ"},
    {"九", "ココノカ"}, {"十", "トーカ"}, {"十四", "ジューヨッカ"},
    {"二十", "ハツカ"}, {"二十四", "ニジューヨッカ"},
};
} // namespace counters

std::string_view counter_reading(std::string_view digit, std::string_view counter) {
    if (digit == "十") {
        for (const auto unit : counters::geminating_ten)
            if (counter == unit) return "ジュッ";
        return {};
    }
    for (const auto & entry : counters::forms) {
        if (counter != entry.surface) continue;
        if (digit == "四") return entry.four;
        if (digit == "七") return entry.seven;
        if (digit == "九") return entry.nine;
    }
    return {};
}

// Irregular day counters from njd_set_digit. Match the complete numeral
// so the last digit of e.g. 十七日 cannot select the reading for 七日.
std::string_view day_reading(std::string_view number, bool after_month) {
    if (number == "一" && after_month) return "ツイタチ";
    for (const auto & [surface, reading] : counters::days)
        if (surface == number) return reading;
    return {};
}

std::vector<JapaneseWord> japanese_readings(const std::vector<JapaneseToken> & tokens, Script script) {
    std::vector<JapaneseWord> words;
    words.reserve(tokens.size());
    for (size_t i = 0; i < tokens.size(); ++i) {
        const auto & token = tokens[i];
        if (i && token.surface == "う" && tokens[i - 1].takes_volitional_suffix()) {
            words.back().reading += U'ー';
            words.back().surface += token.surface;
            continue;
        }
        const auto category = token.word_class();
        std::string_view unit = token.pronunciation.empty() || token.pronunciation == "*"
            ? token.surface : token.pronunciation;
        if (category == WordClass::Numeral && i + 1 < tokens.size()) {
            const auto & next = tokens[i + 1];
            if (next.surface == "日" || next.surface == "日間") {
                size_t start = i;
                while (start && tokens[start - 1].word_class() == WordClass::Numeral) --start;
                std::string number;
                for (size_t j = start; j <= i; ++j) number += tokens[j].surface;
                const bool calendar = start && next.surface == "日" && last_codepoint(tokens[start - 1].surface) == U'月';
                const auto day = day_reading(number, calendar);
                if (!day.empty()) {
                    words.resize(words.size() - (i - start));
                    auto reading = std::string(day);
                    if (next.surface == "日間") reading += "カン";
                    if (script == Script::Hiragana) reading = to_hiragana(reading, {true, false, false});
                    words.push_back({number + next.surface, utf8_to_utf32(reading), WordClass::Counter, tokens[start].offset});
                    ++i;
                    continue;
                }
            }
            if (next.word_class() == WordClass::Counter) {
                const auto reading = counter_reading(token.surface, next.surface);
                if (!reading.empty()) unit = reading;
            }
        }
        // IPAdic pronunciation (unlike orthographic reading) marks vowel
        // length explicitly. Do not collapse adjacent vowels across morae.
        const auto kana = script == Script::Hiragana ? to_hiragana(unit, {true, false, false})
                                                    : to_katakana(unit, {true, false, false});
        words.push_back({token.surface, utf8_to_utf32(kana), category, token.offset});
    }
    return words;
}
} // namespace

std::string japanese_spoken_kana(const std::vector<JapaneseToken> & tokens) {
    std::string result;
    for (const auto & word : japanese_readings(tokens, Script::Hiragana)) {
        if (!result.empty() && word.reading != U"ー") result += ' ';
        result += utf32_to_utf8(word.reading);
    }
    return result;
}

namespace {
using Phones = std::vector<std::string>;
using Inventory = std::unordered_map<std::u32string, Phones>;

// Narrow segment inventory from VoXtream JapaneseG2P._kana_table.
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

// Open JTalk njd_set_unvoiced_vowel candidate groups 1–3. IPAdic
// does not expose accent position, so only segmental constraints apply.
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

std::vector<SpeechWord> japanese_ipa_words(const std::vector<JapaneseToken> & tokens,
    const std::vector<normalization::Span> & spans) {
    static const auto kana = narrow_ipa();
    auto words = japanese_readings(tokens, Script::Katakana);
    std::vector<SpeechWord> output;
    output.reserve(words.size());
    size_t span = 0, begin = 0;
    bool geminate = false;
    bool previous_devoiced = false;
    for (size_t n = 0; n < words.size(); ++n) {
        const auto & chars = words[n].reading;
        // Dictionary offsets refer to the spoken text, not the original spelling.
        while (span < spans.size() && begin + spans[span].text.size() <= words[n].offset)
            begin += spans[span++].text.size();
        const bool continuation = span < spans.size() && spans[span].quantity && n && !output.empty() &&
            begin <= words[n - 1].offset && words[n].offset + words[n].surface.size() <= begin + spans[span].text.size();
        auto & word = continuation ? output.back() : output.emplace_back();
        if (continuation) word.form += words[n].surface;
        else word.form = std::move(words[n].surface);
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
                const auto category = words[n].category;
                const bool polite = i == chars.size() && (chars == U"デス" || chars == U"マス") &&
                    (category == WordClass::Auxiliary || category == WordClass::Verb || category == WordClass::Interjection);
                previous_devoiced = polite ? following != U'?' && following != U'ー' :
                    category != WordClass::Filler && !previous_devoiced && devoice(syllable, following);
                if (previous_devoiced) mora.back() += "̥";
                word.phones.insert(word.phones.end(), mora.begin(), mora.end());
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
        // Only unresolved alphanumeric runs need the fallback voice.
        if (word.phones.empty() && (word.form.empty() ||
            !std::all_of(chars.begin(), chars.end(), [](char32_t cp) {
                return ((is_unicode_letter(cp) || is_unicode_mark(cp)) && !engine::text::kana.contains(cp)) ||
                       is_unicode_number(cp);
            })))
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
    std::u32string output;
    for (size_t start = 0; start < tokens.size();) {
        auto & w = tokens[start];
        const auto kind = w.reading_class();
        size_t end = start + 1;
        std::string combined = w.surface;
        for (size_t j = end; j < tokens.size() && tokens[j].reading_class() == kind; ++j) {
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
        else if (kind == MecabReader::Token::ReadingClass::Other) continue;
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
            // Broad lexical IPA assimilates to the next onset in this word.
            // The narrow inventory instead keeps the moraic nasal invariant.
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
            if (ps.empty() && c != U' ' && c != U'\u3099' && c != U'\u309a')
                throw std::runtime_error("Japanese pronunciation missing for: " + utf32_to_utf8(mora));
            phonemes += ps;
        });
        if (phonemes.empty()) continue;
        const bool single = phonemes.size() == 1;
        const bool attach_left = single && lexicon.attach_left.find(phonemes.front()) != std::u32string::npos;
        if (!output.empty() && !attach_left && lexicon.attach_right.find(output.back()) == std::u32string::npos)
            output += U' ';
        output += phonemes;
    }
    return utf32_to_utf8(output);
}

} // namespace engine::text
