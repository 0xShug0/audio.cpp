#include "engine/models/kokoro_tts/g2p_multilingual.h"
#include "engine/framework/text/codepoints.h"
#include "engine/framework/text/preparation.h"
#include "engine/framework/text/espeak_phonemizer.h"
#include "engine/framework/io/json.h"
#include "engine/framework/text/pronunciation/mandarin_pinyin.h"
#include "engine/framework/text/pronunciation/jieba_segmenter.h"
#include "engine/framework/text/pronunciation/mecab_reader.h"

#include <algorithm>
#include <cstdlib>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace engine::models::kokoro_tts {
namespace {
using engine::io::json::Value;
using U = std::u32string;
void replace(std::string & s, const std::string & from, const std::string & to) {
    size_t p = 0;
    while ((p = s.find(from, p)) != std::string::npos) { s.replace(p, from.size(), to); p += to.size(); }
}
namespace prep = engine::text::normalization;
const prep::PreparationOptions kPhonemeSpacing{prep::UnicodeForm::Preserve, prep::Whitespace::Collapse};

/// Phonemizes through eSpeak and returns its output WITH the tie characters intact, so that a
/// caller can still see `a^ɪ` and `ə^l` as units. The two mapping arms below both need that:
/// upstream applies its tables to eSpeak's raw output, not to an already-collapsed string.
std::string espeak_raw(const std::string & text, const std::string & language, const std::filesystem::path & root) {
    const auto * library_override = std::getenv("AUDIOCPP_ESPEAK_LIBRARY");
    const auto * data_override = std::getenv("AUDIOCPP_ESPEAK_DATA");
    const auto library = library_override && *library_override
        ? std::filesystem::u8path(library_override) : std::filesystem::path{};
    std::filesystem::path data;
    if (data_override && *data_override) data = std::filesystem::u8path(data_override);
#ifdef AUDIOCPP_STATIC_ESPEAK
    else if (!library.empty() && std::filesystem::is_regular_file(root / "espeak-ng-data" / "phontab")) data = root / "espeak-ng-data";
#else
    else if (std::filesystem::is_regular_file(root / "espeak-ng-data" / "phontab")) data = root / "espeak-ng-data";
#endif
    engine::audio::EspeakPhonemizer phonemizer(library, data, {language == "fr-fr" ? "fr" : language});
    // ⚠ GUILLEMETS ARE NOT IN KOKORO'S VOCABULARY, but the curly quotes upstream turns them into
    // are. Spanish and French prose carries « » as ordinary quotation marks, and passing them
    // through as punctuation — which is what happened — put an untokenizable symbol in front of
    // the model. Measured over real corpus text, that was ~12% of Spanish and ~15% of French
    // sentences.
    std::string source = text;
    replace(source, u8"«", u8"“");
    replace(source, u8"»", u8"”");
    static constexpr audio::EspeakOptions options{
        u8";:,.!?¡¿—…\"“”()", audio::EspeakIpa::Tied, true, U'^', audio::EspeakSpacing::SeparateFollowing, u8"¿¡"};
    // Remove eSpeak switches before restoring parentheses from the source.
    return phonemizer.phonemize(source, options);
}

/// The mapping every language except English gets: the tie-bar digraphs, and nothing else.
///
/// ⚠ DELIBERATELY NARROW. Upstream keeps a second, much richer table for English alone, and
/// applying it here would be destructive rather than approximate: `r`→`ɹ` flattens the Spanish
/// and Italian trill, `x`→`k` flattens the jota, and stripping the nasalisation tilde deletes
/// the French nasal vowels. English can afford those because it has no trill and its `ɾ` really
/// is an allophone of /t/.
std::string generic_kokoro_mapping(std::string out) {
    for (const auto & pair : std::vector<std::pair<std::string, std::string>>{
        {u8"a^ɪ", "I"}, {u8"a^ʊ", "W"}, {"d^z", u8"ʣ"}, {u8"d^ʒ", u8"ʤ"},
        {u8"e^ɪ", "A"}, {u8"o^ʊ", "O"}, {u8"ə^ʊ", "Q"}, {"s^s", "S"},
        {"t^s", u8"ʦ"}, {u8"t^ʃ", u8"ʧ"}, {u8"ɔ^ɪ", "Y"}}) replace(out, pair.first, pair.second);
    replace(out, "^", ""); replace(out, "-", "");
    return prep::prepare_text(out, kPhonemeSpacing);
}

/// The English arm, which upstream keeps separate from the one above and which this port did not
/// have.
///
/// ⚠ THE TWO ARMS ARE NOT INTERCHANGEABLE. Measured against upstream over 60 sentences of
/// ordinary English, the generic table agreed on NONE of them: it emitted `ː` in 60 sentences,
/// `ɚ` in 50, `ɐ` in 39 and `ɾ` in 39, where upstream emits none of those and emits `ᵊ` in 31.
/// Every one of those symbols IS in Kokoro's vocabulary, so nothing ever failed — the model was
/// simply handed tokens it had not been trained on, on every English sentence.
std::string english_kokoro_mapping(std::string ps, bool british) {
    // Longest key first, as upstream sorts it: a diphthong must be claimed before its bare
    // vowel, and the glottal+syllabic pair before syllabic_to_schwa sees it.
    static const std::vector<std::pair<std::string, std::string>> kE2M = {
        {u8"ʔˌn\u0329", u8"ʔn"}, {u8"ʔn\u0329", u8"ʔn"},
        {u8"a^ɪ", "I"}, {u8"a^ʊ", "W"}, {u8"d^ʒ", u8"ʤ"}, {u8"e^ɪ", "A"},
        {u8"t^ʃ", u8"ʧ"}, {u8"ɔ^ɪ", "Y"}, {u8"ə^l", u8"ᵊl"},
        {u8"ʲo", "jo"}, {u8"ʲə", u8"jə"},
        {"e", "A"}, {u8"ʲ", ""}, {u8"ɚ", u8"əɹ"}, {"r", u8"ɹ"},
        {"x", "k"}, {u8"ç", "k"}, {u8"ɐ", u8"ə"}, {u8"ɬ", "l"}, {u8"\u0303", ""},
    };
    for (const auto & entry : kE2M) replace(ps, entry.first, entry.second);

    ps = audio::syllabic_to_schwa(std::move(ps));

    if (british) {
        // Dead in upstream too, and kept that way on purpose. kE2M above is sorted longest
        // key first, and `e^ə` is not one of its keys, so the bare {"e", "A"} rule has
        // already turned every `e^ə` into `A^ə` before control reaches here — SQUARE comes
        // out of upstream as `skwˈAə`, never `skwˈɛː`. Making this line live would be the more
        // faithful transcription and the wrong change: Kokoro's bf_/bm_ voices were trained
        // on `Aə` for SQUARE, so `ɛː` would push en-GB off-distribution. Retained so this
        // function stays diffable line-for-line against misaki.
        replace(ps, u8"e^ə", u8"ɛː");
        replace(ps, u8"iə", u8"ɪə");
        replace(ps, u8"ə^ʊ", "Q");
    } else {
        replace(ps, u8"o^ʊ", "O");
        replace(ps, u8"ɜːɹ", u8"ɜɹ");
        replace(ps, u8"ɜː", u8"ɜɹ");
        replace(ps, u8"ɪə", u8"iə");
        replace(ps, u8"ː", "");        // en-us drops length marks; en-gb keeps them
    }
    replace(ps, "o", u8"ɔ");           // upstream: eSpeak < 1.52 compatibility
    replace(ps, u8"ɾ", "T");           // the flap is its own token, not a tap
    replace(ps, u8"ʔ", "t");           // ...and the glottal stop is the /t/ it stands for
    replace(ps, "^", "");
    replace(ps, "-", "");
    return prep::prepare_text(ps, kPhonemeSpacing);
}

std::string espeak_text(const std::string & text, const std::string & language, const std::filesystem::path & root) {
    return generic_kokoro_mapping(espeak_raw(text, language, root));
}

U cjk_number(uint64_t n, bool ja) {
    const U digits = ja ? U"零一二三四五六七八九" : U"零一二三四五六七八九";
    if (n < 10) return U(1, digits[n]);
    const std::vector<std::pair<uint64_t, U>> units = {
        {100000000, ja ? U"億" : U"亿"}, {10000, U"万"}, {1000, U"千"}, {100, U"百"}, {10, U"十"}};
    for (const auto & [unit, name] : units) if (n >= unit) {
        auto head = n / unit; auto rest = n % unit;
        auto out = ((head == 1 && (ja ? unit < 10000 : unit == 10)) ? U{} : cjk_number(head, ja)) + name;
        if (rest) {
            if (!ja && unit >= 100 && rest < unit / 10) out += U'零';
            out += cjk_number(rest, ja);
        }
        return out;
    }
    return {};
}
std::string normalize_numbers(const std::string & text, bool ja) {
    U out;
    const auto s = engine::text::utf8_to_utf32(text);
    for (size_t i = 0; i < s.size();) {
        char32_t c = s[i];
        if (text::fullwidth_ascii_graphics.contains(c)) c -= 0xfee0;
        if (c < U'0' || c > U'9') { out.push_back(c); ++i; continue; }
        std::string number;
        while (i < s.size()) {
            c = s[i]; if (text::fullwidth_digits.contains(c)) c -= 0xfee0;
            if (c < U'0' || c > U'9') break;
            number += static_cast<char>(c); ++i;
        }
        if (number.size() > 12) throw std::runtime_error("Kokoro CJK number exceeds 12 digits; spell it out");
        out += cjk_number(std::stoull(number), ja);
    }
    return engine::text::utf32_to_utf8(out);
}
}

struct MultilingualG2P::Impl {
    std::filesystem::path root;
    mutable std::once_flag ja_once, zh_once;
    mutable std::unordered_map<U, U> kana;
    mutable std::set<std::string> ja_words;
    mutable std::shared_ptr<const Value> zh;
    mutable std::unique_ptr<text::JiebaSegmenter> jieba;
    mutable std::unique_ptr<text::MandarinPinyinReader> pinyin;
    mutable std::unique_ptr<text::MecabReader> mecab;
    explicit Impl(std::filesystem::path path) : root(std::move(path)) {}
    void load_ja() const {
        std::call_once(ja_once, [&] {
            const auto g2p_path = root / "g2p/ja.json";
            if (!std::filesystem::is_regular_file(g2p_path)) {
                throw std::runtime_error(
                    "Kokoro Japanese G2P resources are not bundled in this GGUF; "
                    "re-export the model with --embed-multilingual-resources to use Japanese voices");
            }
            const auto unidic_path = root / "unidic";
            if (!std::filesystem::is_regular_file(unidic_path / "dicrc")) {
                throw std::runtime_error(
                    "Kokoro UniDic resources are not bundled in this GGUF; "
                    "re-export the model with --embed-multilingual-resources to use Japanese voices");
            }
            mecab = text::MecabReader::try_load(unidic_path, text::MecabReader::Dictionary::Unidic);
            if (!mecab) throw std::runtime_error("Missing Kokoro pronunciation library; set AUDIOCPP_MECAB_LIBRARY");
            auto value = engine::io::json::parse_file(g2p_path);
            for (const auto & [k, v] : value.require("kana").as_object()) kana.emplace(engine::text::utf8_to_utf32(k), engine::text::utf8_to_utf32(v.as_string()));
            for (const auto & v : value.require("words").as_array()) ja_words.insert(v.as_string());
        });
    }
    std::string japanese(const std::string & text) const {
        load_ja();
        struct Word { std::string surface; U reading; int type; };
        std::vector<Word> words;
        for (auto & token : mecab->read(normalize_numbers(text, true))) {
            if (token.reading.empty()) continue; // Misaki skips UniDic's no-pronunciation marker.
            const int type = !token.unknown || token.character_type == 7 ? 6 : token.character_type;
            words.push_back({std::move(token.surface), std::move(token.reading), type});
        }
        // Preserve Misaki's lexical grouping before inserting spaces.
        for (size_t i = 0; i < words.size(); ++i) {
            std::string combined; size_t last = i;
            for (size_t j = i; j < words.size() && words[j].type == words[i].type; ++j) {
                combined += words[j].surface;
                if (ja_words.count(combined)) last = j;
            }
            while (last > i) {
                words[i].surface += words[i + 1].surface;
                words[i].reading += words[i + 1].reading;
                words.erase(words.begin() + i + 1); --last;
            }
        }
        auto mapping = [&](const U & key) { auto it = kana.find(key); return it == kana.end() ? U{} : it->second; };
        U output;
        for (const auto & w : words) {
            U phonemes;
            auto surface = engine::text::utf8_to_utf32(w.surface);
            bool ascii = std::all_of(surface.begin(), surface.end(), [](char32_t c) { return c < 128; });
            if (ascii) phonemes = surface;
            else if (w.type != 6 && w.type != 3) continue;
            else for (size_t i = 0; i < w.reading.size(); ++i) {
                auto c = w.reading[i]; U key(1, c);
                auto prev = i ? w.reading.substr(i - 1, 2) : U{};
                auto next = w.reading.substr(i, 2);
                if (prev.size() == 2 && kana.count(prev)) { phonemes += mapping(prev); continue; }
                if (next.size() == 2 && kana.count(next)) continue;
                if (c == U'ー') { phonemes += U"ː"; continue; }
                if (c == U'っ') { phonemes += U"ʔ"; continue; }
                if (c == U'ん') {
                    auto after = i + 1 < w.reading.size() ? mapping(w.reading.substr(i + 1, 1)) : U{};
                    phonemes += after.empty() ? U"ɴ" : U(U"mpb").find(after[0]) != U::npos ? U"m" :
                        U(U"kɡ").find(after[0]) != U::npos ? U"ŋ" : U(U"ɲʨʥ").find(after[0]) != U::npos ? U"ɲ" :
                        U(U"ntdɾz").find(after[0]) != U::npos ? U"n" : U"ɴ";
                    continue;
                }
                if (U(U"ゃゅょぁぃぅぇぉ").find(c) != U::npos) continue;
                auto ps = mapping(key);
                if (ps.empty() && c != U' ' && c != 0x3099 && c != 0x309a)
                    throw std::runtime_error("Japanese pronunciation missing for: " + engine::text::utf32_to_utf8(key));
                phonemes += ps;
            }
            if (phonemes.empty()) continue;
            if (phonemes.size() == 1 && U(U"]).,?!:").find(phonemes[0]) != U::npos)
                while (!output.empty() && output.back() == U' ') output.pop_back();
            output += phonemes;
            if (!(phonemes.size() == 1 && U(U"([“").find(phonemes[0]) != U::npos)) output += U' ';
        }
        auto out = prep::prepare_text(engine::text::utf32_to_utf8(output), kPhonemeSpacing);
        replace(out, "(", u8"«"); replace(out, ")", u8"»");
        return out;
    }

    void load_zh() const {
        std::call_once(zh_once, [&] {
            const auto g2p_path = root / "g2p/zh.json";
            if (!std::filesystem::is_regular_file(g2p_path)) {
                throw std::runtime_error(
                    "Kokoro Chinese G2P resources are not bundled in this GGUF; "
                    "re-export the model with --embed-multilingual-resources to use Chinese voices");
            }
            zh = std::make_shared<Value>(engine::io::json::parse_file(g2p_path));
            jieba = std::make_unique<text::JiebaSegmenter>(
                std::shared_ptr<const Value>(zh, &zh->require("frequency")), zh->require("total").as_number(),
                zh->require("start"), zh->require("transition"), zh->require("emission"));
            pinyin = std::make_unique<text::MandarinPinyinReader>(
                zh->require("chars").as_object(), zh->require("phrases").as_object());
        });
    }

    static std::string prepare_chinese(const std::string & input) {
        static const std::vector<text::CodepointReplacement> punctuation = {
            {{U'、', U'、'}, ", "}, {{U'，', U'，'}, ", "}, {{U'。', U'。'}, ". "},
            {{U'．', U'．'}, ". "}, {{U'！', U'！'}, "! "}, {{U'：', U'：'}, ": "},
            {{U'；', U'；'}, "; "}, {{U'？', U'？'}, "? "}, {{U'«', U'«'}, " “"},
            {{U'»', U'»'}, "” "}, {{U'《', U'《'}, " “"}, {{U'》', U'》'}, "” "},
            {{U'「', U'「'}, " “"}, {{U'」', U'」'}, "” "}, {{U'【', U'【'}, " “"},
            {{U'】', U'】'}, "” "}, {{U'（', U'（'}, " ("}, {{U'）', U'）'}, ") "}
        };
        const auto mapped = text::replace_codepoints(input, punctuation);
        return prep::prepare_text(mapped, {prep::UnicodeForm::Preserve, prep::Whitespace::Trim});
    }

    std::string chinese_ipa(const std::vector<text::PinyinReading> & readings) const {
        const auto & ipa = zh->require("ipa").as_object();
        std::string out;
        bool previous_syllable = false;
        for (const auto & reading : readings) {
            if (reading.kind == text::PinyinReading::Kind::Unresolved)
                throw std::runtime_error("Missing Chinese pronunciation for " + reading.value);
            if (reading.kind == text::PinyinReading::Kind::Literal) {
                out += reading.value;
            } else {
                if (previous_syllable && reading.word_start) out += ' ';
                const auto found = ipa.find(reading.value);
                if (found == ipa.end()) throw std::runtime_error("Missing Chinese pinyin mapping: " + reading.value);
                out += found->second.as_string();
            }
            previous_syllable = reading.kind == text::PinyinReading::Kind::Syllable;
        }
        return out;
    }

    std::string chinese(const std::string & input) const {
        load_zh();
        const auto prepared = prepare_chinese(input);
        const auto normalized = normalize_numbers(prepared, false);
        const auto readings = pinyin->pronounce(normalized, *jieba, text::HanCoverage::UnifiedIdeographs);
        return chinese_ipa(readings);
    }
};
MultilingualG2P::MultilingualG2P(const std::filesystem::path & root) : impl_(std::make_unique<Impl>(root)) {}
MultilingualG2P::~MultilingualG2P() = default;
std::string MultilingualG2P::phonemize(const std::string & text, const std::string & language) const {
    if (language == "j") return impl_->japanese(text);
    if (language == "z") return impl_->chinese(text);
    static const std::map<std::string, std::string> langs = {{"a", "en-us"}, {"b", "en"},
        {"e", "es"}, {"f", "fr-fr"}, {"h", "hi"}, {"i", "it"}, {"p", "pt-br"}};
    auto it = langs.find(language);
    if (it == langs.end()) throw std::runtime_error("Unsupported Kokoro language: " + language);
    // English has its own mapping upstream, and gets it here too.
    if (language == "a" || language == "b") {
        return english_kokoro_mapping(espeak_raw(text, it->second, impl_->root), language == "b");
    }
    return espeak_text(text, it->second, impl_->root);
}
}
