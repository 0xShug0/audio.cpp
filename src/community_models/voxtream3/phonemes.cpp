#include "engine/community_models/voxtream3/phonemes.h"

#include "engine/framework/text/codepoints.h"
#include "engine/framework/text/pronunciation/mandarin_pinyin.h"
#include "engine/framework/text/pronunciation/jieba_segmenter.h"
#include "engine/framework/text/pronunciation/japanese_kanji.h"
#include "engine/framework/text/transliteration/japanese_kana.h"
#include "engine/framework/text/TN/frontend.h"
#include "engine/framework/text/TN/languages.h"
#include "engine/framework/text/espeak_phonemizer.h"
#include "engine/framework/text/language.h"
#include "engine/framework/text/preparation.h"
#include "engine/framework/runtime/errors.h"

#include <utf8proc.h>

#include <algorithm>
#include <set>
#include <stdexcept>
#include <sstream>
#include <unordered_set>

namespace engine::community_models::voxtream3 {
namespace tn = text::normalization;

PhoneVocabulary::PhoneVocabulary(const io::json::Value & vocabulary) {
    int32_t id = 5;
    for (const auto & root : vocabulary.require("roots").as_array()) roots_.emplace(root.as_string(), id++);
    for (const auto & [key, value] : vocabulary.require("stress").as_object()) stress_.emplace(key, value.as_i64());
    id = 1;
    for (const auto & tone : vocabulary.require("tones").as_array()) tones_.emplace(tone.as_string(), id++);
    id = 1;
    for (const auto & mark : vocabulary.require("marks").as_array()) {
        mark_order_.push_back(mark.as_string());
        marks_.emplace(mark.as_string(), id++);
    }
    const auto & sizes = vocabulary.require("vocab_sizes").as_array();
    const std::array<int64_t, 7> expected{162, 4, 2, 5, 2, 18, 17};
    if (sizes.size() != expected.size()) throw std::runtime_error("VoXtream3 requires seven phoneme streams");
    for (size_t i = 0; i < expected.size(); ++i) {
        if (sizes[i].as_i64() != expected[i]) throw std::runtime_error("VoXtream3 phoneme vocabulary does not match the checkpoint");
    }
}

PhoneRow PhoneVocabulary::row(const std::string & phoneme) const {
    static const std::unordered_map<uint32_t, std::string> marks{
        {U'ʲ', "palatalized"}, {U'ʰ', "aspirated"}, {U'ʷ', "labialized"},
        {U'ˤ', "pharyngealized"}, {U'ʼ', "ejective"}, {U'ˀ', "glottalized"},
        {U'̃', "nasalized"}, {U'̩', "syllabic"}, {U'̍', "syllabic"},
        {U'̯', "non-syllabic"}, {U'̥', "voiceless"}, {U'̊', "voiceless"},
        {U'̪', "dental"}, {U'̻', "laminal"}, {U'̺', "apical"},
        {U'̝', "raised"}, {U'͈', "tense"}, {U'̆', "extra-short"}};
    const auto raw = text::decode_codepoints(tn::prepare_text(phoneme, {tn::UnicodeForm::Preserve, tn::Whitespace::Trim}));
    auto letters = raw;
    while (!letters.empty() && (letters.front() == '.' || letters.front() == ',')) letters.erase(letters.begin());
    while (!letters.empty() && (letters.back() == '.' || letters.back() == ',')) letters.pop_back();
    const bool has_tone = std::any_of(letters.begin(), letters.end(), [](uint32_t c) { return c >= U'˥' && c <= U'˩'; });
    std::vector<uint32_t> root, tone, stress;
    std::set<std::string> annotations;
    for (uint32_t c : letters) {
        if (c == U'ˈ' || c == U'ˌ' || c == U'ˊ') {
            if (stress.empty()) stress.push_back(c);
        } else if (has_tone && ((c >= U'˥' && c <= U'˩') || c == U'ˀ')) {
            tone.push_back(c);
        } else if (const auto it = marks.find(c); it != marks.end()) {
            annotations.insert(it->second);
        } else if (c != U'͡') {
            if (c == U'ε') c = U'ɛ';
            else if (c == U'g') c = U'ɡ';
            if (c != U'ː' || root.empty() || root.back() != U'ː') root.push_back(c);
        }
    }
    bool long_phone = false;
    if (std::all_of(root.begin(), root.end(), [](uint32_t c) { return c == U'ː'; })) {
        // Upstream keeps a standalone mark as a root rather than dropping it.
        root.clear();
        for (uint32_t c : raw) if (c != U'ˈ' && c != U'ˌ' && c != U'ˊ') root.push_back(c);
        annotations.clear();
        tone.clear();
    } else {
        if (!root.empty() && root.back() == U'ː') {
            long_phone = true;
            root.pop_back();
        }
        while (root.size() >= 2 && root.size() % 2 == 0 &&
               std::equal(root.begin(), root.begin() + root.size() / 2, root.begin() + root.size() / 2)) {
            root.resize(root.size() / 2);
            long_phone = true;
        }
    }
    PhoneRow result{3, 0, 0, 0, 0, 0, 0};
    const auto root_id = roots_.find(text::encode_codepoints(root));
    if (root_id == roots_.end()) return result;
    result[0] = root_id->second;
    if (const auto it = stress_.find(text::encode_codepoints(stress)); it != stress_.end()) result[1] = it->second;
    result[2] = long_phone ? 1 : 0;
    if (const auto it = tones_.find(text::encode_codepoints(tone)); it != tones_.end()) result[5] = it->second;
    std::string combined;
    for (const auto & mark : annotations) {
        if (!combined.empty()) combined += '+';
        combined += mark;
    }
    if (const auto it = marks_.find(combined); it != marks_.end()) result[6] = it->second;
    else {
        for (const auto & mark : mark_order_) {
            if (annotations.count(mark)) {
                result[6] = marks_.at(mark);
                break;
            }
        }
    }
    return result;
}

namespace {
using Phones = std::vector<std::string>;
using Groups = std::vector<Phones>;
struct Word {
    std::string form;
    char mark = 0;
    bool numeric_field = false;
};

tn::Language multilingual_rules() {
    // A written number owns a single word boundary even when spoken as
    // several words. Canonicalize the digits and let the voice read them.
    tn::NumericSyntax syntax;
    syntax.groupings = {" "};
    syntax.compounds = tn::NumericCompounds::SplitPunctuation;
    return {"multilingual", tn::numeric_rules(syntax, {tn::NumericClass::Number}),
        [](const tn::Value & value, const tn::Context &) {
            const auto & number = std::get<tn::Number>(value);
            std::string result = number.negative ? "-" : "";
            result += number.integer;
            if (!number.fraction.empty()) result += "." + number.fraction;
            return result;
        }};
}

tn::Language english_rules() {
    tn::EnglishOptions options;
    options.money_patterns = {
        {{{"currency", "USD"}, {"integer", "0"}, {"fraction", "0[1-9]|[1-9][0-9]"}, {"scale", ""}, {"negative", "false"}}, "{minor_words} {minor_unit}"},
        {{{"currency", "USD"}, {"fraction", "0[1-9]|[1-9][0-9]"}, {"scale", ""}}, "{major_words} {major_unit} {minor_words} {minor_unit}"},
        {{}, "{default}"},
    };
    options.time_patterns = {
        {{{"second", ""}, {"minute", "0"}}, "{hour_words} {meridiem_words}"},
        {{}, "{default}"},
    };
    auto pack = tn::english(std::move(options));
    // Upstream reads a clock without a suffix in twelve-hour time.
    pack.verbalize = [read = std::move(pack.verbalize)](const tn::Value & value, const tn::Context & context) {
        if (const auto * clock = std::get_if<tn::Time>(&value); clock && !clock->second && clock->meridiem.empty()) {
            auto time = *clock;
            time.meridiem = time.hour >= 12 ? "pm" : "am";
            time.hour = (time.hour + 11) % 12 + 1;
            return read(time, context);
        }
        return read(value, context);
    };
    return pack;
}

std::string prepare_input(const std::string & input) {
    auto chars = text::utf8_to_utf32(tn::prepare_text(input, {tn::UnicodeForm::NFKC, tn::Whitespace::Collapse,
                                                              tn::LetterCase::Preserve, tn::Quotes::Ascii}));
    for (auto & cp : chars) {
        if (cp == U'।' || cp == U'॥' || cp == U'。') cp = '.';
        if (cp == U'、') cp = ',';
        if (cp == U'ʼ') cp = U'\'';
        if (cp == U'–' || cp == U'—' || cp == U'−') cp = '-';
    }
    return text::utf32_to_utf8(chars);
}

std::vector<Word> split_words(const std::string & input, const std::string & code) {
    const auto chars = text::utf8_to_utf32(input);
    std::vector<Word> words;
    std::u32string token;
    bool field = false;
    auto flush = [&](bool separator = false) {
        if (token.empty()) return;
        words.push_back({text::utf32_to_utf8(token), 0, field || separator});
        field = separator;
        token.clear();
    };
    for (size_t i = 0; i < chars.size(); ++i) {
        auto c = chars[i];
        const auto prev = i ? chars[i - 1] : 0;
        const auto next = i + 1 < chars.size() ? chars[i + 1] : 0;
        const bool numeric = text::is_ascii_digit(prev) && text::is_ascii_digit(next);
        if (!c) continue;
        if (c == ' ' || std::u32string_view(U"\"“”„«»()[]{}<>*#•|~^_\\/@¡¿·").find(c) != std::u32string_view::npos ||
            (numeric && (c == ':' || c == '-'))) {
            flush(numeric && (c == ':' || c == '-'));
            continue;
        }
        if (c == '\'' && !(text::is_unicode_letter(prev) && text::is_unicode_letter(next))) continue;
        if (c == 0x200b || c == 0xfeff || c == 0xad || c == 0xfe0f ||
            utf8proc_get_property(c)->boundclass == UTF8PROC_BOUNDCLASS_EXTENDED_PICTOGRAPHIC) continue;
        if (c == '.' && next == '.') {
            while (i + 1 < chars.size() && chars[i + 1] == '.') ++i;
            c = ',';
        }
        if (c == ':' || c == ';' || c == U'…' || (c == '-' && (!next || next == ' '))) c = ',';
        if (c == '!' || c == '?' || ((c == '.' || c == ',') && !numeric)) {
            flush();
            if (!words.empty() && !words.back().mark) words.back().mark = static_cast<char>(c);
        } else {
            token += c;
        }
    }
    flush();
    const bool ordinal = code == "de" || code == "nl" || code == "hu";
    for (size_t i = 1; i < words.size(); ++i) {
        auto & word = words[i - 1];
        auto & next = words[i].form;
        const bool number = std::all_of(word.form.begin(), word.form.end(), text::is_ascii_digit);
        if (word.mark == '.' && (number ? ordinal : text::is_unicode_letter(text::utf8_to_utf32(word.form).back()) &&
                utf8proc_islower(text::first_codepoint(next)))) {
            word.form += '.';
            word.mark = 0;
            if (number && code == "de") {
                auto letters = text::utf8_to_utf32(next);
                letters.front() = utf8proc_tolower(letters.front());
                next = text::utf32_to_utf8(letters);
            }
        }
    }
    return words;
}

constexpr std::u32string_view vowels = U"aeiouyɑɐɒæəɘɚɛɜɝɞɨɪɔøœɶʉʊʌɯɤʏ";

// eSpeak's language voices sometimes emit mnemonic spellings rather than IPA.
std::string clean_espeak_phone(std::string phone) {
    std::string stress;
    while (phone.rfind("ˈ", 0) == 0 || phone.rfind("ˌ", 0) == 0) {
        stress = phone.substr(0, 2);
        phone.erase(0, 2);
    }
    static const std::unordered_map<std::string, std::string> mnemonics{
        {"S", "ʃ"}, {"Z", "ʒ"}, {"N", "ŋ"}, {"X", "χ"}, {"A", "ɑ"},
        {"tS", "tʃ"}, {"dZ", "dʒ"}, {"oe", "ø"}, {"r.", "ɽ"},
        {"u\"", "ʉ"}, {"u\"ː", "ʉː"}, {"ʦ", "ts"}};
    if (const auto found = mnemonics.find(phone); found != mnemonics.end()) return stress + found->second;
    if (!phone.empty() && std::all_of(phone.begin(), phone.end(), text::is_ascii_digit)) return {};
    auto symbols = text::decode_codepoints(phone);
    if (!symbols.empty() && symbols.back() == '-') symbols.pop_back();
    const bool vowel = !symbols.empty() && vowels.find(symbols.front()) != vowels.npos;
    std::vector<uint32_t> ipa;
    for (auto c : symbols) {
        if (c == '`') { if (!vowel) ipa.push_back(U'ʼ'); }
        else ipa.push_back(c == '#' ? 0x0325 : c == '^' ? U'ʲ' : c == '[' ? 0x032A :
                           c == ':' ? U'ː' : c == '?' ? U'ʔ' : c == '+' ? U'˦' : c);
    }
    return ipa.empty() ? std::string{} : stress + text::encode_codepoints(ipa);
}

// Preserve the contextual phonemes and recover source-word boundaries from the
// stand-alone readings, with the same edit-distance/backtracking order as upstream.
std::vector<std::vector<std::string>> align_phone_words(
    const std::vector<std::string> & phones, const std::vector<std::vector<std::string>> & alone) {
    const auto base = [](std::string phone) {
        while (phone.rfind("ˈ", 0) == 0 || phone.rfind("ˌ", 0) == 0) phone.erase(0, 2);
        while (phone.size() >= 2 && phone.compare(phone.size() - 2, 2, "ː") == 0) phone.resize(phone.size() - 2);
        return phone;
    };
    std::vector<std::string> reference, actual;
    std::vector<size_t> owners;
    for (size_t word = 0; word < alone.size(); ++word) for (const auto & phone : alone[word]) {
        reference.push_back(base(phone)); owners.push_back(word);
    }
    for (const auto & phone : phones) actual.push_back(base(phone));
    std::vector<std::vector<std::string>> output(alone.size());
    if (reference.empty() || actual.empty()) return output;
    const auto n = actual.size(), m = reference.size();
    // Only the traceback directions need to survive the current cost row.
    enum Step : uint8_t { diagonal, up, left };
    std::vector<Step> path(n * m);
    std::vector<size_t> cost(m + 1);
    for (size_t j = 0; j <= m; ++j) cost[j] = j;
    for (size_t i = 1; i <= n; ++i) {
        size_t prior = cost[0];
        cost[0] = i;
        for (size_t j = 1; j <= m; ++j) {
            const auto sub = prior + (actual[i - 1] != reference[j - 1]);
            const auto del = cost[j] + 1, ins = cost[j - 1] + 1;
            prior = cost[j];
            cost[j] = std::min({sub, del, ins});
            path[(i - 1) * m + j - 1] = cost[j] == sub ? diagonal : cost[j] == del ? up : left;
        }
    }
    std::vector<int64_t> assignment(n, -1);
    size_t i = n, j = m;
    while (i && j) {
        const auto step = path[(i - 1) * m + j - 1];
        if (step == diagonal) {
            assignment[i - 1] = static_cast<int64_t>(owners[j - 1]);
            --i;
            --j;
        } else if (step == up) --i;
        else --j;
    }
    int64_t last = -1, next = 0;
    for (auto & owner : assignment) { if (owner < 0) owner = last; last = owner; }
    for (auto owner : assignment) if (owner >= 0) { next = owner; break; }
    for (size_t k = 0; k < n; ++k) {
        if (assignment[k] < 0) assignment[k] = next;
        if (k && assignment[k] < assignment[k - 1]) assignment[k] = assignment[k - 1];
        output[static_cast<size_t>(assignment[k])].push_back(phones[k]);
    }
    return output;
}

Groups read_groups(const audio::EspeakPhonemizer & reader, const std::string & value) {
    audio::EspeakOptions options{};
    options.phone_separator = "|";
    std::istringstream input(reader.phonemize(value, options));
    Groups groups;
    for (std::string word; input >> word;) {
        Phones phones;
        std::istringstream parts(word);
        for (std::string phone; std::getline(parts, phone, '|');) {
            auto clean = clean_espeak_phone(std::move(phone));
            if (!clean.empty()) phones.push_back(std::move(clean));
        }
        if (!phones.empty()) groups.push_back(std::move(phones));
    }
    return groups;
}

struct Reading {
    Phones phones;
    char mark = 0;
};

std::vector<std::string> pinyin_phones(std::string syllable) {
    if (syllable.empty() || syllable.back() < '1' || syllable.back() > '5')
        throw runtime::InvalidRequestError("VoXtream3 cannot pronounce " + syllable + ". Supply phonemes.");
    static const std::array<std::string, 5> tones{"˥", "˧˥", "˨˩˦", "˥˩", ""};
    const auto & letters = tones[syllable.back() - '1'];
    syllable.pop_back();
    static const std::unordered_map<std::string, std::array<std::string, 2>> syllabic{
        {"m", {"", "m̩"}}, {"n", {"", "n̩"}}, {"ng", {"", "ŋ̍"}},
        {"hm", {"x", "m̩"}}, {"hn", {"x", "n̩"}}, {"hng", {"x", "ŋ̍"}}};
    if (const auto found = syllabic.find(syllable); found != syllabic.end()) {
        if (found->second[0].empty()) return {found->second[1] + letters};
        return {found->second[0], found->second[1] + letters};
    }
    static const std::unordered_map<std::string, std::string> initials{
        {"b", "p"}, {"p", "pʰ"}, {"m", "m"}, {"f", "f"}, {"d", "t"}, {"t", "tʰ"},
        {"n", "n"}, {"l", "l"}, {"g", "k"}, {"k", "kʰ"}, {"h", "x"}, {"j", "tɕ"},
        {"q", "tɕʰ"}, {"x", "ɕ"}, {"zh", "ʈʂ"}, {"ch", "ʈʂʰ"}, {"sh", "ʂ"},
        {"r", "ʐ"}, {"z", "ts"}, {"c", "tsʰ"}, {"s", "s"}};
    static const std::unordered_map<std::string, std::array<std::string, 3>> finals{
        {"a", {"", "a", ""}}, {"o", {"", "o", ""}}, {"e", {"", "ɤ", ""}}, {"ê", {"", "ɛ", ""}},
        {"ai", {"", "ai", ""}}, {"ei", {"", "ei", ""}}, {"ao", {"", "au", ""}}, {"ou", {"", "ou", ""}},
        {"an", {"", "a", "n"}}, {"en", {"", "ə", "n"}}, {"ang", {"", "ɑ", "ŋ"}},
        {"eng", {"", "ə", "ŋ"}}, {"ong", {"", "ʊ", "ŋ"}}, {"er", {"", "ɚ", ""}},
        {"i", {"", "i", ""}}, {"ia", {"j", "a", ""}}, {"ie", {"j", "ɛ", ""}}, {"io", {"j", "o", ""}},
        {"iao", {"j", "au", ""}}, {"iu", {"j", "ou", ""}}, {"iou", {"j", "ou", ""}},
        {"ian", {"j", "ɛ", "n"}}, {"in", {"", "i", "n"}}, {"iang", {"j", "ɑ", "ŋ"}},
        {"ing", {"", "i", "ŋ"}}, {"iong", {"j", "ʊ", "ŋ"}},
        {"u", {"", "u", ""}}, {"ua", {"w", "a", ""}}, {"uo", {"w", "o", ""}}, {"uai", {"w", "ai", ""}},
        {"ui", {"w", "ei", ""}}, {"uei", {"w", "ei", ""}}, {"uan", {"w", "a", "n"}},
        {"un", {"w", "ə", "n"}}, {"uen", {"w", "ə", "n"}}, {"uang", {"w", "ɑ", "ŋ"}}, {"ueng", {"w", "ə", "ŋ"}},
        {"ü", {"", "y", ""}}, {"üe", {"ɥ", "ɛ", ""}}, {"üan", {"ɥ", "ɛ", "n"}}, {"ün", {"", "y", "n"}}};
    std::string initial = syllable.substr(0, 2);
    if (initial != "zh" && initial != "ch" && initial != "sh") initial = syllable.substr(0, 1);
    std::string final;
    if (initial == "y" || initial == "w") {
        final = syllable.substr(1);
        if (initial == "y") {
            if (final.rfind("u", 0) == 0) final.replace(0, 1, "ü");
            else if (final.rfind("i", 0) != 0) final = "i" + final;
        } else if (final != "u") final = "u" + final;
        initial.clear();
    } else if (initials.count(initial)) {
        final = syllable.substr(initial.size());
        if ((initial == "j" || initial == "q" || initial == "x") && final.rfind("u", 0) == 0) final.replace(0, 1, "ü");
    } else { initial.clear(); final = syllable; }
    const auto found = finals.find(final);
    if (found == finals.end()) throw runtime::InvalidRequestError("VoXtream3 unsupported pinyin: " + syllable);
    auto [medial, nucleus, coda] = found->second;
    if (final == "i" && (initial == "z" || initial == "c" || initial == "s")) nucleus = "ɹ̩";
    else if (final == "i" && (initial == "zh" || initial == "ch" || initial == "sh" || initial == "r")) nucleus = "ɻ̩";
    else if (final == "o" && (initial == "b" || initial == "p" || initial == "m" || initial == "f")) medial = "w";
    std::vector<std::string> output;
    if (!initial.empty()) output.push_back(initials.at(initial));
    if (!medial.empty()) output.push_back(medial);
    output.push_back(nucleus + letters);
    if (!coda.empty()) output.push_back(coda);
    return output;
}


struct Mandarin {
    text::MandarinPinyinReader pinyin;
    text::JiebaSegmenter jieba;
    tn::Frontend normalizer{tn::chinese()};

    explicit Mandarin(const assets::ResourceBundle & resources)
        : pinyin(resources.require_file("pinyin_characters"), resources.require_file("pinyin_phrases")),
          jieba(resources.require_file("jieba_dictionary"), resources.require_file("jieba_model")) {}

    std::vector<Reading> read(const std::string & input, const audio::EspeakPhonemizer & english) const {
        std::vector<Reading> words;
        // Phrase readings span Jieba boundaries. Segment only to place word ends.
        text::PinyinOptions options;
        options.v_to_u = true;
        for (const auto & run : text::MandarinPinyinReader::split_runs(normalizer.normalize(input))) {
            auto readings = pinyin.lazy_pinyin(run, options);
            if (readings.size() == 1 && readings.front() == run) {
                const auto first = run.find_first_not_of(' ');
                if (!words.empty() && first != run.npos && std::string_view(".,?!").find(run[first]) != run.npos)
                    words.back().mark = run[first];
                for (const auto & part : split_words(run, "en")) {
                    for (auto & phones : read_groups(english, part.form)) words.push_back({std::move(phones)});
                    if (part.mark && !words.empty()) words.back().mark = part.mark;
                }
                continue;
            }
            text::apply_mandarin_tone_sandhi(text::utf8_to_utf32(run), readings);
            size_t index = 0;
            for (const auto & word : jieba.cut(run)) {
                Reading spoken;
                const auto end = index + text::count_codepoints(word);
                for (; index < end; ++index) {
                    auto phones = pinyin_phones(readings.at(index));
                    spoken.phones.insert(spoken.phones.end(), phones.begin(), phones.end());
                }
                words.push_back(std::move(spoken));
            }
        }
        return words;
    }
};

struct Japanese {
    text::IpadicKanjiReader dictionary;
    tn::Frontend normalizer{tn::japanese()};
    std::unordered_map<std::string, std::vector<std::string>> kana;
    explicit Japanese(const assets::ResourceBundle & resources)
        : dictionary(resources.require_file("ipadic_analysis")) {
        const auto vowels = text::decode_codepoints("aiɯeo");
        const std::array<std::pair<std::string, std::string>, 14> rows{{
            {"k", "カキクケコ"}, {"ɡ", "ガギグゲゴ"}, {"s", "サシスセソ"}, {"z", "ザジズゼゾ"},
            {"t", "タチツテト"}, {"d", "ダヂヅデド"}, {"n", "ナニヌネノ"}, {"h", "ハヒフヘホ"},
            {"b", "バビブベボ"}, {"p", "パピプペポ"}, {"m", "マミムメモ"}, {"ɾ", "ラリルレロ"},
            {"", "アイウエオ"}, {"", "ァィゥェォ"}}};
        for (const auto & [c, row] : rows) {
            const auto chars = text::decode_codepoints(row);
            for (size_t i = 0; i < chars.size(); ++i) {
                auto & entry = kana[text::encode_codepoints({chars[i]})];
                if (!c.empty()) entry.push_back(c);
                entry.push_back(text::encode_codepoints({vowels[i]}));
            }
        }
        const auto add = [&](const std::string & pairs) {
            std::istringstream stream(pairs);
            std::string pair;
            while (stream >> pair) {
                const auto equal = pair.find('=');
                std::vector<std::string> values;
                std::istringstream parts(pair.substr(equal + 1));
                std::string value;
                while (std::getline(parts, value, ',')) values.push_back(value);
                kana[pair.substr(0, equal)] = std::move(values);
            }
        };
        add("シ=ɕ,i ジ=dʑ,i チ=tɕ,i ヂ=dʑ,i ツ=ts,ɯ ヅ=z,ɯ ニ=ɲ,i ヒ=ç,i フ=ɸ,ɯ "
            "ヤ=j,a ユ=j,ɯ ヨ=j,o ワ=w,a ヰ=i ヱ=e ヲ=o ン=ɴ ヴ=b,ɯ ヮ=w,a ャ=j,a ュ=j,ɯ ョ=j,o");
        std::istringstream palatal("キ=kʲ ギ=ɡʲ シ=ɕ ジ=dʑ チ=tɕ ヂ=dʑ ニ=ɲ ヒ=ç ビ=bʲ ピ=pʲ ミ=mʲ リ=ɾʲ テ=tʲ デ=dʲ フ=ɸʲ ヴ=bʲ");
        std::string pair;
        const auto small = text::decode_codepoints("ャュョェ");
        const auto small_vowels = text::decode_codepoints("aɯoe");
        while (palatal >> pair) {
            const auto equal = pair.find('=');
            for (size_t i = 0; i < small.size(); ++i) kana[pair.substr(0, equal) + text::encode_codepoints({small[i]})] =
                {pair.substr(equal + 1), text::encode_codepoints({small_vowels[i]})};
        }
        std::istringstream loans("フ=ɸ ヴ=b ツ=ts ウ=w ク=k,w グ=ɡ,w ス=s ズ=z テ=t デ=d ト=t ド=d イ=j");
        const auto loan_small = text::decode_codepoints("ァィゥェォ");
        while (loans >> pair) {
            const auto equal = pair.find('=');
            std::vector<std::string> c;
            std::istringstream stream(pair.substr(equal + 1));
            std::string piece;
            while (std::getline(stream, piece, ',')) c.push_back(piece);
            for (size_t i = 0; i < loan_small.size(); ++i) {
                auto value = c; value.push_back(text::encode_codepoints({vowels[i]}));
                kana.try_emplace(pair.substr(0, equal) + text::encode_codepoints({loan_small[i]}), std::move(value));
            }
        }
        add("クヮ=k,w,a グヮ=ɡ,w,a");
    }
    // IPAdic has no pitch accent or Open JTalk devoicing annotations. Apply
    // the context rules inferable from the mora sequence, including across words.
    static bool devoice(std::u32string_view mora, char32_t next) {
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

    std::vector<Reading> read(const std::string & input, const audio::EspeakPhonemizer & english) const {
        const auto segments = dictionary.analyze(normalizer.normalize(input));
        std::vector<Reading> words;
        const auto reading = [](const auto & segment) {
            const auto & kana = segment.pronunciation == "*" ? segment.surface : segment.pronunciation;
            return text::utf8_to_utf32(text::to_katakana(kana, {true, false, false}));
        };
        bool geminate = false;
        bool previous_devoiced = false;
        std::u32string next;
        if (!segments.empty()) next = reading(segments.front());
        for (size_t n = 0; n < segments.size(); ++n) {
            const auto & segment = segments[n];
            const auto chars = std::move(next);
            next = n + 1 < segments.size() ? reading(segments[n + 1]) : std::u32string{};
            if (segment.surface.find_first_not_of(" \n\t\r") == std::string::npos) continue;
            if (segment.surface.find_first_not_of(".,?!") == std::string::npos) {
                if (geminate && !words.empty()) words.back().phones.push_back("ʔ");
                geminate = previous_devoiced = false;
                if (!words.empty()) words.back().mark = segment.surface.front();
                continue;
            }
            Reading word;
            for (size_t i = 0; i < chars.size();) {
                const auto start = i;
                const auto current = chars[i];
                std::string key = text::encode_codepoints({current});
                auto found = kana.end();
                if (i + 1 < chars.size()) found = kana.find(text::encode_codepoints({current, chars[i + 1]}));
                if (found != kana.end()) i += 2;
                else { found = kana.find(key); ++i; }
                if (found != kana.end()) {
                    auto mora = found->second;
                    if (geminate) {
                        if (mora[0] == "a" || mora[0] == "i" || mora[0] == "ɯ" || mora[0] == "e" || mora[0] == "o" || mora[0] == "ɴ")
                            word.phones.push_back("ʔ");
                        else mora[0] += "ː";
                        geminate = false;
                    }
                    const auto following = i < chars.size() ? chars[i] : next.empty() ? U' ' : next.front();
                    const bool polite = i == chars.size() && (chars == U"デス" || chars == U"マス") &&
                        following != U'?' && following != U'ー';
                    const auto syllable = std::u32string_view(chars).substr(start, i - start);
                    previous_devoiced = polite || (!previous_devoiced && devoice(syllable, following));
                    if (previous_devoiced) mora.back() += "̥";
                    // IPAdic stores orthographic おう/えい where Open JTalk's NJD
                    // pronunciation stage emits a long vowel.
                    if (mora.size() == 1 && !word.phones.empty() &&
                        ((mora[0] == "ɯ" && word.phones.back() == "o") ||
                         (mora[0] == "i" && word.phones.back() == "e"))) word.phones.back() += "ː";
                    else word.phones.insert(word.phones.end(), mora.begin(), mora.end());
                } else if (current == 0x30c3) geminate = true;
                else if (text::is_cjk_unified_ideograph(current)) {
                    throw runtime::InvalidRequestError("Japanese dictionary has no reading for " + key);
                }
                else if (current == 0x30fc) {
                    if (!word.phones.empty() && word.phones.back().find("ː") == std::string::npos) word.phones.back() += "ː";
                }
            }
            if (word.phones.empty() && std::all_of(segment.surface.begin(), segment.surface.end(), [](unsigned char c) { return c < 128; })) {
                for (auto & group : read_groups(english, segment.surface))
                    word.phones.insert(word.phones.end(), group.begin(), group.end());
            }
            if (!word.phones.empty()) words.push_back(std::move(word));
        }
        if (geminate && !words.empty()) words.back().phones.push_back("ʔ");
        return words;
    }
};

std::vector<Reading> read_words(const audio::EspeakPhonemizer & reader, const std::string & value,
                                const std::string & code) {
    auto words = split_words(value, code);
    // Keep expanded Czech cardinals in one word. Clock and range fields
    // are separate eSpeak readings, so leave those to the voice.
    if (code == "cs") {
        static const tn::Frontend czech(tn::czech());
        for (auto & word : words) {
            if (!word.numeric_field && std::all_of(word.form.begin(), word.form.end(), text::is_ascii_digit))
                word.form = czech.normalize(word.form);
        }
    }
    std::vector<Reading> output;
    for (size_t first = 0; first < words.size();) {
        size_t last = first + 1;
        while (last < words.size() && words[last - 1].mark == 0) ++last;
        std::string clause;
        bool plain = true;
        for (size_t w = first; w < last; ++w) {
            if (!clause.empty()) clause += ' ';
            clause += words[w].form;
            const auto chars = text::decode_codepoints(words[w].form);
            plain &= std::all_of(chars.begin(), chars.end(), [](uint32_t c) {
                return text::is_unicode_letter(c) || c == '\'' || c == '-';
            });
        }
        auto groups = read_groups(reader, clause);
        size_t count = 0;
        for (const auto & group : groups) count += group.size();
        if (count > 6000) throw runtime::InvalidRequestError("VoXtream3 text exceeds 6000 phoneme rows");
        if (last == first + 1 && groups.size() != 1) {
            Phones all;
            for (const auto & group : groups) all.insert(all.end(), group.begin(), group.end());
            groups = {std::move(all)};
        } else if (groups.size() != last - first || !plain) {
            std::vector<std::vector<std::string>> alone;
            bool one_group = true;
            for (size_t w = first; w < last; ++w) {
                const auto spoken = read_groups(reader, words[w].form);
                one_group &= spoken.size() == 1;
                std::vector<std::string> flattened;
                for (const auto & group : spoken) flattened.insert(flattened.end(), group.begin(), group.end());
                alone.push_back(std::move(flattened));
            }
            if (groups.size() != last - first || !one_group) {
                std::vector<std::string> flattened;
                for (const auto & group : groups) flattened.insert(flattened.end(), group.begin(), group.end());
                groups = align_phone_words(flattened, alone);
            }
        }
        for (size_t w = first; w < last; ++w) {
            auto & phones = groups[w - first];
            if (!phones.empty()) output.push_back({std::move(phones), words[w].mark});
            else if (!output.empty() && !output.back().mark) output.back().mark = words[w].mark;
        }
        first = last;
    }
    return output;
}

std::vector<Reading> read_stream(const audio::EspeakPhonemizer & reader, const std::string & value,
                                 const std::string & code, const std::string & previous) {
    auto words = read_words(reader, value, code);
    if (words.empty()) return words;
    // Upstream reads a chunk between the preceding word and a repeated final word.
    // Only take the contextual phones when word counts agree, keeping the original punctuation.
    const auto right = value.substr(value.find_last_of(' ') + 1);
    const size_t skip = previous.empty() ? 0 : read_words(reader, previous, code).size();
    auto context = read_words(reader, previous + " " + value + " " + right, code);
    if (context.size() == skip + words.size() + read_words(reader, right, code).size()) {
        for (size_t i = 0; i < words.size(); ++i) words[i].phones = std::move(context[skip + i].phones);
    }
    return words;
}
}  // namespace

struct TextFrontend::Impl {
    PhoneVocabulary vocabulary;
    std::vector<std::string> languages;
    const assets::ResourceBundle & resources;
    std::unique_ptr<Mandarin> mandarin;
    std::unique_ptr<Japanese> japanese;
    std::unordered_map<std::string, std::unique_ptr<audio::EspeakPhonemizer>> readers;

    Impl(const io::json::Value & vocab, const std::vector<std::string> & langs, const assets::ResourceBundle & bundle)
        : vocabulary(vocab), languages(langs), resources(bundle) {}
};

TextFrontend::TextFrontend(const io::json::Value & vocabulary, const std::vector<std::string> & languages,
    const assets::ResourceBundle & resources)
    : impl_(std::make_unique<Impl>(vocabulary, languages, resources)) {}
TextFrontend::~TextFrontend() = default;

int32_t TextFrontend::language_id(const std::string & language) const {
    const auto & languages = impl_->languages;
    const auto key = language.empty() || language == "auto" ? "en" : text::language_key(language);
    const auto base = text::base_language(key, "-_");
    auto match = std::find(languages.begin(), languages.end(), base);
    if (match == languages.end()) {
        const auto resolved = base == "no" ? "nb" : text::resolve_language(language);
        auto code = text::base_language(resolved);
        if (code == "zh") code = "cmn";
        match = std::find(languages.begin(), languages.end(), code);
    }
    if (match == languages.end())
        throw runtime::InvalidRequestError("VoXtream3 checkpoint does not contain language: " + language);
    return static_cast<int32_t>(std::distance(languages.begin(), match) + 1);
}

TextRows TextFrontend::encode(const std::string & input, const std::string & language, bool ipa, bool streaming,
                              const std::string & previous) {
    const auto id = language_id(language);
    const auto & code = impl_->languages.at(id - 1);
    static const std::unordered_map<std::string, std::string> voices{
        {"en", "en-us"}, {"es", "es-419"}, {"fr", "fr"}, {"it", "it"}, {"de", "de"},
        {"nl", "nl"}, {"hu", "hu"}, {"hi", "hi"}, {"tr", "tr"}, {"cs", "cs"}};
    const bool dictionary = code == "cmn" || code == "ja";
    const auto voice = voices.find(dictionary ? "en" : code);
    if (!ipa && voice == voices.end())
        throw runtime::InvalidRequestError("VoXtream3 requires IPA using the phonemes option for " + language + ".");
    auto value = ipa ? input : prepare_input(input);
    if (value.empty()) return {};
    if (!ipa && value.find_first_not_of(".,?! ") != std::string::npos) {
        if (code == "en") {
            static const tn::Frontend english(english_rules());
            value = english.normalize(value);
        } else if (!dictionary) {
            static const tn::Frontend multilingual(multilingual_rules());
            value = multilingual.normalize(value);
        }
        auto & reader = impl_->readers[voice->first];
        if (!reader)
            reader = std::make_unique<audio::EspeakPhonemizer>(
                std::filesystem::path{}, impl_->resources.require_file("espeak_phontab").parent_path(), std::vector<std::string>{voice->second});
        if (code != "en") {
            const auto & resources = impl_->resources;
            std::vector<Reading> words;
            if (code == "cmn") {
                if (!impl_->mandarin) impl_->mandarin = std::make_unique<Mandarin>(resources);
                words = impl_->mandarin->read(value, *reader);
            } else if (code == "ja") {
                if (!impl_->japanese) impl_->japanese = std::make_unique<Japanese>(resources);
                words = impl_->japanese->read(value, *reader);
            } else {
                words = streaming ? read_stream(*reader, value, code, previous) : read_words(*reader, value, code);
            }
            TextRows rows;
            if (streaming) rows.last_word = value.substr(value.find_last_of(' ') + 1);
            for (const auto & word : words) {
                for (const auto & phone : word.phones) rows.phones.push_back(impl_->vocabulary.row(phone));
                if (word.mark) rows.phones.back()[3] = static_cast<int32_t>(std::string_view(" .,?!").find(word.mark));
                rows.phones.back()[4] = 1;
            }
            rows.languages.assign(rows.phones.size(), id);
            return rows;
        }
        audio::EspeakOptions options{".,?!"};
        options.phone_separator = "|";
        options.spacing = audio::EspeakSpacing::SeparateFollowing;
        value = reader->phonemize(streaming ? value + " context" : value, options);
        if (streaming) {
            const auto boundary = value.find_last_of(' ');
            if (boundary == std::string::npos)
                throw std::runtime_error("VoXtream3 eSpeak streaming context was not separated");
            value.resize(boundary);
        }
    }
    const auto punctuation = [](const std::string & symbols) {
        int32_t token = 0, priority = 0;
        for (char symbol : symbols) {
            const int rank = symbol == '?' ? 4 : symbol == '!' ? 3 : symbol == '.' ? 2 : symbol == ',' ? 1 : 0;
            if (rank > priority) {
                priority = rank;
                token = symbol == '?' ? 3 : symbol == '!' ? 4 : symbol == '.' ? 1 : 2;
            }
        }
        return token;
    };
    TextRows result;
    std::istringstream words(value);
    for (std::string word; words >> word;) {
        std::istringstream tokens(word);
        std::string marks;
        for (std::string phone; std::getline(tokens, phone, '|');) {
            const auto last = phone.find_last_not_of(".,?!") + 1;
            marks.append(phone, last, std::string::npos);
            if (!last) continue;
            result.phones.push_back(impl_->vocabulary.row(phone.substr(0, last)));
            result.languages.push_back(id);
        }
        if (result.phones.empty()) {
            result.carry_punctuation = punctuation(marks);
        } else {
            if (!marks.empty()) result.phones.back()[3] = punctuation(marks);
            result.phones.back()[4] = 1;
        }
    }
    if (result.carry_punctuation && !result.phones.empty()) {
        result.phones.back()[3] = result.carry_punctuation;
        result.phones.back()[4] = 1;
        result.carry_punctuation = 0;
    }
    if (result.phones.empty() && !result.carry_punctuation && !value.empty())
        throw std::runtime_error("VoXtream3 text contains no phonemes");
    return result;
}

}  // namespace engine::community_models::voxtream3
