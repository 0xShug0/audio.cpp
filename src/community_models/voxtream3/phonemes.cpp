#include "engine/community_models/voxtream3/phonemes.h"

#include "engine/framework/text/codepoints.h"
#include "engine/framework/text/pronunciation/mandarin_pinyin.h"
#include "engine/framework/text/pronunciation/jieba_segmenter.h"
#include "engine/framework/text/pronunciation/japanese.h"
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
using Reading = text::SpeechWord;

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

std::string prepare_input(const std::string & input, std::string_view language, std::string * history) {
    auto chars = text::utf8_to_utf32(tn::prepare_text(input, {tn::UnicodeForm::NFKC, tn::Whitespace::Collapse,
                                                              tn::LetterCase::Preserve, tn::Quotes::Ascii}));
    for (auto & cp : chars) {
        if (cp == U'।' || cp == U'॥' || cp == U'。') cp = '.';
        if (cp == U'、') cp = ',';
        if (cp == U'ʼ') cp = U'\'';
        if (cp == U'–' || cp == U'—' || cp == U'−') cp = '-';
    }
    if (history) {
        const auto last = chars.find_last_of(U' ') + 1;
        *history = text::utf32_to_utf8(std::u32string_view(chars).substr(last));
    }
    // VoXtream multilingual TN separates formatting marks before G2P.
    constexpr std::u32string_view separators =
        U"\"“”„‟«»‹›「」『』《》〈〉⟨⟩【】〔〕〖〗（）［］｛｝()[]{}<>*#•†‡‖§¶©®™|~^_\\/@¡¿〜～・‧";
    if (language == "cmn") {
        // Resolve dates, clocks and ratios before the numeric fallback splits punctuation.
        static const tn::Frontend structured([] {
            tn::ChineseOptions options;
            options.numeric_classes = {tn::NumericClass::Date, tn::NumericClass::Time};
            return tn::chinese(std::move(options));
        }());
        chars = text::utf8_to_utf32(structured.normalize(text::utf32_to_utf8(chars)));
    }
    if (language == "cmn" || language == "ja") {
        for (auto & cp : chars)
            if (separators.find(cp) != separators.npos) cp = U' ';
    }
    return text::utf32_to_utf8(chars);
}

// Resolve ambiguous stops after segmentation, before contextual G2P.
std::vector<text::SpeechWord> normalize_words(const std::string & value, const std::string & code) {
    auto words = text::split_speech_words(value);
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
    // Keep expanded Czech cardinals in one word. Clock and range fields
    // are separate eSpeak readings, so leave those to the voice.
    if (code == "cs") {
        static const tn::Frontend czech(tn::czech());
        for (auto & word : words) {
            if (!word.numeric_field && std::all_of(word.form.begin(), word.form.end(), text::is_ascii_digit))
                word.form = czech.normalize(word.form);
        }
    }
    return words;
}

constexpr size_t kMaxPhones = 6000;

std::vector<Reading> japanese_words(const std::string & value, const text::IpadicKanjiReader & dictionary) {
    static const tn::Frontend normalizer([] {
        tn::JapaneseOptions options;
        options.units = {{"%", {"", "パーセント"}}};
        return tn::japanese(std::move(options));
    }());
    // This profile rewrites numbers and addresses. Plain Japanese needs
    // neither a second normalization pass nor a trace of numeric spans.
    const auto chars = text::utf8_to_utf32(value);
    const bool normalize = std::any_of(chars.begin(), chars.end(), [](char32_t cp) {
        return text::is_unicode_number(cp) || text::is_ascii_alpha(cp);
    });
    const auto normalized = normalize ? normalizer.analyze(value) : tn::Result{};
    const auto tokens = dictionary.analyze(normalize ? normalized.output : value, true,
                                           text::IpadicKanjiReader::Segmentation::Speech);
    auto words = text::japanese_ipa_words(tokens, normalized.spans);
    // IPAdic retains /ei/ in Sino-Japanese compounds where Open JTalk
    // typically supplies /eː/. Keep kana spellings and word boundaries intact.
    static const text::CodepointMatchOptions kanji{{text::cjk_unified_ideographs_block}, text::CodepointMatch::SingleRange};
    for (auto & word : words) {
        auto & phones = word.phones;
        for (size_t i = 1; i < phones.size(); ++i) {
            if (phones[i - 1] != "e" || phones[i] != "i") continue;
            if (!text::process_codepoints(word.form, kanji)) break;
            phones[i - 1] = "eː";
            phones.erase(phones.begin() + i);
        }
    }
    return words;
}

tn::Language mandarin_rules() {
    tn::ChineseOptions options;
    options.numerals = tn::ChineseNumerals::Spoken;
    // Read numeric runs even inside identifiers and compound expressions.
    // The Chinese verbalizer still sees the entire clause for counter readings.
    tn::NumericSyntax syntax;
    syntax.compounds = tn::NumericCompounds::SplitPunctuation;
    syntax.groupings = {",", " "};
    tn::Rule number{"number", 0, [syntax](const tn::Context & context) -> std::optional<tn::Match> {
        const auto input = context.text.substr(context.offset);
        // A sign attached to Han text starts a quantity. Elsewhere retain
        // the normal boundary check for ranges and identifier separators.
        auto start = context;
        if (input.front() == '-' && context.offset) {
            const auto before = context.text.substr(0, context.offset);
            const auto end = tn::trimmed_end(before);
            const auto previous = end ? text::last_codepoint(before.substr(0, end)) : 0;
            if (text::is_unicode_number(previous)) return std::nullopt;
            if (text::is_cjk_unified_ideograph(previous)) start = {input, 0};
        } else if (input.front() != '-' && !text::is_unicode_number(text::first_codepoint(input))) {
            return std::nullopt;
        }
        auto match = tn::recognize_number(start, syntax);
        if (match && match->length < input.size() && input[match->length] == '%') {
            return tn::Match{match->length + 1, tn::Measurement{std::get<tn::Number>(std::move(match->value)), "%"}};
        }
        return match;
    }};
    // VoXtream's multilingual normalization keeps the first pause of a
    // cluster. Internal separators split runs without closing the clause.
    tn::Rule pause{"pause", 0, [](const tn::Context & context) -> std::optional<tn::Match> {
        constexpr std::string_view marks = ".,?!:;";
        const auto input = context.text.substr(context.offset);
        const auto mark = input.front();
        if (marks.find(mark) == marks.npos) return std::nullopt;
        const auto before = context.text.substr(0, context.offset);
        if (!before.empty() && input.size() > 1) {
            if ((mark == '.' || mark == ',' || mark == ':') && text::is_ascii_digit(before.back()) &&
                text::is_ascii_digit(input[1])) return tn::Match{1, tn::Expansion{" "}};
            if (mark == '.' && before.size() >= 2 && input.size() >= 3 &&
                text::is_ascii_alpha(before.back()) && text::is_ascii_alpha(before[before.size() - 2]) &&
                text::ascii_lower.contains(input[1]) && text::ascii_lower.contains(input[2]))
                return tn::Match{1, tn::Expansion{" "}};
        }
        size_t end = 1;
        while (end < input.size() && (input[end] == ' ' || marks.find(input[end]) != marks.npos)) ++end;
        const bool comma = mark == ':' || mark == ';' || input.substr(0, 2) == "..";
        return tn::Match{end, tn::Expansion{std::string(1, comma ? ',' : mark)}};
    }};
    return {"zh", {std::move(number), std::move(pause)}, tn::chinese(std::move(options)).verbalize};
}

struct Mandarin {
    text::MandarinPinyinReader pinyin;
    text::JiebaSegmenter jieba;
    tn::Frontend normalizer{mandarin_rules()};

    explicit Mandarin(const assets::ResourceBundle & resources)
        : pinyin(resources.require_file("pinyin_characters"), resources.require_file("pinyin_phrases")),
          jieba(resources.require_file("jieba_dictionary"), resources.require_file("jieba_model")) {}
};

std::vector<Reading> read_stream(const audio::EspeakPhonemizer & reader, const std::string & value,
                                 const std::string & code, const std::string & previous) {
    const auto read = [&](const std::string & chunk) {
        return reader.phonemize_words(normalize_words(chunk, code), kMaxPhones);
    };
    auto words = read(value);
    if (words.empty()) return words;
    // Upstream reads a chunk between the preceding word and a repeated final word.
    // Only take the contextual phones when word counts agree, keeping the original punctuation.
    const auto right = value.substr(value.find_last_of(' ') + 1);
    const size_t skip = previous.empty() ? 0 : read(previous).size();
    auto context = read(previous + " " + value + " " + right);
    if (context.size() == skip + words.size() + read(right).size()) {
        for (size_t i = 0; i < words.size(); ++i) words[i].phones = std::move(context[skip + i].phones);
    }
    return words;
}
std::vector<Reading> parse_ipa(const std::string & value) {
    std::istringstream input(value);
    std::vector<Reading> words;
    constexpr std::string_view priority = ",.!?";
    for (std::string word; input >> word;) {
        auto & reading = words.emplace_back();
        std::istringstream tokens(word);
        for (std::string phone; std::getline(tokens, phone, '|');) {
            const auto last = phone.find_last_not_of(priority) + 1;
            for (size_t i = last; i < phone.size(); ++i)
                if (!reading.mark || priority.find(phone[i]) > priority.find(reading.mark)) reading.mark = phone[i];
            if (last) reading.phones.push_back(phone.substr(0, last));
        }
    }
    return words;
}
}  // namespace

struct TextFrontend::Impl {
    PhoneVocabulary vocabulary;
    std::vector<std::string> languages;
    const assets::ResourceBundle & resources;
    std::unique_ptr<Mandarin> mandarin;
    std::unique_ptr<text::IpadicKanjiReader> japanese;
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
    std::string history;
    auto value = ipa ? input : prepare_input(input, code, streaming && dictionary ? &history : nullptr);
    if (value.empty()) return {};
    std::vector<Reading> words;
    TextRows result;
    const bool contextual = !ipa && code != "en" && value.find_first_not_of(".,?! ") != std::string::npos;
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
        if (contextual) {
            if (streaming) result.last_word = dictionary ? std::move(history) : value.substr(value.find_last_of(' ') + 1);
            const auto & resources = impl_->resources;
            if (code == "cmn") {
                if (!impl_->mandarin) impl_->mandarin = std::make_unique<Mandarin>(resources);
                const auto & zh = *impl_->mandarin;
                words = reader->phonemize_words(zh.pinyin.ipa_words(zh.normalizer.analyze(value).spans, zh.jieba),
                    kMaxPhones, audio::EspeakWordMode::Individual);
            } else if (code == "ja") {
                if (!impl_->japanese)
                    impl_->japanese = std::make_unique<text::IpadicKanjiReader>(resources.require_file("ipadic_analysis"));
                words = reader->phonemize_words(japanese_words(value, *impl_->japanese),
                    kMaxPhones, audio::EspeakWordMode::Individual);
            } else {
                words = streaming ? read_stream(*reader, value, code, previous) :
                    reader->phonemize_words(normalize_words(value, code), kMaxPhones);
            }
        } else {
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
    }
    if (!contextual) words = parse_ipa(value);
    for (const auto & word : words) {
        for (const auto & phone : word.phones) result.phones.push_back(impl_->vocabulary.row(phone));
        const auto mark = word.mark ? static_cast<int32_t>(std::string_view(" .,?!").find(word.mark)) : 0;
        if (result.phones.empty()) {
            result.carry_punctuation = mark;
        } else {
            if (mark) result.phones.back()[3] = mark;
            result.phones.back()[4] = 1;
        }
    }
    result.languages.assign(result.phones.size(), id);
    if (result.carry_punctuation && !result.phones.empty()) {
        result.phones.back()[3] = result.carry_punctuation;
        result.phones.back()[4] = 1;
        result.carry_punctuation = 0;
    }
    if (!contextual && result.phones.empty() && !result.carry_punctuation && !value.empty())
        throw std::runtime_error("VoXtream3 text contains no phonemes");
    return result;
}

}  // namespace engine::community_models::voxtream3
