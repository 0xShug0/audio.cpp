#include "engine/community_models/voxtream3/phonemes.h"

#include "engine/framework/text/codepoints.h"
#include "engine/framework/text/TN/frontend.h"
#include "engine/framework/text/TN/languages.h"
#include "engine/framework/text/espeak_phonemizer.h"
#include "engine/framework/text/language.h"
#include "engine/framework/text/preparation.h"
#include "engine/framework/runtime/errors.h"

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
    auto raw = text::decode_codepoints(phoneme);
    while (!raw.empty() && text::is_extended_whitespace(raw.front())) raw.erase(raw.begin());
    while (!raw.empty() && text::is_extended_whitespace(raw.back())) raw.pop_back();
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

struct TextFrontend::Impl {
    PhoneVocabulary vocabulary;
    std::vector<std::string> languages;
    std::filesystem::path espeak_data;
    std::unique_ptr<audio::EspeakPhonemizer> reader;

    Impl(const io::json::Value & vocab, const std::vector<std::string> & langs, std::filesystem::path data)
        : vocabulary(vocab), languages(langs), espeak_data(std::move(data)) {}

    std::string language(const std::string & input) const {
        if (input.empty() || input == "auto") return "en";
        const auto key = text::language_key(input);
        const auto base_key = std::string(text::base_language(key, "-_"));
        if (std::find(languages.begin(), languages.end(), base_key) != languages.end()) return base_key;
        if (base_key == "no") return "nb";
        const auto resolved = text::resolve_language(input);
        const auto base = text::base_language(resolved);
        const std::string code = base == "zh" ? "cmn" : std::string(base);
        if (std::find(languages.begin(), languages.end(), code) == languages.end()) {
            throw runtime::InvalidRequestError("VoXtream3 checkpoint does not contain language: " + input);
        }
        return code;
    }
};

TextFrontend::TextFrontend(const io::json::Value & vocabulary, const std::vector<std::string> & languages,
    std::filesystem::path espeak_data)
    : impl_(std::make_unique<Impl>(vocabulary, languages, std::move(espeak_data))) {}
TextFrontend::~TextFrontend() = default;

int32_t TextFrontend::language_id(const std::string & language) const {
    const auto code = impl_->language(language);
    return static_cast<int32_t>(std::distance(impl_->languages.begin(),
        std::find(impl_->languages.begin(), impl_->languages.end(), code)) + 1);
}

TextRows TextFrontend::encode(const std::string & input, const std::string & language, bool ipa, bool streaming) {
    const auto id = language_id(language);
    if (!ipa && impl_->languages.at(id - 1) != "en")
        throw runtime::InvalidRequestError("VoXtream3 supports built-in text processing only for English. "
            "Provide IPA using the phonemes option for " + language + ".");
    auto value = ipa ? input : tn::prepare_text(input, {});
    if (value.empty()) return {};
    if (!ipa && value.find_first_not_of(".,?! ") != std::string::npos) {
        if (!impl_->reader)
            impl_->reader = std::make_unique<audio::EspeakPhonemizer>(
                std::filesystem::path{}, impl_->espeak_data, std::vector<std::string>{"en-us"});
        static const tn::Frontend english([] {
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
        }());
        value = english.normalize(value);
        audio::EspeakOptions options{".,?!"};
        options.phone_separator = "|";
        options.spacing = audio::EspeakSpacing::SeparateFollowing;
        value = impl_->reader->phonemize(streaming ? value + " context" : value, options);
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
