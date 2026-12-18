// Native transcription of the upstream Amphion Mandarin frontend (MIT),
// using its exported pronunciation rules and Jieba dictionary/HMM data (MIT).
#include "engine/models/yingmusic_singer_plus/mandarin.h"
#include "engine/models/yingmusic_singer_plus/mandarin_encoder.h"
#include "engine/framework/text/pronunciation/mandarin_pinyin.h"
#include "engine/framework/text/codepoints.h"
#include "engine/framework/io/json.h"
#include "engine/framework/text/chinese_normalization.h"
#include "engine/framework/text/text_normalization.h"
#include "engine/framework/text/pronunciation/jieba_segmenter.h"

#include <algorithm>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

namespace engine::models::yingmusic_singer_plus {
class MandarinFrontend::Impl {
    using U = std::u32string;
public:
    Impl(core::ExecutionContext & execution, const assets::TensorSource & source, const std::filesystem::path & resources)
        : encoder_(execution, source), resources_(std::make_shared<io::json::Value>(io::json::parse_file(resources))),
          jieba_(std::shared_ptr<const io::json::Value>(resources_, &resources_->require("jieba_frequencies")),
                 resources_->require("jieba_total").as_number(),
                 resources_->require("hmm_start"), resources_->require("hmm_trans"), resources_->require("hmm_emit")) {
        numeric_chars_ = text::utf8_to_utf32(resources_->require("numeric_chars").as_string());
        for (const auto & item : resources_->require("poly_chars").as_array())
            polyphones_.insert(text::utf8_to_utf32(item.as_string()).at(0));
        const auto & vocabulary = resources_->require("bert_vocabulary").as_array();
        for (size_t i = 0; i < vocabulary.size(); ++i) vocabulary_.emplace(vocabulary[i].as_string(), int32_t(i));
        for (const auto & rule : resources_->require("bopomofo_ipa").as_array())
            ipa_rules_.emplace_back(text::utf8_to_utf32(rule.as_array().at(0).as_string()), text::utf8_to_utf32(rule.as_array().at(1).as_string()));
    }

    std::string phonemize(const std::string & input) {
        const auto lyrics = input.find_first_of("0123456789") == std::string::npos
            ? prepare_lyrics(input)
            : prepare_lyrics(text::normalize_chinese_text(input));
        if (lyrics.empty()) return {};
        const auto predictions = predict_polyphones(lyrics);
        return to_ipa(pronounce(segment(lyrics), predictions));
    }

private:
    std::vector<U> segment(const U & input) const {
        const auto words = jieba_.cut(text::utf32_to_utf8(input));
        // Merge A-一-A before attaching standalone 一 to the following word.
        std::vector<U> merged;
        for (size_t i = 0; i < words.size(); ++i) {
            auto word = text::utf8_to_utf32(words[i]);
            if (i + 2 < words.size() && words[i + 1] == "一" && words[i] == words[i + 2]) {
                word += U"一" + word;
                i += 2;
            }
            if (!merged.empty() && merged.back() == U"一") merged.back() += word;
            else merged.push_back(std::move(word));
        }

        // Keep a trailing or repeated 不 so prediction offsets stay aligned.
        std::vector<U> result;
        for (size_t i = 0; i < merged.size(); ++i) {
            auto word = std::move(merged[i]);
            if (word == U"不" && i + 1 < merged.size() && merged[i + 1] != U"不")
                word += merged[++i];
            if (!result.empty() && word == U"儿") result.back() += word;
            else result.push_back(std::move(word));
        }
        return result;
    }

    static U prepare_lyrics(const std::string & input) {
        static const std::vector<text::CodepointReplacement> punctuation = {
            {{U'，', U'，'}, ","}, {{U'。', U'。'}, "."}, {{U'！', U'！'}, "!"},
            {{U'？', U'？'}, "?"}, {{U'；', U'；'}, ";"}, {{U'：', U'：'}, ":"},
            {{U'、', U'、'}, ","}, {{U'‘', U'‘'}, "'"}, {{U'’', U'’'}, "'"},
            {{U'⋯', U'⋯'}, "…"}
        };
        static const std::vector<text::CodepointRange> allowed = {
            text::cjk_unified_ideographs_block, {U'_', U'_'}, {U',', U','}, {U'.', U'.'},
            {U'?', U'?'}, {U'!', U'!'}, {U';', U';'}, {U':', U':'}, {U'\'', U'\''}, {U'…', U'…'}
        };
        auto lyrics = text::replace_codepoints(input, punctuation);
        for (const auto * dots : {"···", "・・・", "..."})
            lyrics = text::replace_all(std::move(lyrics), dots, "…");
        return text::filter_codepoints(lyrics, allowed);
    }

    std::vector<std::string> predict_polyphones(const U & normalized) {
        std::vector<std::string> predictions(normalized.size());
        if (std::none_of(normalized.begin(), normalized.end(), [&](char32_t c) { return polyphones_.count(c); }))
            return predictions;
        std::vector<int32_t> tokens{vocabulary_.at("[CLS]")};
        tokens.reserve(normalized.size() + 1);
        for (auto ch : normalized) {
            const auto found = vocabulary_.find(text::utf32_to_utf8({&ch, 1}));
            tokens.push_back(found == vocabulary_.end() ? vocabulary_.at("[UNK]") : found->second);
        }
        constexpr size_t classes = 391;
        const auto logits = encoder_.encode(tokens);
        const auto & labels = resources_->require("pronunciations");
        for (size_t i = 0; i < normalized.size(); ++i) {
            if (!polyphones_.count(normalized[i])) continue;
            const auto row = logits.data() + i * classes;
            const auto index = std::max_element(row, row + classes) - row;
            const auto & label = labels.require(std::to_string(index + 1)).as_string();
            const auto open = label.find('{');
            if (open == label.npos || open + 2 >= label.size() || label.back() != '}')
                throw std::runtime_error("Invalid YingMusic pronunciation label: " + label);
            predictions[i] = label.substr(open + 1, label.size() - open - 2);
            // The predictor spells 乐 as yve4. Standard pinyin omits the umlaut after y.
            if (predictions[i] == "yve4") predictions[i] = "yue4";
        }
        return predictions;
    }

    U pronounce(const std::vector<U> & words, const std::vector<std::string> & predictions) const {
        using Match = text::MandarinToneOverride::Match;
        static const std::vector<text::MandarinToneOverride> overrides = {
            {Match::Suffix, U"儿", 0, 5, {U"儿", U"女儿", U"老儿", U"男儿", U"少儿", U"小儿"}},
        };
        const auto & dictionary = resources_->require("word_pinyin").as_object();
        U bopomofo;
        size_t character = 0;
        for (const auto & word : words) {
            auto readings = text::MandarinPinyinReader::read_word(dictionary, word, [&](size_t i) {
                return predictions.at(character + i);
            });
            try {
                text::apply_mandarin_tone_sandhi(word, readings, overrides, numeric_chars_);
                for (size_t i = 0; i < readings.size(); ++i) {
                    if (!bopomofo.empty()) bopomofo += U'|';
                    const auto & reading = readings[i];
                    // Sandhi validates numbered syllables and preserves literal characters.
                    if (reading.size() < 2 || !text::ascii_digits.contains(reading.back())) {
                        bopomofo += word[i];
                        continue;
                    }
                    bopomofo += text::utf8_to_utf32(text::format_pinyin(reading, {text::PinyinStyle::Bopomofo}));
                    if (reading.back() == '1') bopomofo += U'ˉ';
                }
            } catch (const std::runtime_error & error) {
                throw std::runtime_error(std::string(error.what()) +
                    ". Check the Mandarin dictionary and download an updated YingMusic-Singer-Plus GGUF.");
            }
            character += word.size();
        }
        return bopomofo;
    }

    std::string to_ipa(U bopomofo) const {
        for (const auto & rule : ipa_rules_) {
            size_t position = 0;
            while ((position = bopomofo.find(rule.first, position)) != U::npos) { bopomofo.replace(position, rule.first.size(), rule.second); position += rule.second.size(); }
        }
        for (int pass = 0; pass < 2; ++pass) for (size_t i = 0; i < bopomofo.size(); ++i) {
            if (bopomofo[i] != U's' && !(pass == 0 && bopomofo[i] == U'ɹ')) continue;
            size_t end = i + 1;
            if (pass == 0) { if (end == bopomofo.size() || bopomofo[end] != U'`') continue; ++end; }
            if (end < bopomofo.size() && (bopomofo[end] == U'⁼' || bopomofo[end] == U'ʰ')) ++end;
            if (end == bopomofo.size() || std::u32string_view(U"→↓↑ ").find(bopomofo[end]) != U::npos) { bopomofo.insert(end, 1, U'ɹ'); i = end; }
        }
        U phones;
        for (auto ch : bopomofo) {
            if (std::u32string_view(U",.?!;:'…").find(ch) != U::npos) { if (!phones.empty() && phones.back() != U'|') phones += U'|'; phones += ch; phones += U'|'; }
            else if (ch != U'|' || (!phones.empty() && phones.back() != U'|')) phones += ch;
        }
        while (!phones.empty() && phones.back() == U'|') phones.pop_back();
        return text::utf32_to_utf8(phones);
    }
    MandarinEncoder encoder_;
    std::shared_ptr<const io::json::Value> resources_;
    text::JiebaSegmenter jieba_;
    std::unordered_map<std::string, int32_t> vocabulary_;
    std::unordered_set<char32_t> polyphones_;
    U numeric_chars_;
    std::vector<std::pair<U, U>> ipa_rules_;
};
MandarinFrontend::MandarinFrontend(core::ExecutionContext & e, const assets::TensorSource & s, const std::filesystem::path & resources)
    : impl_(std::make_unique<Impl>(e, s, resources)) {}
MandarinFrontend::~MandarinFrontend() = default;
std::string MandarinFrontend::phonemize(const std::string & text) { return impl_->phonemize(text); }
}
