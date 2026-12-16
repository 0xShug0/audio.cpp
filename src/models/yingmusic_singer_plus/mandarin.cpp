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
        for (const auto & item : resources_->require("poly_chars").as_array())
            polyphones_.insert(text::utf8_to_utf32(item.as_string()).at(0));
        const auto & vocabulary = resources_->require("bert_vocabulary").as_array();
        for (size_t i = 0; i < vocabulary.size(); ++i) vocabulary_.emplace(vocabulary[i].as_string(), int32_t(i));
        numeric_chars_ = text::utf8_to_utf32(resources_->require("numeric_chars").as_string());
        for (const auto & rule : resources_->require("bopomofo_ipa").as_array())
            ipa_rules_.emplace_back(text::utf8_to_utf32(rule.as_array().at(0).as_string()), text::utf8_to_utf32(rule.as_array().at(1).as_string()));
    }

    std::vector<U> segment(const U & input) const {
        std::vector<U> result;
        for (const auto & word : jieba_.cut(text::utf32_to_utf8(input)))
            result.push_back(text::utf8_to_utf32(word));
        // Upstream merge_yi, merge_bu and merge_er, in that order.
        std::vector<U> merged;
        for (size_t i = 0; i < result.size(); ++i) {
            const auto & word = result[i];
            if (i && word == U"一" && i + 1 < result.size() && result[i - 1] == result[i + 1]) {
                if (i - 1 < merged.size()) merged[i - 1] += U"一" + merged[i - 1];
                else { merged.push_back(word); merged.push_back(result[i + 1]); }
            } else if (!(i >= 2 && result[i - 1] == U"一" && result[i - 2] == word)) merged.push_back(word);
        }
        result.clear();
        for (const auto & word : merged) {
            if (!result.empty() && result.back() == U"一") result.back() += word;
            else result.push_back(word);
        }
        merged.clear(); U last;
        for (auto word : result) {
            if (word != U"不") { if (last == U"不") word = last + word; merged.push_back(word); }
            last = word;
        }
        result.clear();
        for (size_t i = 0; i < merged.size(); ++i) {
            if (i && merged[i] == U"儿") result.back() += merged[i];
            else result.push_back(merged[i]);
        }
        return result;
    }

    static void change_tone(U & syllable, char32_t tone) {
        if (!syllable.empty() && std::u32string_view(U"˙ˊˇˋ").find(syllable.back()) != U::npos) syllable.pop_back();
        if (tone) syllable += tone;
    }

    std::string phonemize(std::string text) {
        if (text.find_first_of("0123456789") != std::string::npos) text = text::normalize_chinese_text(text);
        for (const auto & mapping : std::vector<std::pair<std::string, std::string>>{{"，", ","}, {"。", "."}, {"！", "!"}, {"？", "?"}, {"；", ";"}, {"：", ":"}, {"、", ","}, {"‘", "'"}, {"’", "'"}, {"⋯", "…"}, {"···", "…"}, {"・・・", "…"}, {"...", "…"}})
            text = text::replace_all(std::move(text), mapping.first, mapping.second);
        U normalized;
        for (auto ch : text::utf8_to_utf32(text))
            if (text::cjk_unified_ideographs_block.contains(ch) || std::u32string_view(U"_,.?!;:'…").find(ch) != U::npos) normalized += ch;
        if (normalized.empty()) return {};
        const auto words = segment(normalized);
        const bool needs_model = std::any_of(normalized.begin(), normalized.end(), [&](char32_t c) { return polyphones_.count(c); });
        std::vector<float> logits;
        if (needs_model) {
            std::vector<int32_t> tokens{vocabulary_.at("[CLS]")};
            for (auto ch : normalized) {
                const auto found = vocabulary_.find(text::utf32_to_utf8({&ch, 1}));
                tokens.push_back(found == vocabulary_.end() ? vocabulary_.at("[UNK]") : found->second);
            }
            logits = encoder_.encode(tokens);
        }
        const auto & dictionary = resources_->require("word_pinyin").as_object();
        U bopomofo;
        size_t character = 0;
        for (const auto & word : words) {
            std::vector<U> syllables;
            const auto word_entry = engine::text::MandarinPinyinReader::lookup_word(dictionary, text::utf32_to_utf8(word));
            const auto append_pinyin = [&](const std::string & pinyin) {
                const auto & base = resources_->require("pinyin_bopomofo").require(pinyin.substr(0, pinyin.size() - 1)).as_string();
                auto syllable = text::utf8_to_utf32(base);
                const char32_t tones[] = {U'˙', 0, U'ˊ', U'ˇ', U'ˋ', U'˙'};
                const auto tone = tones[static_cast<size_t>(pinyin.back() - '0')];
                if (tone) syllable += tone;
                syllables.push_back(std::move(syllable));
            };
            if (!word_entry.empty() && !(word.size() == 1 && polyphones_.count(word[0]))) {
                for (const auto & pinyin : word_entry) {
                    if (resources_->require("pinyin_bopomofo").find(pinyin.substr(0, pinyin.size() - 1))) append_pinyin(pinyin);
                    else for (const auto & fallback : resources_->require("fallback_bopomofo").require(text::utf32_to_utf8(word)).as_array()) syllables.push_back(text::utf8_to_utf32(fallback.as_string()));
                }
            } else for (size_t i = 0; i < word.size(); ++i) {
                if (polyphones_.count(word[i])) {
                    const auto begin = logits.begin() + static_cast<ptrdiff_t>((character + i) * 391);
                    const auto index = std::max_element(begin, begin + 391) - begin;
                    const auto label = resources_->require("pronunciations").require(std::to_string(index + 1)).as_string();
                    const auto open = label.find('{');
                    append_pinyin(label.substr(open + 1, label.size() - open - 2));
                } else {
                    const auto entry = engine::text::MandarinPinyinReader::lookup_word(dictionary, text::utf32_to_utf8({&word[i], 1}));
                    if (!entry.empty()) append_pinyin(entry.front());
                    else syllables.push_back(U(1, word[i]));
                }
            }
            character += word.size();
            if (word.size() == 3 && syllables.size() == 3 && syllables[0].back() == U'ˇ' && syllables[1].back() == U'ˇ' && syllables[2].back() == U'ˇ') {
                syllables[0] += U'ˊ'; syllables[1] += U'ˊ';
            }
            if (word.size() == 2 && syllables.size() == 2 && syllables[0].back() == U'ˇ' && syllables[1].back() == U'ˇ') change_tone(syllables[0], U'ˊ');
            if (!(word.find_first_not_of(U'不') == U::npos || word == U"不字")) {
                if (word.size() == 3 && word[1] == U'不' && syllables[1].substr(0, syllables[1].size() - 1) == U"ㄅㄨ") change_tone(syllables[1], U'˙');
                else for (size_t i = 0; i + 1 < word.size(); ++i)
                    if (word[i] == U'不' && syllables[i + 1].back() == U'ˋ') change_tone(syllables[i], U'ˊ');
            }
            const bool numeric = std::any_of(word.begin(), word.end(), [&](char32_t c) { return c != U'一' && numeric_chars_.find(c) != U::npos; });
            if (word.find(U'一') != U::npos && numeric) {
                for (size_t i = 0; i < word.size(); ++i) {
                    if (i == 0 && word[0] == U'一' && word.size() > 1 && std::u32string_view(U"零一二三四五六七八九十").find(word[1]) == U::npos)
                        change_tone(syllables[0], std::u32string_view(U"ˋ˙").find(syllables[1].back()) != U::npos ? U'ˊ' : U'ˋ');
                    else if (word[i] == U'一') change_tone(syllables[i], 0);
                }
            } else if (word.size() == 3 && word[1] == U'一' && word.front() == word.back()) change_tone(syllables[1], U'˙');
            else if (word.rfind(U"第一", 0) == 0) change_tone(syllables[1], 0);
            else if (word.rfind(U"一月", 0) == 0 || word.rfind(U"一日", 0) == 0 || word.rfind(U"一号", 0) == 0) change_tone(syllables[0], 0);
            else for (size_t i = 0; i + 1 < word.size(); ++i)
                if (word[i] == U'一' && std::u32string_view(U"：，；。？！“”‘’':,;.?!()（）{}【】[]-~`、 ").find(word[i + 1]) == U::npos)
                    change_tone(syllables[i], syllables[i + 1].back() == U'ˋ' ? U'ˊ' : U'ˋ');
            if (word.size() > 1 && word.back() == U'儿' && word != U"女儿" && word != U"老儿" && word != U"男儿" && word != U"少儿" && word != U"小儿") change_tone(syllables.back(), U'˙');
            for (auto syllable : syllables) {
                if (!syllable.empty() && syllable.back() >= 0x3105 && syllable.back() <= 0x3129) syllable += U'ˉ';
                if (!bopomofo.empty()) bopomofo += U'|';
                bopomofo += syllable;
            }
        }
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
private:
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
