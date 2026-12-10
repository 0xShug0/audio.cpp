// Native transcription of the upstream Amphion Mandarin frontend (MIT),
// using its exported pronunciation rules and Jieba dictionary/HMM data (MIT).
#include "engine/models/yingmusic_singer_plus/mandarin.h"
#include "engine/models/yingmusic_singer_plus/mandarin_encoder.h"
#include "engine/framework/text/mandarin_pinyin_reader.h"
#include "engine/framework/io/json.h"
#include "engine/framework/text/chinese_normalization.h"
#include "engine/framework/text/text_normalization.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <codecvt>
#include <limits>
#include <locale>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

namespace engine::models::yingmusic_singer_plus {
class MandarinFrontend::Impl {
    using U = std::u32string;
    static constexpr double minimum_probability = -3.14e100;
    static constexpr std::array<char, 4> states{'B', 'M', 'E', 'S'};
public:
    Impl(core::ExecutionContext & execution, const assets::TensorSource & source, const std::filesystem::path & resources)
        : encoder_(execution, source), resources_(io::json::parse_file(resources)) {
        for (const auto & item : resources_.require("jieba_frequencies").as_object()) {
            auto word = utf8_.from_bytes(item.first);
            max_word_length_ = std::max(max_word_length_, word.size());
            frequencies_.emplace(std::move(word), item.second.as_number());
        }
        log_total_ = std::log(resources_.require("jieba_total").as_number());
        std::vector<engine::text::MandarinPinyinDictionaryEntry> entries;
        const auto & dictionary = resources_.require("word_pinyin").as_object();
        entries.reserve(dictionary.size());
        for (const auto & item : dictionary) {
            std::vector<std::string> syllables;
            std::istringstream stream(item.second.as_string());
            std::string syllable;
            while (stream >> syllable) syllables.push_back(std::move(syllable));
            entries.push_back({item.first, std::move(syllables)});
        }
        try {
            pinyin_reader_.emplace(std::move(entries));
        } catch (const std::invalid_argument & error) {
            throw std::runtime_error(std::string("YingMusic Mandarin pronunciation table is invalid: ") + error.what() +
                ". You are likely using an old GGUF with a corrupt pronunciation table. Download an updated GGUF from "
                "https://huggingface.co/audio-cpp/audio.cpp-gguf/tree/main/YingMusic-Singer-Plus-GGUF");
        }
        for (const auto & item : resources_.require("poly_chars").as_array())
            polyphones_.insert(utf8_.from_bytes(item.as_string()).at(0));
        const auto & vocabulary = resources_.require("bert_vocabulary").as_array();
        for (size_t i = 0; i < vocabulary.size(); ++i) vocabulary_.emplace(vocabulary[i].as_string(), int32_t(i));
        numeric_chars_ = utf8_.from_bytes(resources_.require("numeric_chars").as_string());
        for (const auto & rule : resources_.require("bopomofo_ipa").as_array())
            ipa_rules_.emplace_back(utf8_.from_bytes(rule.as_array().at(0).as_string()), utf8_.from_bytes(rule.as_array().at(1).as_string()));
        const auto & start = resources_.require("hmm_start");
        const auto & trans = resources_.require("hmm_trans");
        const auto & emit = resources_.require("hmm_emit");
        for (size_t i = 0; i < states.size(); ++i) {
            const std::string state(1, states[i]);
            start_[i] = start.require(state).as_number();
            for (size_t j = 0; j < states.size(); ++j) {
                const auto * value = trans.require(state).find(std::string(1, states[j]));
                transitions_[i][j] = value ? value->as_number() : minimum_probability;
            }
            for (const auto & item : emit.require(state).as_object())
                emissions_[i].emplace(utf8_.from_bytes(item.first).at(0), item.second.as_number());
        }
    }

    std::vector<U> hmm_segment(const U & text) const {
        if (text.empty()) return {};
        std::vector<std::array<size_t, 4>> previous(text.size());
        std::array<double, 4> scores;
        for (size_t state = 0; state < states.size(); ++state) {
            const auto found = emissions_[state].find(text[0]);
            scores[state] = start_[state] + (found == emissions_[state].end() ? minimum_probability : found->second);
        }
        for (size_t i = 1; i < text.size(); ++i) {
            std::array<double, 4> next;
            for (size_t state = 0; state < states.size(); ++state) {
                const auto found = emissions_[state].find(text[i]);
                const double emission = found == emissions_[state].end() ? minimum_probability : found->second;
                double best = -std::numeric_limits<double>::infinity();
                size_t selected = 0;
                for (size_t predecessor = 0; predecessor < states.size(); ++predecessor) {
                    if (transitions_[predecessor][state] == minimum_probability) continue;
                    const double value = scores[predecessor] + transitions_[predecessor][state] + emission;
                    if (value > best || (value == best && states[predecessor] > states[selected])) {
                        best = value; selected = predecessor;
                    }
                }
                next[state] = best; previous[i][state] = selected;
            }
            scores = next;
        }
        size_t state = scores[1] > scores[3] ? 1 : 3;
        std::vector<size_t> path(text.size());
        for (size_t i = text.size(); i-- > 0;) { path[i] = state; if (i) state = previous[i][state]; }
        std::vector<U> result;
        size_t begin = 0, next = 0;
        for (size_t i = 0; i < path.size(); ++i) {
            if (states[path[i]] == 'B') begin = i;
            else if (states[path[i]] == 'E') { result.push_back(text.substr(begin, i - begin + 1)); next = i + 1; }
            else if (states[path[i]] == 'S') { result.push_back(text.substr(i, 1)); next = i + 1; }
        }
        if (next < text.size()) result.push_back(text.substr(next));
        return result;
    }

    std::vector<U> segment(const U & text) const {
        struct Route { double score = 0; size_t end = 0; };
        std::vector<Route> route(text.size() + 1);
        for (size_t i = text.size(); i-- > 0;) {
            bool found = false;
            route[i].score = -std::numeric_limits<double>::infinity();
            for (size_t j = i; j < text.size() && j - i < max_word_length_; ++j) {
                const auto word = frequencies_.find(text.substr(i, j - i + 1));
                if (word == frequencies_.end()) continue;
                const double score = std::log(word->second) - log_total_ + route[j + 1].score;
                if (!found || score >= route[i].score) route[i] = {score, j};
                found = true;
            }
            if (!found) route[i] = {-log_total_ + route[i + 1].score, i};
        }
        std::vector<U> result;
        U buffer;
        const auto flush = [&]() {
            if (buffer.empty()) return;
            if (buffer.size() == 1 || frequencies_.count(buffer)) {
                for (auto ch : buffer) result.push_back(U(1, ch));
            } else {
                size_t start = 0;
                while (start < buffer.size()) {
                    if (buffer[start] < 0x4e00 || buffer[start] > 0x9fd5) { result.push_back(buffer.substr(start++, 1)); continue; }
                    size_t end = start + 1;
                    while (end < buffer.size() && buffer[end] >= 0x4e00 && buffer[end] <= 0x9fd5) ++end;
                    auto words = hmm_segment(buffer.substr(start, end - start));
                    result.insert(result.end(), words.begin(), words.end()); start = end;
                }
            }
            buffer.clear();
        };
        for (size_t i = 0; i < text.size();) {
            const size_t end = route[i].end + 1;
            if (end - i == 1) buffer += text[i];
            else { flush(); result.push_back(text.substr(i, end - i)); }
            i = end;
        }
        flush();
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
        for (auto ch : utf8_.from_bytes(text))
            if ((ch >= 0x4e00 && ch <= 0x9fff) || std::u32string_view(U"_,.?!;:'…").find(ch) != U::npos) normalized += ch;
        if (normalized.empty()) return {};
        const auto words = segment(normalized);
        const bool needs_model = std::any_of(normalized.begin(), normalized.end(), [&](char32_t c) { return polyphones_.count(c); });
        std::vector<float> logits;
        if (needs_model) {
            std::vector<int32_t> tokens{vocabulary_.at("[CLS]")};
            for (auto ch : normalized) {
                const auto found = vocabulary_.find(utf8_.to_bytes(ch));
                tokens.push_back(found == vocabulary_.end() ? vocabulary_.at("[UNK]") : found->second);
            }
            logits = encoder_.encode(tokens);
        }
        U bopomofo;
        size_t character = 0;
        for (const auto & word : words) {
            std::vector<U> syllables;
            const auto * word_entry = pinyin_reader_->lookup(utf8_.to_bytes(word));
            const auto append_pinyin = [&](const std::string & pinyin) {
                const auto & base = resources_.require("pinyin_bopomofo").require(pinyin.substr(0, pinyin.size() - 1)).as_string();
                auto syllable = utf8_.from_bytes(base);
                const char32_t tones[] = {U'˙', 0, U'ˊ', U'ˇ', U'ˋ', U'˙'};
                const auto tone = tones[static_cast<size_t>(pinyin.back() - '0')];
                if (tone) syllable += tone;
                syllables.push_back(std::move(syllable));
            };
            if (word_entry != nullptr && !(word.size() == 1 && polyphones_.count(word[0]))) {
                for (const auto & reading : *word_entry) {
                    const auto pinyin = reading.numbered();
                    if (resources_.require("pinyin_bopomofo").find(pinyin.substr(0, pinyin.size() - 1))) append_pinyin(pinyin);
                    else for (const auto & fallback : resources_.require("fallback_bopomofo").require(utf8_.to_bytes(word)).as_array()) syllables.push_back(utf8_.from_bytes(fallback.as_string()));
                }
            } else for (size_t i = 0; i < word.size(); ++i) {
                if (polyphones_.count(word[i])) {
                    const auto begin = logits.begin() + static_cast<ptrdiff_t>((character + i) * 391);
                    const auto index = std::max_element(begin, begin + 391) - begin;
                    const auto label = resources_.require("pronunciations").require(std::to_string(index + 1)).as_string();
                    const auto open = label.find('{');
                    append_pinyin(label.substr(open + 1, label.size() - open - 2));
                } else {
                    const auto * entry = pinyin_reader_->lookup(utf8_.to_bytes(word[i]));
                    if (entry != nullptr) append_pinyin(entry->front().numbered());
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
        return utf8_.to_bytes(phones);
    }
private:
    MandarinEncoder encoder_;
    io::json::Value resources_;
    std::wstring_convert<std::codecvt_utf8<char32_t>, char32_t> utf8_;
    std::unordered_map<U, double> frequencies_;
    std::optional<engine::text::MandarinPinyinReader> pinyin_reader_;
    std::unordered_map<std::string, int32_t> vocabulary_;
    std::unordered_set<char32_t> polyphones_;
    U numeric_chars_;
    std::vector<std::pair<U, U>> ipa_rules_;
    double log_total_ = 0;
    size_t max_word_length_ = 0;
    std::array<double, 4> start_;
    std::array<std::array<double, 4>, 4> transitions_;
    std::array<std::unordered_map<char32_t, double>, 4> emissions_;
};
MandarinFrontend::MandarinFrontend(core::ExecutionContext & e, const assets::TensorSource & s, const std::filesystem::path & resources)
    : impl_(std::make_unique<Impl>(e, s, resources)) {}
MandarinFrontend::~MandarinFrontend() = default;
std::string MandarinFrontend::phonemize(const std::string & text) { return impl_->phonemize(text); }
}
