#include "engine/community_models/zipvoice/emilia_tokenizer.h"

#include "engine/framework/text/espeak_phonemizer.h"
#include "engine/framework/text/TN/languages.h"
#include "engine/framework/text/codepoints.h"
#include "engine/framework/text/chinese_normalization.h"
#include "engine/framework/text/pronunciation/mandarin_pinyin.h"
#include "engine/framework/text/pronunciation/jieba_segmenter.h"

#include <algorithm>
#include <fstream>
#include <mutex>
#include <stdexcept>

namespace engine::models::zipvoice {
namespace {

std::string normalize_english(const std::string & text) {
    namespace tn = text::normalization;
    static const tn::Frontend english([] {
        tn::EnglishOptions options;
        options.numbers.fractions = tn::FractionReading::CommonDenominator;
        options.abbreviations.emplace_back("btw", "by the way");
        options.abbreviations.emplace_back("etc", "et cetera");
        options.units = {{"%", "percent", "percent"}};
        options.compounds = tn::NumericCompounds::SplitPunctuation;
        options.case_sensitive_abbreviations.clear();
        return tn::english(std::move(options));
    }());
    return english.normalize(text);
}

// Reference EmiliaTokenizer checks U+4E00..U+9FA5, not the full Han script.
constexpr text::CodepointRange kHan{0x4E00, 0x9FA5};

// Older packages store each reading as an optional initial ending in 0
// followed by a numbered final. Reassemble TONE3 once at dictionary load.
text::MandarinPinyinReader::Dictionary load_dictionary(const EmiliaTokenizer::TablePaths & paths) {
    text::MandarinPinyinReader::Dictionary dictionary;
    for (const auto * path : {&paths.chars, &paths.phrases}) {
        std::ifstream in(*path);
        if (!in) throw std::runtime_error("zipvoice: missing Chinese table " + path->string());
        std::string line;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            const auto tab = line.find('\t');
            if (tab == line.npos) throw std::runtime_error("zipvoice: missing TSV separator in " + path->string());
            auto key = line.substr(0, tab);
            std::vector<std::string> readings;
            std::string syllable;
            for (size_t i = tab + 1; i < line.size(); ++i) {
                const char c = line[i];
                if (c == ' ' || c == '0') continue;
                syllable += c;
                if (c >= '1' && c <= '5') {
                    readings.push_back(std::move(syllable));
                    syllable.clear();
                }
            }
            // The legacy exporter dropped the entire final for syllabic nasals.
            // Restore pypinyin 0.55 default readings only for those incomplete rows.
            if (path == &paths.chars && readings.empty() &&
                ((syllable == "n" && (key == "\u55ef" || key == "\u3576")) || (syllable == "m" && key == "\u5463"))) {
                readings.push_back(syllable + (key == "\u3576" ? "3" : "2"));
                syllable.clear();
            }
            if (!syllable.empty() || readings.empty()) throw std::runtime_error("zipvoice: incomplete reading for " + key);
            if (path == &paths.chars) {
                if (readings.size() != 1 || text::count_codepoints(key) != 1)
                    throw std::runtime_error("zipvoice: invalid character entry for " + key);
                dictionary.characters.emplace(text::first_codepoint(key), std::move(readings.front()));
            } else {
                dictionary.phrases.emplace(std::move(key), std::move(readings));
            }
        }
        if (in.bad()) throw std::runtime_error("zipvoice: failed to read " + path->string());
    }
    return dictionary;
}

}  // namespace

EmiliaTokenizer::EmiliaTokenizer(
    const TablePaths & tables,
    const std::unordered_map<std::string, int32_t> & vocab,
    const EspeakConfig & espeak)
    : vocab_(vocab), tables_(tables), espeak_(espeak) {}

EmiliaTokenizer::~EmiliaTokenizer() = default;

std::vector<int32_t> EmiliaTokenizer::encode(const std::string & raw_text, bool text_normalization) const {
    std::vector<int32_t> ids;
    const auto emit = [&](const std::string & phone) {
        if (const auto it = vocab_.find(phone); it != vocab_.end()) ids.push_back(it->second);
    };
    const auto emit_syllable = [&](const std::string & syllable) {
        // Emilia uses pypinyin strict=False, including y/w as initials.
        text::PinyinOptions options;
        options.strict = false;
        options.style = text::PinyinStyle::Initials;
        auto initial = text::format_pinyin(syllable, options);
        if (!initial.empty()) {
            initial += '0';
            emit(initial);
        }
        options.style = text::PinyinStyle::FinalsTone3;
        emit(text::format_pinyin(syllable, options));
    };

    // Classify bracketed parts before their ASCII contents can start an English run.
    struct Part { std::string text; char lang; };
    std::vector<Part> parts;
    const auto chars = text::codepoint_spans(raw_text);
    char lang = 'o';
    size_t start = 0;
    for (size_t i = 0; i < chars.size(); ++i) {
        const auto cp = chars[i].codepoint;
        const auto pos = chars[i].start;
        if (cp == '<' || cp == '[') {
            const auto end = raw_text.find(cp == '<' ? '>' : ']', pos + 1);
            if (end != raw_text.npos) {
                if (lang == 'o' && cp == '<') lang = 'z';
                if (pos > start) parts.push_back({raw_text.substr(start, pos - start), lang});
                parts.push_back({raw_text.substr(pos, end - pos + 1), 'b'});
                if (cp == '<') lang = 'z';
                start = end + 1;
                while (i + 1 < chars.size() && chars[i + 1].start < start) ++i;
                continue;
            }
        }
        const char type = kHan.contains(cp) ? 'z' : (text::is_ascii_alpha(cp) ? 'e' : 'o');
        if (type == 'o' || type == lang) continue;
        if (lang != 'o' && pos > start) {
            parts.push_back({raw_text.substr(start, pos - start), lang});
            start = pos;
        }
        lang = type;
    }
    if (start < raw_text.size()) parts.push_back({raw_text.substr(start), lang});

    for (auto & part : parts) {
        if (part.lang == 'b') {
            if (part.text.front() == '[') emit(part.text);
            else {
                const auto syllable = part.text.substr(1, part.text.size() - 2);
                if (syllable.size() < 2 || syllable.back() < '1' || syllable.back() > '5') continue;
                const auto letters = text::utf8_to_utf32(std::string_view(syllable).substr(0, syllable.size() - 1));
                if (std::all_of(letters.begin(), letters.end(), text::is_unicode_letter))
                    emit_syllable(syllable);
            }
            continue;
        }
        if (part.lang == 'e') {
            if (!phonemizer_) {
                phonemizer_ = std::make_unique<audio::EspeakPhonemizer>(
                    std::filesystem::path{espeak_.library_path},
                    std::filesystem::path{espeak_.data_path},
                    std::vector<std::string>{espeak_.lang.empty() ? "en-us" : espeak_.lang});
            }
            if (text_normalization) part.text = normalize_english(part.text);
            audio::EspeakOptions options;
            options.punctuation_mode = audio::EspeakPunctuation::RestoreClauseTerminators;
            const auto phones = text::normalization::normalize_unicode(
                phonemizer_->phonemize(part.text, options), text::normalization::UnicodeForm::NFD);
            for (const auto & phone : text::split_codepoints(phones)) emit(phone);
            continue;
        }
        if (part.lang != 'z') continue;  // "other"-only segments are dropped

        // Jieba word boundaries determine both phrase lookup and sandhi.
        const std::string normalized = text::normalize_chinese_text(part.text);
        std::vector<std::string> words;
        {
            std::lock_guard<std::mutex> lock(segmenter_mutex_);
            if (!segmenter_) {
                if (!std::filesystem::is_regular_file(tables_.jieba_dict) ||
                    !std::filesystem::is_regular_file(tables_.hmm_model)) {
                    throw std::runtime_error(
                        "zipvoice: jieba dictionaries missing (expected zh_jieba_dict.txt "
                        "and zh_hmm_model.txt in the package or next to it); run "
                        "tools/gguf/zipvoice/zipvoice_zh_dictionary_export.py");
                }
                pinyin_ = std::make_unique<text::MandarinPinyinReader>(load_dictionary(tables_));
                segmenter_ = std::make_unique<text::JiebaSegmenter>(
                    tables_.jieba_dict, tables_.hmm_model);
            }
            words = segmenter_->cut(normalized);
        }
        text::PinyinOptions options;
        options.tone_sandhi = true;
        for (const auto & reading : pinyin_->lazy_pinyin(words, options)) {
            if (reading.size() > 1 && reading.back() >= '1' && reading.back() <= '5' &&
                text::is_ascii_alpha(reading.front())) emit_syllable(reading);
            else emit(reading);
        }
    }
    return ids;
}

}  // namespace engine::models::zipvoice
