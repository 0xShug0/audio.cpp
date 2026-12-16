#include "engine/community_models/zipvoice/emilia_tokenizer.h"

#include "engine/framework/text/espeak_phonemizer.h"
#include "engine/framework/text/codepoints.h"
#include "engine/framework/text/preparation.h"
#include "engine/framework/text/chinese_normalization.h"

#include "engine/framework/text/pronunciation/jieba_segmenter.h"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>

namespace engine::models::zipvoice {
namespace {

// Reference EmiliaTokenizer checks U+4E00..U+9FA5, not the full Han script.
constexpr text::CodepointRange kHan{0x4E00, 0x9FA5};
const text::CodepointMatchOptions kContainsHan{{kHan}};

// ---------------------------------------------------------------------------
// Table loading

std::unordered_map<std::string, std::vector<std::string>> load_token_table(
    const std::filesystem::path & path) {
    std::unordered_map<std::string, std::vector<std::string>> out;
    std::ifstream in(path);
    if (!in) throw std::runtime_error("zipvoice: missing Chinese table " + path.string());
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        const auto tab = line.find('\t');
        if (tab == std::string::npos) continue;
        std::vector<std::string> tokens;
        std::istringstream rest(line.substr(tab + 1));
        std::string token;
        while (rest >> token) tokens.push_back(token);
        out.emplace(line.substr(0, tab), std::move(tokens));
    }
    return out;
}

// ---------------------------------------------------------------------------
// Tone sandhi (pypinyin contrib/tone_sandhi.py semantics)
//
// Scope note: the reference only reaches this with a word the pypinyin
// phrases_dict matched (whole-word scope) or a single unmatched character;
// the caller mirrors that by applying it per phrase-match / per character.

void apply_tone_sandhi(std::vector<std::string> & tokens, const std::string & han) {
    // Syllables are the tokens whose last char is a tone digit.
    std::vector<size_t> finals;
    for (size_t i = 0; i < tokens.size(); ++i) {
        const auto & t = tokens[i];
        if (!t.empty() && t.back() >= '1' && t.back() <= '5') finals.push_back(i);
    }
    const size_t n = finals.size();
    if (n == 0) return;
    auto tone = [&](size_t s) { return tokens[finals[s]].back(); };
    auto set_tone = [&](size_t s, char d) { tokens[finals[s]].back() = d; };

    // Third tone: pypinyin counts the TRAILING consecutive run of '3'
    // syllables. A run of exactly 2 turns the first '3' in the word into
    // '2'; a longer run turns every '3' but the last into '2'.
    size_t run = 0;
    for (size_t s = n; s > 0; --s) {
        if (tone(s - 1) != '3') break;
        ++run;
    }
    if (run == 2) {
        for (size_t s = 0; s < n; ++s) {
            if (tone(s) == '3') { set_tone(s, '2'); break; }
        }
    } else if (run > 2) {
        size_t seen = 0;
        for (size_t s = 0; s < n; ++s) {
            if (tone(s) != '3') continue;
            if (++seen == run) break;
            set_tone(s, '2');
        }
    }

    // 不 / 一 (pypinyin's replace('4','2') only fires when the current tone
    // is '4'; the non-4th branch FORCES '4'; a final 一 forces '1').
    const auto han_chars = text::split_codepoints(han);
    for (size_t s = 0; s < n && s < han_chars.size(); ++s) {
        const bool is_bu = han_chars[s] == "不";
        const bool is_yi = han_chars[s] == "一";
        if (!is_bu && !is_yi) continue;
        if (s + 1 < n) {
            if (tone(s + 1) == '4') {
                if (tone(s) == '4') set_tone(s, '2');
            } else {
                set_tone(s, '4');
            }
        } else {
            set_tone(s, is_yi ? '1' : '4');
        }
    }
}

}  // namespace

std::string phonemize_clauses(const audio::EspeakPhonemizer & phonemizer, const std::string & input) {
    // Stock eSpeak lacks Piper's clause terminator API. Keep punctuation inside
    // words (including decimal points) in context for eSpeak to interpret.
    static constexpr audio::EspeakOptions options{};
    std::string phones;
    size_t begin = 0;
    for (size_t i = 0; i < input.size(); ++i) {
        if (std::string_view(".,!?;:").find(input[i]) == std::string_view::npos) continue;
        size_t end = input.find_first_not_of(".,!?;:", i);
        if (end == std::string::npos) end = input.size();
        if (end < input.size() && !text::is_unicode_whitespace(text::first_codepoint(std::string_view(input).substr(end)))) {
            i = end - 1;
            continue;
        }
        if (i > begin) phones += phonemizer.phonemize(input.substr(begin, i - begin), options);
        if (input[i] != '.' || end == i + 1) phones += input[i];
        if (input[i] == ',' || input[i] == ':' || input[i] == ';') phones += ' ';
        begin = end;
        i = end - 1;
    }
    if (begin < input.size()) phones += phonemizer.phonemize(input.substr(begin), options);
    return text::normalization::normalize_unicode(phones, text::normalization::UnicodeForm::NFD);
}

// ---------------------------------------------------------------------------
// EmiliaTokenizer

EmiliaTokenizer::EmiliaTokenizer(
    const TablePaths & tables,
    const std::unordered_map<std::string, int32_t> & vocab,
    const EspeakConfig & espeak)
    : vocab_(vocab), tables_(tables), espeak_(espeak) {
    chars_ = load_token_table(tables_.chars);
    phrases_ = load_token_table(tables_.phrases);
    syllables_ = load_token_table(tables_.syllables);
}

EmiliaTokenizer::~EmiliaTokenizer() = default;

std::vector<int32_t> EmiliaTokenizer::encode(const std::string & raw_text) const {
    // phone string -> id
    auto emit = [&](const std::vector<std::string> & phones, std::vector<int32_t> & ids) {
        for (const auto & phone : phones) {
            if (const auto it = vocab_.find(phone); it != vocab_.end()) {
                ids.push_back(it->second);
            }
        }
    };

    // Segment into (text, lang) runs: zh (Han), en (ASCII letters), other.
    // "other" attaches to the current language; a leading "other" run takes
    // the language of the following text.
    struct Segment { std::string text; char lang; };
    std::vector<Segment> segments;
    {
        const auto chars = text::utf8_to_utf32(raw_text);
        const std::u32string_view input(chars);
        char lang = 'o';
        size_t begin = 0;
        for (size_t i = 0; i < chars.size(); ++i) {
            const auto cp = chars[i];
            const char type = kHan.contains(cp) ? 'z' : (text::is_ascii_alpha(cp) ? 'e' : 'o');
            if (type == 'o' || type == lang) continue;
            if (lang != 'o') {
                segments.push_back({text::utf32_to_utf8(input.substr(begin, i - begin)), lang});
                begin = i;
            }
            lang = type;
        }
        if (begin < chars.size()) segments.push_back({text::utf32_to_utf8(input.substr(begin)), lang});
    }

    // Split <pinyin> / [tag] parts out of every segment.
    struct Part { std::string text; char lang; bool bracket; };
    std::vector<Part> parts;
    for (auto & seg : segments) {
        std::string pending;
        for (size_t i = 0; i < seg.text.size();) {
            const char c = seg.text[i];
            if (c == '<' || c == '[') {
                const char close = c == '<' ? '>' : ']';
                const auto end = seg.text.find(close, i + 1);
                if (end != std::string::npos) {
                    if (!pending.empty()) {
                        parts.push_back({pending, seg.lang, false});
                        pending.clear();
                    }
                    parts.push_back({seg.text.substr(i, end - i + 1), seg.lang, true});
                    i = end + 1;
                    continue;
                }
            }
            pending += c;
            ++i;
        }
        if (!pending.empty()) parts.push_back({pending, seg.lang, false});
    }

    std::vector<int32_t> ids;
    for (const auto & part : parts) {
        if (part.bracket) {
            if (part.text.front() == '<' && part.text.back() == '>') {
                // Inline pinyin override, e.g. <wo3> -> "w0 o3".
                const std::string syllable = part.text.substr(1, part.text.size() - 2);
                if (!syllable.empty() && text::is_ascii_alpha(syllable.front()) &&
                    syllable.back() >= '1' && syllable.back() <= '5') {
                    if (const auto it = syllables_.find(syllable); it != syllables_.end()) {
                        emit(it->second, ids);
                    }
                }
            } else {
                // [tag]: the whole bracketed string is one phone (usually OOV).
                emit({part.text}, ids);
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
            emit(text::split_codepoints(phonemize_clauses(*phonemizer_, part.text)), ids);
            continue;
        }
        if (part.lang != 'z') continue;  // "other"-only segments are dropped

        // Chinese segment: digit normalization, then jieba word segmentation
        // (the shared MixSegment port, identical to python jieba.cut).
        // Each word is one reading + sandhi unit, exactly like the reference
        // pipeline lazy_pinyin(jieba.cut(text), tone_sandhi=True).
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
                segmenter_ = std::make_unique<text::JiebaSegmenter>(
                    tables_.jieba_dict, tables_.hmm_model);
            }
            words = segmenter_->cut(normalized);
        }
        for (const auto & word : words) {
            if (!text::process_codepoints(word, kContainsHan)) {
                emit(text::split_codepoints(word), ids);
                continue;
            }
            std::vector<std::string> tokens;
            if (const auto it = phrases_.find(word); it != phrases_.end()) {
                tokens = it->second;
            } else {
                // Unknown word: per-character default readings; characters
                // without a pinyin entry are skipped, like the reference.
                for (const auto & ch : text::split_codepoints(word)) {
                    if (const auto cit = chars_.find(ch); cit != chars_.end()) {
                        tokens.insert(tokens.end(), cit->second.begin(), cit->second.end());
                    }
                }
            }
            apply_tone_sandhi(tokens, word);
            emit(tokens, ids);
        }
    }
    return ids;
}

}  // namespace engine::models::zipvoice
