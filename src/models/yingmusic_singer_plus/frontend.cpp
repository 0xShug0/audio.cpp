#include "engine/models/yingmusic_singer_plus/frontend.h"
#include "engine/framework/io/json.h"
#include "engine/framework/text/codepoints.h"
#include "engine/framework/text/text_normalization.h"
#include <algorithm>
#include <codecvt>
#include <locale>
#include <iterator>
#include <regex>
#include <sstream>
#include <string_view>
#include <stdexcept>

namespace engine::models::yingmusic_singer_plus {
TextFrontend::TextFrontend(const assets::TensorSource & source, const std::filesystem::path & vocabulary,
    core::ExecutionContext & execution, std::filesystem::path espeak_library, std::filesystem::path espeak_data)
    : source_(source), execution_(execution), mandarin_resources_(vocabulary.parent_path() / "mandarin.json"),
      espeak_library_(std::move(espeak_library)), espeak_data_(std::move(espeak_data)) {
    const auto root = io::json::parse_file(vocabulary);
    for (const auto & entry : root.require("vocab").as_object())
        vocabulary_.emplace(entry.first, static_cast<int32_t>(entry.second.as_i64() + 1));
    for (const auto & range : root.require("word_ranges").as_array())
        word_ranges_.emplace_back(static_cast<char32_t>(range.as_array().at(0).as_i64()), static_cast<char32_t>(range.as_array().at(1).as_i64()));
    for (const auto & value : root.require("whitespace").as_array()) whitespace_.push_back(static_cast<char32_t>(value.as_i64()));
    // The upstream tokenizer inserts PAD and PUNCT before the sentence separator.
    separator_ = static_cast<int32_t>(vocabulary_.size() + 2);
}

std::string TextFrontend::english_phonemes(const std::string & input) const {
    if (!english_) english_ = std::make_unique<audio::EspeakPhonemizer>(
        espeak_library_, espeak_data_, std::vector<std::string>{"en-us"});
    auto value = text::normalize_index_tts_punctuation(input);
    // Amphion English frontend's abbreviation and IPA rules (MIT licensed).
    const std::pair<const char *, const char *> abbreviations[] = {
        {"mrs", "misess"}, {"mr", "mister"}, {"dr", "doctor"}, {"st", "saint"},
        {"co", "company"}, {"jr", "junior"}, {"maj", "major"}, {"gen", "general"},
        {"drs", "doctors"}, {"rev", "reverend"}, {"lt", "lieutenant"}, {"hon", "honorable"},
        {"sgt", "sergeant"}, {"capt", "captain"}, {"esq", "esquire"}, {"ltd", "limited"},
        {"col", "colonel"}, {"ft", "fort"}, {"etc", "et cetera"}, {"btw", "by the way"}};
    for (const auto & rule : abbreviations)
        value = std::regex_replace(value, std::regex(std::string("\\b") + rule.first + "\\b", std::regex::icase), rule.second);
    value = text::normalize_english_numbers(value);
    std::wstring_convert<std::codecvt_utf8<char32_t>, char32_t> utf8;
    std::u32string filtered;
    for (auto codepoint : utf8.from_bytes(value)) {
        auto range = std::upper_bound(word_ranges_.begin(), word_ranges_.end(), codepoint,
            [](char32_t c, const auto & item) { return c < item.first; });
        const bool word = range != word_ranges_.begin() && codepoint <= std::prev(range)->second;
        if (std::binary_search(whitespace_.begin(), whitespace_.end(), codepoint)) filtered += U' ';
        else if (word || std::u32string_view(U",.?!;:'…").find(codepoint) != std::u32string_view::npos) filtered += codepoint;
    }
    filtered = utf8.from_bytes(text::collapse_ascii_whitespace(utf8.to_bytes(filtered)));
    std::string phones;
    size_t begin = 0;
    for (size_t end = 0; end <= filtered.size(); ++end) {
        if (end != filtered.size() && std::u32string_view(U",.?!;:'…").find(filtered[end]) == std::u32string_view::npos) continue;
        if (end > begin) {
            auto raw = english_->phonemize(utf8.to_bytes(filtered.substr(begin, end - begin)), ('_' << 8) | 2);
            raw = text::replace_all(std::move(raw), "ˈ", "");
            raw = text::replace_all(std::move(raw), "ˌ", "");
            raw = std::regex_replace(raw, std::regex("\\([^)]*\\)"), "");
            raw = std::regex_replace(raw, std::regex("_+"), "_");
            raw = text::replace_all(std::move(raw), "_ ", " ");
            std::istringstream words(raw);
            std::string word;
            bool first = true;
            while (words >> word) {
                if (!first) phones += "|_|";
                while (!word.empty() && word.back() == '_') word.pop_back();
                phones += text::replace_all(word, "_", "|");
                first = false;
            }
        }
        if (end < filtered.size()) { phones += '|'; phones += utf8.to_bytes(filtered[end]); phones += '|'; }
        begin = end + 1;
    }
    phones = std::regex_replace(phones, std::regex("\\|+"), "|");
    const std::pair<const char *, const char *> mappings[] = {
        {"t\\|ɹ", "tɹ"}, {"d\\|ɹ", "dɹ"}, {"t\\|s", "ts"}, {"d\\|z", "dz"},
        {"ɪ\\|ɹ", "ɪɹ"}, {"ɐ", "ɚ"}, {"ᵻ", "ɪ"}, {"əl", "l"}, {"x", "k"},
        {"ɬ", "l"}, {"ʔ", "t"}, {"n̩", "n"}, {"oː\\|ɹ", "oːɹ"}};
    for (const auto & rule : mappings) {
        const std::regex pattern(std::string("(^|[_|])") + rule.first + "([_|]|$)");
        while (std::regex_search(phones, pattern))
            phones = std::regex_replace(phones, pattern, std::string("$1") + rule.second + "$2");
    }
    return phones;
}

std::vector<int32_t> TextFrontend::tokenize(const std::string & input) const {
    std::wstring_convert<std::codecvt_utf8<char32_t>, char32_t> utf8;
    std::vector<std::pair<std::u32string, int>> segments;
    std::u32string current;
    int language = 0;
    for (auto ch : utf8.from_bytes(input)) {
        const int type = ch >= 0x4e00 && ch <= 0x9fa5 ? 1 :
            (text::is_ascii_alpha(ch) ? 2 : 0);
        if (!current.empty() && language && type && language != type) {
            segments.emplace_back(std::move(current), language); current.clear();
            language = type;
        } else if (!language) language = type;
        current += ch;
    }
    if (!current.empty()) segments.emplace_back(std::move(current), language);
    std::vector<int32_t> result;
    for (size_t i = 0; i < segments.size(); ++i) {
        std::string phones;
        if (segments[i].second == 1) {
            if (!mandarin_) mandarin_ = std::make_unique<MandarinFrontend>(execution_, source_, mandarin_resources_);
            phones = mandarin_->phonemize(utf8.to_bytes(segments[i].first));
        } else if (segments[i].second == 2) {
            phones = english_phonemes(utf8.to_bytes(segments[i].first));
            const auto decoded = utf8.from_bytes(phones);
            if (i + 1 < segments.size() && !decoded.empty() &&
                std::u32string_view(U"p⁼ʰmftnlkxʃs`ɹaoəɛɪeɑʊŋiuɥwæjː").find(decoded.back()) != std::u32string_view::npos)
                phones += "|_";
        } else throw std::invalid_argument("YingMusic lyrics must contain English letters or Chinese characters");
        std::istringstream pieces(phones);
        std::string phone;
        while (std::getline(pieces, phone, '|')) {
            const auto found = vocabulary_.find(phone);
            // Upstream's phoneme2token omits symbols absent from its vocabulary.
            if (found != vocabulary_.end()) result.push_back(found->second);
        }
    }
    return result;
}

std::vector<int32_t> TextFrontend::align(const std::vector<std::pair<int64_t, std::string>> & lines,
    int64_t frames) const {
    if (frames <= 0) throw std::invalid_argument("YingMusic invalid lyric alignment length");
    std::vector<int32_t> result(size_t(frames), 0);
    int64_t cursor = 0, previous_start = -1;
    for (const auto & entry : lines) {
        if (entry.first < 0 || entry.first < previous_start)
            throw std::invalid_argument("YingMusic lyric line starts must be nonnegative and ordered");
        previous_start = entry.first;
        auto line = text::replace_all(entry.second, "|", " ");
        for (const auto * punctuation : {"，", "。", "！", "？", "、", "；", "：", ",", ".", "!", "?", ";", ":"})
            line = text::replace_all(std::move(line), punctuation, ",");
        const auto start = line.find_first_not_of(", ");
        line = start == std::string::npos ? "" : line.substr(start, line.find_last_not_of(", ") - start + 1);
        auto tokens = tokenize(line);
        tokens.push_back(separator_);
        // Upstream align_lrc_sentence_level postpones a timestamp when the
        // preceding line's tokens occupy it; it never overwrites those tokens.
        cursor = std::max(cursor, entry.first);
        if (cursor + int64_t(tokens.size()) > frames)
            throw std::invalid_argument("YingMusic lyrics exceed available latent frames");
        std::copy(tokens.begin(), tokens.end(), result.begin() + cursor);
        cursor += int64_t(tokens.size());
    }
    return result;
}

std::vector<int32_t> TextFrontend::align(const std::string & reference, const std::string & target,
    int64_t reference_frames, int64_t frames, const std::string & mode) const {
    if (frames <= 0 || reference_frames < 0 || reference_frames > frames)
        throw std::invalid_argument("YingMusic invalid lyric alignment length");
    if (mode != "sentence_level" && mode != "put_to_front")
        throw std::invalid_argument("YingMusic lyric_alignment must be sentence_level or put_to_front");
    std::vector<int32_t> result(static_cast<size_t>(frames), 0);
    int64_t cursor = 0;
    int part = 0;
    for (const auto * input : {&reference, &target}) {
        std::vector<std::string> lines;
        if (mode == "put_to_front") {
            std::istringstream stream(*input); std::string line;
            while (std::getline(stream, line, '|')) lines.push_back(line);
        } else {
            auto line = text::replace_all(*input, "|", " ");
            for (const auto * punctuation : {"，", "。", "！", "？", "、", "；", "：", ",", ".", "!", "?", ";", ":"})
                line = text::replace_all(std::move(line), punctuation, ",");
            const auto start = line.find_first_not_of(", ");
            line = start == std::string::npos ? "" : line.substr(start, line.find_last_not_of(", ") - start + 1);
            lines.push_back(std::move(line));
            if (part == 1) cursor = std::max(cursor, reference_frames);
        }
        for (const auto & line : lines) {
            auto tokens = tokenize(line);
            tokens.push_back(separator_);
            if (cursor + static_cast<int64_t>(tokens.size()) > frames)
                throw std::invalid_argument("YingMusic lyrics exceed available latent frames");
            std::copy(tokens.begin(), tokens.end(), result.begin() + cursor);
            cursor += static_cast<int64_t>(tokens.size());
        }
        ++part;
    }
    return result;
}
}
