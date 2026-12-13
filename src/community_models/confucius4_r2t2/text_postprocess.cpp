#include "engine/community_models/confucius4_r2t2/text_postprocess.h"
#include "engine/framework/io/text.h"
#include "engine/framework/text/codepoints.h"
#include "engine/framework/text/preparation.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace engine::community_models::confucius4_r2t2 {
namespace prep = engine::text::normalization;
namespace {

const prep::PreparationOptions kTrim{prep::UnicodeForm::Preserve, prep::Whitespace::Trim};
const prep::PreparationOptions kTrimEnd{prep::UnicodeForm::Preserve, prep::Whitespace::TrimEnd};

/// The punctuation set matched by _ALL_PUNCT_PAT in the reference code.
bool is_normalized_punctuation(uint32_t codepoint) {
    switch (codepoint) {
        case ',':
        case '.':
        case '!':
        case '?':
        case ';':
        case ':':
        case '(':
        case ')':
        case 0xFF0C:  // ，
        case 0x3002:  // 。
        case 0xFF01:  // ！
        case 0xFF1F:  // ？
        case 0xFF1B:  // ；
        case 0xFF1A:  // ：
        case 0xFF08:  // （
        case 0xFF09:  // ）
            return true;
        default:
            return false;
    }
}

uint32_t en_to_zh_punctuation(uint32_t codepoint) {
    switch (codepoint) {
        case ',':
            return 0xFF0C;
        case '.':
            return 0x3002;
        case '!':
            return 0xFF01;
        case '?':
            return 0xFF1F;
        case ';':
            return 0xFF1B;
        case ':':
            return 0xFF1A;
        case '(':
            return 0xFF08;
        case ')':
            return 0xFF09;
        default:
            return codepoint;
    }
}

uint32_t zh_to_en_punctuation(uint32_t codepoint) {
    switch (codepoint) {
        case 0xFF0C:
            return ',';
        case 0x3002:
            return '.';
        case 0xFF01:
            return '!';
        case 0xFF1F:
            return '?';
        case 0xFF1B:
            return ';';
        case 0xFF1A:
            return ':';
        case 0xFF08:
            return '(';
        case 0xFF09:
            return ')';
        default:
            return codepoint;
    }
}

bool is_ascii_alnum_or_quote(uint32_t codepoint) {
    return engine::text::is_ascii_alnum(codepoint) || codepoint == '"' || codepoint == '\'';
}

std::vector<uint32_t> fix_char_repeats(const std::vector<uint32_t> & s, int threshold) {
    std::vector<uint32_t> out;
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        size_t count = 1;
        while (i + count < n && s[i + count] == s[i]) {
            ++count;
        }
        if (static_cast<int>(count) > threshold) {
            out.push_back(s[i]);
        } else {
            out.insert(out.end(), s.begin() + static_cast<std::ptrdiff_t>(i), s.begin() + static_cast<std::ptrdiff_t>(i + count));
        }
        i += count;
    }
    return out;
}

std::vector<uint32_t> fix_pattern_repeats(const std::vector<uint32_t> & s, int threshold, int max_len) {
    const size_t n = s.size();
    const size_t min_repeat_chars = static_cast<size_t>(threshold) * 2;
    if (n < min_repeat_chars) {
        return s;
    }
    std::vector<uint32_t> result;
    size_t i = 0;
    bool exhausted = false;
    while (i + min_repeat_chars <= n) {
        bool found = false;
        for (int k = 1; k <= max_len; ++k) {
            const size_t pattern_length = static_cast<size_t>(k);
            if (i + static_cast<size_t>(k) * static_cast<size_t>(threshold) > n) {
                break;
            }
            const auto pattern_begin = s.begin() + static_cast<std::ptrdiff_t>(i);
            const auto pattern = std::vector<uint32_t>(pattern_begin, pattern_begin + static_cast<std::ptrdiff_t>(pattern_length));
            bool valid = true;
            for (int rep = 1; rep < threshold; ++rep) {
                const size_t start_idx = i + static_cast<size_t>(rep) * pattern_length;
                if (std::vector<uint32_t>(s.begin() + static_cast<std::ptrdiff_t>(start_idx), s.begin() + static_cast<std::ptrdiff_t>(start_idx + pattern_length)) != pattern) {
                    valid = false;
                    break;
                }
            }
            if (valid) {
                size_t end_index = i + pattern_length * static_cast<size_t>(threshold);
                while (end_index + pattern_length <= n &&
                       std::vector<uint32_t>(s.begin() + static_cast<std::ptrdiff_t>(end_index), s.begin() + static_cast<std::ptrdiff_t>(end_index + pattern_length)) == pattern) {
                    end_index += pattern_length;
                }
                result.insert(result.end(), pattern.begin(), pattern.end());
                const auto rest = fix_pattern_repeats(
                    std::vector<uint32_t>(s.begin() + static_cast<std::ptrdiff_t>(end_index), s.end()), threshold, max_len);
                result.insert(result.end(), rest.begin(), rest.end());
                i = n;
                found = true;
                break;
            }
        }
        if (found) {
            exhausted = true;
            break;
        }
        result.push_back(s[i]);
        ++i;
    }
    if (!exhausted && i <= n) {
        result.insert(result.end(), s.begin() + static_cast<std::ptrdiff_t>(std::min(i, n)), s.end());
    }
    return result;
}

bool contains_ascii_needle(const std::string & text, const char * needle) {
    return text.find(needle) != std::string::npos;
}

bool starts_with_ascii(const std::string & text, const char * prefix) {
    const size_t length = std::char_traits<char>::length(prefix);
    if (text.size() < length) {
        return false;
    }
    return text.compare(0, length, prefix) == 0;
}

R2T2ParsedOutput parse_tagged_output(const std::string & raw, const std::string & user_language, bool apply_repetition_fix) {
    auto s = prep::prepare_text(raw, kTrim);
    if (!s.empty() && apply_repetition_fix) {
        s = detect_and_fix_repetitions(s);
    }
    if (!user_language.empty()) {
        return {user_language, std::move(s)};
    }
    if (!contains_asr_text_tag(s)) {
        return {{}, apply_repetition_fix ? prep::prepare_text(s, kTrim) : std::move(s)};
    }
    const std::string meta_part = text_before_asr_tag(s);
    auto text_part = prep::prepare_text(text_after_asr_tag(s), kTrim);
    if (engine::io::lowercase_ascii(meta_part).find("language none") != std::string::npos) {
        return {{}, std::move(text_part)};
    }
    std::string language;
    std::string_view lines(meta_part);
    while (!lines.empty()) {
        const auto end = lines.find('\n');
        const auto line = prep::prepare_text(lines.substr(0, end), kTrim);
        if (starts_with_ascii(line, kLanguagePrefix)) {
            language = normalize_language_name(line.substr(std::char_traits<char>::length(kLanguagePrefix)));
            break;
        }
        if (end == std::string_view::npos) break;
        lines.remove_prefix(end + 1);
    }
    return {std::move(language), std::move(text_part)};
}

}  // namespace

std::string normalize_punct_by_context(const std::string & text) {
    const auto codepoints = engine::text::decode_codepoints(text);
    std::vector<uint32_t> out;
    out.reserve(codepoints.size());
    for (size_t pos = 0; pos < codepoints.size(); ++pos) {
        const uint32_t punct = codepoints[pos];
        if (!is_normalized_punctuation(punct)) {
            out.push_back(punct);
            continue;
        }
        // Find the closest preceding non-space character.
        uint32_t previous = 0;
        bool has_previous = false;
        for (size_t back = pos; back-- > 0;) {
            if (!engine::text::is_extended_whitespace(codepoints[back])) {
                previous = codepoints[back];
                has_previous = true;
                break;
            }
        }
        if (!has_previous) {
            out.push_back(punct);
            continue;
        }
        if (engine::text::is_cjk_unified_ideograph(previous)) {
            out.push_back(en_to_zh_punctuation(punct));
        } else if (previous < 0x80 && is_ascii_alnum_or_quote(previous)) {
            out.push_back(zh_to_en_punctuation(punct));
        } else {
            out.push_back(punct);
        }
    }
    return engine::text::encode_codepoints(out);
}

std::string detect_and_fix_repetitions(const std::string & text, int threshold) {
    auto codepoints = engine::text::decode_codepoints(text);
    codepoints = fix_char_repeats(codepoints, threshold);
    codepoints = fix_pattern_repeats(codepoints, threshold, 20);
    return engine::text::encode_codepoints(codepoints);
}

std::string remove_spaces_between_chinese(const std::string & text) {
    const auto codepoints = engine::text::decode_codepoints(text);
    std::vector<uint32_t> out;
    out.reserve(codepoints.size());
    size_t i = 0;
    while (i < codepoints.size()) {
        if (engine::text::is_extended_whitespace(codepoints[i])) {
            size_t j = i;
            while (j < codepoints.size() && engine::text::is_extended_whitespace(codepoints[j])) {
                ++j;
            }
            const bool between_chinese = i > 0 && j < codepoints.size() &&
                engine::text::is_cjk_unified_ideograph(codepoints[i - 1]) && engine::text::is_cjk_unified_ideograph(codepoints[j]);
            if (!between_chinese) {
                out.insert(out.end(), codepoints.begin() + static_cast<std::ptrdiff_t>(i), codepoints.begin() + static_cast<std::ptrdiff_t>(j));
            }
            i = j;
            continue;
        }
        out.push_back(codepoints[i]);
        ++i;
    }
    return engine::text::encode_codepoints(out);
}

std::string normalize_language_name(const std::string & language) {
    auto name = engine::io::lowercase_ascii(prep::prepare_text(language, kTrim));
    if (name.empty()) {
        throw std::runtime_error("language is empty");
    }
    if (name.front() >= 'a' && name.front() <= 'z') name.front() -= 'a' - 'A';
    return name;
}

std::string resolve_language(const std::string & language) {
    const auto trimmed = prep::prepare_text(language, kTrim);
    if (trimmed.empty()) {
        return {};
    }
    // The model spec and the WebUI speak ISO-639 style codes; the R2T2 prompt
    // wants the canonical names from config.json.
    static constexpr std::pair<const char *, const char *> kIsoToName[] = {
        {"zh", "Chinese"},      {"en", "English"},     {"yue", "Cantonese"},
        {"ar", "Arabic"},       {"de", "German"},      {"fr", "French"},
        {"es", "Spanish"},      {"pt", "Portuguese"},  {"id", "Indonesian"},
        {"it", "Italian"},      {"ko", "Korean"},      {"ru", "Russian"},
        {"th", "Thai"},         {"vi", "Vietnamese"},  {"ja", "Japanese"},
        {"tr", "Turkish"},      {"hi", "Hindi"},       {"ms", "Malay"},
        {"nl", "Dutch"},        {"sv", "Swedish"},     {"da", "Danish"},
        {"fi", "Finnish"},      {"pl", "Polish"},      {"cs", "Czech"},
        {"fil", "Filipino"},    {"fa", "Persian"},     {"el", "Greek"},
        {"hu", "Hungarian"},    {"mk", "Macedonian"},  {"ro", "Romanian"},
        {"auto", ""},           {"none", ""},
    };
    const std::string lowered = engine::io::lowercase_ascii(trimmed);
    for (const auto & [code, name] : kIsoToName) {
        if (lowered == code) {
            return name;
        }
    }
    return normalize_language_name(trimmed);
}

R2T2ParsedOutput parse_language_output(const std::string & raw, const std::string & user_language) {
    if (user_language.empty()) {
        return parse_tagged_output(raw, {}, /*apply_repetition_fix=*/false);
    }
    // Forced English preserves leading whitespace.
    auto s = prep::prepare_text(raw, user_language == "English" ? kTrimEnd : kTrim);
    if (s.empty()) return {};
    return {user_language, std::move(s)};
}

R2T2ParsedOutput parse_asr_output(const std::string & raw, const std::string & user_language) {
    return parse_tagged_output(raw, user_language, /*apply_repetition_fix=*/true);
}

std::string truncate_at_pipe(const std::string & text) {
    const size_t pipe = text.find('|');
    return pipe == std::string::npos ? text : text.substr(0, pipe);
}

bool contains_asr_text_tag(const std::string & text) {
    return contains_ascii_needle(text, kAsrTextTag);
}

std::string text_before_asr_tag(const std::string & text) {
    const size_t tag = text.find(kAsrTextTag);
    return tag == std::string::npos ? std::string() : text.substr(0, tag);
}

std::string text_after_asr_tag(const std::string & text) {
    const size_t tag = text.find(kAsrTextTag);
    if (tag == std::string::npos) {
        return {};
    }
    return text.substr(tag + std::char_traits<char>::length(kAsrTextTag));
}

bool ends_with_rollback_punctuation(const std::string & trimmed_text) {
    static constexpr std::array<uint32_t, 12> kPunct = {
        0xFF0C, 0x3002, 0xFF01, 0xFF1F, 0x3001, 0xFF1B, 0xFF1A, ',', '.', '!', '?',
    };
    // The reference list also covers ':' and ';'.
    const auto codepoints = engine::text::decode_codepoints(trimmed_text);
    if (codepoints.empty()) {
        return false;
    }
    const uint32_t last = codepoints.back();
    for (const uint32_t punct : kPunct) {
        if (last == punct) {
            return true;
        }
    }
    return last == ':' || last == ';';
}

}  // namespace engine::community_models::confucius4_r2t2
