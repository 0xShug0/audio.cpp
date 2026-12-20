#include "engine/framework/text/codepoints.h"
#include "engine/framework/io/text.h"

#include <utf8proc.h>

#include <algorithm>
#include <cctype>
#include <iterator>
#include <stdexcept>
#include <utility>

namespace engine::text {

bool is_unicode_letter(uint32_t cp) noexcept {
    if (cp < 128) return is_ascii_alpha(cp);
    const auto category = utf8proc_category(static_cast<utf8proc_int32_t>(cp));
    return category >= UTF8PROC_CATEGORY_LU && category <= UTF8PROC_CATEGORY_LO;
}

bool is_unicode_number(uint32_t cp) noexcept {
    if (cp < 128) return is_ascii_digit(cp);
    const auto category = utf8proc_category(static_cast<utf8proc_int32_t>(cp));
    return category >= UTF8PROC_CATEGORY_ND && category <= UTF8PROC_CATEGORY_NO;
}

bool is_unicode_mark(uint32_t cp) noexcept {
    const auto category = utf8proc_category(static_cast<utf8proc_int32_t>(cp));
    return category >= UTF8PROC_CATEGORY_MN && category <= UTF8PROC_CATEGORY_ME;
}

bool is_unicode_other(uint32_t cp) noexcept {
    if (cp < 0x80) return cp < 0x20 || cp == 0x7F;
    const auto category = utf8proc_category(static_cast<utf8proc_int32_t>(cp));
    return category == UTF8PROC_CATEGORY_CN || category >= UTF8PROC_CATEGORY_CC;
}

namespace {
// The well-formed UTF-8 byte sequences (Unicode Table 3-7) by the range of
// their first byte: the range of the second byte, and the length. Any further
// bytes are 80..BF.
struct Utf8Sequence {
    unsigned char first_low;
    unsigned char first_high;
    unsigned char second_low;
    unsigned char second_high;
    size_t length;
};

constexpr Utf8Sequence kWellFormedUtf8[] = {
    {0x00, 0x7F, 0x00, 0x00, 1}, {0xC2, 0xDF, 0x80, 0xBF, 2}, {0xE0, 0xE0, 0xA0, 0xBF, 3},
    {0xE1, 0xEC, 0x80, 0xBF, 3}, {0xED, 0xED, 0x80, 0x9F, 3}, {0xEE, 0xEF, 0x80, 0xBF, 3},
    {0xF0, 0xF0, 0x90, 0xBF, 4}, {0xF1, 0xF3, 0x80, 0xBF, 4}, {0xF4, 0xF4, 0x80, 0x8F, 4},
};

std::string repair_prefix(std::string_view & bytes) {
    std::string text;
    size_t pos = 0;
    while (pos < bytes.size()) {
        const auto first = static_cast<unsigned char>(bytes[pos]);
        const auto * sequence = std::find_if(std::begin(kWellFormedUtf8), std::end(kWellFormedUtf8),
            [&](const Utf8Sequence & row) { return first >= row.first_low && first <= row.first_high; });
        const size_t needed = sequence == std::end(kWellFormedUtf8) ? 0 : sequence->length;

        // How much of a well-formed sequence starts here: at least this byte,
        // which is the maximal subpart when no sequence starts with it.
        size_t length = 1;
        while (length < needed && pos + length < bytes.size()) {
            const auto byte = static_cast<unsigned char>(bytes[pos + length]);
            const bool fits = length == 1 ? byte >= sequence->second_low && byte <= sequence->second_high : (byte & 0xC0) == 0x80;
            if (!fits) {
                break;
            }

            ++length;
        }

        if (length == needed) {
            text.append(bytes, pos, length);
        } else if (needed != 0 && pos + length == bytes.size()) {
            break;  // the next bytes may finish it
        } else {
            text += "\xEF\xBF\xBD";
        }

        pos += length;
    }

    bytes.remove_prefix(pos);
    return text;
}

}  // namespace

std::string consume_utf8_prefix(std::string & bytes) {
    std::string_view remaining(bytes);
    auto text = repair_prefix(remaining);
    bytes.erase(0, bytes.size() - remaining.size());
    return text;
}

std::string repair_utf8(std::string_view input) {
    auto text = repair_prefix(input);
    if (!input.empty()) text += "\xEF\xBF\xBD";
    return text;
}

namespace {

struct Character {
    uint32_t value;
    size_t width;
};

[[noreturn]] void invalid_utf8(size_t offset) {
    throw std::invalid_argument("Strict UTF-8 validation failed at byte offset " + std::to_string(offset) +
                                ". The input contains an invalid or incomplete UTF-8 sequence.");
}

Character read(std::string_view input, size_t offset) {
    char32_t value;
    const auto width = try_decode_first(input.substr(offset), value);
    if (!width) invalid_utf8(offset);
    return {value, width};
}

template<typename Output>
Output decode(std::string_view input) {
    Output result;
    result.reserve(input.size());
    for (size_t offset = 0; offset < input.size();) {
        const auto cp = read(input, offset);
        result.push_back(cp.value);
        offset += cp.width;
    }
    return result;
}

template<typename Input>
std::string encode(const Input & input) {
    std::string result;
    result.reserve(input.size());
    for (const auto cp : input) {
        if (cp < 0x80) { result.push_back(static_cast<char>(cp)); continue; }
        utf8proc_uint8_t bytes[4];
        // utf8proc rejects out-of-range values but deliberately permits surrogates.
        const auto width = cp >= 0xD800 && cp <= 0xDFFF ? 0 :
            utf8proc_encode_char(static_cast<utf8proc_int32_t>(cp), bytes);
        if (width <= 0) {
            throw std::invalid_argument("cannot encode invalid Unicode scalar " + std::to_string(cp));
        }
        result.append(reinterpret_cast<const char *>(bytes), static_cast<size_t>(width));
    }
    return result;
}

// Also used to reserve capacity before strict decoding.
size_t leading_bytes(std::string_view input) {
    return std::count_if(input.begin(), input.end(),
        [](unsigned char byte) { return (byte & 0xC0) != 0x80; });
}

}  // namespace

size_t try_decode_first(std::string_view input, char32_t & value) noexcept {
    if (input.empty()) return 0;
    const auto first = static_cast<unsigned char>(input.front());
    if (first < 0x80) {
        value = first;
        return 1;
    }
    utf8proc_int32_t cp;
    const auto width = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t *>(input.data()),
        static_cast<utf8proc_ssize_t>(std::min<size_t>(4, input.size())), &cp);
    if (width <= 0) return 0;
    value = static_cast<char32_t>(cp);
    return static_cast<size_t>(width);
}

char32_t first_codepoint(std::string_view input) {
    if (input.empty()) throw std::invalid_argument("empty input has no first codepoint");
    return read(input, 0).value;
}

char32_t last_codepoint(std::string_view input) {
    if (input.empty()) throw std::invalid_argument("empty input has no last codepoint");
    size_t start = input.size() - 1;
    while (start && input.size() - start < 4 && (static_cast<unsigned char>(input[start]) & 0xc0) == 0x80)
        --start;
    const auto cp = read(input, start);
    if (start + cp.width != input.size()) invalid_utf8(start + cp.width);
    return cp.value;
}

std::vector<CodepointSpan> codepoint_spans(std::string_view input) {
    std::vector<CodepointSpan> spans;
    spans.reserve(leading_bytes(input));
    for (size_t offset = 0; offset < input.size();) {
        const auto [value, width] = read(input, offset);
        auto & span = spans.emplace_back();
        span.codepoint = value;
        span.start = offset;
        span.end = offset + width;
        span.text = std::string_view(input.data() + offset, width);
        offset += width;
    }
    return spans;
}

bool process_codepoints(std::string_view input, const CodepointMatchOptions & options) {
    bool any = false;
    std::vector<bool> uniform(
        options.match == CodepointMatch::SingleRange ? options.ranges.size() : 0, !input.empty());
    for (size_t offset = 0; offset < input.size();) {
        const auto cp = read(input, offset);
        for (size_t i = 0; i < options.ranges.size(); ++i) {
            const bool matched = options.ranges[i].contains(cp.value);
            any = any || matched;
            if (options.match == CodepointMatch::SingleRange) uniform[i] = uniform[i] && matched;
        }
        offset += cp.width;
    }
    return options.match == CodepointMatch::Any ? any :
        std::any_of(uniform.begin(), uniform.end(), [](bool matched) { return matched; });
}

std::vector<std::string> split_codepoints(std::string_view input, const std::vector<CodepointRange> & ranges) {
    std::vector<std::string> pieces;
    if (ranges.empty()) {
        pieces.reserve(leading_bytes(input));
    }
    bool selected = true;
    for (size_t offset = 0; offset < input.size();) {
        const auto cp = read(input, offset);
        if (!ranges.empty()) {
            selected = selected && std::any_of(ranges.begin(), ranges.end(),
                [&](const CodepointRange & range) { return range.contains(cp.value); });
        }
        if (selected) pieces.emplace_back(input.data() + offset, cp.width);
        offset += cp.width;
    }
    if (!selected) pieces.clear();
    return pieces;
}

size_t count_codepoints(std::string_view input, CodepointCountMode mode) {
    if (mode == CodepointCountMode::LeadingBytes) return leading_bytes(input);
    size_t count = 0;
    for (size_t offset = 0; offset < input.size(); ++count) offset += read(input, offset).width;
    return count;
}

std::vector<size_t> count_codepoints(std::u32string_view input,
    const std::vector<std::vector<CodepointRange>> & groups) {
    std::vector<size_t> counts(groups.size(), 0);
    for (const auto cp : input) {
        if (cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) {
            throw std::invalid_argument("cannot classify invalid Unicode scalar " + std::to_string(cp));
        }
        for (size_t i = 0; i < groups.size(); ++i) {
            for (const auto & range : groups[i]) {
                if (range.contains(cp)) {
                    ++counts[i];
                    break;
                }
            }
        }
    }
    return counts;
}

std::vector<size_t> count_codepoints(std::string_view input,
    const std::vector<std::vector<CodepointRange>> & groups) {
    std::vector<size_t> counts(groups.size(), 0);
    const auto tally = [&](uint32_t value, size_t frequency) {
        for (size_t i = 0; i < groups.size(); ++i) {
            for (const auto & range : groups[i]) {
                if (range.contains(value)) {
                    counts[i] += frequency;
                    break;
                }
            }
        }
    };
    // Short prompts rarely repeat enough characters to amortize a histogram.
    if (input.size() < 64) {
        for (size_t offset = 0; offset < input.size();) {
            const auto cp = read(input, offset);
            tally(cp.value, 1);
            offset += cp.width;
        }
        return counts;
    }
    size_t ascii[128] = {};
    for (size_t offset = 0; offset < input.size();) {
        const auto cp = read(input, offset);
        if (cp.value < 128) ++ascii[cp.value];
        else tally(cp.value, 1);
        offset += cp.width;
    }
    for (uint32_t c = 0; c < 128; ++c) {
        if (ascii[c]) tally(c, ascii[c]);
    }
    return counts;
}

CodepointReplacement::CodepointReplacement(CodepointRange match, std::string value)
    : range(match), replacement(std::move(value)) {
    count_codepoints(replacement);
}

std::string replace_codepoints(std::string_view input, const std::vector<CodepointReplacement> & rules) {
    std::string out;
    out.reserve(input.size());
    size_t start = 0;
    for (size_t offset = 0; offset < input.size();) {
        const auto cp = read(input, offset);
        for (const auto & rule : rules) {
            if (!rule.range.contains(cp.value)) continue;
            out.append(input.substr(start, offset - start));
            out += rule.replacement;
            start = offset + cp.width;
            break;
        }
        offset += cp.width;
    }
    out.append(input.substr(start));
    return out;
}

std::u32string filter_codepoints(std::string_view input,
    const std::vector<CodepointRange> & ranges, CodepointFilter mode) {
    std::u32string result;
    result.reserve(input.size());
    for (size_t offset = 0; offset < input.size();) {
        const auto cp = read(input, offset);
        const bool matched = std::any_of(ranges.begin(), ranges.end(),
            [&](const CodepointRange & range) { return range.contains(cp.value); });
        if (matched == (mode == CodepointFilter::Include)) result.push_back(cp.value);
        offset += cp.width;
    }
    return result;
}

std::u32string utf8_to_utf32(std::string_view input) {
    return decode<std::u32string>(input);
}

size_t count_codepoint_sequences(std::u32string_view input,
    const std::vector<std::u32string_view> & sequences) {
    for (const auto cp : input) {
        if (cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF))
            throw std::invalid_argument("cannot match invalid Unicode scalar " + std::to_string(cp));
    }
    for (const auto sequence : sequences) {
        if (sequence.empty()) throw std::invalid_argument("codepoint sequence must not be empty");
        for (const auto cp : sequence) {
            if (cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF))
                throw std::invalid_argument("invalid Unicode scalar in codepoint sequence " + std::to_string(cp));
        }
    }
    size_t count = 0;
    for (size_t pos = 0; pos < input.size();) {
        size_t longest = 0;
        for (const auto sequence : sequences) {
            if (sequence.size() > longest && sequence.size() <= input.size() - pos &&
                input.compare(pos, sequence.size(), sequence) == 0) {
                longest = sequence.size();
            }
        }
        count += longest > 0;
        pos += longest > 0 ? longest : 1;
    }
    return count;
}

std::string utf32_to_utf8(std::u32string_view input) {
    return encode(input);
}

std::vector<uint32_t> decode_codepoints(std::string_view input) {
    return decode<std::vector<uint32_t>>(input);
}

std::string encode_codepoints(const std::vector<uint32_t> & input) {
    return encode(input);
}

std::string slice_codepoints(const std::vector<std::string> & pieces, size_t first, size_t count) {
    if (first > pieces.size() || count > pieces.size() - first) {
        throw std::out_of_range("codepoint slice is outside text bounds");
    }
    size_t bytes = 0;
    for (size_t i = first; i < first + count; ++i) bytes += pieces[i].size();
    std::string result;
    result.reserve(bytes);
    for (size_t i = first; i < first + count; ++i) result += pieces[i];
    return result;
}

std::string process_codepoints(std::string_view input, const CodepointSpacingOptions & options) {
    std::string result;
    result.reserve(input.size());
    size_t run_begin = 0;
    const auto append = [&](std::string_view part) {
        if (part.empty()) return;
        if (!result.empty()) result.push_back(' ');
        result.append(part);
    };
    const auto flush = [&](size_t end) {
        auto run = io::trim_ascii_whitespace(std::string(input.substr(run_begin, end - run_begin)));
        if (options.run_case == CodepointRunCase::AsciiUpper) {
            for (auto & ch : run) {
                ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
            }
        }
        append(run);
    };
    for (size_t offset = 0; offset < input.size();) {
        const auto cp = read(input, offset);
        if (std::any_of(options.separate.begin(), options.separate.end(),
                [&](const CodepointRange & range) { return range.contains(cp.value); })) {
            flush(offset);
            append(input.substr(offset, cp.width));
            run_begin = offset + cp.width;
        }
        offset += cp.width;
    }
    flush(input.size());
    return result;
}

std::vector<std::string> process_codepoints(std::string_view input, const CodepointSplitOptions & options) {
    if (options.budget <= 0 || !options.measure) {
        throw std::invalid_argument("codepoint splitting requires a positive budget and a text-size function");
    }
    std::vector<std::string> result;
    const auto emit = [&](std::string_view part) {
        if (options.measure(std::string(part)) <= options.budget) {
            result.emplace_back(part);
            return;
        }
        size_t begin = 0;
        for (size_t offset = 0; offset < part.size();) {
            const auto cp = read(part, offset);
            const auto end = offset + cp.width;
            if (offset > begin && options.measure(std::string(part.substr(begin, end - begin))) > options.budget) {
                result.emplace_back(part.substr(begin, offset - begin));
                begin = offset;
            }
            offset = end;
        }
        if (begin < part.size()) result.emplace_back(part.substr(begin));
    };
    size_t begin = 0;
    for (size_t offset = 0; offset < input.size();) {
        const auto cp = read(input, offset);
        offset += cp.width;
        if (options.delimiters.find(static_cast<char32_t>(cp.value)) != std::u32string::npos) {
            emit(input.substr(begin, offset - begin));
            begin = offset;
        }
    }
    if (begin < input.size()) emit(input.substr(begin));
    return result;
}

}  // namespace engine::text
