#include "engine/framework/text/codepoints.h"
#include "engine/framework/io/text.h"

#include <utf8proc.h>

#include <algorithm>
#include <cctype>
#include <stdexcept>

namespace engine::text {
namespace {

// Private cursor: callers consume complete operations, never decoding machinery.
struct Character {
    uint32_t value;
    size_t width;
};

Character read(std::string_view input, size_t offset) {
    utf8proc_int32_t value;
    const auto remaining = input.size() - offset;
    const auto width = utf8proc_iterate(
        reinterpret_cast<const utf8proc_uint8_t *>(input.data() + offset),
        static_cast<utf8proc_ssize_t>(remaining < 4 ? remaining : 4), &value);
    if (width < 0) {
        throw std::invalid_argument("invalid UTF-8 at byte " + std::to_string(offset) + ": " + utf8proc_errmsg(width));
    }
    return {static_cast<uint32_t>(value), static_cast<size_t>(width)};
}

bool contains(uint32_t value, const CodepointRange & range) {
    return value >= range.first && value <= range.last;
}

}  // namespace

bool process_codepoints(std::string_view input, const CodepointMatchOptions & options) {
    bool any = false;
    std::vector<bool> uniform(
        options.match == CodepointMatch::SingleRange ? options.ranges.size() : 0, !input.empty());
    for (size_t offset = 0; offset < input.size();) {
        const auto cp = read(input, offset);
        for (size_t i = 0; i < options.ranges.size(); ++i) {
            const bool matched = contains(cp.value, options.ranges[i]);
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
    bool selected = true;
    for (size_t offset = 0; offset < input.size();) {
        const auto cp = read(input, offset);
        if (!ranges.empty()) {
            selected = selected && std::any_of(ranges.begin(), ranges.end(),
                [&](const CodepointRange & range) { return contains(cp.value, range); });
        }
        if (selected) pieces.emplace_back(input.substr(offset, cp.width));
        offset += cp.width;
    }
    if (!selected) pieces.clear();
    return pieces;
}

size_t count_codepoints(std::string_view input) {
    size_t count = 0;
    for (size_t offset = 0; offset < input.size(); ++count) offset += read(input, offset).width;
    return count;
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
                [&](const CodepointRange & range) { return contains(cp.value, range); })) {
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
