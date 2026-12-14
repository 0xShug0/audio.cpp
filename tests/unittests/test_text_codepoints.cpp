#include "engine/framework/debug/profiler.h"
#include "engine/framework/text/codepoints.h"
#include "test_assert.h"

#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace engine::text;
using engine::test::require;

// Count A once in the first group and independently in the second.
const std::vector<std::vector<CodepointRange>> groups{
    {{'A', 'Z'}, {'A', 'A'}, {'a', 'z'}}, {{'A', 'A'}}, {{'0', '9'}},
    {{0x80, 0x10FFFF}}, {{0, 0}}, {}};

void check(const std::string & input, const std::vector<size_t> & counts,
           const std::vector<std::string> & pieces) {
    const auto label = std::to_string(input.size()) + " bytes";
    const auto spans = codepoint_spans(input);
    require(spans.size() == pieces.size() && count_codepoints(input) == pieces.size(), "scalar count for " + label);
    size_t offset = 0;
    for (size_t i = 0; i < spans.size(); ++i) {
        require(spans[i].start == offset && spans[i].text == pieces[i] &&
                spans[i].text.data() == input.data() + offset, "borrowed UTF-8 span for " + label);
        offset += pieces[i].size();
        require(spans[i].end == offset, "exclusive byte end for " + label);
    }
    require(count_codepoints(input, groups) == counts, "group counts for " + label);
    require(split_codepoints(input) == pieces, "split pieces for " + label);
}

void test_text() {
    check("", {0, 0, 0, 0, 0, 0}, {});
    check(std::string("A\0", 2) + "e\u0301𠀀", {2, 1, 0, 2, 1, 0},
          {"A", std::string(1, '\0'), "e", "\u0301", "𠀀"});
    for (size_t n : {32, 63, 64, 65, 128, 256, 512, 1024}) {
        check(std::string(n, 'A'), {n, n, 0, 0, 0, 0}, std::vector<std::string>(n, "A"));
    }
    for (size_t copies : {4, 8, 16, 32, 64, 128, 256}) {
        std::string mixed, chinese;
        std::vector<std::string> mixed_pieces, chinese_pieces;
        for (size_t i = 0; i < copies; ++i) {
            mixed += "Aa7A中é😀!";
            mixed_pieces.insert(mixed_pieces.end(), {"A", "a", "7", "A", "中", "é", "😀", "!"});
            chinese += "今天我们去散步。";
            chinese_pieces.insert(chinese_pieces.end(), {"今", "天", "我", "们", "去", "散", "步", "。"});
        }
        check(mixed, {3 * copies, 2 * copies, copies, 3 * copies, 0, 0}, mixed_pieces);
        check(chinese, {0, 0, 0, 8 * copies, 0, 0}, chinese_pieces);
    }
}

void test_filter() {
    const std::vector<CodepointRange> ranges{{'A', 'Z'}, {'A', 'C'}, {0x1F600, 0x1F601}};
    const auto input = std::string("A\0", 2) + "中😀Zé😁";
    require(filter_codepoints(input, ranges) == U"A😀Z😁", "default includes each matching scalar once");
    require(filter_codepoints(input, ranges, CodepointFilter::Exclude) == std::u32string{0, U'中', U'é'},
            "exclude preserves order and embedded NUL");
    require(filter_codepoints("中😀", {}, CodepointFilter::Exclude) == U"中😀", "empty exclusion keeps all");
}

void test_boundaries() {
    require(first_codepoint("𠀀a") == U'𠀀' && last_codepoint("a𠀀") == U'𠀀', "supplementary boundaries");
    require(first_codepoint("é中") == U'é' && last_codepoint("é中") == U'中', "multibyte boundaries");
    require(last_codepoint("e\u0301") == 0x301, "combining mark stays separate");
    for (auto operation : {first_codepoint, last_codepoint}) {
        bool rejected = false;
        try { (void)operation(""); } catch (const std::invalid_argument &) { rejected = true; }
        require(rejected, "empty text has no boundary scalar");
    }
}

void test_named_ranges_and_replacements() {
    const auto check_range = [](CodepointRange range, uint32_t first, uint32_t last) {
        require(!range.contains(first - 1) && range.contains(first) &&
                range.contains(last) && !range.contains(last + 1), "inclusive range boundaries");
    };
    check_range(ascii_lower, 97, 122);
    check_range(ascii_upper, 65, 90);
    check_range(ascii_digits, 48, 57);
    check_range(hiragana, 0x3040, 0x309F);
    check_range(katakana, 0x30A0, 0x30FF);
    check_range(kana, 0x3040, 0x30FF);
    check_range(cjk_extension_a, 0x3400, 0x4DBF);
    check_range(cjk_unified_ideographs, 0x4E00, 0x9FFF);
    check_range(cjk_compatibility_ideographs, 0xF900, 0xFAFF);
    check_range(hangul_syllables, 0xAC00, 0xD7A3);
    const std::vector<CodepointReplacement> rules{
        {hiragana, "A"}, {kana, ""}, {ascii_upper, "12"}, {ascii_digits, "#"}};
    require(replace_codepoints(u8"あカA9中한🙂", rules) == u8"A12#中한🙂", "first match without cascading");
    require(replace_codepoints(std::string("a\0b", 3), {}) == std::string("a\0b", 3), "retain embedded NUL");
    for (int length : {512, 1024, 2048}) {
        std::string input, expected;
        for (int i = 0; i < length / 8; ++i) {
            input += u8"あカA9中한🙂z";
            expected += u8"A12#中한🙂z";
        }
        require(replace_codepoints(input, rules) == expected, "mixed-language replacements");
    }
    bool invalid = false;
    try { (void)replace_codepoints("A\x80", rules); }
    catch (const std::invalid_argument &) { invalid = true; }
    require(invalid, "reject malformed input after a match");
    invalid = false;
    try { (void)replace_codepoints("a", {{ascii_lower, "\x80"}}); }
    catch (const std::invalid_argument &) { invalid = true; }
    require(invalid, "reject malformed replacement");
}

void test_invalid_tail() {
    require(count_codepoints("A\xe4\xb8", CodepointCountMode::LeadingBytes) == 2, "truncated leading byte counts once");
    require(count_codepoints("\xad", CodepointCountMode::LeadingBytes) == 0, "stray continuation has no leading byte");
    require(count_codepoints("é今𠀀", CodepointCountMode::LeadingBytes) == 3, "valid multilingual display width");
    for (const auto * tail : {"\x80", "\xC0\x80", "\xED\xA0\x80", "\xF4\x90\x80\x80", "\xE4\xB8"}) {
        const auto input = std::string(256, 'A') + tail;
        bool strict_rejected = false;
        try { (void)count_codepoints(input); } catch (const std::invalid_argument &) { strict_rejected = true; }
        require(strict_rejected, "default count rejects malformed input");
        bool count_rejected = false, split_rejected = false;
        try { (void)count_codepoints(input, groups); }
        catch (const std::invalid_argument &) { count_rejected = true; }
        try { (void)split_codepoints(input); }
        catch (const std::invalid_argument &) { split_rejected = true; }
        bool span_rejected = false, last_rejected = false, first_rejected = false;
        try { (void)codepoint_spans(input); } catch (const std::invalid_argument &) { span_rejected = true; }
        try { (void)last_codepoint(input); } catch (const std::invalid_argument &) { last_rejected = true; }
        try { (void)first_codepoint(tail); } catch (const std::invalid_argument &) { first_rejected = true; }
        require(span_rejected && last_rejected && first_rejected, "invalid scalar at a span boundary");
        bool filter_rejected = false;
        try { (void)filter_codepoints(input, {{0, 0x10FFFF}}, CodepointFilter::Exclude); }
        catch (const std::invalid_argument &) { filter_rejected = true; }
        require(filter_rejected, "exclusion must validate even when all scalars are discarded");
        require(count_rejected && split_rejected, "both operations must reject a malformed suffix");
    }
}
} // namespace

int main() try {
    engine::debug::configure_logging({true, std::nullopt});
    const auto start = std::chrono::steady_clock::now();
    test_text();
    test_boundaries();
    test_filter();
    test_named_ranges_and_replacements();
    test_invalid_tail();
    engine::debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(start));
    return 0;
} catch (const std::exception & error) {
    std::cerr << error.what() << '\n';
    return 1;
}
