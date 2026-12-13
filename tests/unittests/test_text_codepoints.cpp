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
    for (size_t copies : {4, 8, 16, 32, 64, 128}) {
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

void test_invalid_tail() {
    for (const auto * tail : {"\x80", "\xC0\x80", "\xED\xA0\x80", "\xF4\x90\x80\x80", "\xE4\xB8"}) {
        const auto input = std::string(256, 'A') + tail;
        bool count_rejected = false, split_rejected = false;
        try { (void)count_codepoints(input, groups); }
        catch (const std::invalid_argument &) { count_rejected = true; }
        try { (void)split_codepoints(input); }
        catch (const std::invalid_argument &) { split_rejected = true; }
        require(count_rejected && split_rejected, "both operations must reject a malformed suffix");
    }
}
} // namespace

int main() try {
    engine::debug::configure_logging({true, std::nullopt});
    const auto start = std::chrono::steady_clock::now();
    test_text();
    test_invalid_tail();
    engine::debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(start));
    return 0;
} catch (const std::exception & error) {
    std::cerr << error.what() << '\n';
    return 1;
}
