#include "engine/framework/text/transliteration/korean_hangul.h"
#include "engine/framework/debug/profiler.h"
#include "test_assert.h"
#include <utf8proc.h>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
std::string encode(int cp) {
    utf8proc_uint8_t bytes[4];
    const auto n = utf8proc_encode_char(cp, bytes);
    return std::string(reinterpret_cast<const char *>(bytes), static_cast<size_t>(n));
}
}
int main(int argc, char **argv) {
    engine::debug::configure_logging({true, std::nullopt});
    const auto started = std::chrono::steady_clock::now();
    try {
        using namespace engine::text;
        using engine::test::require_eq;
        require_eq(hangul_to_latin("안녕하세요"), std::string("annyeonghase-yo"), "academic greeting");
        require_eq(hangul_to_latin("한글"), std::string("hangeul"), "academic spelling");
        require_eq(hangul_to_latin("국어"), std::string("gug-eo"), "silent onset boundary");
        require_eq(hangul_to_latin("  한글! café 東京\n"), std::string("  hangeul! café 東京\n"), "mixed text preserved");
        require_eq(hangul_to_latin("아!아"), std::string("a!a"), "punctuation resets adjacency");
        require_eq(hangul_to_jamo("한글", HangulJamoForm::Compatibility), std::string("ㅎㅏㄴㄱㅡㄹ"), "compatibility Jamo");
        require_eq(hangul_to_latin("각"), std::string("gag"), "mixed LV plus trailing Jamo");
        require_eq(hangul_to_latin("ㄱᄀᅠힰ"), std::string("ㄱᄀᅠힰ"), "non-syllabic Jamo preserved");
        require_eq(hangul_to_jamo("\xED\x9E\xA4"), std::string("\xED\x9E\xA4"), "reserved code point preserved");
        constexpr JamoOffsets offsets{0xe000, 0xe100, 0xe200};
        require_eq(hangul_to_jamo(U"ᄀ 가각!", offsets), std::string("ᄀ \ue000\ue100\ue000\ue100\ue201!"),
                   "custom vocabulary preserves isolated Jamo");
        for (int cp = 0xac00; cp <= 0xd7a3; ++cp) {
            const auto composed = encode(cp);
            const auto index = cp - 0xac00;
            const auto custom = encode(0xe000 + index / 588) + encode(0xe100 + index / 28 % 21)
                + (index % 28 ? encode(0xe200 + index % 28) : "");
            require_eq(hangul_to_jamo(std::u32string(1, cp), offsets), custom, "custom Jamo indices");
            utf8proc_int32_t decomposition[4];
            int boundary = 0;
            const auto n = utf8proc_decompose_char(cp, decomposition, 4, UTF8PROC_DECOMPOSE, &boundary);
            std::string expected;
            for (int j = 0; j < n; ++j) expected += encode(decomposition[j]);
            const auto actual = hangul_to_jamo(composed);
            require_eq(actual, expected, "Unicode decomposition " + std::to_string(cp));
            require_eq(hangul_to_jamo(actual), actual, "decomposition idempotence");
            require_eq(hangul_to_latin(actual), hangul_to_latin(composed), "NFC/NFD Latin equivalence");
            require_eq(hangul_to_jamo(actual, HangulJamoForm::Compatibility),
                       hangul_to_jamo(composed, HangulJamoForm::Compatibility), "compatibility equivalence");
        }
        for (const auto &bad : {std::string("\xc0\xaf"), std::string("\xed\xa0\x80"),
                                std::string("\xe3\x81"), std::string("\xff")}) {
            for (int operation = 0; operation < 2; ++operation) {
                bool rejected = false;
                try { if (operation) hangul_to_latin(bad); else hangul_to_jamo(bad); }
                catch (const std::invalid_argument &) { rejected = true; }
                require_eq(rejected, true, "invalid UTF-8 rejected");
            }
        }
        const std::string with_nul("a\0b", 3);
        require_eq(hangul_to_latin(with_nul), with_nul, "embedded NUL preserved");
        require_eq(hangul_to_jamo(with_nul), with_nul, "embedded NUL Jamo preserved");
        require_eq(hangul_to_latin(""), std::string(), "empty input");
        require_eq(hangul_to_jamo("ㄱㅏ", HangulJamoForm::Conjoining), std::string("ㄱㅏ"),
                   "compatibility input does not guess syllables");
        bool invalid_form = false;
        try { hangul_to_jamo("한", static_cast<HangulJamoForm>(99)); }
        catch (const std::invalid_argument &) { invalid_form = true; }
        require_eq(invalid_form, true, "invalid output form rejected");
        size_t reference_count = 0;
        for (int i = 1; i < argc; ++i) {
            if (std::string(argv[i]) == "--log") continue;
            std::ifstream reference(argv[i]);
            if (!reference) throw std::runtime_error("cannot open reference corpus");
            std::string line;
            while (std::getline(reference, line)) {
                const auto tab = line.find('\t');
                if (tab == std::string::npos) throw std::runtime_error("invalid reference record");
                const auto input = line.substr(0, tab);
                const auto expected = line.substr(tab + 1);
                require_eq(hangul_to_latin(input), expected, "upstream academic: " + input);
                require_eq(hangul_to_latin(hangul_to_jamo(input)), expected, "upstream academic NFD: " + input);
                ++reference_count;
            }
        }
        std::cout << "11172 Unicode syllables passed; upstream reference cases: " << reference_count << '\n';
        engine::debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(started));
    } catch (const std::exception &error) { std::cerr << error.what() << '\n'; return 1; }
}
