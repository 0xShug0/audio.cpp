// Manual A/B checks of the actual private frontend functions. Follow the
// component-test convention: include the implementation, add no production hook.
#if defined(TEXT_CODEPOINT_SESSION_MIO)
#include "../../src/models/miotts/session.cpp"
#elif defined(TEXT_CODEPOINT_SESSION_MING)
#include "../../src/models/ming3_tts/session.cpp"

#endif

#include "engine/framework/debug/profiler.h"
#include "engine/framework/io/json.h"
#include "engine/framework/text/codepoints.h"
#include "../unittests/test_assert.h"

#include <chrono>
#include <iomanip>
#include <iostream>
#include <limits>

namespace {
void print(const std::string & value) { std::cout << engine::io::json::stringify_string(value); }
template<typename T> void print(const T & value) { std::cout << value; }
template<typename T> void print(const std::vector<T> & values) {
    std::cout << '[';
    for (size_t i = 0; i < values.size(); ++i) { if (i) std::cout << ','; print(values[i]); }
    std::cout << ']';
}
size_t size(const std::string & value) { return value.size(); }
template<typename T> size_t size(const std::vector<T> & value) { return value.size(); }
template<typename T> size_t size(const T & value) { return static_cast<size_t>(value); }

template<typename Function>
void check(const char * label, const std::vector<std::string> & cases, Function function) {
    for (size_t i = 0; i < cases.size(); ++i) {
        std::cout << label << " case=" << i << " result=";
        print(function(cases[i]));
        std::cout << '\n';
    }
    volatile size_t retained = 0;
    for (const auto index : {size_t{0}, cases.size() - 1}) {
        const std::string * volatile input = &cases[index];
        Function * volatile callable = &function;
        const auto start = std::chrono::steady_clock::now();
        const std::string unicode = std::string("A\0", 2) + "é𠀀";
        const std::vector<std::vector<engine::text::CodepointRange>> groups{
            {{'A', 'Z'}, {'A', 'A'}}, {{0x20000, 0x2FA1F}}, {}, {{0, 0}}};
        engine::test::require(engine::text::count_codepoints(unicode, groups) ==
            engine::text::count_codepoints(engine::text::utf8_to_utf32(unicode), groups),
            "UTF-8 and decoded range counts agree, including NUL and supplementary characters");
        for (int i = 0; i < 100; ++i) retained += size((*callable)(*input));
        engine::debug::timing_log_scalar(std::string("text.codepoints.") + label +
            (index ? ".long.ms_per_call" : ".short.ms_per_call"), engine::debug::elapsed_ms(start) / 100);
    }
    (void)retained;
}
}

int main(int argc, char ** argv) {
    try {
        if (argc != 2 || std::string(argv[1]) != "--log")
            throw std::invalid_argument("usage: codepoint_session_probe --log");
        engine::debug::configure_logging({true, std::nullopt});
        const auto start = std::chrono::steady_clock::now();
        std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
        std::string long_text;
        for (int i = 0; i < 16; ++i) long_text += "The morning light. 今朝の光。 مرحباً بكم. café e\u0301 😀 ";
        const std::vector<std::string> cases{
            "The morning light filled the room.", "a漢", "ab漢", "漢漢a", "𠀀😀é", "\t\n\r ",
            "漢字abcdefgh", "漢abcdefghi", "㐀かなカナ豈", std::string("A\0漢", 5), long_text};
#if defined(TEXT_CODEPOINT_SESSION_MIO)
        namespace model = engine::models::miotts;
        check("mio_chunk_budget", cases, model::default_text_chunk_size);
        check("mio_language", cases, model::detect_best_of_n_language);
        check("mio_cer", cases, model::normalize_for_cer);
#elif defined(TEXT_CODEPOINT_SESSION_MING)
        check("ming_chunk_budget", cases, engine::models::ming3_tts::default_text_chunk_size);
        for (const auto & invalid : {std::string("\x80"), std::string("\xC0\xAF"),
                 std::string("\xED\xA0\x80"), std::string("\xF4\x90\x80\x80")}) {
            bool rejected = false;
            try { (void)engine::models::ming3_tts::default_text_chunk_size(invalid); }
            catch (const engine::runtime::InvalidRequestError &) { rejected = true; }
            engine::test::require(rejected, "Malformed Ming text is a client error");
        }

#endif
        engine::debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(start));
        return 0;
    } catch (const std::exception & error) { std::cerr << error.what() << '\n'; return 1; }
}
