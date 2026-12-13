// Exercise the production private normalizer without a production test hook.
#include "../../src/models/irodori_tts/session.cpp"
#include "engine/models/irodori_tts/duration.h"
#include "../unittests/test_assert.h"

#include <iomanip>
#include <iostream>

int main(int argc, char ** argv) {
  try {
    if (argc != 2 || std::string(argv[1]) != "--log")
      throw std::invalid_argument("usage: irodori_codepoint_frontend --log");
    engine::debug::configure_logging({true, std::nullopt});
    const auto started = std::chrono::steady_clock::now();
    using namespace engine::models::irodori_tts;
    using engine::test::require;
    require(engine::text::count_codepoint_sequences(U"aaaa", {U"aa", U"aaa"}) == 1 &&
        engine::text::count_codepoint_sequences(U"aaaa", {U"aaa", U"aa"}) == 1,
        "Sequence matching chooses the longest non-overlapping match independent of order");
    require(engine::text::count_codepoint_sequences(U"😮‍💨😮", {U"😮", U"😮‍💨", U"💨"}) == 2,
        "Sequence matching consumes complete multi-codepoint patterns");
    require(engine::text::count_codepoint_sequences(std::u32string_view(U"a\0b", 3),
        {std::u32string_view(U"\0b", 2)}) == 1, "Sequence matching preserves embedded NUL");
    require(engine::text::count_codepoint_sequences(U"", {U"a"}) == 0 &&
        engine::text::count_codepoint_sequences(U"abc", {}) == 0, "Empty sequence matching inputs");
    for (const auto pattern : {std::u32string{}, std::u32string{char32_t{0xD800}}}) {
      bool rejected = false;
      try { (void)engine::text::count_codepoint_sequences(U"a", {pattern}); }
      catch (const std::invalid_argument &) { rejected = true; }
      require(rejected, "Empty and invalid sequence patterns are rejected");
    }
    bool invalid_sequence_input = false;
    try { (void)engine::text::count_codepoint_sequences(std::u32string{char32_t{0xD800}}, {}); }
    catch (const std::invalid_argument &) { invalid_sequence_input = true; }
    require(invalid_sequence_input, "Sequence matching validates input even with no patterns");
    const std::u32string scalars{U'A', U'Z', U'\0', U'𠀀'};
    require(engine::text::count_codepoints(scalars,
        {{{'A', 'Z'}, {'A', 'A'}}, {{0x20000, 0x2FA1F}}, {}, {{0, 0}}}) ==
        std::vector<size_t>({2, 1, 0, 1}), "Shared range counts preserve boundaries, NUL and supplementary characters");
    require(engine::text::count_codepoints(U"", {{{'A', 'Z'}}}) == std::vector<size_t>({0}),
        "Empty decoded input has zero counts");
    for (const auto invalid : {char32_t{0xD800}, char32_t{0xDFFF}, char32_t{0x110000}}) {
      bool rejected = false;
      try { (void)engine::text::count_codepoints(std::u32string{invalid}, {{{0, 0xFFFFFFFF}}}); }
      catch (const std::invalid_argument &) { rejected = true; }
      require(rejected, "Range counting rejects invalid Unicode scalars");
    }
    const std::vector<std::pair<std::string, std::string>> cases{
        {"", ""}, {" \t\r\n", ""}, {"\u00A0\u2003\u2028", ""},
        {"「おはようございます。」", "おはようございます。"},
        {"（「今朝は晴れです。」）", "今朝は晴れです。"},
        {"(Hello) world", "(Hello) world"}, {"(a)(b)", "(a)(b)"},
        {"…… …… ………", "…… …… ……"}, {"ＡＢＣ１２３！？\u3000", "ABC123!?"},
        {"ガガ e\u0301 ♥●◯〇", "ガガ é ♡○○○"},
        {"\t[n]\\[n\\]前後\u00A0\n", "前後"},
        {std::string("A\0漢", 5), std::string("A\0漢", 5)},
        {"𠀀😀😮‍💨", "𠀀😀😮‍💨"}};
    for (size_t i = 0; i < cases.size(); ++i) {
      const auto normalized = normalize_text(cases[i].first);
      require(normalized == cases[i].second, "Irodori normalization case " + std::to_string(i));
      const auto features = build_irodori_duration_features(cases[i].first, 64, 256, true);
      engine::debug::trace_log_f32("irodori.codepoints.features." + std::to_string(i),
          {static_cast<int64_t>(features.size())}, features);
    }
    for (const auto & invalid : {std::string("\x80"), std::string("\xE4\xB8"),
             std::string("\xC0\xAF"), std::string("\xED\xA0\x80"), std::string("\xF4\x90\x80\x80")}) {
      bool rejected = false;
      try { (void)normalize_text(invalid); }
      catch (const engine::runtime::InvalidRequestError &) { rejected = true; }
      require(rejected, "Malformed normalization input remains a client error");
    }
    std::string long_text;
    for (int i = 0; i < 20; ++i) long_text += "今朝は晴れです。公園まで歩いて、川のそばで休みましょう。😮‍💨 ⏱️𠀀 e\u0301 ";
    for (const auto & text : {cases[3].first, long_text}) {
      const auto normalized = normalize_text(text);
      const auto features = build_irodori_duration_features(text, 64, 256, true);
      const auto begin_normalize = std::chrono::steady_clock::now();
      for (int i = 0; i < 200; ++i)
        require(normalize_text(text) == normalized, "Repeated normalization");
      engine::debug::timing_log_scalar("irodori.codepoints.normalize_ms", engine::debug::elapsed_ms(begin_normalize) / 200);
      const auto begin_features = std::chrono::steady_clock::now();
      for (int i = 0; i < 200; ++i)
        require(build_irodori_duration_features(text, 64, 256, true) == features, "Repeated duration features");
      engine::debug::timing_log_scalar("irodori.codepoints.features_ms", engine::debug::elapsed_ms(begin_features) / 200);
    }
    engine::debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(started));
    std::cout << "Irodori codepoint frontend passed\n";
    return 0;
  } catch (const std::exception & error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
