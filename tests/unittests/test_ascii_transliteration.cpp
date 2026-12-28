#include "engine/framework/text/transliteration/ascii.h"
#include "engine/framework/debug/profiler.h"
#include "test_assert.h"

#include <chrono>
#include <iostream>
#include <stdexcept>

int main() try {
    engine::debug::configure_logging({true, std::nullopt});
    const auto started = std::chrono::steady_clock::now();
    using engine::test::require_eq;
    using namespace engine::text;

    require_eq(transliterate_ascii("Café naïve 中文"), std::string("Cafe naive 中文"), "Latin decomposition preserves unmapped scripts");
    constexpr AsciiMapping vocabulary[] = {{U'ß', "ss"}, {U'中', "zhong"}};
    const AsciiTransliteration table{UnmappedCharacter::Remove, {}, vocabulary};
    require_eq(transliterate_ascii("Aßé中", table), std::string("Asszhong"), "table takes precedence over decomposition");
    AsciiTransliteration strict;
    strict.unmapped = UnmappedCharacter::Error;
    bool rejected = false;
    try { transliterate_ascii("中", strict); }
    catch (const std::invalid_argument &) { rejected = true; }
    require_eq(rejected, true, "unmapped transliteration can fail explicitly");

    require_eq(transliterate_ascii("e\u0301 中\u0301 Ａ１２ ﬀ"), std::string("e 中\u0301 A12 ff"),
               "detached marks and compatibility decomposition");
    const AsciiTransliteration custom{UnmappedCharacter::Remove, {{U'ß', "ss"}, {U'A', "a"}}};
    require_eq(transliterate_ascii("Aß中", custom), std::string("ass"), "overrides and removal");
    engine::debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(started));
    std::cout << "ascii_transliteration_test passed\n";
    return 0;
} catch (const std::exception & error) {
    std::cerr << error.what() << '\n';
    return 1;
}
