#pragma once

namespace engine::test {

// Four parallel CTest jobs share three cores on the macOS CPU runner.
constexpr int cpu_threads(int requested) {
#ifdef AUDIOCPP_TEST_MACOS_CPU_ONLY
    return requested > 2 ? 2 : requested;
#else
    return requested;
#endif
}

}  // namespace engine::test
