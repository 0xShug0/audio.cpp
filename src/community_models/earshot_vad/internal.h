#pragma once

// Private to the Earshot sources: the instruction-set macros and the weight cache.

#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
#define EARSHOT_SSE2 1
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
// AVX2 and AVX-512 kernels are compiled for their targets and picked at run time.
#define EARSHOT_X86_DISPATCH 1
#endif
#elif defined(__ARM_NEON) || defined(_M_ARM64)
#include <arm_neon.h>
#define EARSHOT_NEON 1
#endif

#if defined(EARSHOT_X86_DISPATCH) && defined(__clang__)
#define EARSHOT_PUSH_AVX2 _Pragma("clang attribute push(__attribute__((target(\"avx2\"))), apply_to = function)")
#define EARSHOT_PUSH_AVX512 \
    _Pragma("clang attribute push(__attribute__((target(\"avx2,avx512f,avx512bw,avx512vnni\"))), apply_to = function)")
#define EARSHOT_POP_TARGET _Pragma("clang attribute pop")
#elif defined(EARSHOT_X86_DISPATCH) && defined(__GNUC__)
#define EARSHOT_PUSH_AVX2 _Pragma("GCC push_options") _Pragma("GCC target(\"avx2\")")
#define EARSHOT_PUSH_AVX512 _Pragma("GCC push_options") _Pragma("GCC target(\"avx2,avx512f,avx512bw,avx512vnni\")")
#define EARSHOT_POP_TARGET _Pragma("GCC pop_options")
#else
// MSVC compiles AVX intrinsics without target flags.
#define EARSHOT_PUSH_AVX2
#define EARSHOT_PUSH_AVX512
#define EARSHOT_POP_TARGET
#endif

namespace engine::community_models::earshot_vad {

// One copy of a weight file's tables for as long as a model holds them.
// `load` returns a std::shared_ptr to the Weights read from a path.
template <class Weights, class Load>
std::shared_ptr<const Weights> cached_earshot_weights(const std::filesystem::path & checkpoint_path, Load load) {
    static std::mutex mutex;
    static std::unordered_map<std::string, std::weak_ptr<const Weights>> cache;
    std::error_code ec;
    const auto canonical = std::filesystem::weakly_canonical(checkpoint_path, ec);
    const std::string key = ec ? checkpoint_path.lexically_normal().string() : canonical.string();
    std::lock_guard<std::mutex> lock(mutex);
    if (const auto it = cache.find(key); it != cache.end()) {
        if (auto existing = it->second.lock()) {
            return existing;
        }
    }
    std::shared_ptr<const Weights> loaded = load(checkpoint_path);
    cache[key] = loaded;
    return loaded;
}

}  // namespace engine::community_models::earshot_vad
