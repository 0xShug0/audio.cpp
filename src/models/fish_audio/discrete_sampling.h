#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <utility>

namespace engine::sampling {

// Portable, zero-allocation MT19937 discrete sampling contract.
//
// std::discrete_distribution and std::uniform_real_distribution do not guarantee
// a portable RNG draw sequence or CDF algorithm across STLs (libc++, libstdc++,
// MSVC) or versions, and std::discrete_distribution heap-allocates per step.
// This matches LLVM/Apple libc++'s 2-draw generate_canonical<double, 53> and
// normalized prefix-CDF upper_bound without allocation, plus a branchless
// LWG-2524 clamp keeping draws in [0.0, 1.0) without extra RNG consumption.
// Shared by CPU paths and any backend sampler using host-precomputed uniforms.

[[nodiscard]] inline double mt19937_canonical_uniform(std::mt19937 & rng) noexcept {
    const uint32_t g0 = static_cast<uint32_t>(rng());
    const uint32_t g1 = static_cast<uint32_t>(rng());
    const double u = (static_cast<double>(g0) + static_cast<double>(g1) * 0x1.0p32) * 0x1.0p-64;
    return (u < 1.0) ? u : 0x1.fffffffffffffp-1;
}

template <typename RandomAccessIt, typename WeightOf>
[[nodiscard]] size_t sample_discrete_with_uniform(
    RandomAccessIt first, RandomAccessIt last, double u, WeightOf && weight_of)
    noexcept(noexcept(static_cast<double>(weight_of(*first)))) {
    const auto diff = last - first;
    if (diff <= 1) { return 0; }
    const size_t count = static_cast<size_t>(diff);
    auto sanitize = [&](const auto & item) -> double {
        const double raw = static_cast<double>(weight_of(item));
        return (raw > 0.0) ? raw : 0.0;
    };
    double total = 0.0;
    for (RandomAccessIt it = first; it != last; ++it) {
        total += sanitize(*it);
    }
    if (!std::isfinite(total) || !(total > 0.0)) { return 0; }
    const double target = (u >= 0.0) ? u : 0.0;
    // Streaming prefix += w_i / total with strict > matches libc++'s partial_sum
    // plus upper_bound bit-for-bit (monotone CDF, identical IEEE-754 fdiv/fadd
    // order, zero FMA contraction risk).
    double prefix = 0.0;
    RandomAccessIt it = first;
    for (size_t i = 0; i + 1 < count; ++i, ++it) {
        prefix += sanitize(*it) / total;
        if (prefix > target) { return i; }
    }
    return count - 1;
}

template <typename RandomAccessIt>
[[nodiscard]] size_t sample_discrete_with_uniform(
    RandomAccessIt first, RandomAccessIt last, double u) noexcept {
    return sample_discrete_with_uniform(first, last, u, [](const auto & w) noexcept { return w; });
}

template <typename Weight>
[[nodiscard]] size_t sample_discrete_with_uniform(
    const Weight * weights, size_t count, double u) noexcept {
    if (weights == nullptr || count <= 1) { return 0; }
    return sample_discrete_with_uniform(weights, weights + count, u);
}

template <typename RandomAccessIt, typename WeightOf>
[[nodiscard]] size_t sample_discrete_mt19937(
    RandomAccessIt first, RandomAccessIt last, std::mt19937 & rng, WeightOf && weight_of)
    noexcept(noexcept(static_cast<double>(weight_of(*first)))) {
    // Always advance rng by exactly 2 draws, even when count <= 1, matching
    // libc++ and host-precomputed GPU streams.
    const double u = mt19937_canonical_uniform(rng);
    return sample_discrete_with_uniform(first, last, u, std::forward<WeightOf>(weight_of));
}

template <typename RandomAccessIt>
[[nodiscard]] size_t sample_discrete_mt19937(
    RandomAccessIt first, RandomAccessIt last, std::mt19937 & rng) noexcept {
    return sample_discrete_mt19937(first, last, rng, [](const auto & w) noexcept { return w; });
}

template <typename Weight>
[[nodiscard]] size_t sample_discrete_mt19937(
    const Weight * weights, size_t count, std::mt19937 & rng) noexcept {
    return sample_discrete_with_uniform(weights, count, mt19937_canonical_uniform(rng));
}

}  // namespace engine::sampling
