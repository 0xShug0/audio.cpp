#include "../../src/models/fish_audio/discrete_sampling.h"

#include "test_assert.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

using engine::sampling::mt19937_canonical_uniform;
using engine::sampling::sample_discrete_mt19937;
using engine::sampling::sample_discrete_with_uniform;
using engine::test::require;
using engine::test::require_eq;

struct WeightedItem {
    int32_t token = 0;
    float probability = 0.0F;
};

uint64_t double_bits(double value) {
    uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

void hash_u64(uint64_t & hash, uint64_t value) {
    for (int shift = 0; shift < 64; shift += 8) {
        hash = (hash ^ ((value >> shift) & 0xFFULL)) * 0x100000001B3ULL;
    }
}

std::string hex_u64(uint64_t value) {
    std::ostringstream oss;
    oss << "0x" << std::uppercase << std::hex << std::setfill('0') << std::setw(16) << value << "ULL";
    return oss.str();
}

double canonical_from_pair(uint32_t g0, uint32_t g1) {
    const double u = (static_cast<double>(g0) + static_cast<double>(g1) * 0x1.0p32) * 0x1.0p-64;
    return (u < 1.0) ? u : 0x1.fffffffffffffp-1;
}

std::vector<double> make_skewed(size_t count, double scale) {
    std::vector<double> weights(count);
    for (size_t i = 0; i < count; ++i) {
        weights[i] = std::exp(-0.35 * static_cast<double>(i % 64)) * scale;
    }
    return weights;
}

std::vector<double> make_near_uniform(size_t count, double scale) {
    std::vector<double> weights(count);
    for (size_t i = 0; i < count; ++i) {
        weights[i] = (1.0 + 1.0e-6 * static_cast<double>((i * 37U) % 13U)) * scale;
    }
    return weights;
}

std::vector<double> make_sparse(size_t count, double scale) {
    std::vector<double> weights(count, 0.0);
    if (count == 1) {
        weights[0] = scale;
        return weights;
    }
    if (count == 2) {
        weights[0] = 0.0;
        weights[1] = scale;
        return weights;
    }
    // Leading zeros, interior nonzero clusters, and trailing zero.
    for (size_t i = 1; i + 1 < count; ++i) {
        if (i == 1 || i == count / 2 || i == count - 2 || (i % 7U == 0U)) {
            weights[i] = static_cast<double>((i % 5U) + 1U) * scale;
        }
    }
    return weights;
}

std::vector<float> to_float_vec(const std::vector<double> & src) {
    std::vector<float> dst;
    dst.reserve(src.size());
    for (const double w : src) {
        dst.push_back(static_cast<float>(w));
    }
    return dst;
}

std::vector<WeightedItem> to_items(const std::vector<double> & src) {
    std::vector<WeightedItem> dst;
    dst.reserve(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        dst.push_back({static_cast<int32_t>(i), static_cast<float>(src[i])});
    }
    return dst;
}

void test_canonical_uniform_contract() {
    constexpr std::array<uint32_t, 5> kSeeds = {0U, 7U, 42U, 1234U, 0xFFFFFFFFU};
    constexpr size_t kDrawsPerSeed = 20000;
    for (const uint32_t seed : kSeeds) {
        std::mt19937 rng_a(seed);
        std::mt19937 rng_b(seed);
        for (size_t i = 0; i < kDrawsPerSeed; ++i) {
            const double u = mt19937_canonical_uniform(rng_a);
            rng_b.discard(2);
            require(std::isfinite(u) && u >= 0.0 && u < 1.0, "canonical uniform out of [0, 1)");
            require(rng_a == rng_b, "canonical uniform did not advance mt19937 by exactly 2 draws");
        }
    }

    // 1024 / 2^64 (2^-54): g1 == 0xFFFFFFFFU and g0 >= 0xFFFFFC00U.
    require_eq(double_bits(canonical_from_pair(0xFFFFFFFFU, 0xFFFFFFFFU)),
               double_bits(0x1.fffffffffffffp-1),
               "clamp max pair");
    require_eq(double_bits(canonical_from_pair(0xFFFFFC00U, 0xFFFFFFFFU)),
               double_bits(0x1.fffffffffffffp-1),
               "clamp threshold pair");
    require_eq(double_bits(canonical_from_pair(0xFFFFFBFFU, 0xFFFFFFFFU)),
               double_bits(0x1.fffffffffffffp-1),
               "largest unclamped pair");
    require_eq(double_bits(canonical_from_pair(0U, 0U)), double_bits(0.0), "zero pair");
}

#if defined(_LIBCPP_VERSION)
void test_libcpp_differential(size_t & uniform_checks, size_t & discrete_checks) {
    constexpr std::array<uint32_t, 5> kSeeds = {0U, 7U, 42U, 1234U, 0xFFFFFFFFU};
    constexpr size_t kUniformDrawsPerSeed = 20000;
    for (const uint32_t seed : kSeeds) {
        std::mt19937 rng_a(seed);
        std::mt19937 rng_b(seed);
        std::uniform_real_distribution<double> dist(0.0, 1.0);
        for (size_t i = 0; i < kUniformDrawsPerSeed; ++i) {
            const double actual = mt19937_canonical_uniform(rng_a);
            const double expected = dist(rng_b);
            require_eq(double_bits(actual), double_bits(expected), "libc++ uniform bit parity");
            require(rng_a == rng_b, "libc++ uniform rng state parity");
            ++uniform_checks;
        }
    }

    constexpr std::array<size_t, 7> kSizes = {1, 2, 3, 7, 32, 256, 4096};
    constexpr std::array<double, 3> kScales = {1.0, 1.0e-30, 1.0e30};
    auto check_case = [&](const std::string & label,
                          const std::vector<double> & weights_d,
                          size_t draws,
                          uint32_t seed) {
        const std::vector<float> weights_f = to_float_vec(weights_d);
        const std::vector<WeightedItem> items = to_items(weights_d);
        // Check double, float, and projected-struct inputs against libc++.
        {
            std::mt19937 rng_a(seed);
            std::mt19937 rng_b(seed);
            std::discrete_distribution<size_t> dist(weights_d.begin(), weights_d.end());
            for (size_t i = 0; i < draws; ++i) {
                const size_t actual = sample_discrete_mt19937(weights_d.begin(), weights_d.end(), rng_a);
                const size_t expected = dist(rng_b);
                require_eq(actual, expected, label + " double idx");
                require(rng_a == rng_b, label + " double rng");
                ++discrete_checks;
            }
        }
        {
            std::mt19937 rng_a(seed + 11U);
            std::mt19937 rng_b(seed + 11U);
            std::discrete_distribution<size_t> dist(weights_f.begin(), weights_f.end());
            for (size_t i = 0; i < draws; ++i) {
                const size_t actual = sample_discrete_mt19937(weights_f.begin(), weights_f.end(), rng_a);
                const size_t expected = dist(rng_b);
                require_eq(actual, expected, label + " float idx");
                require(rng_a == rng_b, label + " float rng");
                ++discrete_checks;
            }
        }
        {
            std::mt19937 rng_a(seed + 23U);
            std::mt19937 rng_b(seed + 23U);
            std::vector<double> proj_weights;
            proj_weights.reserve(items.size());
            for (const auto & item : items) {
                proj_weights.push_back(static_cast<double>(item.probability));
            }
            std::discrete_distribution<size_t> dist(proj_weights.begin(), proj_weights.end());
            for (size_t i = 0; i < draws; ++i) {
                const size_t actual = sample_discrete_mt19937(
                    items.begin(), items.end(), rng_a,
                    [](const WeightedItem & item) noexcept { return item.probability; });
                const size_t expected = dist(rng_b);
                require_eq(actual, expected, label + " struct idx");
                require(rng_a == rng_b, label + " struct rng");
                ++discrete_checks;
            }
        }
    };

    uint32_t seed = 100U;
    for (const size_t size : kSizes) {
        const size_t draws = (size <= 2) ? 64U : (size == 4096 ? 8U : 16U);
        for (const double scale : kScales) {
            const std::string tag = "n=" + std::to_string(size) + " s=" + std::to_string(scale);
            check_case("skewed " + tag, make_skewed(size, scale), draws, seed++);
            check_case("near_uniform " + tag, make_near_uniform(size, scale), draws, seed++);
            check_case("sparse " + tag, make_sparse(size, scale), draws, seed++);
        }
    }
}
#endif

void test_golden_checksums() {
    uint64_t uniform_hash = 0xCBF29CE484222325ULL;
    constexpr std::array<uint32_t, 3> kSeeds = {0U, 42U, 1234U};
    for (const uint32_t seed : kSeeds) {
        std::mt19937 rng(seed);
        for (size_t i = 0; i < 1024; ++i) {
            hash_u64(uniform_hash, double_bits(mt19937_canonical_uniform(rng)));
        }
    }

    uint64_t discrete_hash = 0xCBF29CE484222325ULL;
    std::mt19937 rng(1234U);
    constexpr std::array<size_t, 5> kSizes = {1, 2, 7, 32, 256};
    for (const size_t size : kSizes) {
        // Pure IEEE-754 arithmetic weights avoid cross-platform libm exp() rounding drift.
        std::vector<double> skewed(size);
        double w = 1.0;
        for (size_t i = 0; i < size; ++i) {
            skewed[i] = w;
            w = ((i + 1) % 64 == 0) ? 1.0 : (w * 0.7);
        }
        const auto near_u = make_near_uniform(size, 1.0e-30);
        const auto sparse = make_sparse(size, 1.0e30);
        for (size_t i = 0; i < 32; ++i) {
            hash_u64(discrete_hash, static_cast<uint64_t>(sample_discrete_mt19937(skewed.data(), skewed.size(), rng)));
            hash_u64(discrete_hash, static_cast<uint64_t>(sample_discrete_mt19937(near_u.data(), near_u.size(), rng)));
            hash_u64(discrete_hash, static_cast<uint64_t>(sample_discrete_mt19937(sparse.data(), sparse.size(), rng)));
        }
    }

    constexpr uint64_t kExpectedUniformHash = 0x5359C7A77AFA370BULL;
    constexpr uint64_t kExpectedDiscreteHash = 0xD109601BC7BF5CC0ULL;
    require(uniform_hash == kExpectedUniformHash, "uniform golden hash mismatch: got " + hex_u64(uniform_hash));
    require(discrete_hash == kExpectedDiscreteHash, "discrete golden hash mismatch: got " + hex_u64(discrete_hash));
}

void test_edge_and_adversarial_cases() {
    // Empty and singleton ranges return 0 and still advance rng by 2 draws.
    {
        const double * null_weights = nullptr;
        std::mt19937 rng_a(77U);
        std::mt19937 rng_b(77U);
        require_eq(sample_discrete_with_uniform(null_weights, 0, 0.25), size_t{0}, "empty with_uniform");
        require_eq(sample_discrete_with_uniform(null_weights, 5, 0.25), size_t{0}, "nullptr nonzero count");
        require_eq(sample_discrete_mt19937(null_weights, 0, rng_a), size_t{0}, "empty mt19937");
        rng_b.discard(2);
        require(rng_a == rng_b, "empty mt19937 advances by 2");
        require_eq(sample_discrete_mt19937(null_weights, 5, rng_a), size_t{0}, "nullptr nonzero mt19937");
        rng_b.discard(2);
        require(rng_a == rng_b, "nullptr nonzero mt19937 advances by 2");

        const std::array<double, 1> single_zero = {0.0};
        const std::array<double, 1> single_pos = {5.0};
        require_eq(sample_discrete_mt19937(single_zero.begin(), single_zero.end(), rng_a), size_t{0}, "single zero");
        rng_b.discard(2);
        require(rng_a == rng_b, "single zero advances by 2");
        require_eq(sample_discrete_mt19937(single_pos.begin(), single_pos.end(), rng_a), size_t{0}, "single pos");
        rng_b.discard(2);
        require(rng_a == rng_b, "single pos advances by 2");
    }

    // u == 0.0 skips leading zeros and picks the first positive weight.
    {
        const std::array<double, 4> w = {0.0, 0.0, 0.25, 0.75};
        require_eq(sample_discrete_with_uniform(w.data(), w.size(), 0.0), size_t{2}, "u=0 skips leading zeros");
    }

    // Exact CDF boundary follows strict > (upper_bound) semantics.
    {
        const std::array<double, 3> w = {0.25, 0.25, 0.5};
        require_eq(sample_discrete_with_uniform(w.data(), w.size(), 0.0), size_t{0}, "boundary 0.0");
        require_eq(sample_discrete_with_uniform(w.data(), w.size(), 0.25), size_t{1}, "boundary 0.25");
        require_eq(sample_discrete_with_uniform(w.data(), w.size(), 0.5), size_t{2}, "boundary 0.5");
    }

    // Max canonical uniform skips trailing zero; out-of-range/NaN u handled safely.
    {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const double inf = std::numeric_limits<double>::infinity();
        const std::array<double, 4> w = {0.0, 0.5, 0.5, 0.0};
        require_eq(sample_discrete_with_uniform(w.data(), w.size(), 0x1.fffffffffffffp-1), size_t{2}, "max uniform skips trailing zero");
        require_eq(sample_discrete_with_uniform(w.data(), w.size(), 1.0), size_t{3}, "u=1.0 returns last index");
        require_eq(sample_discrete_with_uniform(w.data(), w.size(), -0.5), size_t{1}, "negative u clamps to 0");
        require_eq(sample_discrete_with_uniform(w.data(), w.size(), nan), size_t{1}, "NaN u clamps to 0");
        require(sample_discrete_with_uniform(w.data(), w.size(), inf) < w.size(), "+inf u in range");
        require_eq(sample_discrete_with_uniform(w.data(), w.size(), -inf), size_t{1}, "-inf u clamps to 0");
    }

    // Negative and NaN weights are sanitized to 0 when positive mass exists.
    {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const std::array<double, 6> w = {-1.0, nan, 0.0, 2.0, -5.0, 2.0};
        require_eq(sample_discrete_with_uniform(w.data(), w.size(), 0.0), size_t{3}, "sanitized u=0");
        require_eq(sample_discrete_with_uniform(w.data(), w.size(), 0.5), size_t{5}, "sanitized u=0.5");
        require_eq(sample_discrete_with_uniform(w.data(), w.size(), 0.99), size_t{5}, "sanitized u=0.99");
    }

    // Invalid totals return 0 safely.
    {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const double inf = std::numeric_limits<double>::infinity();
        const std::array<double, 3> all_zero = {0.0, 0.0, 0.0};
        const std::array<double, 3> all_neg = {-1.0, -2.0, -0.5};
        const std::array<double, 3> all_nan = {nan, nan, nan};
        const std::array<double, 3> has_inf = {1.0, inf, 1.0};
        const std::array<double, 2> overflow = {1.0e308, 1.0e308};
        require_eq(sample_discrete_with_uniform(all_zero.data(), all_zero.size(), 0.3), size_t{0}, "all zero");
        require_eq(sample_discrete_with_uniform(all_neg.data(), all_neg.size(), 0.3), size_t{0}, "all neg");
        require_eq(sample_discrete_with_uniform(all_nan.data(), all_nan.size(), 0.3), size_t{0}, "all nan");
        require_eq(sample_discrete_with_uniform(has_inf.data(), has_inf.size(), 0.3), size_t{0}, "has +inf");
        require_eq(sample_discrete_with_uniform(overflow.data(), overflow.size(), 0.3), size_t{0}, "overflow +inf");
    }

    // Pointer+count overload matches iterator overload identically.
    {
        const std::vector<double> w = make_sparse(32, 1.0);
        std::mt19937 rng_it(999U);
        std::mt19937 rng_ptr(999U);
        for (size_t i = 0; i < 64; ++i) {
            const double u = static_cast<double>(i) / 64.0;
            require_eq(
                sample_discrete_with_uniform(w.data(), w.size(), u),
                sample_discrete_with_uniform(w.begin(), w.end(), u),
                "ptr vs it with_uniform");
            require_eq(
                sample_discrete_mt19937(w.data(), w.size(), rng_ptr),
                sample_discrete_mt19937(w.begin(), w.end(), rng_it),
                "ptr vs it mt19937");
            require(rng_ptr == rng_it, "ptr vs it rng state");
        }
    }
}

}  // namespace

int main() {
    try {
        test_canonical_uniform_contract();
        size_t uniform_checks = 0;
        size_t discrete_checks = 0;
#if defined(_LIBCPP_VERSION)
        test_libcpp_differential(uniform_checks, discrete_checks);
#endif
        test_edge_and_adversarial_cases();
        test_golden_checksums();
        std::cout << "discrete_sampling_test passed"
                  << " (libcpp_uniform=" << uniform_checks
                  << ", libcpp_discrete=" << discrete_checks << ")\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "discrete_sampling_test failed: " << ex.what() << "\n";
        return 1;
    }
}
