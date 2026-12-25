#include "engine/community_models/musicgen/pattern.h"
#include "../unittests/test_assert.h"

#include <cmath>
#include <iostream>

namespace {
using namespace engine::community_models::musicgen;
using engine::test::require;
using engine::test::require_close;
using engine::test::require_eq;

// The worked example from AudioCraft's DelayedPatternProvider documentation:
// codes [[1,2,3,4],[1,2,3,4],[1,2,3,4],[1,2,3,4]] over 4 timesteps.
void test_delay_pattern_example() {
    const DelayPattern pattern({0, 1, 2, 3}, 4);
    require_eq(pattern.steps(), 8, "steps");
    require_eq(pattern.first_step_with_timestep(0), 1, "first step of timestep 0");
    const std::vector<int32_t> codes = {1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4};
    const auto sequence = build_pattern_sequence(pattern, codes, 2048);
    const std::vector<int32_t> expected = {
        2048, 1, 2, 3, 4, 2048, 2048, 2048,
        2048, 2048, 1, 2, 3, 4, 2048, 2048,
        2048, 2048, 2048, 1, 2, 3, 4, 2048,
        2048, 2048, 2048, 2048, 1, 2, 3, 4};
    require(sequence == expected, "delay pattern sequence layout");
    require(revert_pattern_sequence(pattern, sequence, 2048) == codes, "delay pattern revert");
    const auto mask = pattern_mask(pattern);
    require_eq(static_cast<int32_t>(mask[0 * 8 + 0]), 0, "step 0 is special");
    require_eq(static_cast<int32_t>(mask[0 * 8 + 1]), 1, "q0 step 1 carries t0");
    require_eq(static_cast<int32_t>(mask[3 * 8 + 1]), 0, "q3 step 1 is special");
    require_eq(static_cast<int32_t>(mask[3 * 8 + 4]), 1, "q3 step 4 carries t0");
    require_eq(static_cast<int32_t>(mask[0 * 8 + 5]), 0, "q0 tail step is special");
}

void test_sinusoidal_position() {
    const auto row0 = sinusoidal_position(0, 1024);
    require_eq(static_cast<int32_t>(row0.size()), 1024, "position width");
    // cos(0) = 1 on the first half, sin(0) = 0 on the second half.
    require_close(row0[0], 1.0f, 1e-6f, "cos(0)");
    require_close(row0[512], 0.0f, 1e-6f, "sin(0)");
    // The exponent denominator is half_dim - 1: the last phase at position 1 is
    // 10000^-1 exactly, not 10000^(-510/512).
    const auto row1 = sinusoidal_position(1, 1024);
    require_close(row1[511], static_cast<float>(std::cos(1.0 / 10000.0)), 1e-6f, "last cos phase");
    require_close(row1[1023], static_cast<float>(std::sin(1.0 / 10000.0)), 1e-6f, "last sin phase");
    const double expected_first = std::cos(1.0 / std::pow(10000.0, 1.0 / 511.0));
    require_close(row1[1], static_cast<float>(expected_first), 1e-6f, "first cos phase");
}

void test_sampling() {
    const float logits[] = {0.0f, 2.0f, 2.0f, -1.0f};
    require_eq(argmax_token(logits, 4), 1, "argmax ties go to the lowest index");
    SamplingRng rng(1234);
    std::vector<float> scratch;
    // Temperature 0 is greedy regardless of the RNG state.
    require_eq(sample_top_k(logits, 4, 250, 0.0f, rng, scratch), 1, "temperature 0 is greedy");
    // Top-k keeps ties at the cutoff: with k=1 the two tied maxima both survive.
    std::vector<float> probs = {0.1f, 0.4f, 0.4f, 0.1f};
    top_k_filter(probs, 1);
    require_close(probs[0], 0.0f, 1e-6f, "top-k drops below cutoff");
    require_close(probs[1], 0.5f, 1e-6f, "top-k renormalizes ties");
    require_close(probs[2], 0.5f, 1e-6f, "top-k keeps tied cutoff");
    // Seeded sampling is reproducible.
    SamplingRng first(42), second(42);
    const int32_t a = sample_top_k(logits, 4, 3, 1.0f, first, scratch);
    const int32_t b = sample_top_k(logits, 4, 3, 1.0f, second, scratch);
    require_eq(a, b, "seeded sampling reproducibility");
    // The draw itself is platform-dependent (uniform_real_distribution mapping is
    // implementation-defined); only its support is contractual: top-3 keeps tokens
    // {0,1,2} here and must never return the filtered-out token 3.
    require(a >= 0 && a <= 2, "top-3 sample stays within the filtered support");
}

void test_guidance_rules() {
    require(use_guidance(3.0f, false), "cfg 3 with a prompt guides");
    require(!use_guidance(3.0f, true), "empty prompt is unguided");
    require(!use_guidance(0.0f, false), "cfg 0 disables guidance");
    require(!use_guidance(1.0f, false), "cfg 1 is the conditional branch only");
}
} // namespace

int main() {
    try {
        test_delay_pattern_example();
        test_sinusoidal_position();
        test_sampling();
        test_guidance_rules();
        std::cout << "MusicGen pattern/sampling: passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
