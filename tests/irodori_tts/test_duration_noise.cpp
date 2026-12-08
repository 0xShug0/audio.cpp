#include "engine/framework/sampling/torch_random.h"
#include "engine/models/irodori_tts/duration.h"
#include "engine/models/irodori_tts/noise.h"

#include "test_assert.h"

#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

// Expected values come from generate_duration_noise_reference.py.

namespace {

using namespace engine::models::irodori_tts;
using engine::core::BackendType;
using engine::test::require;

constexpr int64_t kSampleRate = 48000;
constexpr int64_t kHopLength = 1920;

struct PredictedCase {
    float frames;
    double scale;
    double min_seconds;
    double max_seconds;
    int64_t latent_steps;
    int64_t target_samples;
};

void check_length(
    const IrodoriGenerationOptions & options,
    float predicted_frames,
    int64_t latent_steps,
    int64_t target_samples,
    const std::string & label) {
    const auto length =
        resolve_irodori_output_length(options, true, predicted_frames, kSampleRate, kHopLength);
    require(
        length.latent_steps == latent_steps && length.target_samples == target_samples,
        label + ": got " + std::to_string(length.latent_steps) + " frames, " +
            std::to_string(length.target_samples) + " samples; expected " + std::to_string(latent_steps) +
            ", " + std::to_string(target_samples));
}

void test_predicted_length() {
    const std::vector<PredictedCase> cases = {
        // Half frames round to even.
        {20.5F, 1.0, 0.5, 30.0, 20, 38400},
        {21.5F, 1.0, 0.5, 30.0, 22, 42240},
        {22.5F, 1.0, 0.5, 30.0, 22, 42240},
        {41.0F, 0.5, 0.5, 30.0, 20, 38400},
        // Clamp to the duration bounds.
        {12.5F, 1.0, 0.5, 30.0, 13, 24960},
        {750.5F, 1.0, 0.5, 30.0, 750, 1440000},
        // The scale and the bounds are applied in double precision.
        {45.0F, 0.7, 0.5, 30.0, 31, 59520},
        {95.0F, 1.3, 0.5, 30.0, 124, 238080},
        {1.0F, 1.0, 0.56, 30.0, 15, 28800},
        {100.0F, 1.0, 0.5, 1.16, 28, 53760},
    };
    for (size_t i = 0; i < cases.size(); ++i) {
        const auto & test = cases[i];
        IrodoriGenerationOptions options;
        options.duration_scale = test.scale;
        options.min_seconds = test.min_seconds;
        options.max_seconds = test.max_seconds;
        check_length(options, test.frames, test.latent_steps, test.target_samples,
                     "predicted case " + std::to_string(i));
    }
}

void test_manual_length() {
    struct Case {
        double seconds;
        int64_t latent_steps;
        int64_t target_samples;
    };
    for (const Case & test : {Case{0.53, 14, 25440}, Case{0.57, 15, 27359}, Case{0.1, 13, 24000},
                              Case{31.0, 750, 1440000}}) {
        IrodoriGenerationOptions options;
        options.duration_seconds = test.seconds;
        options.duration_seconds_specified = true;
        check_length(options, 0.0F, test.latent_steps, test.target_samples,
                     "manual " + std::to_string(test.seconds));
    }
}

uint64_t fnv1a64(const std::vector<float> & values) {
    uint64_t hash = 0xCBF29CE484222325ULL;
    for (const float value : values) {
        uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        for (int shift = 0; shift < 32; shift += 8) {
            hash = (hash ^ ((bits >> shift) & 0xFFU)) * 0x100000001B3ULL;
        }
    }
    return hash;
}

void check_noise(
    uint32_t seed,
    size_t count,
    uint64_t checksum,
    const std::vector<std::pair<size_t, float>> & spots) {
    const auto noise = generate_irodori_initial_noise(count, seed, BackendType::Cpu);
    const std::string label = "noise seed " + std::to_string(seed) + " count " + std::to_string(count);
    require(noise.size() == count, label + ": size");
    for (const auto & [index, expected] : spots) {
        require(noise[index] == expected,
                label + " at " + std::to_string(index) + ": got " + std::to_string(noise[index]) +
                    ", expected " + std::to_string(expected));
    }
    require(fnv1a64(noise) == checksum, label + ": checksum");
}

void test_cpu_initial_noise() {
    // Latent shape [1, 100, 32].
    check_noise(0, 3200, 0x3D62E6E9E22465E2ULL,
                {{0, -0x1.20370ap+0F}, {8, 0x1.4a027p-2F}, {15, -0x1.fa6cf8p-3F},
                 {16, -0x1.5a4784p+0F}, {3184, 0x1.b6e00ep-1F}, {3199, 0x1.3fcd36p-3F}});
    check_noise(1234, 3200, 0x8C906B4952203149ULL,
                {{0, -0x1.c99968p-4F}, {8, -0x1.b8d688p-3F}, {15, -0x1.059874p+0F},
                 {16, 0x1.990096p-1F}, {3184, 0x1.3a7a46p+1F}, {3199, -0x1.7707ecp-6F}});
    check_noise(4294967295U, 3200, 0xDE71428155C2B52BULL,
                {{0, -0x1.5507b4p+1F}, {8, -0x1.c061f4p+0F}, {15, 0x1.209538p-3F},
                 {16, 0x1.cb1c42p+0F}, {3184, 0x1.5cf422p-1F}, {3199, 0x1.071b2p-1F}});
    // A count that is not a multiple of 16 redraws the final block.
    check_noise(1234, 35, 0xB244A4A931E2F65FULL,
                {{0, -0x1.c99968p-4F}, {8, -0x1.b8d688p-3F}, {15, -0x1.059874p+0F},
                 {16, 0x1.990096p-1F}, {19, -0x1.de3498p-1F}, {34, -0x1.3f9dd4p+0F}});
}

// The CUDA backend draws from the framework's torch CUDA generator.
void test_cuda_initial_noise() {
    for (const uint32_t seed : {0U, 1234U, 4294967295U}) {
        const auto noise = generate_irodori_initial_noise(3200, seed, BackendType::Cuda);
        const auto expected = engine::sampling::generate_torch_cuda_randn(
            3200, seed, engine::sampling::TorchRandnPrecision::Float32);
        require(noise == expected, "CUDA noise seed " + std::to_string(seed));
        require(noise != generate_irodori_initial_noise(3200, seed, BackendType::Cpu),
                "CUDA and CPU noise must differ for seed " + std::to_string(seed));
    }
}

}  // namespace

int main() {
    int failures = 0;
    for (const auto test : {&test_predicted_length, &test_manual_length, &test_cpu_initial_noise,
                            &test_cuda_initial_noise}) {
        try {
            test();
        } catch (const std::exception & ex) {
            std::cerr << ex.what() << '\n';
            ++failures;
        }
    }
    if (failures != 0) {
        return 1;
    }
    std::cout << "irodori duration and noise ok\n";
    return 0;
}
