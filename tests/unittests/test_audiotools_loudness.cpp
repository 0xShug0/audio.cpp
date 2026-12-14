#include "engine/framework/audio/loudness.h"

#include "test_assert.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

// Reference values: tests/unittests/audiotools_loudness_reference.py.

namespace {

using engine::test::require;

struct Reference {
    const char * name;
    int rate;
    double lufs;
    double scale;
    double peak;
};

const Reference kReferences[] = {
    {"gated", 48000, -18.2019539, 1.28853938, 0.482002914},
    {"short", 48000, -21.6467857, 1.91575206, 0.357690752},
    {"partial", 48000, -7.15575123, 0.361233119, 0.360114187},
    {"peak", 48000, -43.1918755, 2, 1},
    {"gated", 44100, -18.107069, 1.27453993, 0.477271795},
    {"partial", 16000, -10.0449781, 0.503789237, 0.374413431},
};

std::vector<float> lcg_noise(int64_t count, uint64_t seed) {
    std::vector<float> values(static_cast<size_t>(count));
    uint64_t state = seed;
    for (auto & value : values) {
        state = (state * 1103515245ULL + 12345ULL) % (1ULL << 31);
        value = static_cast<float>(static_cast<int64_t>((state >> 8) % 65536) - 32768) / 32768.0F;
    }
    return values;
}

// Segments of 0.5 s; exponent e scales a part by 2^-e, no value silences it.
std::vector<float> signal(int rate, int64_t count, uint64_t seed, const std::vector<std::optional<int>> & noise_exp,
                          const std::vector<std::optional<int>> & tri_exp, int64_t impulse_at = -1,
                          float impulse = 0.0F) {
    const auto noise = lcg_noise(count, seed);
    const int64_t segment = rate / 2;
    std::vector<float> out(static_cast<size_t>(count), 0.0F);
    for (int64_t i = 0; i < count; ++i) {
        const size_t k = static_cast<size_t>(i / segment) % noise_exp.size();
        const auto n = static_cast<size_t>(i);
        if (noise_exp[k]) {
            out[n] += noise[n] * std::ldexp(1.0F, -*noise_exp[k]);
        }
        if (tri_exp[k]) {
            const float tri = static_cast<float>(std::abs(i % 1024 - 512) - 256) / 256.0F;
            out[n] += tri * std::ldexp(1.0F, -*tri_exp[k]);
        }
    }
    if (impulse_at >= 0) {
        out[static_cast<size_t>(impulse_at)] = impulse;
    }
    return out;
}

std::vector<float> make_case(const std::string & name, int rate) {
    if (name == "gated" && rate == 48000) {
        return signal(rate, 192000, 1, {2, 5, std::nullopt, 3, 8, 2, 4, 6}, {3, 3, std::nullopt, 3, 3, 4, 3, 5});
    }
    if (name == "short") {
        return signal(rate, 14400, 2, {3}, {4});
    }
    if (name == "partial" && rate == 48000) {
        return signal(rate, 59040, 3, {1}, {1});
    }
    if (name == "peak") {
        return signal(rate, 96000, 4, {7}, {std::nullopt}, 50000, 0.5F);
    }
    if (name == "gated") {
        return signal(rate, 176400, 5, {2, 5, std::nullopt, 3, 8, 2, 4, 6}, {3, 3, std::nullopt, 3, 3, 4, 3, 5});
    }
    return signal(rate, 21000, 6, {1, 4}, {2, std::nullopt});
}

void run() {
    for (const auto & reference : kReferences) {
        const std::string name = std::string(reference.name) + " at " + std::to_string(reference.rate) + " Hz";
        const auto input = make_case(reference.name, reference.rate);
        const double lufs = engine::audio::audiotools_loudness(input, reference.rate);
        require(std::abs(lufs - reference.lufs) <= 1e-4,
                name + ": loudness " + std::to_string(lufs) + " LUFS, audiotools " + std::to_string(reference.lufs));

        auto output = input;
        engine::audio::audiotools_normalize_loudness(output, reference.rate, -16.0F);
        size_t loudest = 0;
        float peak = 0.0F;
        for (size_t i = 0; i < input.size(); ++i) {
            if (std::abs(input[i]) > std::abs(input[loudest])) {
                loudest = i;
            }
            peak = std::max(peak, std::abs(output[i]));
        }
        const double scale = static_cast<double>(output[loudest]) / static_cast<double>(input[loudest]);
        require(std::abs(scale / reference.scale - 1.0) <= 2e-5,
                name + ": gain " + std::to_string(scale) + ", audiotools " + std::to_string(reference.scale));
        require(std::abs(peak / reference.peak - 1.0) <= 2e-5,
                name + ": peak " + std::to_string(peak) + ", audiotools " + std::to_string(reference.peak));
    }
    const std::vector<float> silence(48000, 0.0F);
    require(engine::audio::audiotools_loudness(silence, 48000) == -70.0F, "silence measures the -70 LUFS floor");
}

}  // namespace

int main() {
    try {
        run();
        std::cout << "audiotools_loudness_test passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "audiotools_loudness_test failed: " << error.what() << '\n';
        return 1;
    }
}
