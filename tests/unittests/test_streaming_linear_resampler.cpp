#include "engine/framework/audio/resampling.h"
#include "engine/framework/audio/streaming_resampler.h"
#include "test_assert.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

using engine::test::require;
using engine::test::require_eq;

namespace {

// Any split of the input must give exactly the samples of the one-shot resampler.
void check(int source, int target, size_t length, const std::vector<size_t> & pieces) {
    std::vector<float> input(length);
    for (size_t i = 0; i < length; ++i) {
        input[i] = static_cast<float>(std::sin(0.013 * static_cast<double>(i)) + 0.1 * std::cos(0.7 * static_cast<double>(i)));
    }
    const auto expected = engine::audio::resample_mono_linear(input, source, target);
    engine::audio::StreamingLinearResampler resampler(source, target);
    std::vector<float> streamed;
    size_t offset = 0, piece = 0;
    while (offset < length) {
        const size_t count = std::min(pieces[piece++ % pieces.size()], length - offset);
        const auto out = resampler.process({input.begin() + static_cast<std::ptrdiff_t>(offset),
                                            input.begin() + static_cast<std::ptrdiff_t>(offset + count)});
        streamed.insert(streamed.end(), out.begin(), out.end());
        offset += count;
    }
    const auto tail = resampler.process({}, true);
    streamed.insert(streamed.end(), tail.begin(), tail.end());
    const std::string what = std::to_string(source) + "->" + std::to_string(target) + " n=" + std::to_string(length);
    require_eq(streamed.size(), expected.size(), what + " sample count");
    for (size_t i = 0; i < expected.size(); ++i) {
        require(streamed[i] == expected[i], what + " sample " + std::to_string(i));
    }
}

}  // namespace

int main() {
    try {
        // A 44.1 kHz input of 44104 samples makes 16001 samples at 16 kHz offline (16001.45 rounded); the stream once
        // made 16002 by emitting a sample past the final count before the end.
        check(44100, 16000, 44104, {44104});
        check(44100, 16000, 44104, {441});
        std::vector<size_t> lengths;
        for (size_t n = 1; n <= 300; ++n) lengths.push_back(n);
        for (const size_t n : {479u, 1000u, 4410u, 44099u, 44100u, 44101u, 44104u, 48001u, 96007u}) lengths.push_back(n);
        for (const int source : {8000, 11025, 16000, 22050, 32000, 44100, 48000, 96000}) {
            for (const int target : {16000, 24000}) {
                for (const size_t length : lengths) {
                    check(source, target, length, {length});
                    check(source, target, length, {1});
                    check(source, target, length, {7, 160, 1, 333});
                    check(source, target, length, {320, 441});
                }
            }
        }
        std::cout << "streaming_linear_resampler_test passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "streaming_linear_resampler_test failed: " << error.what() << "\n";
        return 1;
    }
}
