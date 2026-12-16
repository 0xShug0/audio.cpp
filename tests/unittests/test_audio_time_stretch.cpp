#include "engine/framework/audio/time_stretch.h"

#include "test_assert.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using engine::audio::WsolaTimeStretchOptions;
using engine::audio::time_stretch_wsola_mono;
using engine::test::require;
using engine::test::require_eq;

namespace {

constexpr int kSampleRate = 44100;
constexpr double kPi = 3.14159265358979323846;

std::vector<float> make_sine(double seconds, double frequency_hz = 440.0) {
    const int64_t count = static_cast<int64_t>(std::llround(seconds * kSampleRate));
    std::vector<float> samples(static_cast<size_t>(count));
    for (int64_t i = 0; i < count; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(kSampleRate);
        samples[static_cast<size_t>(i)] =
            static_cast<float>(0.5 * std::sin(2.0 * kPi * frequency_hz * t));
    }
    return samples;
}

double tone_magnitude(const std::vector<float> & samples, size_t begin, size_t end,
                      double frequency_hz) {
    double real = 0.0;
    double imag = 0.0;
    const double angular = 2.0 * kPi * frequency_hz / static_cast<double>(kSampleRate);
    for (size_t i = begin; i < end; ++i) {
        const double phase = angular * static_cast<double>(i);
        const double value = static_cast<double>(samples[i]);
        real += value * std::cos(phase);
        imag -= value * std::sin(phase);
    }
    return std::sqrt(real * real + imag * imag) / static_cast<double>(end - begin);
}

double dominant_frequency(const std::vector<float> & samples) {
    const size_t margin =
        std::min<size_t>(samples.size() / 4, static_cast<size_t>(kSampleRate / 20));
    require(samples.size() > margin * 2 + 1000, "signal is too short for frequency check");
    const size_t begin = margin;
    const size_t end = samples.size() - margin;
    double best_frequency = 0.0;
    double best_magnitude = -1.0;
    for (double frequency = 200.0; frequency <= 900.0; frequency += 2.0) {
        const double magnitude = tone_magnitude(samples, begin, end, frequency);
        if (magnitude > best_magnitude) {
            best_magnitude = magnitude;
            best_frequency = frequency;
        }
    }
    return best_frequency;
}

double middle_rms(const std::vector<float> & samples) {
    const size_t margin =
        std::min<size_t>(samples.size() / 4, static_cast<size_t>(kSampleRate / 20));
    const size_t begin = margin;
    const size_t end = samples.size() - margin;
    double sum = 0.0;
    for (size_t i = begin; i < end; ++i) {
        const double value = static_cast<double>(samples[i]);
        sum += value * value;
    }
    return std::sqrt(sum / static_cast<double>(end - begin));
}

void test_identity_and_padding() {
    const auto input = make_sine(0.25);
    const auto identity = time_stretch_wsola_mono(
        input, kSampleRate, static_cast<int64_t>(input.size()));
    require_eq(identity.size(), input.size(), "identity output size");
    require(identity == input, "identity output must match the input");

    const int64_t target = static_cast<int64_t>(input.size()) + 1234;
    const auto padded = time_stretch_wsola_mono(input, kSampleRate, target);
    require_eq(padded.size(), target, "padded output size");
    require(std::equal(input.begin(), input.end(), padded.begin()),
            "padded output prefix must match the input");
    for (size_t i = input.size(); i < padded.size(); ++i) {
        require_eq(padded[i], 0.0F, "padded tail must be silent");
    }

    require(time_stretch_wsola_mono({}, kSampleRate, 100).empty(),
            "empty input must produce empty output");
    require(time_stretch_wsola_mono(input, kSampleRate, 0).empty(),
            "non-positive target must produce empty output");
}

void test_compression_preserves_pitch_and_length() {
    const auto input = make_sine(1.0, 440.0);
    const int64_t target = static_cast<int64_t>(std::llround(0.65 * kSampleRate));
    const auto output = time_stretch_wsola_mono(input, kSampleRate, target);
    require_eq(output.size(), target, "compressed output size");
    const double frequency = dominant_frequency(output);
    require(std::abs(frequency - 440.0) <= 15.0,
            "WSOLA changed pitch: dominant frequency " +
                std::to_string(frequency) + " Hz");

    const double input_rms = middle_rms(input);
    const double output_rms = middle_rms(output);
    require(std::abs(output_rms - input_rms) <= input_rms * 0.2,
            "WSOLA amplitude drifted: input_rms=" + std::to_string(input_rms) +
                " output_rms=" + std::to_string(output_rms));
}

void test_compression_limit_is_explicit() {
    const auto input = make_sine(1.0, 440.0);
    bool threw = false;
    try {
        (void)time_stretch_wsola_mono(
            input, kSampleRate, static_cast<int64_t>(input.size()) / 5);
    } catch (const std::runtime_error & error) {
        threw = true;
        require(std::string(error.what()).find("compression") != std::string::npos,
                "compression error should describe the rejected ratio");
    }
    require(threw, "compression beyond max_compression_ratio must be rejected");

    const auto compressed = time_stretch_wsola_mono(
        input, kSampleRate, static_cast<int64_t>(input.size()) / 4);
    require_eq(compressed.size(), input.size() / 4, "4x compressed output size");
}

void test_invalid_parameters_are_rejected() {
    const auto input = make_sine(0.1);
    bool threw = false;
    try {
        (void)time_stretch_wsola_mono(input, 0, 2000);
    } catch (const std::runtime_error &) {
        threw = true;
    }
    require(threw, "non-positive sample rate must be rejected");

    WsolaTimeStretchOptions options;
    options.max_compression_ratio = 0.5;
    threw = false;
    try {
        (void)time_stretch_wsola_mono(input, kSampleRate, 2000, options);
    } catch (const std::runtime_error &) {
        threw = true;
    }
    require(threw, "max_compression_ratio below 1 must be rejected");
}

}  // namespace

int main() {
    try {
        test_identity_and_padding();
        test_compression_preserves_pitch_and_length();
        test_compression_limit_is_explicit();
        test_invalid_parameters_are_rejected();
        std::cout << "audio_time_stretch_test passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "audio_time_stretch_test failed: " << error.what() << "\n";
        return 1;
    }
}
