// Overtone domain checks without a checkpoint: config parsing, the spectral
// transform's round trips and the prior envelope.
#include "engine/community_models/overtone/config.h"
#include "engine/community_models/overtone/spectral.h"

#include "test_assert.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

using engine::test::require;
using engine::test::require_eq;
using engine::test::require_close;
namespace overtone = engine::models::overtone;

// Deterministic stereo test signal.
std::vector<float> test_signal(int64_t samples) {
    std::vector<float> out(static_cast<size_t>(2 * samples));
    const double pi = 3.14159265358979323846;
    uint32_t state = 12345U;
    for (int64_t i = 0; i < samples; ++i) {
        const double t = static_cast<double>(i) / 48000.0;
        const double envelope = 0.6 + 0.4 * std::sin(2.0 * pi * 3.0 * t);
        state = state * 1664525U + 1013904223U;
        const double noise = static_cast<double>(state) / 4294967296.0 * 2.0 - 1.0;
        const float left = static_cast<float>(0.3 * std::sin(2.0 * pi * 150.0 * t) * envelope +
            0.15 * std::sin(2.0 * pi * 450.0 * t + 0.5) * envelope + 0.05 * std::sin(2.0 * pi * 3100.0 * t) +
            0.08 * noise);
        state = state * 1664525U + 1013904223U;
        const double noise_r = static_cast<double>(state) / 4294967296.0 * 2.0 - 1.0;
        const float right = static_cast<float>(0.3 * std::sin(2.0 * pi * 151.3 * t) * envelope +
            0.15 * std::sin(2.0 * pi * 448.7 * t + 0.5) * envelope + 0.05 * std::sin(2.0 * pi * 3050.0 * t) +
            0.08 * noise_r);
        out[static_cast<size_t>(2 * i)] = left;
        out[static_cast<size_t>(2 * i + 1)] = right;
    }
    return out;
}

void config_cases() {
    const auto base = overtone::parse_config(R"({"arch": "base"})");
    require(base.arch == overtone::Config::Arch::Base, "base arch");
    require_eq(base.n_low_tok(), 48, "base low tokens");
    require_eq(base.n_hi_tok(), 20, "base high tokens");
    require_eq(base.n_tok(), 68, "base tokens");
    require_eq(base.head_dim(), 64, "base head dim");
    const auto small = overtone::parse_config(R"({"arch": "small"})");
    require(small.arch == overtone::Config::Arch::Small, "small arch");
    require_eq(small.head_dim(), 64, "small head dim");
    require(!small.use_gate, "small has no gate");
    bool refused = false;
    try {
        overtone::parse_config(R"({"arch": "medium"})");
    } catch (const std::exception &) {
        refused = true;
    }
    require(refused, "unknown arch is refused");
}

void spectral_cases() {
    auto wav = test_signal(48000);
    const auto gain = overtone::spectral::rms_normalize(wav);
    require(gain > 0.0F, "positive gain");
    int64_t frames = 0;
    const auto spec = overtone::spectral::encode(wav, frames);
    require_eq(frames, 1 + 48000 / 512, "encode frames");
    require_eq(spec.size(), static_cast<size_t>(4 * 1024 * frames), "encode size");
    const auto back = overtone::spectral::decode(spec, frames, 48000);
    require_eq(back.size(), wav.size(), "decode size");
    float max_diff = 0.0F;
    for (size_t i = 1024; i < back.size(); ++i) {  // skip the padded first window
        max_diff = std::max(max_diff, std::fabs(back[i] - wav[i]));
    }
    std::cout << "spectral round trip max_diff=" << max_diff << "\n";
    // The Nyquist bin is dropped by design (the model discards it too), so the
    // round trip keeps the broadband noise's share of that one bin out of the
    // reconstruction; the residual stays around that scale.
    require(max_diff < 5.0e-3F, "spectral round trip is close");

    const auto envelope = overtone::spectral::sigma_envelope();
    require_eq(envelope.size(), static_cast<size_t>(1024), "envelope size");
    require_close(envelope.front(), 0.28F, 1.0e-6F, "envelope low end");
    require_close(envelope.back(), 0.08F, 1.0e-6F, "envelope high end");
}

}  // namespace

int main() {
    try {
        config_cases();
        spectral_cases();
        std::cout << "overtone domain test passed\n";
    } catch (const std::exception & ex) {
        std::cerr << "overtone domain test failed: " << ex.what() << "\n";
        return 1;
    }
    return 0;
}