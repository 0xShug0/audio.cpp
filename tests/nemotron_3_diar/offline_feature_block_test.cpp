#include "engine/models/nemotron_3_diar/frontend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace engine::models::nemotron_3_diar;

void require(bool condition, const std::string & message) {
    if (!condition) throw std::runtime_error(message);
}

Assets make_assets() {
    Assets assets;
    const auto & config = assets.feature_config;
    const int64_t bins = config.n_fft / 2 + 1;
    assets.mel_filterbank.resize(static_cast<size_t>(config.num_mel_bins * bins));
    for (int64_t m = 0; m < config.num_mel_bins; ++m) {
        for (int64_t f = 0; f < bins; ++f) {
            const float center = static_cast<float>(m + 1) * static_cast<float>(bins) /
                static_cast<float>(config.num_mel_bins + 1);
            const float weight = 1.0F - std::abs(static_cast<float>(f) - center) / 6.0F;
            assets.mel_filterbank[static_cast<size_t>(m * bins + f)] = std::max(0.0F, weight);
        }
    }
    assets.frontend = std::make_shared<const engine::audio::NemoMelFrontend>(make_frontend(assets));
    return assets;
}

std::vector<float> signal(int64_t samples) {
    std::vector<float> values(static_cast<size_t>(samples));
    uint32_t state = 12345U;
    for (int64_t i = 0; i < samples; ++i) {
        state = state * 1664525U + 1013904223U;
        const float noise = static_cast<float>(state >> 8) / 16777216.0F - 0.5F;
        values[static_cast<size_t>(i)] =
            0.4F * std::sin(0.031F * static_cast<float>(i)) + 0.1F * noise;
    }
    return values;
}

void test_blocks_match_whole_file(const Assets & assets, int64_t samples, int64_t block) {
    const auto mono = signal(samples);
    const auto whole = assets.frontend->extract_audio(
        mono, 16000, 1, {true, engine::audio::ValidFrameRule::FloorHops}, 1);
    const int64_t mel_bins = assets.feature_config.num_mel_bins;
    const int64_t valid = samples / assets.feature_config.hop_length;
    require(whole.valid_frames == valid, "unexpected whole-file frame count");
    for (int64_t first = 0; first < valid; first += block) {
        const int64_t count = std::min(block, valid - first);
        const auto values = compute_feature_block(mono, assets, first, count, 1);
        require(values.size() == static_cast<size_t>(count * mel_bins),
            "block size mismatch at frame " + std::to_string(first));
        for (size_t i = 0; i < values.size(); ++i) {
            require(values[i] == whole.values[static_cast<size_t>(first * mel_bins) + i],
                "block differs from whole-file features: samples=" + std::to_string(samples) +
                " block=" + std::to_string(block) + " frame=" + std::to_string(first));
        }
    }
}

void test_layout(const Assets & assets) {
    const auto short_input = signal(700);
    const auto long_input = signal(48123);
    const auto layout = offline_feature_layout({&short_input, &long_input}, assets);
    require(layout.batch == 2, "layout batch");
    require(layout.valid_feature_frames == std::vector<int64_t>({4, 300}), "layout feature frames");
    require(layout.valid_encoder_frames == std::vector<int64_t>({1, 38}), "layout encoder frames");
    require(layout.encoder_frames == 38 && layout.feature_frames == 304, "layout padded frames");
    require(layout.stacked.empty(), "layout carries no feature values");

    const auto too_short = signal(100);
    bool rejected = false;
    try {
        offline_feature_layout({&too_short}, assets);
    } catch (const std::runtime_error &) {
        rejected = true;
    }
    require(rejected, "input shorter than one feature frame must be rejected");
}

}  // namespace

int main() {
    try {
        const auto assets = make_assets();
        for (const int64_t samples : {700LL, 16000LL, 48123LL, 160000LL}) {
            for (const int64_t block : {1LL, 37LL, 6000LL}) {
                test_blocks_match_whole_file(assets, samples, block);
            }
        }
        test_layout(assets);
    } catch (const std::exception & error) {
        std::cerr << "nemotron_3_diar_offline_feature_block_test failed: " << error.what() << "\n";
        return 1;
    }
    std::cout << "nemotron_3_diar_offline_feature_block_test passed\n";
    return 0;
}
