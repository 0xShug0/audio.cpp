#pragma once

#include "engine/framework/assets/resource_bundle.h"
#include "engine/framework/assets/tensor_source.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace engine::models::deformer {

// One frequency band of a band-split level: bins before and after the strided convolution.
struct Band {
    int64_t stride = 1, kernel = 1, depth = 0;
    int64_t bins_in = 0, pad_before = 0, pad_after = 0, bins_out = 0;
};

// One encoder level (and its mirrored decoder stage).
struct Level {
    int64_t channels_in = 0, channels_out = 0, freq_in = 0, freq_out = 0;
    std::array<Band, 3> bands;
};

// Architecture of a released two-level stereo DeFormer checkpoint.
struct Config {
    std::string variant;
    std::vector<std::string> sources;
    int sample_rate = 44100;
    int64_t channels = 2;
    int64_t segment_samples = 176400;
    int64_t n_fft = 4096, hop = 1024;
    int64_t stft_pad = 0;      // right padding of each window before the STFT
    int64_t frames = 0;        // STFT frames of a padded window
    int64_t freq_bins = 0;     // n_fft / 2 + 1
    int64_t slot_width = 0, demix_layers = 0;
    int64_t latent_channels = 0;
    std::array<Level, 2> levels;
    int64_t latent_freq() const { return levels[1].freq_out; }
    int64_t slots() const { return static_cast<int64_t>(sources.size()); }
};

struct Assets {
    assets::ResourceBundle resources;
    std::shared_ptr<const assets::TensorSource> tensors;
    Config config;
};

// Head count of the upstream JointAttention: head dim divisible by 4 and closest to 64.
int64_t pick_num_heads(int64_t dim);

std::shared_ptr<const Assets> load_assets(const std::filesystem::path & path);

}  // namespace engine::models::deformer
