#pragma once

#include "engine/framework/io/json.h"

#include <cstdint>
#include <string>

namespace engine::models::overtone {

// One Overtone checkpoint's architecture: "base" (dual-scale bottleneck,
// gated residual) or "small" (uniform bottleneck), as described by the
// config.json the GGUF embeds or the safetensors release ships beside the
// weights.
struct Config {
    enum class Arch {
        Base,
        Small,
    };
    Arch arch = Arch::Base;

    // base
    int64_t c1 = 64;
    int64_t c2 = 128;
    int64_t dim = 384;
    int64_t depth = 8;
    int64_t num_heads = 6;
    int64_t ffn_dim = 1024;
    int64_t t_emb_dim = 256;
    int64_t in_channels = 4;
    int64_t low_split_256 = 96;
    bool use_gate = true;
    // small
    int64_t base_ch = 48;

    // The spectrum keeps 1024 of the 2048-point FFT's 1025 bins; down1 folds
    // the frequency axis by 4 before the bottleneck splits it.
    static constexpr int64_t kFreqBins = 1024;
    static constexpr int64_t kFoldedBins = kFreqBins / 4;

    int64_t hi_bins() const { return kFoldedBins - low_split_256; }
    int64_t n_low_tok() const { return low_split_256 / 2; }
    int64_t n_hi_tok() const { return hi_bins() / 8; }
    int64_t n_tok() const { return n_low_tok() + n_hi_tok(); }
    int64_t head_dim() const { return dim / num_heads; }
    // Channels entering the Axial DiT bottleneck.
    int64_t bottleneck_channels() const { return dim; }
};

// Parses the release config JSON ("arch": "base" or "small").
Config parse_config(const std::string & text);

}  // namespace engine::models::overtone