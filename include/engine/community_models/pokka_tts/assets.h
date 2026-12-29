#pragma once

#include "engine/framework/assets/resource_bundle.h"
#include "engine/framework/assets/tensor_source.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace engine::io::json {
class Value;
}

namespace engine::community_models::pokka_tts {

// Flow LM shape, written by tools/gguf/pokka_tts_convert.py from the checkpoint.
struct ArchConfig {
    int64_t d_model = 640;
    int64_t layers = 12;
    int64_t heads = 10;
    int64_t kv_heads = 2;
    int64_t head_dim = 64;
    int64_t ff_dim = 1920;
    int64_t vocab_rows = 12161;
    int64_t latent_dim = 32;
    int64_t flow_dim = 768;
    int64_t flow_depth = 6;
    float rope_theta = 10000.0F;
    float norm_eps = 1e-6F;
    float flow_eps = 1e-6F;
};

// Causal Vocos: pre-conv, 8x latent upsampling, ConvNeXt blocks, log-magnitude/phase iSTFT head.
struct VocosConfig {
    int64_t in_dim = 32;
    int64_t dim = 640;
    int64_t layers = 10;
    int64_t mult = 3;
    int64_t pre_kernel = 3;
    int64_t kernel = 7;
    int64_t upsample = 8;
    int64_t hop = 240;
    int64_t n_fft = 960;
    int64_t sample_rate = 24000;
    float log_mag_min = -12.0F;
    float log_mag_max = 6.0F;
    int64_t pre_right_pad = 1;
    std::vector<int64_t> block_right_pads;
    int64_t istft_lookahead_hops = 2;
};

struct GenerationDefaults {
    float temperature = 0.25F;
    uint32_t seed = 470;
    float eos_threshold = -4.0F;
    int64_t min_steps_before_eos = 6;
    int64_t steps_after_eos = 2;
    int64_t max_tokens_per_chunk = 280;
    float chunk_pause_seconds = 0.22F;
};

struct VoicePreset {
    std::string id;
    std::string variety;
    int64_t frames = 0;
};

struct PokkaAssets {
    assets::ResourceBundle resources;
    std::string variant;
    ArchConfig arch;
    VocosConfig vocos;
    GenerationDefaults defaults;
    int32_t lang_en_token = 0;
    std::unordered_map<std::string, int32_t> variety_tokens;  // en-US, en-GB, en-AU
    std::unordered_map<std::string, int32_t> en_phone_tokens; // "<en:X>" -> id
    std::vector<VoicePreset> voices;
    std::string default_voice;
    std::unordered_map<std::string, std::string> default_voice_by_variety;
    std::shared_ptr<const assets::TensorSource> backbone_weights;
    std::shared_ptr<const assets::TensorSource> vocos_weights;
    std::shared_ptr<const assets::TensorSource> voice_weights;

    // Voice latents [frames, latent_dim] of a built-in preset, row-major.
    std::vector<float> voice_latents(const std::string & id) const;
};

// The "arch" and "vocos" objects of the package config.json. Both throw
// std::runtime_error for shapes the graphs or the iSTFT cannot use.
ArchConfig parse_arch_config(const io::json::Value & config);
VocosConfig parse_vocos_config(const io::json::Value & config);
void validate_arch_config(const ArchConfig & config);
void validate_vocos_config(const VocosConfig & config);

std::shared_ptr<const PokkaAssets> load_pokka_assets(const std::filesystem::path & model_path);

}  // namespace engine::community_models::pokka_tts
