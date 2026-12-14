#pragma once

#include "engine/framework/assets/resource_bundle.h"
#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/codecs/semantic_dac_vae_runtime.h"
#include "engine/framework/modules/text_encoders/modernbert_runtime.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace engine::models::irodori_tts_v5 {

// The model config of a v5 checkpoint, with Python's ModelConfig /
// TrainConfig / SamplingConfig defaults for what it leaves out.
struct IrodoriV5Config {
    // flow_parameterization: rf_velocity, or meanflow for a MeanFlow checkpoint.
    bool meanflow = false;
    int64_t latent_dim = 32;
    int64_t model_dim = 1280;
    int64_t num_layers = 12;
    int64_t num_heads = 20;
    // MLP widths are int(dim * ratio) in Python, a double product.
    double mlp_ratio = 2.875;
    int64_t text_vocab_size = 102400;
    // Tokens appended after the text_vocab_size tokens of the tokenizer, in id order.
    std::vector<std::string> text_special_tokens;
    bool text_add_bos = true;
    double pretrained_projector_hidden_ratio = 2.0;
    int64_t text_dim = 512;
    int64_t caption_dim = 512;
    // The reference and preceding-audio LatentEncoders.
    int64_t speaker_dim = 768;
    int64_t speaker_layers = 8;
    int64_t speaker_heads = 12;
    double speaker_mlp_ratio = 2.6;
    int64_t speaker_patch_size = 4;
    int64_t prefix_dim = 768;
    int64_t prefix_layers = 8;
    int64_t prefix_heads = 12;
    double prefix_mlp_ratio = 2.6;
    int64_t prefix_patch_size = 4;
    int64_t timestep_embed_dim = 512;
    int64_t adaln_rank = 192;
    float norm_eps = 1.0e-5F;
    bool use_duration_predictor = false;
    int64_t duration_hidden_dim = 1024;
    int64_t duration_layers = 3;
    int64_t max_text_len = 1024;
    int64_t max_voice_len = 256;
    int64_t max_style_len = 256;
    // Default reference length cap in seconds (30 when the config has none).
    float ref_max_seconds = 30.0F;
    // Clip geometry of training, in frames: the longest history + target of one
    // pass, the longest history, and the history kept free when both compete.
    int64_t max_clip_frames = 1500;
    int64_t max_prefix_frames = 1500;
    int64_t min_frames = 25;
    // False for a MeanFlow checkpoint distilled without voice captions.
    bool supports_voice_caption = true;
    // The transcript and caption backbones (text_encoder_config.json); its
    // vocabulary includes the appended special tokens.
    modules::ModernBertEncoderConfig backbone;

    // text_vocab_size plus the appended special tokens.
    int64_t text_vocab_size_resolved() const noexcept;
    int64_t default_inference_steps() const noexcept;
};

struct IrodoriV5Assets {
    // The model directory as given (or the directory of the given file), where
    // user files such as embeddings/ live.
    std::filesystem::path model_dir;
    assets::ResourceBundle resources;
    IrodoriV5Config config;
    codecs::SemanticDacVaeConfig codec;
    std::shared_ptr<const assets::TensorSource> model_weights;
    std::shared_ptr<const assets::TensorSource> codec_weights;
};

std::shared_ptr<const IrodoriV5Assets> load_irodori_tts_v5_assets(const std::filesystem::path & model_path);

}  // namespace engine::models::irodori_tts_v5
