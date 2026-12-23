#pragma once

#include "engine/framework/assets/resource_bundle.h"

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace engine::models::zonos3::small {

// Backbone hyperparameters read from a ZONOS3-Small backbone GGUF (general.architecture zonos3_small).
struct Hparams {
    int n_layer = 0;               // 48
    int n_embd = 0;                // 2560
    int head_dim = 0;              // 128
    int n_head = 0;                // 32
    int n_head_kv = 0;             // 4
    int n_ff = 0;                  // dense layer-0 SwiGLU width (5120)
    int n_expert = 0;              // 256
    int n_expert_used = 0;         // 8
    int expert_ff = 0;             // expert hidden width (2560)
    int expert_latent = 0;         // latent MoE width (640)
    int moe_start_layer = 1;       // layers below are dense
    int n_ctx_train = 0;           // 16384
    int attnres_block_layers = 0;  // transformer layers per Block AttnRes block (4)
    float rope_freq_base = 10000.0f;
    float rms_eps = 1e-5f;
    float qk_norm_eps = 1e-6f;
    float logit_softcap = 15.0f;
    int n_codebooks = 0;           // 10
    int codebook_size = 0;         // 4096
    int audio_vocab = 0;           // 4098
    int eoa_id = 0;                // 4096
    int audio_pad_id = 0;          // 4097
    int text_vocab = 0;            // 41088 text-head width; the text pad id equals text_vocab
    int context_codebooks = 0;     // audio columns embedded per row (2)
    int gdn_k_heads = 0;           // 12
    int gdn_v_heads = 0;           // 24
    int gdn_head_dim = 0;          // 128
    int gdn_conv_kernel = 0;       // 4

    bool is_gdn(int layer) const { return (layer + 1) % 4 != 0; }
    bool is_moe(int layer) const { return layer >= moe_start_layer; }
    int queries() const { return 2 * n_layer + 1; }
};

// Reference-compressor (refcomp.gguf, general.architecture zonos3_refcomp) hyperparameters.
struct RefcompHparams {
    int latent_dim = 0;     // 1024
    int enc_dim = 0;        // 1024
    int enc_layers = 0;     // 16
    int enc_head_dim = 0;   // 128
    int enc_ff = 0;         // 2816
    int max_x = 0;          // frame slots per row (8)
    int x_tts = 0;          // frames per row of TTS references (2)
    int x_user = 0;         // frames per row of user / ASR audio (4)
    int out_dim = 0;        // backbone width (2560)
    float norm_eps = 1e-5f;
    float qk_norm_eps = 1e-6f;
    float rope_freq_base = 10000.0f;
};

// One wave-encoder stage: layers at one token rate, then `merge` consecutive tokens become one.
struct WaveEncoderStage {
    int heads = 0;
    int context = 0;  // tokens a query sees back, itself included
    int merge = 0;
    int layers = 0;
};

// Wave-encoder (wave-encoder.gguf, general.architecture zonos3_wave_encoder) hyperparameters.
struct WaveEncoderHparams {
    int sample_rate = 0;             // input rate (44100)
    int internal_sample_rate = 0;    // rate the patches are cut at (44160)
    int frame_samples = 0;           // input samples per 15 Hz latent frame (2940)
    int internal_frame_samples = 0;  // internal samples per frame (2944)
    int patch_samples = 0;           // internal samples per stage-0 token (92)
    int lookahead = 0;               // tokens a query sees ahead (4)
    int latent_dim = 0;              // 1024
    float norm_eps = 1e-5f;
    float rope_freq_base = 10000.0f;
    std::vector<WaveEncoderStage> stages;
};

struct Assets {
    assets::ResourceBundle resources;
    Hparams hparams;
    RefcompHparams refcomp_hparams;
    WaveEncoderHparams wave_encoder_hparams;
    std::string tokenizer_json;
    std::shared_ptr<const assets::TensorSource> backbone;      // backbone-*.gguf
    std::shared_ptr<const assets::TensorSource> refcomp;       // refcomp.gguf
    std::shared_ptr<const assets::TensorSource> wave_encoder;  // wave-encoder.gguf
    std::shared_ptr<const assets::TensorSource> decoder;       // zac.gguf (mossdual_istft)
};

std::shared_ptr<const Assets> load_assets(const std::filesystem::path & model_path);

// A backbone GGUF alone (parity tests): `backbone`, `hparams` and `tokenizer_json`; no companion files.
std::shared_ptr<const Assets> load_backbone_assets(const std::filesystem::path & backbone_gguf);

// Validated metadata of a refcomp.gguf on its own (load_assets also checks out_dim against the backbone).
RefcompHparams load_refcomp_hparams(const std::filesystem::path & refcomp_gguf);

// Validated metadata of a wave-encoder.gguf on its own (load_assets also checks latent_dim against the refcomp).
WaveEncoderHparams load_wave_encoder_hparams(const std::filesystem::path & wave_encoder_gguf);

}  // namespace engine::models::zonos3::small
