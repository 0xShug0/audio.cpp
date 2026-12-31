#include "engine/models/groovamusic/producer.h"
#include "engine/framework/model_spec/package.h"
#include <cmath>

namespace engine::models::groovamusic {

Model::Model(const std::filesystem::path & path)
    : resources(model_spec::load_resource_bundle_for_family(path, "groovamusic")),
      producer(resources.open_tensor_source("groova")), vae(resources.open_tensor_source("msvae")),
      tokenizer(tokenizers::load_qwen_bpe_tokenizer(resources)) {
    using namespace io::json;
    const auto config = resources.parse_json("config");
    const auto & lm = config.require("lm_config");
    const auto & flow = config.require("dit_config");
    const auto & noise = flow.require("cfm_config");
    const auto & encoder = config.require("encoder_config");
    if (require_i32(config, "patch_size") != 4 || require_i32(config, "feat_dim") != 64 ||
        require_i32(lm, "intermediate_size") != 8960 || require_i32(lm, "num_attention_heads") != 12 ||
        require_i32(lm, "num_key_value_heads") != 2 || require_bool(lm, "no_rope") ||
        require_i32(config, "scalar_quantization_latent_dim") != 512 ||
        require_i32(config, "scalar_quantization_scale") != 9 || require_i32(encoder, "num_heads") != 16 ||
        require_i32(encoder, "ffn_dim") != 4096 || require_i32(flow, "hidden_dim") != 1536 ||
        require_i32(flow, "num_heads") != 16 || require_i32(flow, "ffn_dim") != 6144 ||
        require_i32(lm, "hidden_size") != 1536 || require_i32(lm, "num_hidden_layers") != 28 ||
        require_i32(config, "residual_lm_num_layers") != 8 || !require_bool(config, "residual_lm_no_rope") ||
        require_i32(encoder, "hidden_dim") != 1024 || require_i32(encoder, "num_layers") != 12 ||
        require_i32(flow, "cond_history_patches") != 4 || require_i32(flow, "num_layers") != 16 ||
        require_bool(flow, "dit_mean_mode") || !require_bool(noise, "history_noise_enabled"))
        throw std::runtime_error("Unsupported GroovaMusic Producer architecture");
    context = require_i32(config, "max_length");
    vocabulary = require_i32(lm, "vocab_size");
    if (context != 9000 || vocabulary != 151936)
        throw std::runtime_error("Unsupported GroovaMusic context or vocabulary");
    history_layers = require_i32(flow, "cond_free_layers");
    history_noise = require_f32(noise, "history_noise_amax");
    for (const auto & x : noise.require("history_noise_mean").as_array())
        mean.push_back(x.as_f32());
    for (const auto & x : noise.require("history_noise_std").as_array())
        stddev.push_back(x.as_f32());
    if (history_layers < 0 || history_layers > 16 || history_noise < 0 || history_noise > 1 || mean.size() != 64 ||
        stddev.size() != 64)
        throw std::runtime_error("Invalid history statistics");
    for (size_t i = 0; i < mean.size(); ++i)
        if (!std::isfinite(mean[i]) || !std::isfinite(stddev[i]) || stddev[i] <= 0)
            throw std::runtime_error("Invalid GroovaMusic channel statistics");
    const auto special = resources.parse_json("tokenizer_config");
    const auto & ids = special.require("groova_special_tokens");
    lyrics_begin = require_i32(ids, "lyrics_start_token");
    lyrics_end = require_i32(ids, "lyrics_end_token");
    style_begin = require_i32(ids, "style_start_token");
    style_end = require_i32(ids, "style_end_token");
    audio_begin = require_i32(ids, "audio_start_token");
    abc_begin = require_i32(ids, "abc_start_token");
    abc_end = require_i32(ids, "abc_end_token");

    for (int id : {lyrics_begin, lyrics_end, style_begin, style_end, audio_begin, abc_begin, abc_end})
        if (id < 0 || id >= vocabulary)
            throw std::runtime_error("Invalid GroovaMusic special token");
    const auto v = resources.parse_json("vae_config");
    if (require_i32(v, "out_channels") != 2 || require_i32(v, "num_mels") != 64 ||
        require_string(v, "activation") != "snakebeta" || require_bool(v, "use_tanh_at_final") ||
        require_bool(v, "use_bias_at_final"))
        throw std::runtime_error("Unsupported MsVAE decoder");
    decoder = {48000,
               64,
               1,
               1920,
               1,
               require_i32(v, "upsample_initial_channel"),
               require_bool(v, "snake_logscale"),
               require_i64_array(v, "upsample_rates"),
               require_i64_array(v, "upsample_kernel_sizes"),
               require_i64_array(v, "resblock_kernel_sizes"),
               assets::TensorStorageType::Native};
}

} // namespace engine::models::groovamusic
