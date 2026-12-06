#include "engine/community_models/haru/assets.h"

#include "engine/framework/core/module.h"
#include "engine/framework/io/json.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace engine::community_models::haru {
namespace {

namespace json = engine::io::json;

CodecConfig codec_config(const json::Value & config, int64_t frame_samples, int64_t latent_dim) {
    const auto & candidate = config.require("codec");
    CodecConfig codec{frame_samples, json::require_i64(candidate, "latent_dim"),
        json::require_i64(candidate, "base_channels"), json::require_i64_array(candidate, "ratios"),
        json::require_i64_array(candidate, "encoder_depths"), json::require_i64_array(candidate, "decoder_depths"),
        json::require_f32(candidate, "norm_eps"), json::require_f32(candidate, "latent_std")};
    const auto invalid_depth = [](int64_t depth) { return depth <= 0; };
    if (codec.latent_dim != latent_dim || codec.latent_dim <= 0 || codec.base_channels <= 0 ||
        codec.ratios.empty() || codec.ratios.size() >= 32 || codec.encoder_depths.size() != codec.ratios.size() + 1 ||
        codec.decoder_depths.size() != codec.encoder_depths.size() ||
        std::any_of(codec.encoder_depths.begin(), codec.encoder_depths.end(), invalid_depth) ||
        std::any_of(codec.decoder_depths.begin(), codec.decoder_depths.end(), invalid_depth) ||
        !std::isfinite(codec.norm_epsilon) || codec.norm_epsilon <= 0 ||
        !std::isfinite(codec.latent_std) || codec.latent_std < 0) {
        throw std::invalid_argument("invalid Haru acoustic codec dimensions");
    }
    auto product = int64_t{1};
    for (const auto ratio : codec.ratios) {
        if (ratio <= 0 || ratio > frame_samples / product) {
            throw std::invalid_argument("invalid Haru acoustic codec ratio");
        }
        product *= ratio;
    }
    if (product != frame_samples) throw std::invalid_argument("Haru acoustic codec ratios do not match the frame");
    return codec;
}

BackboneConfig backbone_config(const json::Value & config, const json::Value & layout,
    const assets::TensorSource & weights, int64_t hidden_size, bool iq) {
    const auto & lm = config.require("lm");
    const auto & rope = lm.require("rope_parameters");
    modules::Qwen35DecoderConfig decoder;
    decoder.vocab_size = json::require_i64(lm, "vocab_size");
    decoder.hidden_size = json::require_i64(lm, "hidden_size");
    decoder.intermediate_size = json::require_i64(lm, iq ? "shared_expert_intermediate_size" : "intermediate_size");
    decoder.layers = json::require_i64(lm, "num_hidden_layers");
    decoder.heads = json::require_i64(lm, "num_attention_heads");
    decoder.kv_heads = json::require_i64(lm, "num_key_value_heads");
    decoder.head_dim = json::require_i64(lm, "head_dim");
    decoder.full_attention_interval = json::require_i64(lm, "full_attention_interval");
    decoder.linear_conv_kernel_dim = json::require_i64(lm, "linear_conv_kernel_dim");
    decoder.linear_key_head_dim = json::require_i64(lm, "linear_key_head_dim");
    decoder.linear_num_key_heads = json::require_i64(lm, "linear_num_key_heads");
    decoder.linear_num_value_heads = json::require_i64(lm, "linear_num_value_heads");
    decoder.linear_value_head_dim = json::require_i64(lm, "linear_value_head_dim");
    decoder.rms_norm_eps = json::require_f32(lm, "rms_norm_eps");
    decoder.rope_theta = json::require_f32(rope, "rope_theta");
    decoder.partial_rotary_factor = json::require_f32(rope, "partial_rotary_factor");
    decoder.weight_prefix = "lm";
    decoder.lm_head_prefix = "lm_head";
    decoder.tie_word_embeddings = json::require_bool(lm, "tie_word_embeddings");
    decoder.lazy_decode_cache = true;
    decoder.decode_cache_steps = json::require_i64(lm, "max_position_embeddings");
    decoder.linear_qk_norm = modules::GatedDeltaNetQkNorm::SumSquares;
    if (iq) decoder.linear_value_head_order = modules::GatedDeltaNetValueHeadOrder::Tiled;
    const auto & layer_types = lm.require("layer_types").as_array();
    if (json::require_string(lm, "model_type") != (iq ? "qwen3_5_moe_text" : "qwen3_5_text") ||
        json::require_string(lm, "hidden_act") != "silu" || json::require_bool(lm, "attention_bias") ||
        !json::require_bool(lm, "attn_output_gate") ||
        json::require_string(rope, "rope_type") != "default" || decoder.tie_word_embeddings == iq ||
        decoder.hidden_size != hidden_size || decoder.full_attention_interval <= 0 ||
        decoder.layers <= 0 || static_cast<size_t>(decoder.layers) != layer_types.size() ||
        decoder.decode_cache_steps <= 0 || decoder.decode_cache_steps > std::numeric_limits<int32_t>::max()) {
        throw std::invalid_argument("unsupported Haru Qwen3.5 configuration");
    }
    for (size_t i = 0; i < layer_types.size(); ++i) {
        const bool full = (i + 1) % static_cast<size_t>(decoder.full_attention_interval) == 0;
        if (layer_types[i].as_string() != (full ? "full_attention" : "linear_attention")) {
            throw std::invalid_argument("unsupported Haru attention layer order");
        }
    }
    const auto pad = json::require_i64(config, "pad_token_id");
    const auto eop = json::require_i64(config, "eop_token_id");
    if (pad == eop || pad < 0 || eop < 0 || pad >= decoder.vocab_size || eop >= decoder.vocab_size ||
        decoder.vocab_size > std::numeric_limits<int32_t>::max()) {
        throw std::invalid_argument("invalid Haru PAD/EOP token IDs");
    }
    std::optional<IqMoeConfig> moe;
    if (iq) {
        moe = IqMoeConfig{json::require_i64(lm, "num_experts"), json::require_i64(lm, "num_experts_per_tok"),
            json::require_i64(lm, "moe_intermediate_size"), decoder.intermediate_size};
        if (moe->experts != 256 || moe->selected != 8 || moe->expert_width != 1024 || moe->shared_width != 1024 ||
            json::require_string(config.require("router_bias"), "applies_to") != "expert selection only") {
            throw std::invalid_argument("unsupported Haru IQ expert routing");
        }
    } else {
        const auto row_ids = json::require_i64_array(layout, "silent_logit_token_ids");
        const auto rows = weights.require_metadata("output_silent");
        if (row_ids != std::vector<int64_t>{pad, eop} || rows.shape != std::vector<int64_t>{2, hidden_size} ||
            assets::ggml_type_for_tensor_dtype(rows.dtype) != GGML_TYPE_F32) {
            throw std::invalid_argument("Haru expects two original FP32 PAD/EOP output rows");
        }
    }
    std::optional<int32_t> eos;
    if (const auto * value = lm.find("eos_token_id"); value && value->is_number()) {
        const auto token = value->as_i64();
        if (token < 0 || token >= decoder.vocab_size) throw std::invalid_argument("invalid Haru EOS token");
        eos = static_cast<int32_t>(token);
    }
    return {std::move(decoder), {static_cast<int32_t>(pad), static_cast<int32_t>(eop)}, eos, moe};
}

PackageAssets parse_package(std::shared_ptr<const assets::TensorSource> weights, const json::Value & layout,
    const json::Value & config, std::filesystem::path tokenizer) {
    if (json::require_i64(layout, "layout_version") != 1 || json::require_string(layout, "model_family") != "haru" ||
        json::require_string(config, "model_type") != "haru" || json::require_i64(config, "sample_rate") != 24000 ||
        json::require_i64(config, "frame_samples") != 3200) {
        throw std::invalid_argument("unsupported Haru package or frame configuration");
    }
    auto profile = json::require_string(layout, "profile");
    auto backbone = json::require_string(layout, "backbone_layout");
    if (!((backbone == "hf-haru" && (profile == "q8_0" || profile == "q4_k")) ||
          (backbone == "llama.cpp-qwen35moe" && profile == "qat-iq") ||
          (backbone == "hf-haru-moe" && profile == "modelopt-nvfp4"))) {
        throw std::invalid_argument("unsupported Haru package profile");
    }
    const auto & head = config.require("head");
    const auto h = json::require_i64(head, "hidden_size");
    const auto d = json::require_i64(head, "latent_dim");
    const auto multiplier = head.require("ffn_ratio").as_number();
    const auto & guidance = head.require("guidance_range").as_array();
    const double ffn = static_cast<double>(h) * multiplier;
    if (json::require_i64(head, "num_steps") != 1 || h <= 0 || h > 32768 ||
        d != json::require_i64(config, "latent_dim") || !std::isfinite(ffn) || ffn <= 0 || ffn > 131072 ||
        guidance.size() != 2) {
        throw std::invalid_argument("unsupported Haru MeanFlow configuration");
    }
    if (!std::filesystem::is_regular_file(tokenizer)) throw std::invalid_argument("Haru package is missing tokenizer.json");
    const auto scale = weights->require_f32("latent_scale", {});
    const auto bias = weights->require_f32("latent_bias", {});
    if (scale.size() != 1 || bias.size() != 1) throw std::invalid_argument("Haru latent normalization needs scalars");
    std::optional<BackboneConfig> decoder;
    if (backbone == "hf-haru" || profile == "qat-iq") decoder = backbone_config(config, layout, *weights, h, profile == "qat-iq");
    return {std::move(weights),
        {h, d, static_cast<int64_t>(ffn), json::require_i64(head, "num_layers"),
         json::require_f32(head, "norm_eps"), json::require_f32(head, "interval_embed"),
         guidance[0].as_f32(), guidance[1].as_f32()},
        {d, h, scale.front(), bias.front(), 1.0e-6F},
        codec_config(config, 3200, d),
        std::move(tokenizer), std::move(profile), std::move(backbone), std::move(decoder)};
}

}  // namespace

PackageAssets load_package(const std::filesystem::path & path) {
    const auto directory = assets::prepare_model_directory(path);
    if (!directory.standalone_gguf || !assets::gguf_has_embedded_sidecars(*directory.standalone_gguf)) {
        throw std::invalid_argument("Haru requires a GGUF with embedded package resources");
    }
    return parse_package(assets::open_tensor_source(*directory.standalone_gguf),
        json::parse_file(directory.model_root / "haru-package.json"),
        json::parse_file(directory.model_root / "config.json"), directory.model_root / "tokenizer.json");
}

PackageAssets load_package(const assets::ResourceBundle & resources) {
    return parse_package(resources.open_tensor_source("weights"), resources.parse_json("layout"),
        resources.parse_json("config"), resources.require_file("tokenizer"));
}

}  // namespace engine::community_models::haru
