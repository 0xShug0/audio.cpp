#include "engine/community_models/musicgen/assets.h"

#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/io/config.h"
#include "engine/framework/model_spec/package.h"
#include "engine/framework/modules/weight_binding.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace engine::community_models::musicgen {
namespace json = engine::io::json;
namespace binding = modules::binding;

std::shared_ptr<const MusicGenAssets> load_musicgen_assets(const std::filesystem::path & model_path) {
    auto out = std::make_shared<MusicGenAssets>();
    out->resources = model_spec::load_resource_bundle_for_family(model_path, "musicgen");
    const auto root = out->resources.parse_json("config");

    const auto & decoder = root.require("decoder");
    if (json::require_string(decoder, "activation_function") != "gelu")
        throw std::runtime_error("MusicGen requires a GELU decoder activation");
    out->dim = json::require_i64(decoder, "hidden_size");
    out->layers = json::require_i64(decoder, "num_hidden_layers");
    out->heads = json::require_i64(decoder, "num_attention_heads");
    out->ff_dim = json::require_i64(decoder, "ffn_dim");
    out->n_q = json::require_i64(decoder, "num_codebooks");
    out->card = json::require_i64(decoder, "vocab_size");
    if (json::optional_bool(decoder, "scale_embedding", false))
        throw std::runtime_error("MusicGen scale_embedding is not supported");
    io::require_positive(out->dim, "decoder.hidden_size");
    io::require_positive(out->heads, "decoder.num_attention_heads");
    io::require_divisible(out->dim, out->heads, "decoder.hidden_size / num_attention_heads");
    out->head_dim = out->dim / out->heads;
    out->special_token_id = out->card; // Embedding tables carry one extra row at this index.
    if (out->n_q != 4)
        throw std::runtime_error("MusicGen text-to-music expects the 32 kHz EnCodec 4-codebook delay pattern");

    const auto & text = root.require("text_encoder");
    auto & t = out->text_config;
    t.hidden_size = json::require_i64(text, "d_model");
    t.layers = json::require_i64(text, "num_layers");
    t.attention_heads = json::require_i64(text, "num_heads");
    t.head_dim = json::require_i64(text, "d_kv");
    t.intermediate_size = json::require_i64(text, "d_ff");
    t.vocab_size = json::require_i64(text, "vocab_size");
    t.relative_attention_num_buckets = json::require_i64(text, "relative_attention_num_buckets");
    t.relative_attention_max_distance = json::optional_i64(text, "relative_attention_max_distance", 128);
    t.rms_norm_eps = json::require_f32(text, "layer_norm_epsilon");
    if (json::optional_string(text, "feed_forward_proj", "relu") != "relu")
        throw std::runtime_error("MusicGen requires the ReLU T5-base text encoder");
    t.feed_forward_kind = modules::T5BaseFeedForwardKind::Relu;
    t.shared_relative_position_bias = true;
    out->cond_dim = t.hidden_size;
    out->max_text_tokens = json::optional_i64(text, "n_positions", 512);
    io::require_positive(out->max_text_tokens, "text_encoder.n_positions");
    (void) out->resources.require_file("tokenizer"); // Spec resource is spiece.model.

    const auto & audio = root.require("audio_encoder");
    if (json::require_string(audio, "pad_mode") != "reflect" ||
        json::require_string(audio, "norm_type") != "weight_norm" ||
        json::optional_bool(audio, "use_causal_conv", false) ||
        json::optional_bool(audio, "use_conv_shortcut", false) ||
        json::optional_bool(audio, "normalize", false) ||
        json::optional_i64(audio, "audio_channels", 1) != 1)
        throw std::runtime_error("MusicGen requires the mono, reflect-padded, weight-norm EnCodec decoder");
    out->sample_rate = json::require_i64(audio, "sampling_rate");
    out->codec_latent_dim = json::require_i64(audio, "hidden_size");
    out->codec_n_filters = json::require_i64(audio, "num_filters");
    out->codec_kernel_size = json::require_i64(audio, "kernel_size");
    out->codec_residual_kernel_size = json::require_i64(audio, "residual_kernel_size");
    out->codec_last_kernel_size = json::require_i64(audio, "last_kernel_size");
    out->codec_lstm_layers = json::require_i64(audio, "num_lstm_layers");
    out->codec_residual_layers = json::require_i64(audio, "num_residual_layers");
    out->codec_ratios = json::require_i64_array(audio, "upsampling_ratios");
    out->rvq_bins = json::require_i64(audio, "codebook_size");
    out->rvq_dim = json::require_i64(audio, "codebook_dim");
    if (out->rvq_dim != out->codec_latent_dim)
        throw std::runtime_error("MusicGen EnCodec quantizes the latent directly; codebook_dim must equal hidden_size");
    int64_t hop = 1;
    int64_t bottleneck = out->codec_n_filters;
    for (const auto ratio : out->codec_ratios) {
        io::require_positive(ratio, "audio_encoder.upsampling_ratios");
        hop *= ratio;
        bottleneck *= 2;
    }
    if (hop <= 0 || out->sample_rate % hop != 0)
        throw std::runtime_error("MusicGen EnCodec hop does not divide the sample rate");
    out->frame_rate = out->sample_rate / hop;
    out->codec_bottleneck_channels = bottleneck;
    if (out->codec_residual_layers != 1)
        throw std::runtime_error("MusicGen EnCodec decoder expects one residual block per stage");

    out->lm_weights = out->resources.open_tensor_source("lm_weights");
    out->text_weights = out->resources.open_tensor_source("text_weights");
    out->codec_weights = out->resources.open_tensor_source("codec_weights");
    return out;
}

MusicGenLmWeights load_musicgen_lm_weights(const MusicGenAssets & assets,
                                           core::ExecutionContext & execution,
                                           assets::TensorStorageType storage_type) {
    MusicGenLmWeights out;
    out.store = std::make_shared<core::BackendWeightStore>(execution.backend(), execution.backend_type(),
        "musicgen.lm.weights", 8ull * 1024ull * 1024ull);
    auto & store = *out.store;
    const auto & source = *assets.lm_weights;
    const auto norm = [&](const std::string & name) {
        return binding::norm_from_named_source(store, source, name + ".weight", name + ".bias");
    };
    const auto linear = [&](const std::string & name, int64_t out_features, int64_t in_features, bool bias) {
        return binding::linear_from_source(store, source, name, storage_type, out_features, in_features, bias);
    };

    for (int64_t q = 0; q < assets.n_q; ++q) {
        out.embeddings.push_back(store.load_tensor(source,
            "emb." + std::to_string(q) + ".weight", storage_type, {assets.card + 1, assets.dim}));
        out.heads.push_back(linear("head." + std::to_string(q), assets.card, assets.dim, false));
    }
    out.cond_proj = linear("cond_proj", assets.dim, assets.cond_dim, true);
    out.out_norm = norm("out_norm");

    for (int64_t i = 0; i < assets.layers; ++i) {
        const std::string prefix = "layers." + std::to_string(i);
        modules::TransformerDecoderBlockWeights layer;
        layer.norm1 = norm(prefix + ".norm1");
        layer.self_attention.qkv_weight = store.load_tensor(source, prefix + ".self_qkv.weight",
            storage_type, {3 * assets.dim, assets.dim});
        const auto self_out = linear(prefix + ".self_out", assets.dim, assets.dim, false);
        layer.self_attention.out_weight = self_out.weight;
        layer.norm2 = norm(prefix + ".norm_cross");
        const auto cross_q = linear(prefix + ".cross_q", assets.dim, assets.dim, false);
        layer.cross_attention.q_weight = cross_q.weight;
        layer.cross_attention.qkv_weight = store.load_tensor(source, prefix + ".cross_kv.weight",
            storage_type, {2 * assets.dim, assets.dim});
        const auto cross_out = linear(prefix + ".cross_out", assets.dim, assets.dim, false);
        layer.cross_attention.out_weight = cross_out.weight;
        layer.norm3 = norm(prefix + ".norm_ffn");
        const auto fc1 = linear(prefix + ".fc1", assets.ff_dim, assets.dim, false);
        const auto fc2 = linear(prefix + ".fc2", assets.dim, assets.ff_dim, false);
        layer.feed_forward = {fc1.weight, fc1.bias, fc2.weight, fc2.bias};
        out.layers.push_back(std::move(layer));
    }
    store.upload();
    return out;
}

modules::T5EncoderRuntimeWeights load_musicgen_text_weights(
    const MusicGenAssets & assets, core::ExecutionContext & execution,
    assets::TensorStorageType storage_type) {
    const auto & c = assets.text_config;
    const auto & source = *assets.text_weights;
    auto store = std::make_shared<core::BackendWeightStore>(execution.backend(), execution.backend_type(),
        "musicgen.text.weights", 8ull * 1024ull * 1024ull);
    modules::T5BaseEncoderWeights weights;
    weights.embed_tokens = store->load_tensor(source, "shared.weight", storage_type, {c.vocab_size, c.hidden_size});
    weights.relative_attention_bias = store->load_f32_tensor(source,
        "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight",
        {c.relative_attention_num_buckets, c.attention_heads});
    weights.final_layer_norm = store->load_f32_tensor(source, "encoder.final_layer_norm.weight", {c.hidden_size});
    for (int64_t i = 0; i < c.layers; ++i) {
        const auto prefix = "encoder.block." + std::to_string(i);
        modules::T5BaseEncoderLayerWeights layer;
        layer.self_attention_layer_norm = store->load_f32_tensor(source, prefix + ".layer.0.layer_norm.weight", {c.hidden_size});
        layer.ffn_layer_norm = store->load_f32_tensor(source, prefix + ".layer.1.layer_norm.weight", {c.hidden_size});
        layer.q_proj.weight = store->load_tensor(source, prefix + ".layer.0.SelfAttention.q.weight", storage_type, {c.attention_heads * c.head_dim, c.hidden_size});
        layer.k_proj.weight = store->load_tensor(source, prefix + ".layer.0.SelfAttention.k.weight", storage_type, {c.attention_heads * c.head_dim, c.hidden_size});
        layer.v_proj.weight = store->load_tensor(source, prefix + ".layer.0.SelfAttention.v.weight", storage_type, {c.attention_heads * c.head_dim, c.hidden_size});
        layer.o_proj.weight = store->load_tensor(source, prefix + ".layer.0.SelfAttention.o.weight", storage_type, {c.hidden_size, c.attention_heads * c.head_dim});
        layer.wi_proj.weight = store->load_tensor(source, prefix + ".layer.1.DenseReluDense.wi.weight", storage_type, {c.intermediate_size, c.hidden_size});
        layer.wo_proj.weight = store->load_tensor(source, prefix + ".layer.1.DenseReluDense.wo.weight", storage_type, {c.hidden_size, c.intermediate_size});
        weights.layers.push_back(std::move(layer));
    }
    store->upload();
    return {std::move(store), std::move(weights), std::nullopt};
}

} // namespace engine::community_models::musicgen
