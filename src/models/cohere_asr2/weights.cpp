#include "engine/models/cohere_asr2/model.h"
#include "engine/framework/modules/weight_binding.h"

namespace engine::models::cohere_asr2 {
std::unique_ptr<Weights> load_weights(const Assets & a, core::ExecutionContext & execution) {
    namespace binding = modules::binding;
    auto w = std::make_unique<Weights>();
    w->store = std::make_unique<core::BackendWeightStore>(execution.backend(), execution.backend_type(), "cohere_asr2.weights", 8 * 1024 * 1024);
    auto & store = *w->store;
    const auto & source = *a.source;
    const auto & c = a.config;
    const auto norm = [&](const std::string & p) -> modules::NormWeights {
        return {store.load_f32_tensor(source, p + ".weight", source.require_metadata(p + ".weight").shape), std::nullopt};
    };
    const auto linear = [&](const std::string & p, bool bias = false) {
        return binding::linear_from_named_source(store, source, p + ".weight", bias ? std::optional<std::string>(p + ".bias") : std::nullopt, assets::TensorStorageType::Native);
    };
    const auto attention = [&](const std::string & p, bool output_bias = false) -> AttentionWeights {
        return {linear(p + ".q_proj"), linear(p + ".k_proj"), linear(p + ".v_proj"), linear(p + ".o_proj", output_bias),
            norm(p + ".q_norm"), norm(p + ".k_norm")};
    };
    const auto ffn = [&](const std::string & p, bool bias = false) -> modules::GatedFeedForwardWeights {
        return {linear(p + ".gate_proj", bias), linear(p + ".up_proj", bias), linear(p + ".down_proj", bias)};
    };
    const auto conv_type = assets::TensorStorageType::F32;
    w->subsampling.input_conv = binding::conv2d_from_source(store, source, "encoder.subsampler.layers.0", conv_type, 256, 1, 3, 3, true);
    w->subsampling.stages.resize(2);
    for (size_t i = 0; i < 2; ++i) {
        const std::string p = "encoder.subsampler.layers.";
        w->subsampling.stages[i].depthwise = binding::conv2d_from_source(store, source, p + std::to_string(2 + i * 3), conv_type, 256, 1, 3, 3, true);
        w->subsampling.stages[i].pointwise = binding::conv2d_from_source(store, source, p + std::to_string(3 + i * 3), conv_type, 256, 256, 1, 1, true);
    }
    w->subsampling.projection = linear("encoder.subsampler.linear", true);
    for (int64_t i = 0; i < c.encoder_layers; ++i) {
        const auto p = "encoder.layers." + std::to_string(i);
        EncoderLayer layer;
        layer.ffn1_norm = norm(p + ".norm_feed_forward1");
        layer.attention_norm = norm(p + ".norm_self_att");
        layer.conv_norm = norm(p + ".norm_conv");
        layer.ffn2_norm = norm(p + ".norm_feed_forward2");
        layer.ffn1 = ffn(p + ".feed_forward1", true);
        layer.ffn2 = ffn(p + ".feed_forward2", true);
        layer.attention = attention(p + ".self_attn", true);
        layer.conv.pointwise_in = linear(p + ".conv.pointwise_conv1", true);
        layer.conv.pointwise_out = linear(p + ".conv.pointwise_conv2", true);
        layer.conv.depthwise = binding::depthwise_conv1d_from_source(store, source, p + ".conv.depthwise_conv", conv_type, c.encoder_width, c.conv_kernel, true);
        layer.conv.depthwise_norm = binding::batch_norm_eval_from_source(store, source, p + ".conv.norm", c.encoder_width, 1e-5f);
        w->encoder.push_back(std::move(layer));
    }
    w->encoder_norm = norm("encoder.out_norm");
    const std::string p = "decoder";
    w->bridge = linear("multi_modal_projector.linear");
    w->embedding = store.load_tensor(source, p + ".embed_tokens.weight", assets::TensorStorageType::Native, {c.vocab_size, c.decoder_width});
    w->decoder_norm = norm(p + ".norm");
    for (int64_t i = 0; i < c.decoder_layers; ++i) {
        const auto b = p + ".layers." + std::to_string(i);
        w->decoder.push_back({norm(b + ".input_layernorm"), norm(b + ".post_attention_layernorm"), norm(b + ".final_layernorm"),
            attention(b + ".self_attn"), attention(b + ".encoder_attn"), ffn(b + ".mlp")});
    }
    store.upload();
    return w;
}

std::unique_ptr<AlignmentWeights> load_alignment_weights(const Assets & a, core::ExecutionContext & execution) {
    namespace binding = modules::binding;
    auto w = std::make_unique<AlignmentWeights>();
    w->store = std::make_unique<core::BackendWeightStore>(execution.backend(), execution.backend_type(), "cohere_asr2.alignment.weights", 1024 * 1024);
    auto & store = *w->store;
    const auto & source = *a.source;
    const auto & c = a.config;
    const std::string p = "alignment_head";
    w->ctc = binding::linear_from_named_source(store, source, p + ".ctc.weight", p + ".ctc.bias", assets::TensorStorageType::F32);
    w->encoder_projection = binding::linear_from_named_source(store, source, p + ".encoder_projection.weight", p + ".encoder_projection.bias", assets::TensorStorageType::F32);
    w->subframes = store.load_f32_tensor(source, p + ".subframes", {8, c.boundary_width});
    w->mel_projection = binding::conv1d_from_source(store, source, p + ".mel_projection", assets::TensorStorageType::F32, c.boundary_width, 128, 5, true);
    w->classifier = binding::conv1d_from_source(store, source, p + ".classifier", assets::TensorStorageType::F32, 2, c.boundary_width, 1, true);
    for (size_t i = 0; i < c.boundary_dilations.size(); ++i) {
        const auto b = p + ".blocks." + std::to_string(i);
        w->blocks.push_back({binding::norm_from_source(store, source, b + ".norm", c.boundary_width),
            binding::conv1d_from_source(store, source, b + ".conv", assets::TensorStorageType::F32, c.boundary_width, c.boundary_width, c.boundary_kernel, true),
            binding::conv1d_from_source(store, source, b + ".pointwise", assets::TensorStorageType::F32, c.boundary_width, c.boundary_width, 1, true)});
    }
    store.upload();
    return w;
}
}  // namespace engine::models::cohere_asr2
