#include "engine/community_models/voxtream3/llama3_decoder.h"

#include "engine/framework/modules/weight_binding.h"

#include <cmath>
#include <stdexcept>

namespace engine::community_models::voxtream3 {

Llama3DecoderRuntime::Llama3DecoderRuntime(core::ExecutionContext & execution,
    const assets::TensorSource & source, assets::TensorStorageType storage, Llama3DecoderConfig config)
    : config_(std::move(config)), store_(execution.backend(), execution.backend_type(),
          "voxtream3." + config_.prefix + ".weights", 4 << 20) {
    const auto & c = config_;
    constexpr int64_t hidden = 1024, intermediate = 4096;
    const int64_t dim = hidden / c.heads;
    std::vector<float> factors(static_cast<size_t>(dim / 2));
    // torchtune's Llama3ScaledRoPE defaults: base=500000, scale=32,
    // original context=8192, low/high frequency factors=1/4.
    for (int64_t i = 0; i < dim / 2; ++i) {
        const double frequency = std::pow(500000.0, -2.0 * i / dim);
        const double wavelength = 2 * 3.14159265358979323846 / frequency;
        double scale = 1;
        if (wavelength > 8192) scale = 32;
        else if (wavelength >= 2048) {
            const auto smooth = (8192 / wavelength - 1) / 3;
            scale = 1 / ((1 - smooth) / 32 + smooth);
        }
        factors[static_cast<size_t>(i)] = static_cast<float>(scale);
    }
    const auto rope = store_.make_f32(core::TensorShape::from_dims({dim / 2}), factors);
    for (int64_t i = 0; i < c.layers; ++i) {
        const auto prefix = c.prefix + ".layers." + std::to_string(i);
        modules::DecoderLayerWeights w;
        w.input_norm.weight = store_.load_tensor(source, prefix + ".sa_norm.scale", assets::TensorStorageType::F32, {hidden});
        w.post_norm.weight = store_.load_tensor(source, prefix + ".mlp_norm.scale", assets::TensorStorageType::F32, {hidden});
        w.self_attention.q_weight = store_.load_tensor(source, prefix + ".attn.q_proj.weight", storage, {hidden, hidden});
        w.self_attention.k_weight = store_.load_tensor(source, prefix + ".attn.k_proj.weight", storage, {c.kv_heads * dim, hidden});
        w.self_attention.v_weight = store_.load_tensor(source, prefix + ".attn.v_proj.weight", storage, {c.kv_heads * dim, hidden});
        w.self_attention.out_weight = store_.load_tensor(source, prefix + ".attn.output_proj.weight", storage, {hidden, hidden});
        w.mlp.gate_proj = modules::binding::linear_from_source(store_, source, prefix + ".mlp.w1", storage, intermediate, hidden, false);
        w.mlp.up_proj = modules::binding::linear_from_source(store_, source, prefix + ".mlp.w3", storage, intermediate, hidden, false);
        w.mlp.down_proj = modules::binding::linear_from_source(store_, source, prefix + ".mlp.w2", storage, hidden, intermediate, false);
        w.rope_frequency_factors = rope;
        weights_.layers.push_back(std::move(w));
    }
    final_norm_.weight = store_.load_tensor(source, c.prefix + ".norm.scale", assets::TensorStorageType::F32, {hidden});
    store_.upload();
    graphs_ = std::make_unique<core::PreparedGraph>(execution,
        core::PreparedGraphConfig{"voxtream3." + c.prefix, 32 << 20, 16384, 1 << 20});
    auto & persistent = graphs_->persistent_build_context();
    const auto cache_shape = core::TensorShape::from_dims({1, c.cache_steps, c.kv_heads, dim});
    for (int64_t i = 0; i < c.layers * c.batch_size; ++i) {
        keys_.push_back(core::make_tensor(persistent, GGML_TYPE_F32, cache_shape));
        values_.push_back(core::make_tensor(persistent, GGML_TYPE_F32, cache_shape));
    }
    graphs_->allocate_persistent();
    modules::DecoderLayerConfig layer;
    layer.hidden_size = hidden;
    layer.intermediate_size = intermediate;
    layer.num_attention_heads = c.heads;
    layer.num_key_value_heads = c.kv_heads;
    layer.head_dim = dim;
    layer.rms_norm_eps = 1e-5F;
    layer.rope_theta = 500000;
    layer.rope_type = GGML_ROPE_TYPE_NORMAL;
    layer.use_qk_norm = false;
    layer.runtime.static_cache.update_mode = modules::DecoderStaticCacheUpdateMode::DirectSetRows;
    layer.runtime.static_cache.set_rows_mode = modules::DecoderStaticCacheSetRowsMode::BackendViewOptimized;
    layer.runtime.attention.static_mode = modules::DecoderAttentionMode::FlashGroupedViewKV;
    auto & ctx = graphs_->build_context();
    for (size_t shape = 0; shape < inputs_.size(); ++shape) {
        auto & in = inputs_[shape];
        in.steps = shape == 0 ? 1 : c.block_steps;
        in.id = shape == 0 ? 0 : graphs_->add_graph("block");
        in.embeddings = core::make_tensor(ctx, GGML_TYPE_F32,
            core::TensorShape::from_dims({c.batch_size, in.steps, hidden}));
        in.positions = core::make_tensor(ctx, GGML_TYPE_I32, core::TensorShape::from_dims({in.steps}));
        in.slots = core::make_tensor(ctx, GGML_TYPE_I32, core::TensorShape::from_dims({in.steps}));
        in.mask = core::make_tensor(ctx, GGML_TYPE_F16,
            core::TensorShape::from_dims({1, 1, in.steps, c.cache_steps}));
        for (auto * value : {&in.embeddings, &in.positions, &in.slots, &in.mask}) ggml_set_input(value->tensor);
        ggml_tensor * output = nullptr;
        for (int64_t batch = 0; batch < c.batch_size; ++batch) {
            auto * input = ggml_view_3d(ctx.ggml, in.embeddings.tensor, hidden, in.steps, 1,
                in.embeddings.tensor->nb[1], in.embeddings.tensor->nb[2], batch * in.embeddings.tensor->nb[2]);
            auto x = core::wrap_tensor(input, core::TensorShape::from_dims({1, in.steps, hidden}));
            for (size_t i = 0; i < weights_.layers.size(); ++i) {
                const auto & key_lane = keys_[static_cast<size_t>(batch * c.layers) + i];
                const auto & value_lane = values_[static_cast<size_t>(batch * c.layers) + i];
                x = modules::DecoderLayerModule(layer).build_with_static_cache_block(ctx, graphs_->graph(in.id),
                    x, in.positions, weights_.layers[i], key_lane, value_lane, in.slots, in.mask).output;
            }
            x = modules::RMSNormModule({hidden, 1e-5F, true, false}).build(ctx, x, final_norm_);
            output = output ? ggml_concat(ctx.ggml, output, x.tensor, 2) : x.tensor;
        }
        in.output = core::wrap_tensor(output, in.embeddings.shape);
        ggml_set_output(output);
        ggml_build_forward_expand(graphs_->graph(in.id), output);
    }
    graphs_->allocate();
    reset();
}

std::vector<float> Llama3DecoderRuntime::run(const std::vector<float> & embeddings,
    const std::vector<int32_t> & positions, const std::vector<int32_t> & slots,
    const std::vector<float> & mask) {
    const auto steps = static_cast<int64_t>(positions.size());
    const auto & in = inputs_[steps == 1 ? 0 : 1];
    if (steps != in.steps || slots.size() != positions.size() ||
        embeddings.size() != static_cast<size_t>(config_.batch_size * steps * 1024) ||
        mask.size() != static_cast<size_t>(steps * config_.cache_steps)) {
        throw std::runtime_error("VoXtream3 transformer input does not match its prepared shape");
    }
    std::vector<ggml_fp16_t> half_mask(mask.size());
    ggml_fp32_to_fp16_row(mask.data(), half_mask.data(), static_cast<int64_t>(mask.size()));
    ggml_backend_tensor_set(in.embeddings.tensor, embeddings.data(), 0, embeddings.size() * sizeof(float));
    ggml_backend_tensor_set(in.positions.tensor, positions.data(), 0, positions.size() * sizeof(int32_t));
    ggml_backend_tensor_set(in.slots.tensor, slots.data(), 0, slots.size() * sizeof(int32_t));
    ggml_backend_tensor_set(in.mask.tensor, half_mask.data(), 0, half_mask.size() * sizeof(ggml_fp16_t));
    graphs_->compute(in.id);
    return core::read_tensor_f32(in.output.tensor);
}

void Llama3DecoderRuntime::reset() { graphs_->clear_persistent(); }

}  // namespace engine::community_models::voxtream3
