#include "engine/models/magenta_realtime_3/runtime.h"

#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/attention/scaled_dot_product_attention.h"
#include "engine/framework/modules/attention/streaming_frame_attention_cache.h"
#include "engine/framework/modules/feed_forward_modules.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/lookup_modules.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/packed_linear_weights.h"
#include "engine/framework/modules/positional_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace engine::models::magenta_realtime_3 {
namespace {
using core::TensorShape;
using core::TensorValue;

class FrameWeights {
public:
    FrameWeights(core::ExecutionContext & execution, const MagentaAssets & assets,
                 engine::assets::TensorStorageType storage)
        : store_(execution.backend(), execution.backend_type(), "magenta_realtime_3.transformer.weights", 2 * 1024 * 1024) {
        std::unordered_set<std::string> packed;
        const auto & c = assets.config;
        for (const auto & stack : {std::make_pair("encoder", c.encoder_layers),
                                  std::make_pair("temporal", c.temporal_layers),
                                  std::make_pair("depth", c.depth_layers)}) {
            const int64_t width = std::string(stack.first) == "depth" ? c.depth_dim : c.temporal_dim;
            for (int64_t layer = 0; layer < stack.second; ++layer) {
                const auto name = std::string(stack.first) + "." + std::to_string(layer) + ".self";
                std::vector<modules::PackedLinearSource> sources;
                for (const auto * projection : {"q", "k", "v"}) {
                    const auto key = name + "." + projection + ".weight";
                    sources.push_back({key, std::nullopt, width});
                    packed.insert(key);
                }
                auto result = modules::PackedLinearWeightsBuilder({width, std::move(sources), false, true})
                                  .build(store_, *assets.weights, storage);
                tensors_.emplace(name + ".qkv.weight", result.weight);
            }
        }
        for (const auto & t : assets.weights->tensors()) {
            if (t.name.rfind("codec.", 0) == 0 || packed.count(t.name)) continue;
            tensors_.emplace(t.name, t.shape.size() == 1 ? store_.load_f32_tensor(*assets.weights, t.name, t.shape)
                                                       : store_.load_tensor(*assets.weights, t.name, storage, t.shape));
        }
        store_.upload();
    }

    const TensorValue & at(const std::string & name) const { return tensors_.at(name); }
    TensorValue linear(core::ModuleBuildContext & ctx, const TensorValue & x, const std::string & name) const {
        const auto & weight = at(name + ".weight");
        const auto bias = tensors_.find(name + ".bias");
        const std::optional<TensorValue> b = bias == tensors_.end() ? std::nullopt : std::optional<TensorValue>(bias->second);
        return modules::LinearModule({weight.shape.dims[1], weight.shape.dims[0], b.has_value(), GGML_PREC_F32})
            .build(ctx, x, {weight, b});
    }
    TensorValue norm(core::ModuleBuildContext & ctx, const TensorValue & x,
                     const std::string & name, bool layer = false) const {
        modules::NormWeights weights{at(name + ".weight"), std::nullopt};
        if (layer) weights.bias = at(name + ".bias");
        const modules::NormConfig config{x.shape.last_dim(), 1.0e-6F, true, layer};
        return layer ? modules::LayerNormModule(config).build(ctx, x, weights)
                     : modules::RMSNormModule(config).build(ctx, x, weights);
    }
    TensorValue feed_forward(core::ModuleBuildContext & ctx, const TensorValue & x, const std::string & name) const {
        auto y = norm(ctx, x, name + ".ffn.pre_norm");
        const auto & up = at(name + ".ffn.up.weight");
        y = modules::FeedForwardModule({up.shape.dims[1], up.shape.dims[0], true,
                                       modules::GeluApproximation::Tanh, GGML_PREC_F32})
                .build(ctx, y, {up, at(name + ".ffn.up.bias"), at(name + ".ffn.down.weight"), at(name + ".ffn.down.bias")});
        return modules::AddModule().build(ctx, x, norm(ctx, y, name + ".ffn.post_norm"));
    }
private:
    core::BackendWeightStore store_;
    std::unordered_map<std::string, TensorValue> tensors_;
};

class FrameGraph {
public:
    FrameGraph(core::ExecutionContext & execution, const FrameWeights & weights, const MagentaConfig & config, bool greedy)
        : execution_(execution), weights_(weights), config_(config), greedy_(greedy),
          graph_(execution, {"magenta_realtime_3.frame", 32 * 1024 * 1024, 65536, 1024 * 1024}) {
        auto & ctx = graph_.build_context();
        auto & state = graph_.persistent_build_context();
        const auto input = [&](ggml_type type, TensorShape shape) {
            auto value = core::make_tensor(state, type, shape);
            ggml_set_input(value.tensor);
            return value;
        };
        auto previous = input(GGML_TYPE_I32, TensorShape::from_dims({12})); previous_ = previous.tensor;
        auto style = input(GGML_TYPE_I32, TensorShape::from_dims({12})); style_ = style.tensor;
        auto controls = input(GGML_TYPE_I32, TensorShape::from_dims({12})); controls_ = controls.tensor;
        auto positions = input(GGML_TYPE_I32, TensorShape::from_dims({1})); position_ = positions.tensor;
        auto depth_positions = input(GGML_TYPE_I32, TensorShape::from_dims({12})); depth_positions_ = depth_positions.tensor;
        const int64_t window = config.window;
        mask_ = input(GGML_TYPE_F32, TensorShape::from_dims({window + 1})).tensor;
        mask_values_.resize(static_cast<size_t>(window + 1));
        distance_weights_ = input(GGML_TYPE_F32, TensorShape::from_dims({1, 1, window + 1, 1})).tensor;
        if (!greedy_) {
            uniforms_ = input(GGML_TYPE_F32, TensorShape::from_dims({12})).tensor;
            temperature_ = input(GGML_TYPE_F32, TensorShape::from_dims({1})).tensor;
            rank_ = input(GGML_TYPE_I32, TensorShape::from_dims({1})).tensor;
        }
        const auto & style_weight = weights.at("condition.style.mulan_dequantizer.weight");
        auto embedded_style = modules::EmbeddingModule({style_weight.shape.dims[0], 768}).build(ctx, style, style_weight);
        embedded_style = modules::ReduceSumModule({0}).build(ctx, embedded_style);
        embedded_style = modules::ReshapeModule({TensorShape::from_dims({1, 768})})
            .build(ctx, core::ensure_backend_addressable_layout(ctx, embedded_style));
        embedded_style = weights.linear(ctx, embedded_style, "condition.style.depth_input_adapter");
        const auto & control_weight = weights.at("condition.controls.weight");
        auto embedded_control = modules::EmbeddingModule({control_weight.shape.dims[0], config.encoder_dim}).build(ctx, controls, control_weight);
        embedded_control = modules::ReduceMeanModule({0}).build(ctx, embedded_control);
        embedded_control = modules::ReshapeModule({TensorShape::from_dims({1, config.encoder_dim})})
            .build(ctx, core::ensure_backend_addressable_layout(ctx, embedded_control));
        auto encoded = modules::ScaleBiasModule({0.5F, 0.0F})
            .build(ctx, modules::AddModule().build(ctx, embedded_style, embedded_control));
        for (int64_t i = 0; i < config.encoder_layers; ++i) {
            const auto name = "encoder." + std::to_string(i);
            encoded = attention(ctx, encoded, name + ".self", config.encoder_heads, positions, true);
            encoded = weights.feed_forward(ctx, encoded, name);
        }
        encoded = weights.norm(ctx, encoded, "condition.encoder_ln", true);
        const auto & token_weight = weights.at("token_embedding.weight");
        auto x = modules::EmbeddingModule({token_weight.shape.dims[0], config.temporal_dim}).build(ctx, previous, token_weight);
        x = modules::ScaleBiasModule({std::sqrt(static_cast<float>(config.temporal_dim)), 0.0F}).build(ctx, x);
        x = modules::ReduceMeanModule({0}).build(ctx, x);
        x = modules::ReshapeModule({TensorShape::from_dims({1, config.temporal_dim})})
            .build(ctx, core::ensure_backend_addressable_layout(ctx, x));
        for (int64_t i = 0; i < config.temporal_layers; ++i) {
            const auto name = "temporal." + std::to_string(i);
            x = attention(ctx, x, name + ".self", config.temporal_heads, positions, true);
            x = attention(ctx, x, name + ".cross", config.temporal_heads, positions, true, encoded);
            x = weights.feed_forward(ctx, x, name);
        }
        std::vector<TensorValue> depth_keys(static_cast<size_t>(config.depth_layers));
        std::vector<TensorValue> depth_values(depth_keys.size());
        TensorValue codes;
        auto depth_input = x;
        for (int64_t step = 0; step < 12; ++step) {
            x = weights.linear(ctx, depth_input, "depth.depth_input_adapter");
            const auto position = core::ensure_backend_addressable_layout(ctx,
                modules::SliceModule({0, step, 1}).build(ctx, depth_positions));
            for (int64_t i = 0; i < config.depth_layers; ++i) {
                const auto name = "depth." + std::to_string(i);
                const size_t layer = static_cast<size_t>(i);
                x = attention(ctx, x, name + ".self", config.depth_heads, position, false, {}, depth_keys[layer], depth_values[layer]);
                depth_keys[layer] = last_key_; depth_values[layer] = last_value_;
                x = weights.feed_forward(ctx, x, name);
            }
            x = weights.norm(ctx, x, "depth.final_ln", true);
            const int64_t offset = 6 + step * 1024;
            const modules::LinearWeights head{
                modules::SliceModule({0, offset, 1024}).build(ctx, weights.at("depth.to_logits.weight")),
                modules::SliceModule({0, offset, 1024}).build(ctx, weights.at("depth.to_logits.bias"))};
            auto logits = modules::LinearModule({config.depth_dim, 1024, true, GGML_PREC_F32}).build(ctx, x, head);
            logits = modules::ScaleBiasModule({1.0F / 30.0F, 0.0F}).build(ctx, logits);
            logits = modules::TanhModule().build(ctx, logits);
            logits = modules::ScaleBiasModule({30.0F, 0.0F}).build(ctx, logits);
            auto * c = ctx.ggml;
            auto code = core::wrap_tensor(greedy ? ggml_argmax(c, logits.tensor) : sample(ctx, logits.tensor, step),
                                         TensorShape::from_dims({1}), GGML_TYPE_I32);
            auto float_code = core::wrap_tensor(ggml_cast(c, code.tensor, GGML_TYPE_F32), code.shape);
            codes = codes.valid() ? modules::ConcatModule({0}).build(ctx, codes, float_code) : float_code;
            if (step + 1 == 12) break;
            auto shifted = modules::ScaleBiasModule({1.0F, static_cast<float>(offset)}).build(ctx, float_code);
            auto unique = core::wrap_tensor(ggml_cast(c, shifted.tensor, GGML_TYPE_I32), shifted.shape, GGML_TYPE_I32);
            depth_input = modules::EmbeddingModule({token_weight.shape.dims[0], config.temporal_dim}).build(ctx, unique, token_weight);
            depth_input = modules::ScaleBiasModule({std::sqrt(static_cast<float>(config.temporal_dim)), 0.0F}).build(ctx, depth_input);
        }
        output_ = ggml_cast(ctx.ggml, codes.tensor, GGML_TYPE_I32);
        ggml_set_output(output_);
        cache_.set_outputs();
        ggml_build_forward_expand(graph_.graph(), output_);
        cache_.build_forward_expand(graph_.graph());
        graph_.allocate_persistent();
        graph_.allocate();
        debug::timing_log_scalar("magenta_realtime_3.frame.state.buffer_mb", graph_.persistent_bytes() / (1024.0 * 1024.0));
        debug::timing_log_scalar("magenta_realtime_3.frame.graph.buffer_mb", graph_.workspace_bytes() / (1024.0 * 1024.0));
    }

    void reset(const SamplingOptions & options) {
        frames_ = 0; codes_.fill(0); graph_.clear_persistent();
        const int32_t positions[12] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
        ggml_backend_tensor_set(depth_positions_, positions, 0, sizeof(positions));
        std::vector<float> weighting(static_cast<size_t>(config_.window + 1));
        for (int64_t i = 0; i <= config_.window; ++i) {
            weighting[static_cast<size_t>(i)] = 1.0F - std::max(0.0F,
                config_.temporal_dropout_rate - std::pow(config_.temporal_dropout_alpha, static_cast<float>(config_.window - i)));
        }
        ggml_backend_tensor_set(distance_weights_, weighting.data(), 0, weighting.size() * sizeof(float));
        if (!greedy_) {
            const float inverse = 1.0F / options.temperature;
            const int32_t rank = options.top_k == 0 ? 1023 : options.top_k - 1;
            ggml_backend_tensor_set(temperature_, &inverse, 0, sizeof(inverse));
            ggml_backend_tensor_set(rank_, &rank, 0, sizeof(rank));
        }
    }

    std::array<int32_t, 12> run(const std::array<int32_t, 12> & style,
                              const std::array<int32_t, 8> & audio,
                              const std::array<int32_t, 4> & controls, std::mt19937 & rng) {
        std::array<int32_t, 12> style_ids, control_ids;
        for (size_t i = 0; i < style.size(); ++i) style_ids[i] = style[i] + 7 + static_cast<int32_t>(i) * 1031;
        for (size_t i = 0; i < audio.size(); ++i) control_ids[i] = audio[i] + 7 + static_cast<int32_t>(i) * 1031;
        int32_t offset = 8 * 1031;
        control_ids[8] = offset + controls[0] + 7; offset += 14;
        control_ids[9] = offset + controls[1] + 6; offset += 32;
        control_ids[10] = offset + controls[2] + 6; offset += 27;
        control_ids[11] = offset + controls[3] + 6;
        const int32_t position = static_cast<int32_t>(frames_);
        ggml_backend_tensor_set(previous_, codes_.data(), 0, sizeof(codes_));
        ggml_backend_tensor_set(style_, style_ids.data(), 0, sizeof(style_ids));
        ggml_backend_tensor_set(controls_, control_ids.data(), 0, sizeof(control_ids));
        ggml_backend_tensor_set(position_, &position, 0, sizeof(position));
        for (int64_t i = 0; i <= config_.window; ++i) mask_values_[static_cast<size_t>(i)] =
            i < config_.window - frames_ ? -std::numeric_limits<float>::infinity() : 0.0F;
        ggml_backend_tensor_set(mask_, mask_values_.data(), 0, mask_values_.size() * sizeof(float));
        if (!greedy_) {
            std::array<float, 12> uniforms;
            for (auto & value : uniforms) value = std::generate_canonical<float, 24>(rng);
            ggml_backend_tensor_set(uniforms_, uniforms.data(), 0, sizeof(uniforms));
        }
        graph_.compute(); cache_.commit_outputs(execution_.backend());
        std::array<int32_t, 12> result;
        ggml_backend_tensor_get(output_, result.data(), 0, sizeof(result));
        for (size_t i = 0; i < result.size(); ++i) codes_[i] = 6 + static_cast<int32_t>(i) * 1024 + result[i];
        ++frames_;
        return result;
    }
private:
    TensorValue heads(core::ModuleBuildContext & ctx, TensorValue x, int64_t count) {
        x = modules::ReshapeModule({TensorShape::from_dims({1, 1, count, 128})})
            .build(ctx, core::ensure_backend_addressable_layout(ctx, x));
        return x;
    }

    TensorValue attention(core::ModuleBuildContext & ctx, const TensorValue & residual, const std::string & name,
                          int64_t count, const TensorValue & position, bool streaming,
                          const TensorValue & memory = {}, const TensorValue & prefix_key = {}, const TensorValue & prefix_value = {}) {
        const auto normalized = weights_.norm(ctx, residual, name + ".pre_norm");
        TensorValue q, k, v;
        if (memory.valid()) {
            q = heads(ctx, weights_.linear(ctx, normalized, name + ".q"), count);
            k = heads(ctx, weights_.linear(ctx, memory, name + ".k"), count);
            v = heads(ctx, weights_.linear(ctx, memory, name + ".v"), count);
        } else {
            const auto qkv = weights_.linear(ctx, normalized, name + ".qkv");
            const int64_t width = count * 128;
            q = heads(ctx, modules::SliceModule({1, 0, width}).build(ctx, qkv), count);
            k = heads(ctx, modules::SliceModule({1, width, width}).build(ctx, qkv), count);
            v = heads(ctx, modules::SliceModule({1, width * 2, width}).build(ctx, qkv), count);
        }
        const modules::RoPEModule rope({128, GGML_ROPE_TYPE_NEOX, 10000.0F});
        q = rope.build(ctx, q, position); k = rope.build(ctx, k, position);
        const modules::TransposeModule split({{0, 2, 1, 3}, 4});
        q = split.build(ctx, q); k = split.build(ctx, k); v = split.build(ctx, v);
        if (streaming) {
            auto & inputs = graph_.persistent_build_context();
            const auto shape = TensorShape::from_dims({1, count, config_.window, 128});
            const auto key_cache = core::make_tensor(inputs, GGML_TYPE_F32, shape);
            const auto value_cache = core::make_tensor(inputs, GGML_TYPE_F32, shape);
            ggml_set_input(key_cache.tensor); ggml_set_input(value_cache.tensor);
            const auto state = modules::StreamingFrameAttentionCacheModule({config_.window}).build(ctx, key_cache, value_cache, k, v);
            cache_.add_layer(key_cache.tensor, value_cache.tensor, state.next_key_cache.tensor, state.next_value_cache.tensor);
            k = state.key_context; v = state.value_context;
        } else if (prefix_key.valid()) {
            k = modules::ConcatModule({2}).build(ctx, prefix_key, k);
            v = modules::ConcatModule({2}).build(ctx, prefix_value, v);
        }
        last_key_ = k; last_value_ = v;
        if (name.rfind("temporal.", 0) == 0 && !memory.valid()) {
            const auto weighting = core::wrap_tensor(distance_weights_, TensorShape::from_dims({1, 1, config_.window + 1, 1}));
            // Upstream applies deterministic distance weights after softmax,
            // without renormalization. Scaling V is the same linear operation.
            v = modules::MulModule().build(ctx, v, modules::RepeatModule({v.shape}).build(ctx, weighting));
        }
        k = core::wrap_tensor(ggml_cast(ctx.ggml, k.tensor, GGML_TYPE_F16), k.shape, GGML_TYPE_F16);
        v = core::wrap_tensor(ggml_cast(ctx.ggml, v.tensor, GGML_TYPE_F16), v.shape, GGML_TYPE_F16);
        std::optional<TensorValue> mask;
        if (streaming) {
            mask = core::wrap_tensor(mask_, TensorShape::from_dims({config_.window + 1}), GGML_TYPE_F32);
            mask = core::wrap_tensor(ggml_cast(ctx.ggml, mask->tensor, GGML_TYPE_F16), mask->shape, GGML_TYPE_F16);
        }
        std::optional<TensorValue> sink;
        if (streaming) sink = weights_.at(name + ".sink_scalars");
        auto context = modules::ScaledDotProductAttentionModule({128,
            modules::ScaledDotProductAttentionLowering::Flash})
            .build(ctx, q, k, v, mask, std::nullopt, sink);
        context = modules::ReshapeModule({TensorShape::from_dims({1, count * 128})})
            .build(ctx, core::ensure_backend_addressable_layout(ctx, context));
        context = weights_.linear(ctx, context, name + ".o");
        return modules::AddModule().build(ctx, residual, weights_.norm(ctx, context, name + ".post_norm"));
    }

    ggml_tensor * sample(core::ModuleBuildContext & ctx, ggml_tensor * logits, int64_t step) {
        auto * c = ctx.ggml;
        logits = ggml_reshape_1d(c, logits, 1024);
        auto * order = ggml_argsort(c, logits, GGML_SORT_ORDER_DESC);
        auto * sorted = ggml_reshape_1d(c, ggml_get_rows(c, ggml_reshape_2d(c, logits, 1, 1024), order), 1024);
        auto * threshold = ggml_get_rows(c, ggml_reshape_2d(c, sorted, 1, 1024), rank_);
        auto * keep = ggml_scale_bias(c, ggml_step(c, ggml_sub(c, ggml_repeat(c, threshold, sorted), sorted)), -1.0F, 1.0F);
        auto * probability = ggml_mul(c, ggml_soft_max(c, ggml_mul(c, sorted, temperature_)), keep);
        auto * cdf = ggml_cumsum(c, probability);
        auto * total = ggml_view_1d(c, cdf, 1, 1023 * sizeof(float));
        auto * uniform = ggml_view_1d(c, uniforms_, 1, static_cast<size_t>(step) * sizeof(float));
        auto * selected = ggml_cast(c, ggml_sum(c, ggml_step(c, ggml_sub(c, ggml_repeat(c, ggml_mul(c, total, uniform), cdf), cdf))), GGML_TYPE_I32);
        return ggml_cast(c, ggml_get_rows(c, ggml_reshape_2d(c, ggml_cast(c, order, GGML_TYPE_F32), 1, 1024), selected), GGML_TYPE_I32);
    }

    core::ExecutionContext & execution_;
    const FrameWeights & weights_;
    const MagentaConfig & config_;
    bool greedy_;
    core::PreparedGraph graph_;
    modules::StreamingFrameAttentionCache cache_;
    ggml_tensor * previous_ = nullptr, *style_ = nullptr, *controls_ = nullptr;
    ggml_tensor * position_ = nullptr, *depth_positions_ = nullptr, *mask_ = nullptr;
    ggml_tensor * distance_weights_ = nullptr;
    ggml_tensor * uniforms_ = nullptr, *temperature_ = nullptr, *rank_ = nullptr, *output_ = nullptr;
    TensorValue last_key_, last_value_;
    std::vector<float> mask_values_;
    std::array<int32_t, 12> codes_{};
    int64_t frames_ = 0;
};
}  // namespace

class AccompanimentRuntime::Impl {
public:
    Impl(core::ExecutionContext & execution, std::shared_ptr<const MagentaAssets> assets,
         engine::assets::TensorStorageType storage)
        : execution(execution), assets(std::move(assets)), weights(execution, *this->assets, storage) {}
    core::ExecutionContext & execution;
    std::shared_ptr<const MagentaAssets> assets;
    FrameWeights weights;
    std::array<std::unique_ptr<FrameGraph>, 2> graphs;
    FrameGraph * current = nullptr;
    std::mt19937 rng;
};

AccompanimentRuntime::AccompanimentRuntime(core::ExecutionContext & execution,
    std::shared_ptr<const MagentaAssets> assets, engine::assets::TensorStorageType storage)
    : impl_(std::make_unique<Impl>(execution, std::move(assets), storage)) {}
AccompanimentRuntime::~AccompanimentRuntime() = default;
void AccompanimentRuntime::reset(const SamplingOptions & options) {
    auto & p = *impl_; p.rng.seed(options.seed);
    const size_t mode = options.temperature <= 0 ? 0 : 1;
    if (!p.graphs[mode]) p.graphs[mode] = std::make_unique<FrameGraph>(p.execution, p.weights, p.assets->config, mode == 0);
    p.current = p.graphs[mode].get(); p.current->reset(options);
}
std::array<int32_t, 12> AccompanimentRuntime::step(const std::array<int32_t, 12> & style,
    const std::array<int32_t, 8> & audio, const std::array<int32_t, 4> & controls) {
    if (!impl_->current) throw std::runtime_error("Magenta RealTime 3 requires stream reset before generation");
    return impl_->current->run(style, audio, controls, impl_->rng);
}
}  // namespace engine::models::magenta_realtime_3
