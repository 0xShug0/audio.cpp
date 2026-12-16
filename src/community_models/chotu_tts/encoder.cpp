#include "engine/community_models/chotu_tts/encoder.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/feed_forward_modules.h"
#include "engine/framework/modules/attention/scaled_dot_product_attention.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace engine::community_models::chotu_tts {
namespace {
constexpr int width = 96, heads = 4, dim = 24, window = 60, sinks = 2;
constexpr int iterations = 4;
constexpr int cache_size = heads * window * dim;
using core::TensorValue;
using core::TensorShape;
TensorValue wrap(ggml_tensor * t, std::initializer_list<int64_t> shape) {
    return core::wrap_tensor(t, TensorShape::from_dims(shape));
}
void finite(const std::vector<float> & values) {
    if (!std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); }))
        throw std::invalid_argument("Chotu input contains nonfinite values");
}
}

class Encoder::Impl {
public:
    Impl(const assets::TensorSource & source, const core::ExecutionContext & execution)
        : weights_(execution.backend(), execution.backend_type(), "chotu.encoder.weights", 64 * 1024),
          graph_(execution, {"chotu.encoder", 2 * 1024 * 1024, 4096}) {
        auto load = [&](const std::string & name, std::initializer_list<int64_t> shape) {
            return weights_.load_f32_tensor(source, name, shape).tensor;
        };
        embedding_ = load("pred.emb.weight", {179, width});
        n1w_ = load("pred.encoder.norm1.weight", {width});
        n1b_ = load("pred.encoder.norm1.bias", {width});
        n2w_ = load("pred.encoder.norm2.weight", {width});
        n2b_ = load("pred.encoder.norm2.bias", {width});
        for (int layer = 0; layer < iterations; ++layer) {
            const auto prefix = "pred.encoder.loop" + std::to_string(layer);
            loop_[layer] = load(prefix + ".embedding", {1, 1, width});
            sink_k_[layer] = load(prefix + ".sink_k", {1, heads, sinks, dim});
            sink_v_[layer] = load(prefix + ".sink_v", {1, heads, sinks, dim});
        }
        auto linear = [&](const std::string & prefix, int in, int out) {
            modules::LinearWeights result;
            result.weight = weights_.load_f32_tensor(source, prefix + ".weight", {out, in});
            result.bias = weights_.load_f32_tensor(source, prefix + ".bias", {out});
            return result;
        };
        qkv_w_ = linear("pred.encoder.qkv", width, 3 * width);
        out_w_ = linear("pred.encoder.out_proj", width, width);
        ffn_w_.up_gate_proj = linear("pred.encoder.ffn.w_gate_up", width, 4 * width);
        ffn_w_.down_proj = linear("pred.encoder.ffn.w_down", 2 * width, width);
        duration_in_ = linear("pred.dur_head.0", width, 32);
        duration_out_ = linear("pred.dur_head.2", 32, 1);
        frequencies_ = source.require_f32("pred.encoder.rope_frequencies", {1, dim / 2});
        finite(frequencies_);
        weights_.upload();
    }

    void reset() { graph_.reset(); length_ = 0; trace_.clear(); }
    size_t graph_builds() const { return builds_; }

    void build(int64_t length) {
        reset();
        auto context = graph_.build_context();
        auto * ctx = context.ggml;
        const auto all = sinks + window + length;
        const auto input = [&](ggml_type type, int64_t n0, int64_t n1 = 1, int64_t n2 = 1) {
            auto * value = ggml_new_tensor_3d(ctx, type, n0, n1, n2);
            ggml_set_input(value);
            return value;
        };
        ids_ = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, length);
        ggml_set_input(ids_);
        voice_ = input(GGML_TYPE_F32, width);
        for (int layer = 0; layer < iterations; ++layer) {
            old_k_[layer] = input(GGML_TYPE_F32, dim, window, heads);
            old_v_[layer] = input(GGML_TYPE_F32, dim, window, heads);
        }
        cos_ = input(GGML_TYPE_F32, dim / 2, length);
        sin_ = input(GGML_TYPE_F32, dim / 2, length);
        mask_ = input(GGML_TYPE_F32, all, length);
        auto * x = ggml_add(ctx, ggml_get_rows(ctx, embedding_, ids_), voice_);
        trace_["embedding"] = x;
        const auto norm = [&](ggml_tensor * v, ggml_tensor * w, ggml_tensor * b) {
            return ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, v, 1.0e-5F), w), b);
        };
        const auto linear = [&](ggml_tensor * v, const modules::LinearWeights & w, int in, int out) {
            modules::LinearConfig config{in, out, true, GGML_PREC_F32};
            return modules::LinearModule(config).build(context, wrap(v, {1, length, in}), w).tensor;
        };
        for (int layer = 0; layer < iterations; ++layer) {
            const auto prefix = "loop" + std::to_string(layer) + "_";
            auto * normalized = norm(ggml_add(ctx, x, loop_[layer]), n1w_, n1b_);
            trace_[prefix + "norm1"] = normalized;
            // Linear returns a reshape view. Give the trace its own storage so the
            // allocator cannot recycle the underlying projection after its consumers.
            auto * qkv = ggml_cont(ctx, linear(normalized, qkv_w_, width, 3 * width));
            trace_[prefix + "qkv"] = qkv;
            const auto split = [&](int part) {
                auto * v = ggml_cont(ctx, ggml_view_2d(ctx, qkv, width, length, qkv->nb[1], part * width * sizeof(float)));
                v = ggml_reshape_3d(ctx, v, dim, heads, length);
                return ggml_cont(ctx, ggml_permute(ctx, v, 0, 2, 1, 3));
            };
            const auto rotate = [&](ggml_tensor * v) {
                auto * a = ggml_view_3d(ctx, v, dim / 2, length, heads, v->nb[1], v->nb[2], 0);
                auto * b = ggml_view_3d(ctx, v, dim / 2, length, heads, v->nb[1], v->nb[2], dim / 2 * sizeof(float));
                return ggml_concat(ctx, ggml_sub(ctx, ggml_mul(ctx, a, cos_), ggml_mul(ctx, b, sin_)),
                    ggml_add(ctx, ggml_mul(ctx, a, sin_), ggml_mul(ctx, b, cos_)), 0);
            };
            auto * q = rotate(split(0));
            auto * k = rotate(split(1));
            auto * v = split(2);
            trace_[prefix + "q_rot"] = q;
            trace_[prefix + "k_rot"] = k;
            trace_[prefix + "v"] = v;
            auto * denominator = ggml_sqrt(ctx, ggml_clamp(ctx, ggml_sum_rows(ctx, ggml_sqr(ctx, v)), 1.0e-12F, INFINITY));
            auto * vn = ggml_div(ctx, v, denominator);
            auto * keys = ggml_concat(ctx, ggml_concat(ctx, sink_k_[layer], old_k_[layer], 1), k, 1);
            auto * values = ggml_concat(ctx, ggml_concat(ctx, sink_v_[layer], old_v_[layer], 1), v, 1);
            modules::ScaledDotProductAttentionConfig attention_config;
            attention_config.head_dim = dim;
            attention_config.scale = 0.20412415266036987F;
            auto attention = modules::ScaledDotProductAttentionModule(attention_config).build(context,
                wrap(q, {1, heads, length, dim}), wrap(keys, {1, heads, all, dim}),
                wrap(values, {1, heads, all, dim}), wrap(mask_, {1, 1, length, all}));
            // XSA removes the component parallel to each current value vector.
            auto * a = ggml_cont(ctx, ggml_permute(ctx, attention.tensor, 0, 2, 1, 3));
            a = ggml_sub(ctx, a, ggml_mul(ctx, vn, ggml_sum_rows(ctx, ggml_mul(ctx, a, vn))));
            trace_[prefix + "attention"] = a;
            auto * merged = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, a, 0, 2, 1, 3)), width, length);
            auto * residual = ggml_add(ctx, x, linear(merged, out_w_, width, width));
            modules::GatedFeedForwardConfig config;
            config.hidden_size = width;
            config.intermediate_size = 2 * width;
            config.use_bias = true;
            config.activation = modules::GatedFeedForwardActivation::Silu;
            config.packed_gate_first = true;
            config.projection_precision = GGML_PREC_F32;
            auto ffn = modules::GatedFeedForwardModule(config).build(context,
                wrap(norm(residual, n2w_, n2b_), {1, length, width}), ffn_w_);
            x = ggml_add(ctx, residual, ffn.tensor);
            trace_[layer == iterations - 1 ? "output" : prefix + "output"] = x;
        }
        // The trace owns storage rather than LinearModule's final reshape view.
        trace_["duration_logits"] = ggml_cont(ctx,
            linear(ggml_silu(ctx, linear(x, duration_in_, width, 32)), duration_out_, 32, 1));
        for (auto & item : trace_) {
            ggml_set_output(item.second); // Preserve intermediate buffers for validation.
            ggml_build_forward_expand(graph_.graph(), item.second);
        }
        graph_.allocate();
        length_ = length;
        ++builds_;
    }

    EncoderResult run(const EncoderInput & in) {
        if (in.ids.empty() || in.ids.size() > 1024 || in.voice.size() != 224 || in.kv.size() != iterations * 2 * cache_size ||
            in.commit <= 0 || in.commit > static_cast<int64_t>(in.ids.size()) || in.position < 0 || in.position > 1000000)
            throw std::invalid_argument("invalid Chotu encoder input shape, position or commit");
        for (const auto id : in.ids) if (id < 0 || id >= 179) throw std::invalid_argument("invalid Chotu phoneme ID");
        finite(in.voice);
        finite(in.kv);
        const auto length = static_cast<int64_t>(in.ids.size());
        if (length_ != length) build(length);
        const auto upload = [](ggml_tensor * tensor, const void * data) {
            ggml_backend_tensor_set(tensor, data, 0, ggml_nbytes(tensor));
        };
        upload(ids_, in.ids.data());
        upload(voice_, in.voice.data());
        for (int layer = 0; layer < iterations; ++layer) {
            upload(old_k_[layer], in.kv.data() + layer * 2 * cache_size);
            upload(old_v_[layer], in.kv.data() + (layer * 2 + 1) * cache_size);
        }
        std::vector<float> cos(length * dim / 2), sin(cos.size()), mask((sinks + window + length) * length);
        for (int64_t t = 0; t < length; ++t) {
            for (int j = 0; j < dim / 2; ++j) {
                const float angle = static_cast<float>(in.position + t) * frequencies_[j];
                cos[t * dim / 2 + j] = std::cos(angle);
                sin[t * dim / 2 + j] = std::sin(angle);
            }
            for (int64_t s = 0; s < sinks + window + length; ++s) {
                const auto p = in.position + s - sinks - window;
                const bool valid = s < sinks || (p >= 0 && p >= in.position + t - window + 1 && p <= in.position + t + 2);
                mask[t * (sinks + window + length) + s] = valid ? 0.0F : -1.0e9F;
            }
        }
        upload(cos_, cos.data()); upload(sin_, sin.data()); upload(mask_, mask.data());
        graph_.compute();
        EncoderResult result;
        result.position = in.position + in.commit;
        for (const auto & item : trace_) {
            auto & values = result.tensors[item.first];
            values.resize(ggml_nelements(item.second));
            ggml_backend_tensor_get(item.second, values.data(), 0, ggml_nbytes(item.second));
            finite(values);
        }
        auto & next = result.tensors["new_kv"];
        next.resize(iterations * 2 * cache_size);
        // Commit only the requested prefix, retaining the newest 60 slots.
        for (int layer = 0; layer < iterations; ++layer) for (int kind = 0; kind < 2; ++kind) {
            const auto prefix = "loop" + std::to_string(layer) + "_";
            const auto & current = result.tensors.at(prefix + (kind == 0 ? "k_rot" : "v"));
            const auto base = (layer * 2 + kind) * cache_size;
            for (int h = 0; h < heads; ++h) for (int t = 0; t < window; ++t) {
                const auto offset = in.commit + t;
                const float * src = offset < window ?
                    in.kv.data() + base + (h * window + offset) * dim :
                    current.data() + (h * length + offset - window) * dim;
                std::copy_n(src, dim, next.data() + base + (h * window + t) * dim);
            }
        }
        for (float log_duration : result.tensors.at("duration_logits")) {
            const float duration = std::exp(std::clamp(log_duration, 0.0F, 4.5F));
            // ONNX Round is ties-to-even, independent of the process rounding mode.
            const auto lower = static_cast<int64_t>(std::floor(duration));
            const float fraction = duration - static_cast<float>(lower);
            const auto rounded = lower + (fraction > 0.5F || (fraction == 0.5F && lower % 2 != 0));
            result.durations.push_back(std::max<int64_t>(1, rounded));
            if (static_cast<int64_t>(result.durations.size()) <= in.commit)
                result.committed_frames += result.durations.back();
        }
        return result;
    }
private:
    core::BackendWeightStore weights_;
    core::PreparedGraph graph_;
    modules::LinearWeights qkv_w_, out_w_, duration_in_, duration_out_;
    modules::GatedFeedForwardWeights ffn_w_;
    ggml_tensor * embedding_, * n1w_, * n1b_, * n2w_, * n2b_;
    std::array<ggml_tensor *, iterations> loop_{}, sink_k_{}, sink_v_{}, old_k_{}, old_v_{};
    ggml_tensor * ids_ = nullptr, * voice_ = nullptr;
    ggml_tensor * cos_ = nullptr, * sin_ = nullptr, * mask_ = nullptr;
    std::map<std::string, ggml_tensor *> trace_;
    std::vector<float> frequencies_;
    int64_t length_ = 0;
    size_t builds_ = 0;
};

Encoder::Encoder(const assets::TensorSource & source, const core::ExecutionContext & execution)
    : impl_(std::make_unique<Impl>(source, execution)) {}
Encoder::~Encoder() = default;
EncoderResult Encoder::run(const EncoderInput & input) { return impl_->run(input); }
void Encoder::reset() { impl_->reset(); }
size_t Encoder::graph_builds() const { return impl_->graph_builds(); }
} // namespace engine::community_models::chotu_tts
