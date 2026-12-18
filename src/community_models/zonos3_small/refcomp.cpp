#include "engine/community_models/zonos3_small/refcomp.h"

#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/attention/scaled_dot_product_attention.h"
#include "engine/framework/modules/feed_forward_modules.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/positional_modules.h"
#include "engine/framework/modules/weight_binding.h"

#include <ggml-backend.h>

#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace engine::models::zonos3::small {
namespace {

using core::TensorValue;

constexpr size_t kGraphNodes = 4096;

// Logical [rows, features] view of a ggml [features, rows] matrix.
TensorValue matrix(ggml_tensor * x) { return core::wrap_tensor(x, core::TensorShape::from_dims({x->ne[1], x->ne[0]})); }

struct EncoderLayerWeights {
    modules::NormWeights attention_norm, ffn_norm;
    TensorValue temp_abs;
    modules::LinearWeights wqkv, wo;
    modules::GatedFeedForwardWeights ffn;  // up_gate_proj: w13, rows [u, g] (u * silu(g)); down_proj: w2
};

}  // namespace

class Refcomp::Impl {
public:
    Impl(std::shared_ptr<const assets::TensorSource> source, const RefcompHparams & hparams,
         core::ExecutionContext & execution)
        : source_(std::move(source)), hp_(hparams), execution_(execution) {
        load_weights();
    }

    ~Impl() { graph_.reset(); }

    std::vector<float> encode(const std::vector<float> & latents, int x) {
        const auto width = static_cast<size_t>(hp_.latent_dim);
        if (latents.empty() || latents.size() % width != 0) {
            throw std::runtime_error("zonos3_small: refcomp latents must be [frames >= 1, " + std::to_string(width) + "]");
        }
        if (x < 1 || x > hp_.max_x) {
            throw std::runtime_error("zonos3_small: refcomp x must be 1.." + std::to_string(hp_.max_x));
        }
        const int frames = static_cast<int>(latents.size() / width);
        if (!graph_ || frames_ != frames || x_ != x) build_graph(frames, x);
        ggml_backend_tensor_set(latents_, latents.data(), 0, latents.size() * sizeof(float));
        graph_->compute();
        std::vector<float> out(static_cast<size_t>(ggml_nelements(output_)));
        ggml_backend_tensor_get(output_, out.data(), 0, out.size() * sizeof(float));
        return out;
    }

private:
    void load_weights() {
        const auto & source = *source_;
        store_ = std::make_unique<core::BackendWeightStore>(execution_.backend(), execution_.backend_type(),
                                                            "zonos3_small.refcomp.weights", 4 * 1024 * 1024);
        size_t loaded = 0;
        auto norm = [&](const std::string & prefix, int64_t size) {
            ++loaded;
            return modules::binding::norm_weight_from_source(*store_, source, prefix, size);
        };
        // Encoder and projector matrices keep their GGUF type (F16 copies of the BF16 checkpoint); biases are F32.
        auto projection = [&](const std::string & prefix, int64_t out, int64_t in, bool bias = false) {
            loaded += bias ? 2 : 1;
            return modules::binding::linear_from_source(*store_, source, prefix, assets::TensorStorageType::Native, out, in, bias);
        };
        const int64_t latent = hp_.latent_dim, dim = hp_.enc_dim, heads = dim / hp_.enc_head_dim;
        in_norm_ = norm("enc.in_norm", latent);
        w_in_ = projection("enc.w_in", dim, latent);
        for (int i = 0; i < hp_.enc_layers; ++i) {
            const std::string p = "enc.layers." + std::to_string(i) + ".";
            EncoderLayerWeights w;
            w.attention_norm = norm(p + "attention_norm", dim);
            w.ffn_norm = norm(p + "ffn_norm", dim);
            w.temp_abs = store_->load_f32_tensor(source, p + "temp_abs", {heads});
            ++loaded;
            w.wqkv = projection(p + "wqkv", 3 * dim, dim);
            w.wo = projection(p + "wo", dim, dim);
            w.ffn.up_gate_proj = projection(p + "w13", 2 * static_cast<int64_t>(hp_.enc_ff), dim);
            w.ffn.down_proj = projection(p + "w2", dim, hp_.enc_ff);
            layers_.push_back(std::move(w));
        }
        out_norm_ = norm("enc.out_norm", dim);
        proj1_ = projection("enc.proj1", hp_.out_dim, static_cast<int64_t>(hp_.max_x) * dim);
        proj2_ = projection("enc.proj2", hp_.out_dim, hp_.out_dim);
        proj_ = projection("proj", hp_.out_dim, static_cast<int64_t>(hp_.max_x) * latent, true);
        if (source.tensors().size() != loaded) {
            throw std::runtime_error("zonos3_small: refcomp GGUF: tensor count does not match its metadata");
        }
        store_->upload();
        source_->release_storage();
    }

    ggml_tensor * linear(core::ModuleBuildContext & ctx, ggml_tensor * x, const modules::LinearWeights & w) const {
        return modules::LinearModule({w.weight.shape.dims[1], w.weight.shape.dims[0], w.bias.has_value(), GGML_PREC_F32})
            .build(ctx, matrix(x), w).tensor;
    }

    ggml_tensor * rms_norm(core::ModuleBuildContext & ctx, ggml_tensor * x, const modules::NormWeights & w) const {
        return modules::RMSNormModule({w.weight->shape.dims[0], hp_.norm_eps, true, false}).build(ctx, matrix(x), w).tensor;
    }

    ggml_tensor * encoder_layer(core::ModuleBuildContext & ctx, ggml_tensor * h, const EncoderLayerWeights & w) const {
        auto * g = ctx.ggml;
        const int64_t hd = hp_.enc_head_dim, dim = hp_.enc_dim, heads = dim / hd, frames = h->ne[1];
        auto * qkv = linear(ctx, rms_norm(ctx, h, w.attention_norm), w.wqkv);
        auto part = [&](int i) {
            return ggml_view_3d(g, qkv, hd, heads, frames, static_cast<size_t>(hd) * qkv->nb[0], qkv->nb[1],
                                static_cast<size_t>(i) * static_cast<size_t>(dim) * qkv->nb[0]);
        };
        auto * q = ggml_mul(g, ggml_rms_norm(g, part(0), hp_.qk_norm_eps), ggml_reshape_3d(g, w.temp_abs.tensor, 1, heads, 1));
        auto * k = ggml_rms_norm(g, part(1), hp_.qk_norm_eps);
        auto * v = part(2);
        const modules::RoPEModule rope({hd, GGML_ROPE_TYPE_NORMAL, hp_.rope_freq_base});
        const auto positions = core::wrap_tensor(positions_, core::TensorShape::from_dims({frames}), GGML_TYPE_I32);
        const auto per_frame = core::TensorShape::from_dims({1, frames, heads, hd});
        q = rope.build(ctx, core::wrap_tensor(q, per_frame), positions).tensor;
        k = rope.build(ctx, core::wrap_tensor(k, per_frame), positions).tensor;
        // [hd, F, heads] views as logical [1, heads, F, hd]; the flash output is [hd, heads, F].
        auto heads_major = [&](ggml_tensor * t) {
            return core::wrap_tensor(ggml_permute(g, t, 0, 2, 1, 3), core::TensorShape::from_dims({1, heads, frames, hd}));
        };
        modules::ScaledDotProductAttentionConfig attention;
        attention.head_dim = hd;
        attention.lowering = modules::ScaledDotProductAttentionLowering::Flash;
        auto * o = modules::ScaledDotProductAttentionModule(attention)
                       .build(ctx, heads_major(q), heads_major(k), heads_major(v)).tensor;
        h = ggml_add(g, h, linear(ctx, ggml_reshape_2d(g, o, dim, frames), w.wo));

        modules::GatedFeedForwardConfig ffn;
        ffn.hidden_size = dim;
        ffn.intermediate_size = hp_.enc_ff;
        ffn.use_bias = false;
        ffn.activation = modules::GatedFeedForwardActivation::Silu;
        ffn.projection_precision = GGML_PREC_F32;
        ffn.fused_swiglu = true;
        auto * f = modules::GatedFeedForwardModule(ffn).build(ctx, matrix(rms_norm(ctx, h, w.ffn_norm)), w.ffn).tensor;
        return ggml_add(g, h, f);
    }

    // [features, F] frames -> [x * features, ceil(F / x)] rows (zero frames past the end); the matching x * features
    // leading columns of a [out, max_x * features] projection. Slots x..max_x-1 are zero, so they drop out.
    ggml_tensor * group(core::ModuleBuildContext & ctx, ggml_tensor * frames, int x) const {
        const int64_t rows = (frames->ne[1] + x - 1) / x;
        auto * padded = rows * x == frames->ne[1] ? frames : ggml_pad(ctx.ggml, frames, 0, static_cast<int>(rows * x - frames->ne[1]), 0, 0);
        return ggml_reshape_2d(ctx.ggml, padded, frames->ne[0] * x, rows);
    }

    modules::LinearWeights leading_columns(core::ModuleBuildContext & ctx, const modules::LinearWeights & w, int x,
                                           int64_t features) const {
        if (x == hp_.max_x) return w;
        const int64_t in = features * x;
        const auto & weight = w.weight;
        auto * view = ggml_view_2d(ctx.ggml, weight.tensor, in, weight.tensor->ne[1], weight.tensor->nb[1], 0);
        return {core::wrap_tensor(ggml_cont(ctx.ggml, view), core::TensorShape::from_dims({weight.shape.dims[0], in}), weight.type),
                w.bias};
    }

    void build_graph(int frames, int x) {
        graph_.reset();
        frames_ = 0;
        const size_t metadata = ggml_graph_overhead_custom(kGraphNodes, false) + kGraphNodes * ggml_tensor_overhead();
        graph_ = std::make_unique<core::PreparedGraph>(execution_, core::PreparedGraphConfig{
            "zonos3_small.refcomp", metadata, kGraphNodes, 4 * ggml_tensor_overhead()});
        auto * pg = graph_->persistent_build_context().ggml;
        latents_ = ggml_new_tensor_2d(pg, GGML_TYPE_F32, hp_.latent_dim, frames);
        positions_ = ggml_new_tensor_1d(pg, GGML_TYPE_I32, frames);
        ggml_set_input(latents_);
        ggml_set_input(positions_);
        graph_->allocate_persistent();
        std::vector<int32_t> positions(static_cast<size_t>(frames));
        std::iota(positions.begin(), positions.end(), 0);
        ggml_backend_tensor_set(positions_, positions.data(), 0, positions.size() * sizeof(int32_t));

        auto & ctx = graph_->build_context();
        auto * g = ctx.ggml;
        // The latents enter rounded to BF16, as in training.
        auto * z = modules::Bf16RoundModule().build(ctx, matrix(latents_)).tensor;
        auto * h = linear(ctx, rms_norm(ctx, z, in_norm_), w_in_);
        for (const auto & layer : layers_) h = encoder_layer(ctx, h, layer);
        h = rms_norm(ctx, h, out_norm_);
        auto * rows = linear(ctx, group(ctx, z, x), leading_columns(ctx, proj_, x, hp_.latent_dim));
        auto * encoded = modules::GeluModule()
                             .build(ctx, matrix(linear(ctx, group(ctx, h, x), leading_columns(ctx, proj1_, x, hp_.enc_dim))))
                             .tensor;
        output_ = ggml_add(g, rows, linear(ctx, encoded, proj2_));
        ggml_set_output(output_);
        ggml_build_forward_expand(graph_->graph(), output_);
        graph_->allocate();
        frames_ = frames;
        x_ = x;
    }

    std::shared_ptr<const assets::TensorSource> source_;
    RefcompHparams hp_;
    core::ExecutionContext & execution_;
    std::unique_ptr<core::BackendWeightStore> store_;
    modules::NormWeights in_norm_, out_norm_;
    modules::LinearWeights w_in_, proj1_, proj2_, proj_;
    std::vector<EncoderLayerWeights> layers_;

    // One graph for the last (frames, x); another segment shape rebuilds it.
    std::unique_ptr<core::PreparedGraph> graph_;
    int frames_ = 0;
    int x_ = 0;
    ggml_tensor * latents_ = nullptr;
    ggml_tensor * positions_ = nullptr;
    ggml_tensor * output_ = nullptr;
};

Refcomp::Refcomp(std::shared_ptr<const assets::TensorSource> source, const RefcompHparams & hparams,
                 core::ExecutionContext & execution)
    : impl_(std::make_unique<Impl>(std::move(source), hparams, execution)) {}

Refcomp::~Refcomp() = default;

std::vector<float> Refcomp::encode(const std::vector<float> & latents, int x) { return impl_->encode(latents, x); }

}  // namespace engine::models::zonos3::small
