#include "engine/community_models/overtone/network.h"

#include "engine/community_models/overtone/config.h"

#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/unet.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/attention/scaled_dot_product_attention.h"
#include "engine/framework/modules/conv_modules.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/positional_modules.h"

#include <ggml-backend.h>
#include <ggml.h>

#include <chrono>
#include <cmath>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace engine::models::overtone {
namespace {

using core::TensorShape;
using core::TensorValue;
using Storage = assets::TensorStorageType;

constexpr float kGroupNormEps = 1.0e-5F; // nn.GroupNorm / nn.LayerNorm default
constexpr float kDiTNormEps = 1.0e-6F;   // Axial DiT norms and head RMSNorms
constexpr float kRopeTheta = 10000.0F;
constexpr int kGraphNodes = 16384;

Storage weight_storage(Storage storage, ggml_backend_t backend) {
    if (storage != Storage::Native) {
        if (storage != Storage::F32 && storage != Storage::F16 && storage != Storage::BF16) {
            throw std::runtime_error("Overtone weights support native, f32, f16 and bf16 storage");
        }
        return storage;
    }
    // BF16 halves weight traffic, but without a native BF16 dot product it runs slower than F32.
    return core::cpu_backend_has_feature(backend, "AVX512_BF16") ? Storage::BF16 : Storage::F32;
}

struct AttentionWeights {
    modules::LinearWeights qkv, proj;
    modules::NormWeights q_norm, k_norm;
};

struct DiTBlockWeights {
    AttentionWeights attn_f, attn_t;
    modules::LinearWeights w12, w3;
    modules::LinearWeights adaln;
};

struct Weights {
    modules::LinearWeights t_mlp0, t_mlp2;
    TensorValue t_freqs; // 1000 * exp(-log(10000) * arange(128) / 128)
    TensorValue one;     // scalar 1 for (1 + scale)
    TensorValue freq_pos;
    modules::Conv2dWeights stem;
    std::vector<modules::UNetResBlock2dWeights> film_res;
    modules::Conv2dWeights down1, down_a, down_b, up_a, up_b, up1, head;
    std::optional<modules::Conv2dWeights> gate_head; // base with the gated residual
    std::vector<DiTBlockWeights> blocks;
    modules::NormWeights head_norm;
    modules::NormWeights bot_norm; // affine LayerNorm after the DiT blocks
};

modules::Conv2dWeights load_conv(core::BackendWeightStore & store, const assets::TensorSource & source,
    const std::string & prefix, int64_t out_c, int64_t in_c, int64_t kh, int64_t kw, Storage storage) {
    return {store.load_tensor(source, prefix + ".weight", storage, {out_c, in_c, kh, kw}),
        store.load_tensor(source, prefix + ".bias", Storage::F32, {out_c})};
}

modules::LinearWeights load_linear(core::BackendWeightStore & store, const assets::TensorSource & source,
    const std::string & prefix, int64_t in_dim, int64_t out_dim, Storage storage, bool bias = true) {
    return {store.load_tensor(source, prefix + ".weight", storage, {out_dim, in_dim}),
        bias ? std::optional<core::TensorValue>(
                    store.load_tensor(source, prefix + ".bias", Storage::F32, {out_dim}))
             : std::nullopt};
}

modules::NormWeights load_norm(core::BackendWeightStore & store, const assets::TensorSource & source,
    const std::string & prefix, int64_t width) {
    return {store.load_tensor(source, prefix + ".weight", Storage::F32, {width}),
        store.load_tensor(source, prefix + ".bias", Storage::F32, {width})};
}

// One FiLM-residual block: weights under `prefix`, `in_c` -> `out_c` channels.
modules::UNetResBlock2dWeights load_film_res(core::BackendWeightStore & store, const assets::TensorSource & source,
    const std::string & prefix, int64_t in_c, int64_t out_c, int64_t t_emb_dim, Storage storage) {
    modules::UNetResBlock2dWeights w;
    w.in_norm = load_norm(store, source, prefix + ".norm1", in_c);
    w.out_norm = load_norm(store, source, prefix + ".norm2", out_c);
    w.in_conv = load_conv(store, source, prefix + ".conv1", out_c, in_c, 3, 3, storage);
    w.out_conv = load_conv(store, source, prefix + ".conv2", out_c, out_c, 3, 3, storage);
    w.projection = load_linear(store, source, prefix + ".film.1", t_emb_dim, 2 * out_c, storage);
    if (in_c != out_c) {
        w.skip = load_conv(store, source, prefix + ".skip", out_c, in_c, 1, 1, storage);
    }
    return w;
}

AttentionWeights load_attention(core::BackendWeightStore & store, const assets::TensorSource & source,
    const std::string & prefix, int64_t dim, int64_t head_dim, Storage storage) {
    AttentionWeights w;
    w.qkv = load_linear(store, source, prefix + ".qkv", dim, 3 * dim, storage, false);
    w.proj = load_linear(store, source, prefix + ".proj", dim, dim, storage, false);
    w.q_norm = {store.load_tensor(source, prefix + ".q_norm.weight", Storage::F32, {head_dim}), std::nullopt};
    w.k_norm = {store.load_tensor(source, prefix + ".k_norm.weight", Storage::F32, {head_dim}), std::nullopt};
    return w;
}

DiTBlockWeights load_block(core::BackendWeightStore & store, const assets::TensorSource & source,
    const std::string & prefix, int64_t dim, int64_t head_dim, int64_t ffn_dim, int64_t t_emb_dim, Storage storage) {
    DiTBlockWeights w;
    w.attn_f = load_attention(store, source, prefix + ".attn_f", dim, head_dim, storage);
    w.attn_t = load_attention(store, source, prefix + ".attn_t", dim, head_dim, storage);
    w.w12 = load_linear(store, source, prefix + ".mlp.w12", dim, 2 * ffn_dim, storage, false);
    w.w3 = load_linear(store, source, prefix + ".mlp.w3", ffn_dim, dim, storage, false);
    w.adaln = load_linear(store, source, prefix + ".adaLN.1", t_emb_dim, 9 * dim, storage);
    return w;
}

}  // namespace

struct Network::State {
    Config config;
    core::ExecutionContext & execution;
    core::BackendWeightStore store;
    Weights weights;
    std::mutex compute;
    std::unique_ptr<core::PreparedGraph> graph;
    core::TensorValue noisy, condition, time, output;

    State(const Config & config_in, const assets::TensorSource & source, core::ExecutionContext & execution_in,
        Storage storage_in);

    void ensure_graph(int64_t frames);
};

// The denoiser over a block of `frames` STFT frames: predicts x1_0 from the
// noisy spectrum x, the encoded input y and the flow time t.
class DenoiseGraph {
public:
    DenoiseGraph(const Config & config, const Weights & weights, core::PreparedGraph & graph, int64_t frames);

    TensorValue build(const TensorValue & noisy, const TensorValue & condition, const TensorValue & time);

private:
    static TensorValue wrap(ggml_tensor * tensor, std::initializer_list<int64_t> dims) {
        return core::wrap_tensor(tensor, TensorShape::from_dims(dims), tensor->type);
    }

    static TensorValue wrap(ggml_tensor * tensor, const TensorShape & shape) {
        return core::wrap_tensor(tensor, shape, tensor->type);
    }

    static TensorValue wrap(ggml_tensor * tensor, const TensorShape & shape, ggml_type type) {
        return core::wrap_tensor(tensor, shape, type);
    }

    static TensorValue wrap(ggml_tensor * tensor, std::initializer_list<int64_t> dims, ggml_type type) {
        return core::wrap_tensor(tensor, TensorShape::from_dims(dims), type);
    }

    // Tokens in [frames, tokens, dim] layout (dim contiguous).
    TensorValue tokens_value(ggml_tensor * tensor) const {
        return wrap(tensor, {frames_, tokens_, dim_});
    }

    // [frames, tokens, dim] <-> [tokens, frames, dim], both contiguous.
    TensorValue swap_time_tokens(const TensorValue & x) const {
        auto * g = ctx_.ggml;
        return wrap(ggml_cont(g, ggml_permute(g, x.tensor, 0, 2, 1, 3)), {x.shape.dims[1], x.shape.dims[0], dim_});
    }

    // Channel-first NCHW {1, C, H, frames} slice of rows [first, first + count).
    TensorValue slice_h(const TensorValue & x, int64_t first, int64_t count) const;

    // Nearest upsample of the H axis by `scale`, in NCHW layout.
    TensorValue upsample_h(const TensorValue & x, int64_t scale) const;

    TensorValue conv2d(const modules::Conv2dWeights & w, int64_t in_c, int64_t out_c, int64_t kh, int64_t kw,
        int64_t stride_h, int64_t stride_w, int64_t pad_h, int64_t pad_w, const TensorValue & input) const {
        modules::Conv2dConfig conv_config;
        conv_config.in_channels = in_c;
        conv_config.out_channels = out_c;
        conv_config.kernel_height = kh;
        conv_config.kernel_width = kw;
        conv_config.stride_height = stride_h;
        conv_config.stride_width = stride_w;
        conv_config.padding_height = pad_h;
        conv_config.padding_width = pad_w;
        conv_config.use_bias = w.bias.has_value();
        return modules::Conv2dModule(conv_config).build(ctx_, input, w);
    }

    // Concatenations along the H (frequency) and channel axes of NCHW tensors.
    TensorValue concat_h(const TensorValue & a, const TensorValue & b) const {
        return wrap(ggml_concat(ctx_.ggml, a.tensor, b.tensor, 1),
            {1, a.shape.dims[1], a.shape.dims[2] + b.shape.dims[2], frames_});
    }

    TensorValue concat_c(const TensorValue & a, const TensorValue & b) const {
        return wrap(ggml_concat(ctx_.ggml, a.tensor, b.tensor, 2),
            {1, a.shape.dims[1] + b.shape.dims[1], a.shape.dims[2], frames_});
    }

    TensorValue timestep_embedding(const TensorValue & time) const;

    // Multi-head self attention over [batch, seq, dim] tokens; RoPE rotates
    // q/k when positions are given.
    TensorValue attention(const AttentionWeights & w, const TensorValue & x, const TensorValue * positions) const;

    TensorValue modulate_tokens(const TensorValue & x, ggml_tensor * shift, ggml_tensor * scale) const {
        auto * g = ctx_.ggml;
        return wrap(ggml_add(g, ggml_mul(g, x.tensor, ggml_add(g, scale, weights_.one.tensor)), shift), x.shape);
    }

    TensorValue axial_block(const DiTBlockWeights & w, TensorValue tokens, ggml_tensor ** mods) const;

    TensorValue bottleneck(const TensorValue & b, const TensorValue & t_silu) const;

    core::ModuleBuildContext & ctx_;
    const Config & config_;
    const Weights & weights_;
    int64_t frames_;
    int64_t tokens_;
    int64_t dim_;
    int64_t heads_;
    int64_t head_dim_;
    int64_t ffn_dim_;
    ggml_tensor * positions_ = nullptr;
};

TensorValue DenoiseGraph::slice_h(const TensorValue & x, int64_t first, int64_t count) const {
    auto * g = ctx_.ggml;
    auto * t = x.tensor;
    auto * view = ggml_view_4d(g, t, t->ne[0], count, t->ne[2], t->ne[3], t->nb[1], t->nb[2], t->nb[3],
        static_cast<size_t>(first) * t->nb[1]);
    return wrap(ggml_cont(g, view), {1, x.shape.dims[1], count, frames_});
}

TensorValue DenoiseGraph::upsample_h(const TensorValue & x, int64_t scale) const {
    // Nearest upsampling with GGML's interpolate: rotate H onto the fastest
    // axis, scale only that axis (i -> i / scale), rotate back.
    auto * g = ctx_.ggml;
    auto * t = x.tensor;
    // ggml_permute(a, i0, i1, i2, i3) sends a's axis k to destination axis i_k.
    auto * rotated = ggml_cont(g, ggml_permute(g, t, 2, 0, 1, 3));
    auto * scaled = ggml_interpolate(g, rotated, t->ne[1] * scale, t->ne[2], t->ne[0], 1,
        GGML_SCALE_MODE_NEAREST);
    auto * back = ggml_cont(g, ggml_permute(g, scaled, 1, 2, 0, 3));
    return wrap(back, {1, t->ne[2], t->ne[1] * scale, frames_});
}

TensorValue DenoiseGraph::timestep_embedding(const TensorValue & time) const {
    auto * g = ctx_.ggml;
    // args = t * 1000 * exp(-log(10000) * arange(128) / 128); emb = [cos, sin].
    // ggml broadcast keeps the first operand's shape: freqs is the target.
    auto * args = ggml_mul(g, weights_.t_freqs.tensor, time.tensor);
    auto * emb = ggml_concat(g, ggml_cos(g, args), ggml_sin(g, args), 0);
    auto emb_value = wrap(emb, {config_.t_emb_dim});
    auto h = modules::LinearModule({config_.t_emb_dim, config_.t_emb_dim, true})
                 .build(ctx_, emb_value, weights_.t_mlp0);
    h = modules::SiluModule().build(ctx_, h);
    return modules::LinearModule({config_.t_emb_dim, config_.t_emb_dim, true}).build(ctx_, h, weights_.t_mlp2);
}

TensorValue DenoiseGraph::attention(const AttentionWeights & w, const TensorValue & x,
    const TensorValue * positions) const {
    auto * g = ctx_.ggml;
    const int64_t batch = x.shape.dims[0];
    const int64_t seq = x.shape.dims[1];
    const int64_t width = x.shape.dims[2];
    auto qkv = modules::LinearModule({width, 3 * width, false}).build(ctx_, x, w.qkv);
    auto * qkv_t = qkv.tensor;
    // The linear output is [3 * dim, batch * seq] with seq the fastest column.
    auto part = [&](int64_t i) {
        return ggml_view_3d(g, qkv_t, dim_, seq, batch, qkv_t->nb[1], seq * qkv_t->nb[1],
            static_cast<size_t>(i) * dim_ * sizeof(float));
    };
    // Per-head views over the contiguous [batch, seq, dim]: RoPE reads the
    // sequence along physical axis 2, so heads stay at logical axis 2 until
    // the attention consumes [batch, heads, seq, dim].
    auto heads = [&](ggml_tensor * p) {
        // Only the feature axis is re-sliced; the seq/batch strides are the
        // source part view's own strides.
        return wrap(ggml_view_4d(g, p, head_dim_, heads_, seq, batch, head_dim_ * sizeof(float),
                       p->nb[1], p->nb[2], 0),
            {batch, seq, heads_, head_dim_});
    };
    const auto to_sdpa = [&](const TensorValue & x) {
        return wrap(ggml_permute(g, x.tensor, 0, 2, 1, 3), {batch, heads_, seq, head_dim_});
    };
    modules::NormConfig norm_config;
    norm_config.hidden_size = head_dim_;
    norm_config.eps = kDiTNormEps;
    norm_config.use_weight = true;
    norm_config.use_bias = false;
    const modules::RMSNormModule rms(norm_config);
    auto q = rms.build(ctx_, heads(part(0)), w.q_norm);
    auto k = rms.build(ctx_, heads(part(1)), w.k_norm);
    auto v = heads(part(2));
    if (positions != nullptr) {
        // The reference rotates half-split (x1, x2 = chunk(2)), which is NEOX here.
        modules::RoPEModule rope({head_dim_, GGML_ROPE_TYPE_NEOX, kRopeTheta});
        q = rope.build(ctx_, q, *positions);
        k = rope.build(ctx_, k, *positions);
    }
    const auto lowering = ctx_.backend_type == core::BackendType::WebGPU
        ? modules::ScaledDotProductAttentionLowering::Flash
        : modules::ScaledDotProductAttentionLowering::FlashPreserveViews;
    auto attended = modules::ScaledDotProductAttentionModule(
                          {head_dim_, lowering, GGML_PREC_F32, modules::AttentionCausality::NonCausal})
                          .build(ctx_, to_sdpa(q), to_sdpa(k), to_sdpa(v));
    // The flash output memory is already [batch, seq, heads, dim]; reinterpreting
    // it as [batch, seq, width] merges the heads without a copy.
    auto merged = wrap(ggml_reshape_3d(g, attended.tensor, width, seq, batch), {batch, seq, width});
    return modules::LinearModule({width, width, false}).build(ctx_, merged, w.proj);
}

TensorValue DenoiseGraph::axial_block(const DiTBlockWeights & w, TensorValue tokens, ggml_tensor ** mods) const {
    auto * g = ctx_.ggml;
    modules::NormConfig norm_config;
    norm_config.hidden_size = dim_;
    norm_config.eps = kDiTNormEps;
    norm_config.use_weight = false;
    norm_config.use_bias = false;
    const modules::LayerNormModule norm(norm_config);

    const auto gate_add = [&](const TensorValue & x, const TensorValue & branch, ggml_tensor * gate) {
        return wrap(ggml_add(g, x.tensor, ggml_mul(g, branch.tensor, gate)), x.shape);
    };
    const auto positions = wrap(positions_, {frames_}, GGML_TYPE_I32);

    // Frequency attention over the token axis, without RoPE.
    auto h = norm.build(ctx_, tokens, {});
    h = modulate_tokens(h, mods[0], mods[1]);
    auto attn_f = attention(w.attn_f, h, nullptr);
    tokens = gate_add(tokens, attn_f, mods[2]);

    // Time attention over the frame axis with 1D RoPE.
    h = norm.build(ctx_, tokens, {});
    h = modulate_tokens(h, mods[3], mods[4]);
    auto swapped = swap_time_tokens(h);
    auto attn_t_raw = attention(w.attn_t, swapped, &positions);
    auto attended = swap_time_tokens(attn_t_raw);
    tokens = gate_add(tokens, attended, mods[5]);

    // SwiGLU FFN.
    h = norm.build(ctx_, tokens, {});
    h = modulate_tokens(h, mods[6], mods[7]);
    auto w12 = modules::LinearModule({dim_, 2 * ffn_dim_, false}).build(ctx_, h, w.w12);
    const auto split = [&](int64_t i) {
        return ggml_view_3d(g, w12.tensor, ffn_dim_, tokens_, frames_, w12.tensor->nb[1],
            tokens_ * w12.tensor->nb[1], static_cast<size_t>(i) * ffn_dim_ * sizeof(float));
    };
    auto gated = modules::SiluModule().build(ctx_, wrap(split(0), {frames_, tokens_, ffn_dim_}));
    auto product = wrap(ggml_mul(g, gated.tensor, split(1)), gated.shape);
    auto ffn = modules::LinearModule({ffn_dim_, dim_, false}).build(ctx_, product, w.w3);
    return gate_add(tokens, ffn, mods[8]);
}

TensorValue DenoiseGraph::bottleneck(const TensorValue & b, const TensorValue & t_silu) const {
    auto * g = ctx_.ggml;
    const auto & c = config_;
    // Tokens [frames, n_tok, dim] plus the learned frequency positions.
    auto tokens = wrap(ggml_cont(g, ggml_permute(g, b.tensor, 2, 1, 0, 3)), {frames_, tokens_, dim_});
    auto * freq_view = ggml_view_4d(g, weights_.freq_pos.tensor, dim_, tokens_, 1, 1, dim_ * sizeof(float),
        dim_ * sizeof(float), 4, 0);
    tokens = wrap(ggml_add(g, tokens.tensor, freq_view), tokens.shape);

    for (const auto & block : weights_.blocks) {
        auto mods = modules::LinearModule({c.t_emb_dim, 9 * dim_, true}).build(ctx_, t_silu, block.adaln);
        ggml_tensor * views[9];
        for (int i = 0; i < 9; ++i) {
            views[i] = ggml_view_1d(g, mods.tensor, dim_, static_cast<size_t>(i) * dim_ * sizeof(float));
        }
        tokens = axial_block(block, tokens, views);
    }

    auto normalized = modules::LayerNormModule({c.dim, kGroupNormEps, true, true}).build(ctx_, tokens, weights_.bot_norm);
    return wrap(ggml_cont(g, ggml_permute(g, normalized.tensor, 2, 1, 0, 3)), {1, c.dim, tokens_, frames_});
}

TensorValue DenoiseGraph::build(const TensorValue & noisy, const TensorValue & y, const TensorValue & time) {
    auto * g = ctx_.ggml;
    const auto & c = config_;
    const bool base = c.arch == Config::Arch::Base;
    const int64_t c1 = base ? c.c1 : c.base_ch;
    const int64_t c2 = base ? c.c2 : 2 * c1;
    const int64_t c3 = 2 * c2;
    const size_t levels = base ? 2 : 3;
    const size_t depth = base ? 2 : 1;
    auto t_silu = modules::SiluModule().build(ctx_, timestep_embedding(time));
    auto input = conv2d(weights_.stem, 2 * c.in_channels, c1, 3, 3, 1, 1, 1, 1, concat_c(noisy, y));
    const modules::UNetResBlock2dModule block({8, kGroupNormEps, modules::UNetConditioning::ShiftScaleAfterNorm});
    const auto residuals = [&](size_t stage, TensorValue h) {
        for (size_t i = 0; i < depth; ++i) {
            h = block.build(ctx_, h, t_silu, weights_.film_res[stage * depth + i]);
        }
        return h;
    };
    modules::UNetStages stages;
    stages.encoder = residuals;
    stages.downsample = [&](size_t i, TensorValue h) {
        if (i == 0) return conv2d(weights_.down1, c1, c2, 4, 3, 4, 1, 0, 1, h);
        if (!base) {
            return i == 1 ? conv2d(weights_.down_a, c2, c3, 4, 3, 4, 1, 0, 1, h)
                          : conv2d(weights_.down_b, c3, c.dim, 2, 3, 2, 1, 0, 1, h);
        }
        // Base folds the low and high bands at different rates.
        auto low = conv2d(weights_.down_a, c2, c.dim, 2, 3, 2, 1, 0, 1, slice_h(h, 0, c.low_split_256));
        auto high = conv2d(weights_.down_b, c2, c.dim, 8, 3, 8, 1, 0, 1, slice_h(h, c.low_split_256, c.hi_bins()));
        return concat_h(low, high);
    };
    stages.middle = [&](TensorValue h) { return bottleneck(h, t_silu); };
    stages.upsample = [&](size_t i, TensorValue h) {
        if (i + 1 == levels) return conv2d(weights_.up1, c2, c1, 3, 3, 1, 1, 1, 1, upsample_h(h, 4));
        if (!base) {
            return i == 0 ? conv2d(weights_.up_a, c.dim, c3, 3, 3, 1, 1, 1, 1, upsample_h(h, 2))
                          : conv2d(weights_.up_b, c3, c2, 3, 3, 1, 1, 1, 1, upsample_h(h, 4));
        }
        auto low = upsample_h(slice_h(h, 0, c.n_low_tok()), 2);
        auto high = upsample_h(slice_h(h, c.n_low_tok(), c.n_hi_tok()), 8);
        low = conv2d(weights_.up_a, c.dim, c2, 3, 3, 1, 1, 1, 1, low);
        high = conv2d(weights_.up_b, c.dim, c2, 3, 3, 1, 1, 1, 1, high);
        return concat_h(low, high);
    };
    stages.decoder = [&](size_t i, TensorValue h) { return residuals(levels + i, h); };
    auto d1 = modules::UNetModule({levels}).build(ctx_, input, stages);
    auto head_norm = modules::GroupNormModule({c1, 8, kGroupNormEps}).build(ctx_, d1, weights_.head_norm);
    auto head_in = modules::SiluModule().build(ctx_, head_norm);
    auto delta = conv2d(weights_.head, c1, c.in_channels, 3, 3, 1, 1, 1, 1, head_in);
    if (!weights_.gate_head) {
        return wrap(ggml_add(g, y.tensor, delta.tensor), delta.shape);
    }
    auto gate = conv2d(*weights_.gate_head, c1, 2, 3, 3, 1, 1, 1, 1, head_in);
    auto sigmoid = modules::SigmoidModule().build(ctx_, gate);
    // g4 = stack([g0, g0, g1, g1]) along channels; the gate multiplies y.
    auto * gt = sigmoid.tensor;
    const auto channel = [&](int64_t i) {
        return wrap(ggml_view_4d(g, gt, gt->ne[0], gt->ne[1], 1, 1, gt->nb[1], gt->nb[2], gt->nb[3],
                       static_cast<size_t>(i) * gt->nb[2]),
            {1, 1, gt->ne[1], frames_});
    };
    auto g4 = concat_c(concat_c(channel(0), channel(0)), concat_c(channel(1), channel(1)));
    return wrap(ggml_add(g, ggml_mul(g, g4.tensor, y.tensor), delta.tensor), delta.shape);
}

DenoiseGraph::DenoiseGraph(const Config & config, const Weights & weights, core::PreparedGraph & graph, int64_t frames)
    : ctx_(graph.build_context()),
      config_(config),
      weights_(weights),
      frames_(frames),
      tokens_(config.arch == Config::Arch::Base ? config.n_tok() : 32),
      dim_(config.dim),
      heads_(config.num_heads),
      head_dim_(config.head_dim()),
      ffn_dim_(config.ffn_dim) {
    positions_ = ggml_new_tensor_1d(graph.persistent_build_context().ggml, GGML_TYPE_I32, frames);
    graph.allocate_persistent();
    std::vector<int32_t> identity(static_cast<size_t>(frames));
    std::iota(identity.begin(), identity.end(), 0);
    ggml_backend_tensor_set(positions_, identity.data(), 0, identity.size() * sizeof(int32_t));
}

Network::State::State(const Config & config_in, const assets::TensorSource & source,
    core::ExecutionContext & execution_in, Storage storage_in)
    : config(config_in),
      execution(execution_in),
      store(execution.backend(), execution.backend_type(), "overtone.weights", 8ull * 1024ull * 1024ull) {
    const auto storage = weight_storage(storage_in, execution.backend());
    const auto & c = config;

    std::vector<float> freqs(128);
    for (int64_t i = 0; i < 128; ++i) {
        freqs[static_cast<size_t>(i)] =
            1000.0F * std::exp(-std::log(10000.0F) * static_cast<float>(i) / 128.0F);
    }
    weights.t_freqs = store.make_f32(TensorShape::from_dims({128}), std::move(freqs));
    weights.one = store.make_f32(TensorShape::from_dims({1, 1, 1, 1}), {1.0F});
    weights.t_mlp0 = load_linear(store, source, "t_embedder.mlp.0", c.t_emb_dim, c.t_emb_dim, storage);
    weights.t_mlp2 = load_linear(store, source, "t_embedder.mlp.2", c.t_emb_dim, c.t_emb_dim, storage);
    weights.stem = load_conv(store, source, "stem", c.arch == Config::Arch::Base ? c.c1 : c.base_ch,
        2 * c.in_channels, 3, 3, storage);
    weights.down1 = load_conv(store, source, "down1", c.arch == Config::Arch::Base ? c.c2 : c.base_ch * 2,
        c.arch == Config::Arch::Base ? c.c1 : c.base_ch, 4, 3, storage);
    weights.head_norm = load_norm(store, source, "head_norm", c.arch == Config::Arch::Base ? c.c1 : c.base_ch);
    weights.bot_norm = load_norm(store, source, "bot_norm", c.dim);
    weights.head = load_conv(store, source, "head", c.in_channels,
        c.arch == Config::Arch::Base ? c.c1 : c.base_ch, 3, 3, storage);

    if (c.arch == Config::Arch::Base) {
        const int64_t c1 = c.c1, c2 = c.c2;
        static const struct {
            const char * prefix;
            int64_t in_c;
            int64_t out_c;
        } kFilmRes[] = {
            {"enc1a", c1, c1}, {"enc1b", c1, c1}, {"enc2a", c2, c2}, {"enc2b", c2, c2},
            {"dec2a", 2 * c2, c2}, {"dec2b", c2, c2}, {"dec1a", 2 * c1, c1}, {"dec1b", c1, c1},
        };
        for (const auto & entry : kFilmRes) {
            weights.film_res.push_back(
                load_film_res(store, source, entry.prefix, entry.in_c, entry.out_c, c.t_emb_dim, storage));
        }
        weights.down_a = load_conv(store, source, "down_low", c.dim, c2, 2, 3, storage);
        weights.down_b = load_conv(store, source, "down_hi", c.dim, c2, 8, 3, storage);
        weights.up_a = load_conv(store, source, "up_low", c2, c.dim, 3, 3, storage);
        weights.up_b = load_conv(store, source, "up_hi", c2, c.dim, 3, 3, storage);
        weights.up1 = load_conv(store, source, "up1", c1, c2, 3, 3, storage);
        if (c.use_gate) {
            weights.gate_head = load_conv(store, source, "gate_head", 2, c1, 3, 3, storage);
        }
    } else {
        const int64_t c1 = c.base_ch, c2 = c.base_ch * 2, c3 = c.base_ch * 4;
        static const struct {
            const char * prefix;
            int64_t in_c;
            int64_t out_c;
        } kFilmRes[] = {
            {"enc1", c1, c1}, {"enc2", c2, c2}, {"enc3", c3, c3},
            {"dec3", 2 * c3, c3}, {"dec2", 2 * c2, c2}, {"dec1", 2 * c1, c1},
        };
        for (const auto & entry : kFilmRes) {
            weights.film_res.push_back(
                load_film_res(store, source, entry.prefix, entry.in_c, entry.out_c, c.t_emb_dim, storage));
        }
        weights.down_a = load_conv(store, source, "down2", c3, c2, 4, 3, storage);
        weights.down_b = load_conv(store, source, "down3", c.dim, c3, 2, 3, storage);
        weights.up_a = load_conv(store, source, "up3", c3, c.dim, 3, 3, storage);
        weights.up_b = load_conv(store, source, "up2", c2, c3, 3, 3, storage);
        weights.up1 = load_conv(store, source, "up1", c1, c2, 3, 3, storage);
    }

    const int64_t n_tok = c.arch == Config::Arch::Base ? c.n_tok() : 32;
    weights.freq_pos = store.load_f32_tensor(source, "freq_pos", {1, n_tok, 1, c.dim});
    for (int64_t i = 0; i < c.depth; ++i) {
        weights.blocks.push_back(load_block(store, source, "blocks." + std::to_string(i), c.dim, c.head_dim(),
            c.ffn_dim, c.t_emb_dim, storage));
    }
    store.upload();
    source.release_storage();
    core::set_backend_threads(execution.backend(), execution.config().threads);
}

void Network::State::ensure_graph(int64_t frames) {
    const auto shape = TensorShape::from_dims({1, config.in_channels, Config::kFreqBins, frames});
    if (graph && noisy.shape.dims == shape.dims) return;
    graph.reset();
    const auto start = std::chrono::steady_clock::now();
    auto next = std::make_unique<core::PreparedGraph>(execution, core::PreparedGraphConfig{
        "overtone", kGraphNodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(kGraphNodes, false),
        kGraphNodes, ggml_tensor_overhead()});
    auto & ctx = next->build_context();
    noisy = core::make_tensor(ctx, GGML_TYPE_F32, shape);
    condition = core::make_tensor(ctx, GGML_TYPE_F32, shape);
    time = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({1, 1, 1, 1}));
    ggml_set_input(noisy.tensor);
    ggml_set_input(condition.tensor);
    ggml_set_input(time.tensor);
    output = DenoiseGraph(config, weights, *next, frames).build(noisy, condition, time);
    output = core::ensure_backend_addressable_layout(ctx, output);
    core::validate_shape(output, shape, "overtone prediction");
    if (output.type != GGML_TYPE_F32) throw std::runtime_error("overtone prediction requires F32 output");
    ggml_set_output(output.tensor);
    ggml_build_forward_expand(next->graph(), output.tensor);
    next->allocate();
    graph = std::move(next);
    debug::timing_log_scalar("overtone.graph.build_ms", debug::elapsed_ms(start));
}

Network::Network(Config config, const assets::TensorSource & source, core::ExecutionContext & execution,
    assets::TensorStorageType weight_storage)
    : state_(std::make_unique<State>(config, source, execution, weight_storage)) {}

Network::~Network() = default;

const Config & Network::config() const noexcept {
    return state_->config;
}

void Network::run(int64_t frames, const float * x, const float * y, float t, float * out) {
    std::lock_guard<std::mutex> lock(state_->compute);
    state_->ensure_graph(frames);
    const auto count = state_->noisy.shape.num_elements();
    core::write_tensor_f32(state_->noisy, x, count);
    core::write_tensor_f32(state_->condition, y, count);
    core::write_tensor_f32(state_->time, &t, 1);
    const auto start = std::chrono::steady_clock::now();
    state_->graph->compute();
    debug::timing_log_scalar("overtone.graph.compute_ms", debug::elapsed_ms(start));
    ggml_backend_tensor_get(state_->output.tensor, out, 0, count * sizeof(float));
}

}  // namespace engine::models::overtone