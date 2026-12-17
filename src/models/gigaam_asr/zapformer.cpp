#include "engine/models/gigaam_asr/zapformer.h"

#include "engine/framework/core/backend.h"

#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/attention/scaled_dot_product_attention.h"
#include "engine/framework/modules/positional_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"

#include <ggml-backend.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <type_traits>

namespace engine::models::gigaam_asr {
namespace {

using core::TensorShape;
using core::TensorValue;

TensorValue wrap(ggml_tensor * tensor, std::initializer_list<int64_t> dims) {
    return core::wrap_tensor(tensor, TensorShape::from_dims(dims), GGML_TYPE_F32);
}

ggml_tensor * contiguous(core::ModuleBuildContext & ctx, ggml_tensor * tensor) {
    return ggml_is_contiguous(tensor) ? tensor : ggml_cont(ctx.ggml, tensor);
}

// Columns [start, start + width) of a [1, frames, features] tensor, made contiguous.
TensorValue columns(core::ModuleBuildContext & ctx, const TensorValue & x, int64_t start, int64_t width) {
    auto * t = contiguous(ctx, x.tensor);
    const int64_t frames = x.shape.dims[1];
    auto * view = ggml_view_2d(ctx.ggml, t, width, frames, t->nb[1], static_cast<size_t>(start) * t->nb[0]);
    return wrap(ggml_cont(ctx.ggml, view), {1, frames, width});
}

TensorValue linear(core::ModuleBuildContext & ctx, const TensorValue & x, const modules::LinearWeights & w,
    int64_t in, int64_t out) {
    return modules::LinearModule({in, out, w.bias.has_value()}).build(ctx, x, w);
}

TensorValue activate(core::ModuleBuildContext & ctx, const TensorValue & x, bool shifted_swish,
    bool convnext = false) {
    using namespace modules;
    if (!shifted_swish) {
        return SiluModule().build(ctx, x);
    }
    // The checkpoint uses SwishL for ConvNeXt, and SwishR elsewhere.
    const ScaleBiasConfig pre = convnext ? ScaleBiasConfig{0.639521598815918f, -2.087040662765503f}
                                        : ScaleBiasConfig{0.683202862739563f, -0.31602001190185547f};
    const ScaleBiasConfig skip = convnext ? ScaleBiasConfig{-0.021007252857089043f, 0.2303316444158554f}
                                         : ScaleBiasConfig{-0.012898006476461887f, 0.133248575988922f};
    const auto silu = SiluModule().build(ctx, ScaleBiasModule(pre).build(ctx, x));
    return AddModule().build(ctx, silu, ScaleBiasModule(skip).build(ctx, x));
}

TensorValue feed_forward(core::ModuleBuildContext & ctx, const TensorValue & x, const modules::LinearWeights & in,
    const modules::LinearWeights & out, int64_t dim, int64_t hidden, bool shifted_swish) {
    auto y = linear(ctx, x, in, dim, hidden);
    y = activate(ctx, y, shifted_swish);
    return linear(ctx, y, out, hidden, dim);
}

TensorValue apply_film(core::ModuleBuildContext & ctx, const TensorValue & x, const TensorValue & language,
    const modules::LinearWeights & film) {
    using namespace modules;
    const auto width = x.shape.at(2);
    const auto proj = linear(ctx, language, film, language.shape.at(0), 2 * width);
    const auto gamma = ScaleBiasModule({1.0f, 1.0f}).build(ctx, SliceModule({0, 0, width}).build(ctx, proj));
    const auto beta = SliceModule({0, width, width}).build(ctx, proj);
    return AddModule(false, true).build(ctx, MulModule(true).build(ctx, x, gamma), beta);
}

TensorValue finish_encoder(core::ModuleBuildContext & ctx, const TensorValue & x, const TensorValue & language,
    const ZapformerConfig & config, const ZapformerWeights & weights) {
    using namespace modules;
    const auto width = config.embed_dim;
    const auto norm = RMSNormModule({width, weights.out_eps * weights.out_eps, false, false}).build(ctx, x, {});
    const auto encoded = ScaleBiasModule({weights.out_scale, 0.0f}).build(ctx, norm);
    if (config.fusion_hidden == 0) {
        return encoded;
    }
    const auto shape = TensorShape::from_dims({1, x.shape.at(1), config.language_dim});
    const auto row = core::reshape_tensor(ctx, language, TensorShape::from_dims({1, 1, config.language_dim}));
    const auto repeated = RepeatModule({shape}).build(ctx, row);
    auto fused = ConcatModule({2}).build(ctx, encoded, repeated);
    fused = linear(ctx, fused, weights.language_fusion_in, width + config.language_dim, config.fusion_hidden);
    fused = ReluModule().build(ctx, fused);
    fused = linear(ctx, fused, weights.language_fusion_out, config.fusion_hidden, width);
    return AddModule().build(ctx, encoded, fused);
}

// First `count` frames of a [1, frames, heads, dim] tensor (a view; heads and dim stay contiguous).
TensorValue first_frames_4d(core::ModuleBuildContext & ctx, const TensorValue & x, int64_t count) {
    auto * t = contiguous(ctx, x.tensor);
    auto * view = ggml_view_3d(ctx.ggml, t, t->ne[0], t->ne[1], count, t->nb[1], t->nb[2], 0);
    return wrap(view, {1, count, x.shape.dims[2], x.shape.dims[3]});
}

struct LayerContext {
    int64_t frames = 0;        // frames of this stack (padded)
    int64_t valid_frames = 0;  // keys/values and averaged frames
    TensorValue positions;     // I32 [frames]
    const TensorValue * valid = nullptr;  // [1, frames, 1] when valid_frames < frames
};

// Only pointwise operations may see the packed time axis. Views below isolate
// each utterance for attention, temporal convolutions, means and language FiLM.
TensorValue pack(core::ModuleBuildContext & ctx, const std::vector<TensorValue> & rows) {
    auto x = rows.at(0);
    for (size_t i = 1; i < rows.size(); ++i) {
        x = modules::ConcatModule({1}).build(ctx, x, rows[i]);
    }
    return x;
}

TensorValue row_view(core::ModuleBuildContext & ctx, const TensorValue & x, int64_t offset, int64_t count) {
    if (count == x.shape.at(1)) return x;
    auto * t = x.tensor;
    auto * view = ggml_view_3d(ctx.ggml, t, t->ne[0], count, 1, t->nb[1], count * t->nb[1], offset * t->nb[1]);
    return wrap(view, {1, count, t->ne[0]});
}

TensorValue build_layer(core::ModuleBuildContext & ctx, const TensorValue & x0, const std::vector<LayerContext> & rows,
    const ZapformerStackConfig & c, const ZapformerLayerWeights & w, const ZapformerConfig & config) {
    using namespace modules;
    const int64_t d = c.dim, heads = c.heads, qd = c.query_head_dim, vd = c.value_head_dim;
    const int64_t hidden = d * c.feedforward_multiple;

    const RMSNormModule norm({d, 1e-6f, true, false});
    auto x = AddModule().build(ctx, x0, feed_forward(ctx, x0, w.ff1_in, w.ff1_out, d, hidden, config.shifted_swish));

    // Attention: queries and keys come from the layer input, values and gates from the feed-forward output.
    auto all_qk = linear(ctx, norm.build(ctx, x0, w.attention_norm), w.qk, d, 2 * heads * qd);
    auto vg = linear(ctx, x, w.vg, d, 3 * heads * vd);
    auto all_v = MulModule().build(ctx, columns(ctx, vg, 0, heads * vd),
        SigmoidModule().build(ctx, columns(ctx, vg, heads * vd, heads * vd)));
    const auto gate_out = SigmoidModule().build(ctx, columns(ctx, vg, 2 * heads * vd, heads * vd));
    std::vector<TensorValue> attended;
    int64_t offset = 0;
    for (const auto & lc : rows) {
        const auto n = lc.frames;
        const auto qk = row_view(ctx, all_qk, offset, n);
        auto v = row_view(ctx, all_v, offset, n);
        offset += n;
        auto q = core::reshape_tensor(ctx, columns(ctx, qk, 0, heads * qd), TensorShape::from_dims({1, n, heads, qd}));
        auto k = core::reshape_tensor(ctx, columns(ctx, qk, heads * qd, heads * qd), TensorShape::from_dims({1, n, heads, qd}));
        const RoPEModule rope({qd, GGML_ROPE_TYPE_NORMAL, config.rope_theta});
        q = rope.build(ctx, q, lc.positions);
        k = rope.build(ctx, k, lc.positions);
        v = core::reshape_tensor(ctx, v, TensorShape::from_dims({1, n, heads, vd}));
        if (lc.valid_frames < n) {
            k = first_frames_4d(ctx, k, lc.valid_frames);
            v = first_frames_4d(ctx, v, lc.valid_frames);
        }
        q = TransposeModule({{0, 2, 1, 3}, 4}).build(ctx, q);
        k = TransposeModule({{0, 2, 1, 3}, 4}).build(ctx, k);
        v = TransposeModule({{0, 2, 1, 3}, 4}).build(ctx, v);
        ScaledDotProductAttentionConfig attention{qd, ScaledDotProductAttentionLowering::Flash};
        attention.pad_head_dim = core::uses_ggml_cuda_or_hip_backend(ctx.backend_type);
        auto a = ScaledDotProductAttentionModule(attention).build(ctx, q, k, v);
        a = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, a), TensorShape::from_dims({1, n, heads * vd}));
        attended.push_back(a);
    }
    auto a = pack(ctx, attended);
    a = linear(ctx, MulModule().build(ctx, a, gate_out), w.attention_out, heads * vd, d);
    x = AddModule().build(ctx, x, a);

    if (w.has_conv) {
        auto ug = linear(ctx, x, w.conv_in, d, 2 * d);
        auto all_u = columns(ctx, ug, 0, d);
        const auto gate = SigmoidModule().build(ctx, columns(ctx, ug, d, d));
        std::vector<TensorValue> convolved;
        offset = 0;
        for (const auto & lc : rows) {
            const auto n = lc.frames;
            auto u = row_view(ctx, all_u, offset, n);
            offset += n;
            if (lc.valid != nullptr) {
                u = MulModule(true).build(ctx, u, *lc.valid);
            }
            // Full-context weighted mean over the valid frames (the padded frame is zero).
            auto * ut = ggml_cont(ctx.ggml, ggml_transpose(ctx.ggml, ggml_reshape_2d(ctx.ggml, u.tensor, d, n)));
            auto mean = wrap(ggml_reshape_1d(ctx.ggml, ggml_sum_rows(ctx.ggml, ut), d), {d});
            mean = ScaleBiasModule({1.0f / static_cast<float>(lc.valid_frames), 0.0f}).build(ctx, mean);
            mean = MulModule().build(ctx, mean, w.mean_weights);
            auto y = TransposeModule({{0, 2, 1, 3}, 3}).build(ctx, u);
            y = DepthwiseConv1dModule({d, c.conv_kernel, 1, static_cast<int>((c.conv_kernel - 1) / 2), 1, true})
                .build(ctx, y, w.depthwise);
            y = TransposeModule({{0, 2, 1, 3}, 3}).build(ctx, y);
            y = core::ensure_backend_addressable_layout(ctx, y);
            y = AddModule(false, true).build(ctx, y, mean);
            convolved.push_back(y);
        }
        auto y = pack(ctx, convolved);
        y = activate(ctx, MulModule().build(ctx, y, gate), config.shifted_swish);
        x = AddModule().build(ctx, x, linear(ctx, y, w.conv_out, d, d));
        x = AddModule().build(ctx, x, feed_forward(ctx, x, w.ff2_in, w.ff2_out, d, hidden, config.shifted_swish));
    }
    // norm(residual + 0.25 * (x - residual))
    const auto delta = core::wrap_tensor(ggml_sub(ctx.ggml, x.tensor, x0.tensor), x0.shape, GGML_TYPE_F32);
    return norm.build(ctx, AddModule().build(ctx, x0, ScaleBiasModule({0.25f, 0.0f}).build(ctx, delta)), w.output_norm);
}

TensorValue conv2d(core::ModuleBuildContext & ctx, const TensorValue & x, const modules::Conv2dWeights & w,
    int64_t in, int64_t out, int64_t kernel, int stride, int pad_time, int pad_freq) {
    modules::Conv2dConfig c;
    c.in_channels = in;
    c.out_channels = out;
    c.kernel_height = kernel;
    c.kernel_width = kernel;
    c.stride_height = stride;
    c.stride_width = stride;
    c.padding_height = pad_time;
    c.padding_width = pad_freq;
    c.use_bias = true;
    return modules::Conv2dModule(c).build(ctx, x, w);
}

}  // namespace

int64_t ZapformerConfig::max_downsampling() const {
    int64_t out = 1;
    for (const auto & s : stacks) out = std::max(out, s.downsampling);
    return out;
}

int64_t ZapformerConfig::frontend_bins() const {
    return ((features - 1) / 2 - 1) / 2;
}

int64_t zapformer_encoder_frames(int64_t mel_frames) {
    const int64_t half = (mel_frames + 1) / 2;
    return (half + 1) / 2;
}

int64_t zapformer_padded_frames(const ZapformerConfig & config, int64_t mel_frames) {
    const int64_t frames = zapformer_encoder_frames(mel_frames);
    const int64_t m = config.max_downsampling();
    return (frames + m - 1) / m * m;
}

static TensorValue build_frontend(
    core::ModuleBuildContext & ctx,
    const ZapformerInputs & inputs,
    int64_t mel_frames,
    const ZapformerConfig & config,
    const ZapformerWeights & weights) {
    using namespace modules;
    const int64_t mels = config.features;
    const int64_t c1 = config.frontend_channels[0], c2 = config.frontend_channels[1], c3 = config.frontend_channels[2];

    // Frontend: [1, mels, T] -> [1, 1, T, mels] (time is height, mel is width).
    auto x = TransposeModule({{0, 2, 1, 3}, 3}).build(ctx, inputs.features);
    x = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, x),
        TensorShape::from_dims({1, 1, mel_frames, mels}));
    x = Pad2dModule({1, 1, 2, 0}).build(ctx, x);  // mel +-1, two causal frames on the left
    x = activate(ctx, conv2d(ctx, x, weights.conv1, 1, c1, 3, 1, 0, 0), config.shifted_swish);
    x = activate(ctx, conv2d(ctx, x, weights.conv2, c1, c2, 3, 2, 1, 0), config.shifted_swish);
    x = activate(ctx, conv2d(ctx, x, weights.conv3, c2, c3, 3, 2, 1, 0), config.shifted_swish);
    {
        auto y = Pad2dModule({1, 1, 2, 0}).build(ctx, x);
        DepthwiseConv2dConfig dw;
        dw.channels = c3;
        dw.kernel_height = 3;
        dw.kernel_width = 3;
        dw.use_bias = true;
        y = DepthwiseConv2dModule(dw).build(ctx, y, weights.convnext_depthwise);
        y = activate(ctx, conv2d(ctx, y, weights.convnext_pointwise1, c3, 3 * c3, 1, 1, 0, 0),
            config.shifted_swish, true);
        y = conv2d(ctx, y, weights.convnext_pointwise2, 3 * c3, c3, 1, 1, 0, 0);
        x = AddModule().build(ctx, x, y);
    }
    const int64_t frames = x.shape.dims[2];
    const int64_t bins = x.shape.dims[3];
    if (frames != zapformer_encoder_frames(mel_frames) || bins != config.frontend_bins()) {
        throw std::runtime_error("GigaAM Zapformer frontend produced an unexpected shape");
    }
    x = TransposeModule({{0, 2, 1, 3}, 4}).build(ctx, x);
    x = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, x),
        TensorShape::from_dims({1, frames, c3 * bins}));
    x = linear(ctx, x, weights.out, c3 * bins, config.embed_dim);

    const int64_t padded = zapformer_padded_frames(config, mel_frames);
    if (padded > frames) {
        x = wrap(ggml_pad(ctx.ggml, contiguous(ctx, x.tensor), 0, static_cast<int>(padded - frames), 0, 0),
            {1, padded, config.embed_dim});
    }
    return x;
}

core::TensorValue build_zapformer_encoder(
    core::ModuleBuildContext & ctx,
    const std::vector<ZapformerInputs> & batch,
    const ZapformerConfig & config,
    const ZapformerWeights & weights) {
    using namespace modules;
    std::vector<TensorValue> features;
    std::vector<TensorValue> masks;
    bool has_padding = false;
    for (const auto & inputs : batch) {
        const auto frames = inputs.features.shape.at(2);
        features.push_back(build_frontend(ctx, inputs, frames, config, weights));
        masks.push_back(inputs.valid);
        has_padding |= zapformer_encoder_frames(frames) != features.back().shape.at(1);
    }
    auto x = pack(ctx, features);
    const auto padded = x.shape.at(1);
    const auto valid = has_padding ? pack(ctx, masks) : TensorValue{};
    const int64_t embed = config.embed_dim;
    const auto condition = [&](const TensorValue & value, int64_t ds, const auto & transform) {
        std::vector<TensorValue> outputs;
        int64_t offset = 0;
        for (size_t i = 0; i < batch.size(); ++i) {
            const int64_t count = features[i].shape.at(1) / ds;
            outputs.push_back(transform(row_view(ctx, value, offset, count), batch[i].language));
            offset += count;
        }
        return pack(ctx, outputs);
    };

    for (size_t s = 0; s < config.stacks.size(); ++s) {
        const auto & c = config.stacks[s];
        const auto & w = weights.stacks[s];
        const int64_t ds = c.downsampling;
        const int64_t n = padded / ds;
        if (ds > 1 && has_padding) {
            x = MulModule(true).build(ctx, x, valid);
        }
        x = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, x),
            TensorShape::from_dims({1, n, embed * ds}));
        const auto input = x;
        const ScaleBiasModule proj_scale({w.proj_scale, 0.0f});
        const auto h = proj_scale.build(ctx, linear(ctx, x, w.proj, embed * ds, c.dim));
        auto bypass = ScaleBiasModule({w.residual_scales.at(0), 0.0f}).build(ctx, h);
        x = ScaleBiasModule({w.input_scale, 0.0f}).build(ctx, h);
        std::vector<LayerContext> rows;
        for (const auto & inputs : batch) {
            const auto frames = zapformer_encoder_frames(inputs.features.shape.at(2));
            const auto count = inputs.valid.shape.at(1) / ds;
            LayerContext lc;
            lc.frames = count;
            lc.valid_frames = ds > 1 ? count : frames;
            lc.positions = core::wrap_tensor(ggml_view_1d(ctx.ggml, inputs.positions.tensor, count, 0),
                TensorShape::from_dims({count}), GGML_TYPE_I32);
            lc.valid = lc.valid_frames < count ? &inputs.valid : nullptr;
            rows.push_back(lc);
        }
        for (size_t i = 0; i < w.layers.size(); ++i) {
            const auto & layer = w.layers[i];
            x = build_layer(ctx, x, rows, c, layer, config);
            if (layer.film) {
                x = condition(x, ds, [&](const auto & row, const auto & language) {
                    return apply_film(ctx, row, language, *layer.film);
                });
            }
            bypass = AddModule().build(ctx, bypass, ScaleBiasModule({w.residual_scales.at(i + 1), 0.0f}).build(ctx, x));
        }
        x = AddModule().build(ctx, input, proj_scale.build(ctx, linear(ctx, bypass, w.proj_t, c.dim, embed * ds)));
        x = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, x),
            TensorShape::from_dims({1, padded, embed}));
    }
    return condition(x, 1, [&](const auto & row, const auto & language) {
        return finish_encoder(ctx, row, language, config, weights);
    });
}

}  // namespace engine::models::gigaam_asr

// ---------------------------------------------------------------------------------------------------------------------
// Streaming: ZapformerEncoder._stream_forward / _forward_chunk / _stream_layer and the stateful ZapformerFrontend.

namespace engine::models::gigaam_asr {
namespace {

using core::TensorShape;
using core::TensorValue;

TensorValue stream_input(core::ModuleBuildContext & ctx, ggml_type type, std::initializer_list<int64_t> dims) {
    auto t = core::make_tensor(ctx, type, TensorShape::from_dims(dims));
    ggml_set_input(t.tensor);
    // Written before every compute (or rewritten by the graph itself); never recycled by the allocator.
    ggml_set_output(t.tensor);
    return t;
}

// Last `count` frames (dim 1) of a contiguous [1, frames, width] or [1, channels, frames, width] tensor.
ggml_tensor * last_frames(core::ModuleBuildContext & ctx, ggml_tensor * t, int64_t count) {
    return ggml_view_4d(ctx.ggml, t, t->ne[0], count, t->ne[2], t->ne[3], t->nb[1], t->nb[2], t->nb[3],
        static_cast<size_t>(t->ne[1] - count) * t->nb[1]);
}

// History = cache ++ new frames along dim 1; the graph rewrites the cache with the last cache-length frames.
ggml_tensor * extend_history(core::ModuleBuildContext & ctx, ZapformerStreamGraph & g, const TensorValue & cache,
    ggml_tensor * fresh) {
    auto * history = ggml_concat(ctx.ggml, cache.tensor, contiguous(ctx, fresh), 1);
    g.updates.push_back(ggml_cpy(ctx.ggml, last_frames(ctx, history, cache.tensor->ne[1]), cache.tensor));
    return history;
}

// Rows [start, start + count) of a contiguous [1, frames, width] tensor.
ggml_tensor * rows(core::ModuleBuildContext & ctx, ggml_tensor * t, int64_t start, int64_t count) {
    return ggml_view_2d(ctx.ggml, t, t->ne[0], count, t->nb[1], static_cast<size_t>(start) * t->nb[1]);
}

TensorValue build_stream_layer(core::ModuleBuildContext & ctx, ZapformerStreamGraph & g, const TensorValue & x0,
    const ZapformerStreamStackInputs & in, int64_t cache_frames, const ZapformerStackConfig & c,
    const ZapformerLayerWeights & w, const ZapformerConfig & config) {
    using namespace modules;
    const int64_t d = c.dim, heads = c.heads, qd = c.query_head_dim, vd = c.value_head_dim;
    const int64_t hidden = d * c.feedforward_multiple;
    const int64_t n = x0.shape.dims[1];
    const int64_t history = cache_frames + n;

    const RMSNormModule norm({d, 1e-6f, true, false});
    auto x = AddModule().build(ctx, x0, feed_forward(ctx, x0, w.ff1_in, w.ff1_out, d, hidden, config.shifted_swish));

    // Queries and keys come from the layer input, values and gates from the feed-forward output. The cache keeps
    // keys before RoPE and gated values (per-frame functions of the inputs that _stream_layer caches), so the
    // projections run on the new frames only; RoPE is re-applied with the history-relative positions.
    auto qk = linear(ctx, norm.build(ctx, x0, w.attention_norm), w.qk, d, 2 * heads * qd);
    auto q = core::reshape_tensor(ctx, columns(ctx, qk, 0, heads * qd), TensorShape::from_dims({1, n, heads, qd}));
    const auto key_cache = stream_input(ctx, GGML_TYPE_F32, {1, cache_frames, heads * qd});
    const auto value_cache = stream_input(ctx, GGML_TYPE_F32, {1, cache_frames, heads * vd});
    g.caches.push_back(key_cache);
    g.caches.push_back(value_cache);
    auto k = core::reshape_tensor(ctx,
        wrap(extend_history(ctx, g, key_cache, columns(ctx, qk, heads * qd, heads * qd).tensor), {1, history, heads * qd}),
        TensorShape::from_dims({1, history, heads, qd}));
    const RoPEModule rope({qd, GGML_ROPE_TYPE_NORMAL, config.rope_theta});
    q = rope.build(ctx, q, in.query_positions);
    k = rope.build(ctx, k, in.key_positions);
    auto vg = linear(ctx, x, w.vg, d, 3 * heads * vd);
    auto v_new = MulModule().build(ctx, columns(ctx, vg, 0, heads * vd),
        SigmoidModule().build(ctx, columns(ctx, vg, heads * vd, heads * vd)));
    const auto gate_out = SigmoidModule().build(ctx, columns(ctx, vg, 2 * heads * vd, heads * vd));
    auto v = core::reshape_tensor(ctx, wrap(extend_history(ctx, g, value_cache, v_new.tensor), {1, history, heads * vd}),
        TensorShape::from_dims({1, history, heads, vd}));
    q = TransposeModule({{0, 2, 1, 3}, 4}).build(ctx, q);
    k = TransposeModule({{0, 2, 1, 3}, 4}).build(ctx, k);
    v = TransposeModule({{0, 2, 1, 3}, 4}).build(ctx, v);
    const auto mask = wrap(ggml_cast(ctx.ggml, in.mask.tensor, GGML_TYPE_F16), {1, n, history});
    ScaledDotProductAttentionConfig attention{qd, ScaledDotProductAttentionLowering::Flash};
    attention.pad_head_dim = core::uses_ggml_cuda_or_hip_backend(ctx.backend_type);
    auto a = ScaledDotProductAttentionModule(attention).build(ctx, q, k, v, mask);
    a = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, a), TensorShape::from_dims({1, n, heads * vd}));
    a = linear(ctx, MulModule().build(ctx, a, gate_out), w.attention_out, heads * vd, d);
    x = AddModule().build(ctx, x, a);

    if (w.has_conv) {
        auto ug = linear(ctx, x, w.conv_in, d, 2 * d);
        auto u = MulModule(true).build(ctx, columns(ctx, ug, 0, d), in.valid);
        const auto gate = SigmoidModule().build(ctx, columns(ctx, ug, d, d));
        // Weighted mean over the frames each query attends to (modeling_gigaam: context @ history / count).
        const auto mean_cache = stream_input(ctx, GGML_TYPE_F32, {1, cache_frames, d});
        g.caches.push_back(mean_cache);
        auto * uh = extend_history(ctx, g, mean_cache, u.tensor);
        auto * uht = ggml_cont(ctx.ggml, ggml_transpose(ctx.ggml, ggml_reshape_2d(ctx.ggml, uh, d, history)));
        auto mean = wrap(ggml_mul_mat(ctx.ggml, uht, ggml_reshape_2d(ctx.ggml, in.mean.tensor, history, n)), {1, n, d});
        mean = MulModule(true).build(ctx, mean, w.mean_weights);
        // Depthwise convolution: two cached past frames, future taps only inside the chunk.
        const int64_t radius = (c.conv_kernel - 1) / 2;
        const auto conv_cache = stream_input(ctx, GGML_TYPE_F32, {1, radius, d});
        g.caches.push_back(conv_cache);
        auto * past = extend_history(ctx, g, conv_cache, u.tensor);                       // [1, radius + n, d]
        auto * future = ggml_pad(ctx.ggml, contiguous(ctx, u.tensor), 0, static_cast<int>(radius), 0, 0);
        auto * weight = w.depthwise.weight.tensor;
        if (weight->type != GGML_TYPE_F32) {
            weight = ggml_cast(ctx.ggml, weight, GGML_TYPE_F32);
        }
        auto * taps = ggml_cont(ctx.ggml, ggml_transpose(ctx.ggml, ggml_reshape_2d(ctx.ggml, weight, c.conv_kernel, d)));
        ggml_tensor * y = nullptr;
        for (int64_t j = 0; j < c.conv_kernel; ++j) {
            auto * tap = ggml_view_1d(ctx.ggml, taps, d, static_cast<size_t>(j) * taps->nb[1]);
            ggml_tensor * term = j <= radius ? ggml_mul(ctx.ggml, rows(ctx, past, j, n), tap)
                : ggml_mul(ctx.ggml, ggml_mul(ctx.ggml, rows(ctx, future, j - radius, n), tap),
                      in.future[j - radius - 1].tensor);
            y = y == nullptr ? term : ggml_add(ctx.ggml, y, term);
        }
        if (w.depthwise.bias) {
            y = ggml_add(ctx.ggml, y, w.depthwise.bias->tensor);
        }
        auto yv = AddModule().build(ctx, wrap(y, {1, n, d}), mean);
        yv = activate(ctx, MulModule().build(ctx, yv, gate), config.shifted_swish);
        x = AddModule().build(ctx, x, linear(ctx, yv, w.conv_out, d, d));
        x = AddModule().build(ctx, x, feed_forward(ctx, x, w.ff2_in, w.ff2_out, d, hidden, config.shifted_swish));
    }
    const auto delta = core::wrap_tensor(ggml_sub(ctx.ggml, x.tensor, x0.tensor), x0.shape, GGML_TYPE_F32);
    return norm.build(ctx, AddModule().build(ctx, x0, ScaleBiasModule({0.25f, 0.0f}).build(ctx, delta)), w.output_norm);
}

// One frontend convolution over [cache ++ chunk] along time; the graph keeps the last `context` input frames.
TensorValue stream_conv_input(core::ModuleBuildContext & ctx, ZapformerStreamGraph & g, const TensorValue & x,
    int64_t context) {
    const int64_t channels = x.shape.dims[1], frames = x.shape.dims[2], width = x.shape.dims[3];
    const auto cache = stream_input(ctx, GGML_TYPE_F32, {1, channels, context, width});
    g.caches.push_back(cache);
    return wrap(extend_history(ctx, g, cache, x.tensor), {1, channels, context + frames, width});
}

std::vector<float> & scratch(std::vector<float> & v, size_t size, float value) {
    v.assign(size, value);
    return v;
}

// Inputs a stack does not use (no convolution module: mean, valid, future taps) stay unallocated.
template <typename T>
void write_if_used(const TensorValue & t, const std::vector<T> & values) {
    if (t.tensor->buffer == nullptr) {
        return;
    }
    if constexpr (std::is_same_v<T, float>) {
        core::write_tensor_f32(t, values);
    } else {
        core::write_tensor_i32(t, values);
    }
}
void write_f32(const TensorValue & t, const std::vector<float> & v) { write_if_used(t, v); }
void write_i32(const TensorValue & t, const std::vector<int32_t> & v) { write_if_used(t, v); }

int64_t floor_div(int64_t a, int64_t b) {
    return a >= 0 ? a / b : -((-a + b - 1) / b);
}

}  // namespace

ZapformerStreamGraph build_zapformer_stream_encoder(
    core::ModuleBuildContext & ctx,
    const ZapformerConfig & config,
    const ZapformerStreamConfig & stream,
    const ZapformerWeights & weights) {
    using namespace modules;
    ZapformerStreamGraph g;
    const int64_t chunk = stream.chunk, mel_frames = 4 * chunk;
    const int64_t mels = config.features;
    const int64_t c1 = config.frontend_channels[0], c2 = config.frontend_channels[1], c3 = config.frontend_channels[2];
    if (chunk <= 0 || chunk % config.max_downsampling() != 0) {
        throw std::runtime_error("GigaAM Zapformer streaming chunk must be a positive multiple of the stack downsampling");
    }
    g.features = stream_input(ctx, GGML_TYPE_F32, {1, 1, mel_frames, mels});
    const int64_t level_frames[3] = {mel_frames, 2 * chunk, chunk};
    for (int i = 0; i < 3; ++i) {
        g.frontend_valid[i] = stream_input(ctx, GGML_TYPE_F32, {1, 1, level_frames[i], 1});
    }
    g.valid = stream_input(ctx, GGML_TYPE_F32, {1, chunk, 1});
    if (config.language_dim > 0) {
        g.language = stream_input(ctx, GGML_TYPE_F32, {config.language_dim});
        ggml_set_output(g.language.tensor);  // Keep the language embedding across chunks.
    }

    // Frontend (ZapformerFrontend.forward with a stream state): caches of 2/1/1/2 input frames, no time padding.
    auto x = stream_conv_input(ctx, g, g.features, 2);
    x = Pad2dModule({1, 1, 0, 0}).build(ctx, x);
    x = activate(ctx, conv2d(ctx, x, weights.conv1, 1, c1, 3, 1, 0, 0), config.shifted_swish);
    x = MulModule(true).build(ctx, x, g.frontend_valid[0]);
    x = activate(ctx, conv2d(ctx, stream_conv_input(ctx, g, x, 1), weights.conv2, c1, c2, 3, 2, 0, 0),
        config.shifted_swish);
    x = MulModule(true).build(ctx, x, g.frontend_valid[1]);
    x = activate(ctx, conv2d(ctx, stream_conv_input(ctx, g, x, 1), weights.conv3, c2, c3, 3, 2, 0, 0),
        config.shifted_swish);
    x = MulModule(true).build(ctx, x, g.frontend_valid[2]);
    {
        auto y = Pad2dModule({1, 1, 0, 0}).build(ctx, stream_conv_input(ctx, g, x, 2));
        DepthwiseConv2dConfig dw;
        dw.channels = c3;
        dw.kernel_height = 3;
        dw.kernel_width = 3;
        dw.use_bias = true;
        y = DepthwiseConv2dModule(dw).build(ctx, y, weights.convnext_depthwise);
        y = activate(ctx, conv2d(ctx, y, weights.convnext_pointwise1, c3, 3 * c3, 1, 1, 0, 0),
            config.shifted_swish, true);
        y = conv2d(ctx, y, weights.convnext_pointwise2, 3 * c3, c3, 1, 1, 0, 0);
        x = AddModule().build(ctx, x, y);
    }
    const int64_t bins = x.shape.dims[3];
    if (x.shape.dims[2] != chunk || bins != config.frontend_bins()) {
        throw std::runtime_error("GigaAM Zapformer streaming frontend produced an unexpected shape");
    }
    x = TransposeModule({{0, 2, 1, 3}, 4}).build(ctx, x);
    x = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, x),
        TensorShape::from_dims({1, chunk, c3 * bins}));
    x = linear(ctx, x, weights.out, c3 * bins, config.embed_dim);
    x = MulModule(true).build(ctx, x, g.valid);

    const int64_t embed = config.embed_dim;
    for (size_t s = 0; s < config.stacks.size(); ++s) {
        const auto & c = config.stacks[s];
        const auto & w = weights.stacks[s];
        const int64_t ds = c.downsampling;
        const int64_t n = chunk / ds;
        const int64_t cache_frames = stream.left_context / ds;
        const int64_t history = cache_frames + n;
        ZapformerStreamStackInputs in;
        in.query_positions = stream_input(ctx, GGML_TYPE_I32, {n});
        in.key_positions = stream_input(ctx, GGML_TYPE_I32, {history});
        in.mask = stream_input(ctx, GGML_TYPE_F32, {1, n, history});
        in.mean = stream_input(ctx, GGML_TYPE_F32, {1, n, history});
        in.valid = stream_input(ctx, GGML_TYPE_F32, {1, n, 1});
        in.future[0] = stream_input(ctx, GGML_TYPE_F32, {1, n, 1});
        in.future[1] = stream_input(ctx, GGML_TYPE_F32, {1, n, 1});
        g.stacks.push_back(in);
        if (ds > 1) {
            x = MulModule(true).build(ctx, x, g.valid);
        }
        x = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, x),
            TensorShape::from_dims({1, n, embed * ds}));
        const auto input = x;
        const ScaleBiasModule proj_scale({w.proj_scale, 0.0f});
        const auto h = proj_scale.build(ctx, linear(ctx, x, w.proj, embed * ds, c.dim));
        auto bypass = ScaleBiasModule({w.residual_scales.at(0), 0.0f}).build(ctx, h);
        x = ScaleBiasModule({w.input_scale, 0.0f}).build(ctx, h);
        for (size_t i = 0; i < w.layers.size(); ++i) {
            const auto & layer = w.layers[i];
            x = build_stream_layer(ctx, g, x, g.stacks.back(), cache_frames, c, layer, config);
            if (layer.film) {
                x = apply_film(ctx, x, g.language, *layer.film);
            }
            bypass = AddModule().build(ctx, bypass, ScaleBiasModule({w.residual_scales.at(i + 1), 0.0f}).build(ctx, x));
        }
        x = AddModule().build(ctx, input, proj_scale.build(ctx, linear(ctx, bypass, w.proj_t, c.dim, embed * ds)));
        x = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, x),
            TensorShape::from_dims({1, chunk, embed}));
    }
    g.encoded = finish_encoder(ctx, x, g.language, config, weights);
    return g;
}

void reset_zapformer_stream(const ZapformerStreamGraph & graph) {
    for (const auto & cache : graph.caches) {
        ggml_backend_tensor_memset(cache.tensor, 0, 0, ggml_nbytes(cache.tensor));
    }
}

void write_zapformer_stream_inputs(const ZapformerStreamGraph & graph, const ZapformerConfig & config,
    const ZapformerStreamConfig & stream, int64_t position, int64_t mel_frames) {
    const int64_t chunk = stream.chunk;
    std::vector<float> buffer;
    // Frontend lengths: mel frames, then (len + 1) / 2 after each stride-2 convolution.
    const int64_t lengths[3] = {mel_frames, (mel_frames + 1) / 2, ((mel_frames + 1) / 2 + 1) / 2};
    const int64_t level_frames[3] = {4 * chunk, 2 * chunk, chunk};
    for (int i = 0; i < 3; ++i) {
        auto & v = scratch(buffer, static_cast<size_t>(level_frames[i]), 0.0f);
        std::fill(v.begin(), v.begin() + std::min(lengths[i], level_frames[i]), 1.0f);
        write_f32(graph.frontend_valid[i], v);
    }
    const int64_t valid = std::min(lengths[2], chunk);
    write_f32(graph.valid, buffer);  // the last level: encoder frames
    std::vector<int32_t> positions;
    for (size_t s = 0; s < config.stacks.size(); ++s) {
        const auto & in = graph.stacks[s];
        const int64_t ds = config.stacks[s].downsampling;
        const int64_t n = chunk / ds, cache = stream.left_context / ds, history = cache + n;
        const int64_t past = std::min(cache, position / ds);  // cached frames of this stream so far
        positions.resize(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i) positions[static_cast<size_t>(i)] = static_cast<int32_t>(past + i);
        write_i32(in.query_positions, positions);
        positions.resize(static_cast<size_t>(history));
        for (int64_t k = 0; k < history; ++k) {
            positions[static_cast<size_t>(k)] = static_cast<int32_t>(std::max<int64_t>(0, k - (cache - past)));
        }
        write_i32(in.key_positions, positions);
        std::vector<float> mask(static_cast<size_t>(n * history)), mean(mask.size());
        for (int64_t i = 0; i < n; ++i) {
            const int64_t q = position + i * ds;
            int64_t count = 0;
            for (int64_t k = 0; k < history; ++k) {
                const int64_t key = position + (k - cache) * ds;
                const bool key_valid = k < cache ? k >= cache - past : (k - cache) * ds < valid;
                bool allowed = floor_div(q, chunk) == floor_div(key, chunk);
                if (stream.window_left != -1 || stream.window_right != -1) {
                    allowed = allowed || ((stream.window_left < 0 || key >= q - stream.window_left) &&
                                          (stream.window_right < 0 || key <= q + stream.window_right));
                }
                const bool on = allowed && key_valid;
                mask[static_cast<size_t>(i * history + k)] = on ? 0.0f : -INFINITY;
                mean[static_cast<size_t>(i * history + k)] = on ? 1.0f : 0.0f;
                count += on;
            }
            const float scale = 1.0f / static_cast<float>(std::max<int64_t>(1, count));
            for (int64_t k = 0; k < history; ++k) mean[static_cast<size_t>(i * history + k)] *= scale;
        }
        write_f32(in.mask, mask);
        write_f32(in.mean, mean);
        std::vector<float> stack_valid(static_cast<size_t>(n)), future1(stack_valid.size()), future2(stack_valid.size());
        const int64_t span = chunk / ds, phase0 = position / ds;
        for (int64_t i = 0; i < n; ++i) {
            stack_valid[static_cast<size_t>(i)] = i * ds < valid ? 1.0f : 0.0f;
            const int64_t phase = (phase0 + i) % span;
            future1[static_cast<size_t>(i)] = phase + 1 < span ? 1.0f : 0.0f;
            future2[static_cast<size_t>(i)] = phase + 2 < span ? 1.0f : 0.0f;
        }
        write_f32(in.valid, stack_valid);
        write_f32(in.future[0], future1);
        write_f32(in.future[1], future2);
    }
}

}  // namespace engine::models::gigaam_asr
