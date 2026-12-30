#include "engine/community_models/parakeet_tdt/encoder.h"
#include "engine/community_models/parakeet_tdt/encoder_input_block.h"

#include "engine/framework/core/backend.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/asr_helpers.h"
#include "engine/framework/modules/attention_modules.h"
#include "engine/framework/modules/conv_modules.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/streaming_conv_modules.h"
#include "engine/framework/modules/structural_modules.h"

#include "../../framework/modules/attention/attention_internal.h"

#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace engine::community_models::parakeet_tdt {
namespace {

using Clock = std::chrono::steady_clock;

// Broadcast each frame flag across channels. Materializing the full mask
// uses a single CPU thread and is particularly costly before subsampling.
core::TensorValue mask_cpu_frames(core::ModuleBuildContext & ctx, const core::TensorValue & input,
                                  const core::TensorValue & keep_mask) {
    const auto & dims = input.shape.dims;
    core::validate_shape(keep_mask, core::TensorShape::from_dims({dims[0], dims[1]}), "keep_mask");
    auto * mask = ggml_cast(ctx.ggml, keep_mask.tensor, GGML_TYPE_F32);
    auto * frames = ggml_reshape_3d(ctx.ggml, mask, 1, dims[1], dims[0]);
    return core::wrap_tensor(ggml_mul(ctx.ggml, input.tensor, frames), input.shape);
}

engine::core::TensorValue build_channels_last_subsampling(
    engine::core::ModuleBuildContext & ctx,
    const engine::core::TensorValue & input,
    const modules::DepthwiseConvSubsamplingWeights & weights,
    int64_t kernel, int64_t stride,
    const std::vector<engine::core::TensorValue> & masks) {
    const auto channels = weights.input_conv.weight.shape.dims[0];
    engine::modules::Conv2dConfig conv{1, channels, kernel, kernel,
        static_cast<int>(stride), static_cast<int>(stride), 1, 1, 1, 1, true};
    const bool cpu = ctx.backend_type == core::BackendType::Cpu;
    if (cpu) {
        conv.impl = modules::Conv2dImpl::ChannelFast;
        // Half weights use the canonical convolution. Add the bias after
        // layout conversion to avoid expanding it over the full spectrogram.
        conv.use_bias = false;
    }
    auto x = engine::modules::ReshapeModule({engine::core::TensorShape::from_dims(
        {input.shape.dims[0], input.shape.dims[2], input.shape.dims[3], 1})}).build(ctx, input);
    x = engine::modules::Conv2dModule(conv).build(ctx, x, weights.input_conv,
        engine::modules::Conv2dLayout::ChannelsLast);
    if (cpu) {
        x = modules::AddModule(false, true).build(ctx, x, weights.input_conv.bias.value());
    }
    auto mask = [&](const engine::core::TensorValue & value, size_t index) {
        const auto & dims = value.shape.dims;
        auto flat = engine::modules::ReshapeModule({engine::core::TensorShape::from_dims(
            {dims[0], dims[1], dims[2] * dims[3]})}).build(ctx, value);
        flat = cpu
            ? mask_cpu_frames(ctx, flat, masks[index])
            : modules::MaskingModule().build(ctx, flat, masks[index]);
        return engine::modules::ReshapeModule({value.shape}).build(ctx, flat);
    };
    x = engine::modules::ReluModule().build(ctx, mask(x, 0));
    engine::modules::DepthwiseConv2dConfig depthwise{channels, kernel, kernel,
        static_cast<int>(stride), static_cast<int>(stride), 1, 1, 1, 1, true};
    if (cpu) depthwise.impl = modules::Conv2dImpl::ChannelFast;
    for (size_t i = 0; i < weights.stages.size(); ++i) {
        const auto & layer = weights.stages[i];
        auto filter = layer.depthwise;
        // Depthwise convolution computes in F32. Cast before layout selection
        // so packed half weights can also use the CPU channels-last kernel.
        if (cpu && filter.weight.type != GGML_TYPE_F32) {
            filter.weight = core::wrap_tensor(ggml_cast(ctx.ggml, filter.weight.tensor, GGML_TYPE_F32), filter.weight.shape);
        }
        x = modules::DepthwiseConv2dModule(depthwise).build(ctx, x, filter, modules::Conv2dLayout::ChannelsLast);
        x = mask(x, i + 1);
        const auto weight = engine::modules::ReshapeModule({
            engine::core::TensorShape::from_dims({channels, channels})}).build(ctx, layer.pointwise.weight);
        x = engine::modules::LinearModule({channels, channels, true}).build(ctx, x, {weight, layer.pointwise.bias});
        x = engine::modules::ReluModule().build(ctx, mask(x, i + 1));
    }
    const auto shape = x.shape;
    x = engine::modules::TransposeModule({{0, 1, 3, 2}, 4}).build(ctx, x);
    x = engine::core::ensure_backend_addressable_layout(ctx, x);
    return engine::modules::ReshapeModule({engine::core::TensorShape::from_dims(
        {shape.dims[0], shape.dims[1], channels * shape.dims[2]})}).build(ctx, x);
}

// NeMo's ConformerConvolution.depthwise_conv is a CausalConv1D, but the
// full-context (non-streaming) encoder constructs it with an explicit int
// `padding=conv_context_size=(kernel_size-1)//2`, which CausalConv1D treats
// as SYMMETRIC left/right padding, not causal-only left padding. Using
// causal-only padding here shifts every frame's receptive field and corrupts
// the residual stream for the whole encoder stack.
engine::core::TensorValue pad_symmetric_1d(
    engine::core::ModuleBuildContext & ctx,
    const engine::core::TensorValue & input,
    int64_t kernel) {
    const int64_t pad = (kernel - 1) / 2;
    if (pad <= 0) { return input; }
    return engine::core::wrap_tensor(
        ggml_pad_ext(ctx.ggml, input.tensor, static_cast<int>(pad), static_cast<int>(pad), 0, 0, 0, 0, 0, 0),
        engine::core::TensorShape::from_dims({input.shape.dims[0], input.shape.dims[1], input.shape.dims[2] + 2 * pad}),
        GGML_TYPE_F32);
}

engine::core::TensorValue build_fastconformer_conv_module(
    engine::core::ModuleBuildContext & ctx,
    const engine::core::TensorValue & input_btc,
    const ParakeetFastConformerLayerWeights & weights,
    const engine::core::TensorValue & keep_mask,
    int64_t conv_kernel) {
    // pointwise_conv1 runs as a Linear over the feature axis, so it wants plain
    // BTC. The BTC->BCT->BTC transpose pair this used to go through cancelled
    // out exactly; only the depthwise conv below actually needs BCT.
    auto x = engine::modules::LinearModule({input_btc.shape.dims[2], 2 * input_btc.shape.dims[2], false}).build(
        ctx,
        input_btc,
        weights.conv_pw1);
    x = modules::GLUModule({core::uses_ggml_cuda_or_hip_backend(ctx.backend_type)}).build(ctx, x);
    const int64_t d_model = x.shape.dims[2];
    if (ctx.backend_type == core::BackendType::Cpu) {
        // Keep BTC through masking and padding. The CPU time-major depthwise
        // kernel returns BTC, so the folded batch-norm bias broadcasts directly.
        x = mask_cpu_frames(ctx, x, keep_mask);
        const int pad = (conv_kernel - 1) / 2;
        auto * padded = ggml_pad_ext(ctx.ggml, x.tensor, 0, 0, pad, pad, 0, 0, 0, 0);
        x = core::wrap_tensor(padded, core::TensorShape::from_dims({1, x.shape.dims[1] + 2 * pad, d_model}));
        x = modules::DepthwiseConv1dModule({d_model, conv_kernel, 1, 0, 1, false})
                .build_time_major(ctx, x, {weights.conv_dw_weight, std::nullopt});
        x = core::wrap_tensor(ggml_add(ctx.ggml, x.tensor, weights.conv_dw_bias.tensor), x.shape);
    } else {
        x = modules::MaskingModule().build(ctx, x, keep_mask);
        x = modules::TransposeModule({{0, 2, 1, 3}, 3}).build(ctx, x);
        x = pad_symmetric_1d(ctx, x, conv_kernel);
        x = modules::DepthwiseConv1dModule({d_model, conv_kernel, 1, 0, 1, true})
                .build(ctx, x, {weights.conv_dw_weight, weights.conv_dw_bias});
        x = modules::TransposeModule({{0, 2, 1, 3}, 3}).build(ctx, x);
    }
    x = engine::modules::SiluModule().build(ctx, x);
    return engine::modules::LinearModule({d_model, d_model, false}).build(ctx, x, weights.conv_pw2);
}

// Transformer-XL relative shift, as a pure view.
//
// The generic helper (attention::internal::relative_shift) implements the shift
// the textbook way: append a zero column, reinterpret the buffer one row
// narrower, drop the first row, then slice. Each of those steps has to
// materialize — a concat, a cont for the reshape, a cont for the slice — which
// is ~1.1 MB of copying per layer here, and the slice throws most of it away
// immediately afterwards.
//
// But the whole point of that dance is that the shift is just a change of row
// stride, so it can be expressed directly. Writing out the composition of
// pad/reshape/slice for the columns we actually keep gives
//
//     out[h][i][j] = raw[h][i][(seq_len - 1) - i + j]
//
// and since raw is contiguous with row stride pos_len = 2*seq_len - 1, element
// (i, j) sits at flat offset i*(pos_len - 1) + (seq_len - 1) + j. That is a
// plain strided view: start (seq_len - 1) elements in, step (pos_len - 1)
// between rows, keep seq_len columns. Zero copies, bit-identical values, and it
// folds the trailing SliceModule({3, 0, seq_len}) in for free.
engine::core::TensorValue relative_shift_view(
    engine::core::ModuleBuildContext & ctx,
    const engine::core::TensorValue & raw,
    int64_t seq_len) {
    engine::core::validate_rank_between(raw, 4, 4, "relative_shift_view.input");
    const int64_t heads = raw.shape.dims[1];
    const int64_t pos_len = raw.shape.dims[3];
    if (raw.shape.dims[2] != seq_len || pos_len != 2 * seq_len - 1) {
        throw std::runtime_error("Parakeet TDT relative shift expects a [heads, seq, 2*seq-1] score matrix");
    }
    ggml_tensor * base = raw.tensor;  // ggml ne = (pos_len, seq_len, heads, 1), contiguous
    return engine::core::wrap_tensor(
        ggml_view_4d(
            ctx.ggml,
            base,
            seq_len, seq_len, heads, 1,
            static_cast<size_t>(pos_len - 1) * base->nb[0],
            base->nb[2],
            base->nb[3],
            static_cast<size_t>(seq_len - 1) * base->nb[0]),
        engine::core::TensorShape::from_dims({1, heads, seq_len, seq_len}),
        GGML_TYPE_F32);
}

}  // namespace

// Exported (not anonymous-namespace) so test/parity harnesses can build a
// single encoder layer in isolation against the exact same code path the
// production encoder graph uses, instead of maintaining a separate copy that
// could silently drift out of sync. See
// ParakeetFastConformerEncoderRuntime::ensure_graph()'s per-layer loop for the only other
// caller, and tests/parakeet_tdt/parity/ for the isolation harness.
engine::core::TensorValue build_encoder_layer(
    engine::core::ModuleBuildContext & ctx,
    const engine::core::TensorValue & input,
    const engine::core::TensorValue & attention_mask,
    const engine::core::TensorValue & keep_mask,
    const engine::core::TensorValue & projected_pos_emb,
    const ParakeetFastConformerLayerWeights & weights,
    int64_t hidden_size,
    int64_t intermediate_size,
    int64_t heads,
    int64_t conv_kernel,
    bool use_flash_attention) {
    namespace ai = engine::modules::attention::internal;

    modules::FeedForwardConfig ffn_config{hidden_size, intermediate_size, false};
    ffn_config.activation = modules::FeedForwardActivation::Silu;
    const modules::FeedForwardModule ffn(ffn_config);
    // Both half-step residual scales are folded into the output weights.
    const auto norm1 = modules::LayerNormModule({hidden_size, 1e-5f, true, true}).build(ctx, input, weights.norm_ff1);
    auto ff1 = ffn.build(ctx, norm1, {weights.ff1_linear1.weight, std::nullopt, weights.ff1_linear2.weight, std::nullopt});
    auto x = modules::AddModule().build(ctx, input, ff1);

    auto attn_input = engine::modules::LayerNormModule({hidden_size, 1.0e-5f, true, true}).build(ctx, x, weights.norm_attn);

    const int64_t head_dim = hidden_size / heads;
    const int64_t seq_len = input.shape.dims[1];
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    if (!weights.self_attn.qkv_weight.has_value()) {
        throw std::runtime_error("Parakeet TDT encoder layer requires a fused QKV weight");
    }
    // One [hidden, 3*hidden] matmul instead of three separate [hidden, hidden]
    // matmuls — see the load-time fusion comment in weights.cpp's load_encoder_layer.
    auto qkv = engine::modules::LinearModule({hidden_size, 3 * hidden_size, false}).build(ctx, attn_input, {*weights.self_attn.qkv_weight, std::nullopt});

    // Read q/k/v out of the fused [seq, 3*hidden] result as strided views that
    // are already in per-head [heads, seq, head_dim] order, instead of slicing
    // the feature axis and calling ensure_contiguous_layout on each slice.
    // Those conts are not optional once you slice: reshape_heads goes through
    // ggml_reshape, which asserts contiguity. So the slice path copies all
    // three projections in full (3 * seq * hidden floats per layer) purely to
    // satisfy the reshape — and then MatMulModule re-materializes its own
    // operands for k and v anyway, so those two get copied twice. A view costs
    // nothing, and leaves exactly one copy of k and one of v (inside
    // MatMulModule) for the whole attention block. Same values, same order.
    auto qkv_head_view = [&](int64_t feature_offset) {
        ggml_tensor * base = qkv.tensor;  // ggml ne = (3*hidden, seq), contiguous
        return engine::core::wrap_tensor(
            ggml_view_4d(
                ctx.ggml,
                base,
                head_dim, seq_len, heads, 1,
                base->nb[1],                                 // stride to the next time step
                static_cast<size_t>(head_dim) * base->nb[0],  // stride to the next head
                base->nb[2],
                static_cast<size_t>(feature_offset) * base->nb[0]),
            engine::core::TensorShape::from_dims({1, heads, seq_len, head_dim}),
            GGML_TYPE_F32);
    };
    auto q_heads = qkv_head_view(0);
    auto k_heads = qkv_head_view(hidden_size);
    auto v_heads = qkv_head_view(2 * hidden_size);

    auto p = ai::reshape_heads(ctx, projected_pos_emb, heads, head_dim);
    auto p_heads = ai::permute_tensor(ctx, p, {0, 2, 1, 3});

    const auto biased_query = [&](const core::TensorValue & bias) {
        if (ctx.backend_type != core::BackendType::Cpu) {
            return ai::add_attention_bias(ctx, q_heads, bias, heads, head_dim);
        }
        auto view = core::reshape_tensor(ctx, bias, core::TensorShape::from_dims({1, heads, 1, head_dim}));
        return core::wrap_tensor(ggml_add(ctx.ggml, q_heads.tensor, view.tensor), q_heads.shape);
    };
    auto q_u = biased_query(weights.pos_bias_u);
    auto q_v = biased_query(weights.pos_bias_v);

    auto matrix_bd_raw = engine::modules::MatMulModule().build(ctx, q_v, ai::permute_tensor(ctx, p_heads, {0, 1, 3, 2}));
    auto matrix_bd = relative_shift_view(ctx, matrix_bd_raw, seq_len);

    engine::core::TensorValue context;
    if (use_flash_attention) {
        // matrix_bd is the relative-position score term (Transformer-XL "BD" term);
        // it is exactly the "dense additive attention bias" ggml_flash_attn_ext_with_bias_mask
        // was built for — it fuses QK^T (the "AC" term via q_u), the bias add, the
        // softmax, and the AV product into one op instead of materializing the full
        // attention matrix, same pattern already used (and validated) by the shared
        // relative-attention module's specialized_flash path (see
        // common_relative_attention.cpp's use_specialized_flash_attention branch).
        auto q_flash = ai::ensure_contiguous_layout(ctx, q_u);
        auto k_flash = ai::ensure_contiguous_layout(ctx, k_heads);
        auto v_flash = ai::ensure_contiguous_layout(ctx, v_heads);
        ggml_tensor * flash = ggml_flash_attn_ext_with_bias_mask(
            ctx.ggml,
            q_flash.tensor,
            k_flash.tensor,
            v_flash.tensor,
            ai::ensure_contiguous_layout(ctx, matrix_bd).tensor,
            attention_mask.tensor,
            scale,
            0.0f,
            0.0f);
        ggml_flash_attn_ext_set_prec(flash, GGML_PREC_F32);
        context = engine::core::wrap_tensor(
            flash,
            engine::core::TensorShape::from_dims({input.shape.dims[0], input.shape.dims[1], heads, head_dim}),
            GGML_TYPE_F32);
    } else {
        auto matrix_ac = engine::modules::MatMulModule().build(ctx, q_u, ai::permute_tensor(ctx, k_heads, {0, 1, 3, 2}));
        auto scores = engine::core::wrap_tensor(ggml_add(ctx.ggml, matrix_ac.tensor, matrix_bd.tensor), matrix_ac.shape, GGML_TYPE_F32);
        auto attn = engine::core::wrap_tensor(
            ggml_soft_max_ext(ctx.ggml, ai::ensure_contiguous_layout(ctx, scores).tensor, attention_mask.tensor, scale, 0.0f),
            scores.shape,
            GGML_TYPE_F32);
        context = engine::modules::MatMulModule().build(ctx, attn, v_heads);
        context = ai::permute_tensor(ctx, context, {0, 2, 1, 3});
    }
    context = ai::ensure_contiguous_layout(ctx, context);
    context = engine::core::reshape_tensor(ctx, context, engine::core::TensorShape::from_dims({input.shape.dims[0], input.shape.dims[1], hidden_size}));
    auto attn_output = engine::modules::LinearModule({hidden_size, hidden_size, false}).build(ctx, context, {weights.self_attn.out_weight, std::nullopt});

    x = engine::core::wrap_tensor(ggml_add(ctx.ggml, x.tensor, attn_output.tensor), x.shape, GGML_TYPE_F32);

    auto conv_input = engine::modules::LayerNormModule({hidden_size, 1.0e-5f, true, true}).build(ctx, x, weights.norm_conv);
    auto conv = build_fastconformer_conv_module(ctx, conv_input, weights, keep_mask, conv_kernel);
    x = engine::core::wrap_tensor(ggml_add(ctx.ggml, x.tensor, conv.tensor), x.shape, GGML_TYPE_F32);

    const auto norm2 = modules::LayerNormModule({hidden_size, 1e-5f, true, true}).build(ctx, x, weights.norm_ff2);
    auto ff2 = ffn.build(ctx, norm2, {weights.ff2_linear1.weight, std::nullopt, weights.ff2_linear2.weight, std::nullopt});
    x = modules::AddModule().build(ctx, x, ff2);

    return engine::modules::LayerNormModule({hidden_size, 1.0e-5f, true, true}).build(ctx, x, weights.norm_out);
}

struct ParakeetFastConformerEncoderRuntime::Graph {
    int64_t input_frames = 0;
    int64_t feature_dim = 0;
    int64_t encoded_frames = 0;
    int64_t hidden = 0;
    int64_t decoder_hidden = 0;
    ggml_backend_t backend = nullptr;
    std::unique_ptr<engine::modules::ConformerEncoderRuntime> encoder;
    engine::core::TensorValue input;
    engine::core::TensorValue mask1;
    engine::core::TensorValue mask2;
    engine::core::TensorValue mask3;
    engine::core::TensorValue keep_mask;
    engine::core::TensorValue attention_mask, attention_keys;
    engine::core::TensorValue output;
};

ParakeetFastConformerEncoderRuntime::ParakeetFastConformerEncoderRuntime(
    std::shared_ptr<const ParakeetTDTAssets> assets,
    std::shared_ptr<const ParakeetWeights> weights,
    engine::core::ExecutionContext & execution_context,
    size_t graph_arena_bytes,
    bool use_flash_attention)
    : assets_(std::move(assets)),
      weights_(std::move(weights)),
      execution_context_(&execution_context),
      graph_arena_bytes_(graph_arena_bytes),
      use_flash_attention_(use_flash_attention) {
    if (assets_ == nullptr || weights_ == nullptr) {
        throw std::runtime_error("Parakeet TDT encoder requires assets and weights");
    }
}

ParakeetFastConformerEncoderRuntime::~ParakeetFastConformerEncoderRuntime() = default;

void ParakeetFastConformerEncoderRuntime::ensure_graph(int64_t input_frames, int64_t feature_dim) {
    if (input_frames <= 0 || feature_dim <= 0) {
        throw std::runtime_error("Parakeet TDT encoder graph requires positive input shape");
    }
    // A cached graph is only reused if it is not much bigger than the request;
    // see asr_graph_capacity_usable() for why. Measured on this encoder: a 7.4s
    // clip costs 1018 ms on a matched graph and 10928 ms on a 60s-capacity one,
    // while rebuilding costs ~400 ms once (dominated by the 24 positional
    // projections; the allocation itself is ~0.4 ms).
    const bool capacity_usable =
        graph_ != nullptr &&
        engine::modules::asr_graph_capacity_usable(graph_->input_frames, input_frames);
    if (capacity_usable &&
        graph_->backend == execution_context_->backend() &&
        graph_->feature_dim == feature_dim) {
        debug::timing_log_scalar("parakeet_tdt.encoder.graph_rebuild_ms", 0.0);
        debug::trace_log_scalar("parakeet_tdt.encoder.graph_cache_hit", true);
        return;
    }

    // A mismatched graph is no longer reused. Release it before allocating
    // its replacement, including on CPU and Metal.
    graph_.reset();

    const auto build_start = Clock::now();
    const auto & config = assets_->config;
    const auto & enc = config.encoder;
    const auto & enc_weights = weights_->encoder;
    const int64_t k = enc.subsampling_kernel;
    const int64_t s = enc.subsampling_stride;
    // NeMo uses Conv2D with pad=1, kernel=3, stride=2 → ceil(input/2)
    auto conv_out = [k,s](int64_t in) { return (in + 2 - k) / s + 1; };
    const int64_t stage1_frames = conv_out(input_frames);
    const int64_t stage2_frames = conv_out(stage1_frames);
    const int64_t stage3_frames = conv_out(stage2_frames);
    const int64_t stage1_features = conv_out(feature_dim);
    const int64_t stage2_features = conv_out(stage1_features);
    const int64_t stage3_features = conv_out(stage2_features);
    if (stage3_features * enc.subsampling_channels != 4096) {
        throw std::runtime_error("Parakeet TDT encoder subsampling feature shape mismatch");
    }

    auto graph = std::make_unique<Graph>();
    graph->input_frames = input_frames;
    graph->feature_dim = feature_dim;
    graph->encoded_frames = stage3_frames;
    graph->hidden = enc.hidden_size;
    graph->decoder_hidden = enc.hidden_size;  // encoder outputs raw 1024-dim
    graph->backend = execution_context_->backend();
    graph->encoder = std::make_unique<engine::modules::ConformerEncoderRuntime>(
        *execution_context_, engine::core::PreparedGraphConfig{"parakeet_tdt.encoder", graph_arena_bytes_, 1024 + static_cast<size_t>(enc.layers) * 256});
    auto & encoder = *graph->encoder;
    auto & ctx = encoder.context();
    graph->input = engine::core::make_tensor(ctx, GGML_TYPE_F32, engine::core::TensorShape::from_dims({1, input_frames, feature_dim}));
    ggml_set_input(graph->input.tensor);
    graph->mask1 = engine::core::make_tensor(ctx, GGML_TYPE_I32, engine::core::TensorShape::from_dims({1, stage1_frames}));
    graph->mask2 = engine::core::make_tensor(ctx, GGML_TYPE_I32, engine::core::TensorShape::from_dims({1, stage2_frames}));
    graph->mask3 = engine::core::make_tensor(ctx, GGML_TYPE_I32, engine::core::TensorShape::from_dims({1, stage3_frames}));
    graph->keep_mask = engine::core::make_tensor(ctx, GGML_TYPE_I32, engine::core::TensorShape::from_dims({1, stage3_frames}));
    graph->attention_keys = engine::core::make_tensor(ctx, GGML_TYPE_F32, engine::core::TensorShape::from_dims({stage3_frames}));
    ggml_set_input(graph->attention_keys.tensor);
    // Upload the shared key row once; materialize the contiguous softmax mask on the backend.
    graph->attention_mask = engine::core::wrap_tensor(ggml_repeat(ctx.ggml,
        graph->attention_keys.tensor, ggml_new_tensor_2d(ctx.ggml, GGML_TYPE_F32, stage3_frames, stage3_frames)),
        engine::core::TensorShape::from_dims({stage3_frames, stage3_frames}));
    for (auto * tensor : {graph->mask1.tensor, graph->mask2.tensor, graph->mask3.tensor,
                          graph->keep_mask.tensor}) {
        ggml_set_input(tensor);
    }

    core::TensorValue x;
    if (ctx.backend_type == core::BackendType::Metal || ctx.backend_type == core::BackendType::Cpu) {
        const auto input = core::reshape_tensor(ctx, graph->input, core::TensorShape::from_dims({1, 1, input_frames, feature_dim}));
        x = build_channels_last_subsampling(ctx, input, enc_weights.subsampling, k, s,
            {graph->mask1, graph->mask2, graph->mask3});
        x = modules::LinearModule({enc.subsampling_channels * stage3_features, enc.hidden_size, true})
            .build(ctx, x, enc_weights.subsampling.projection);
    } else {
        x = modules::DepthwiseConvSubsamplingModule({feature_dim, enc.hidden_size, enc.subsampling_channels,
            static_cast<int>(k), static_cast<int>(s), 1})
            .build(ctx, graph->input, enc_weights.subsampling, {graph->mask1, graph->mask2, graph->mask3});
    }
    if (enc_weights.input_block) x = enc_weights.input_block->build(ctx, x, graph->keep_mask);

    for (int64_t layer = 0; layer < enc.layers; ++layer) {
        x = build_encoder_layer(
            ctx,
            x,
            graph->attention_mask,
            graph->keep_mask,
            encoder.project_positions(enc_weights.layers[static_cast<size_t>(layer)].pos_weight, stage3_frames),
            enc_weights.layers[static_cast<size_t>(layer)],
            enc.hidden_size,
            enc.intermediate_size,
            enc.heads,
            enc.conv_kernel,
            use_flash_attention_);
    }

    // No projector here — encoder outputs raw 1024-dim. Projection to 640 happens in decoder joint_enc.
    graph->output = x;
    const auto alloc_start = Clock::now();
    encoder.prepare(graph->output);
    debug::timing_log_scalar("parakeet_tdt.encoder.graph_alloc_ms", engine::debug::elapsed_ms(alloc_start, Clock::now()));
    debug::trace_log_scalar("parakeet_tdt.encoder.graph_buffer_bytes", static_cast<int64_t>(encoder.workspace_bytes()));
    encoder.initialize_positions(positions_.get(enc.hidden_size, stage3_frames, enc.max_position_embeddings));
    graph_ = std::move(graph);
    const double build_ms = engine::debug::elapsed_ms(build_start, Clock::now());
    debug::timing_log_scalar("parakeet_tdt.encoder.graph_build_ms", build_ms);
    debug::timing_log_scalar("parakeet_tdt.encoder.graph_rebuild_ms", build_ms);
    debug::trace_log_scalar("parakeet_tdt.encoder.graph_cache_hit", false);
    debug::trace_log_scalar("parakeet_tdt.encoder.graph_input_frames", input_frames);
    debug::trace_log_scalar("parakeet_tdt.encoder.graph_encoded_frames", stage3_frames);
}

void ParakeetFastConformerEncoderRuntime::prepare_capacity(int64_t input_frames, int64_t feature_dim) {
    ensure_graph(input_frames, feature_dim);
}

void ParakeetFastConformerEncoderRuntime::release_offline_graph() {
    graph_.reset();
}

ParakeetEncodedAudio ParakeetFastConformerEncoderRuntime::encode(
    const ParakeetFrontendFeatures & features) {
    if (features.frames <= 0 || features.feature_dim <= 0) {
        throw std::runtime_error("Parakeet TDT encoder requires positive frontend shape");
    }
    const auto wall_start = Clock::now();
    ensure_graph(features.frames, features.feature_dim);
    auto & graph = *graph_;

    const auto & enc = assets_->config.encoder;
    std::vector<float> input_scratch(static_cast<size_t>(graph.input_frames * graph.feature_dim), 0.0f);
    for (int64_t t = 0; t < features.frames; ++t) {
        for (int64_t f = 0; f < features.feature_dim; ++f) {
            input_scratch[static_cast<size_t>(t * graph.feature_dim + f)] =
                features.values[static_cast<size_t>(t * features.feature_dim + f)];
        }
    }
    engine::core::write_tensor_f32(graph.input, input_scratch);

    auto conv_out = [&enc](int64_t in) { return (in + 2 - enc.subsampling_kernel) / enc.subsampling_stride + 1; };
    const int64_t valid1 = std::min<int64_t>(graph.mask1.shape.dims[1], conv_out(features.valid_frames));
    const int64_t valid2 = std::min<int64_t>(graph.mask2.shape.dims[1], conv_out(valid1));
    const int64_t valid3 = std::min<int64_t>(graph.encoded_frames, conv_out(valid2));

    engine::modules::fill_asr_keep_mask(mask_scratch_, graph.mask1.shape.dims[1], valid1);
    engine::core::write_tensor_i32(graph.mask1, mask_scratch_);
    engine::modules::fill_asr_keep_mask(mask_scratch_, graph.mask2.shape.dims[1], valid2);
    engine::core::write_tensor_i32(graph.mask2, mask_scratch_);
    engine::modules::fill_asr_keep_mask(mask_scratch_, graph.mask3.shape.dims[1], valid3);
    engine::core::write_tensor_i32(graph.mask3, mask_scratch_);
    engine::modules::fill_asr_keep_mask(mask_scratch_, graph.encoded_frames, valid3);
    engine::core::write_tensor_i32(graph.keep_mask, mask_scratch_);

    // Attention is fully bidirectional across the real frames, but the padded
    // tail must be masked out of it.
    //
    // ensure_graph() reuses a graph whose capacity merely *exceeds* the request,
    // and the input write above zero-pads up to that capacity. Zero input does
    // not stay zero: every subsampling conv has a bias, so the padded tail
    // carries nonzero garbage into the encoder stack. An all-zero attention
    // mask lets the real frames attend to that garbage, and because softmax
    // normalizes across keys, it silently rescales every real frame's attention
    // — feeding a 60s-capacity graph a 7.4s clip drops a whole sentence from the
    // transcription.
    //
    // Mask by key column only, never by query row: that leaves the padded query
    // rows (whose outputs are discarded below anyway) with a full set of valid
    // keys, so no softmax row degenerates to all -inf and produces NaN.
    const size_t frames = static_cast<size_t>(graph.encoded_frames);
    attention_mask_scratch_.assign(frames, 0.0f);
    if (valid3 > 0 && valid3 < graph.encoded_frames) {
        std::fill(attention_mask_scratch_.begin() + valid3, attention_mask_scratch_.end(),
            -std::numeric_limits<float>::infinity());
    }
    engine::core::write_tensor_f32(graph.attention_keys, attention_mask_scratch_);

    engine::core::set_backend_threads(execution_context_->backend(), execution_context_->config().threads);
    const auto compute_start = Clock::now();
    graph.encoder->compute();
    ggml_backend_synchronize(execution_context_->backend());
    debug::timing_log_scalar("parakeet_tdt.encoder.graph.compute_ms", engine::debug::elapsed_ms(compute_start, Clock::now()));


    output_scratch_.resize(static_cast<size_t>(graph.encoded_frames * graph.decoder_hidden));
    engine::core::read_tensor_f32_into(graph.output.tensor, output_scratch_);

    if (valid3 < graph.encoded_frames) {
        for (int64_t row = valid3; row < graph.encoded_frames; ++row) {
            std::fill_n(
                output_scratch_.begin() + static_cast<std::ptrdiff_t>(row * graph.decoder_hidden),
                static_cast<std::ptrdiff_t>(graph.decoder_hidden),
                0.0f);
        }
    }

    ParakeetEncodedAudio out;
    out.values = output_scratch_;
    out.frames = graph.encoded_frames;
    out.valid_frames = valid3;
    out.hidden_size = graph.decoder_hidden;
    debug::timing_log_scalar("parakeet_tdt.encoder_ms", engine::debug::elapsed_ms(wall_start, Clock::now()));
    debug::trace_log_scalar("parakeet_tdt.encoder.valid_frames", valid3);
    return out;
}

}  // namespace engine::community_models::parakeet_tdt
