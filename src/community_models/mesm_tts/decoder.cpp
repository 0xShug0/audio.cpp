#include "engine/community_models/mesm_tts/decoder.h"

#include "engine/framework/modules/streaming_conv_modules.h"
#include "engine/framework/modules/structural_modules.h"

#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/conv_modules.h"
#include "engine/framework/modules/vocoders/vocos_vocoder.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/recurrent_modules.h"
#include "weights.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace engine::community_models::mesm_tts {
namespace {

void finite(const std::vector<float> & values) {
    if (!std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); }))
        throw std::invalid_argument("mesm-tts decoder produced nonfinite values");
}

}  // namespace

class Decoder::Impl {
  public:
    Impl(const ModelAssets & model, const core::ExecutionContext & execution)
        : w_(model, execution),
          graph_(execution, {"mesm_tts.decoder", 32 * 1024 * 1024, 65536}) {}

    void reset() {
        graph_.reset();
        frames_ = phonon_tokens_ = 0;
    }
    size_t graph_builds() const { return builds_; }

    ggml_tensor * project(core::ModuleBuildContext & context, ggml_tensor * x,
                          const modules::LinearWeights & weights, int64_t in, int64_t out, int64_t length) const {
        return modules::LinearModule({in, out, weights.bias.has_value(), GGML_PREC_F32})
            .build(context, core::wrap_tensor(x, core::TensorShape::from_dims({1, length, in})), weights)
            .tensor;
    }

    // The trunk and spectral head use symmetric, odd-width temporal kernels.
    ggml_tensor * temporal_projection(core::ModuleBuildContext & context, ggml_tensor * x,
                                       const modules::Conv1dWeights & weights) const {
        const auto & dims = weights.weight.shape.dims;
        const auto input = core::wrap_tensor(x, core::TensorShape::from_dims({1, x->ne[1], x->ne[0]}));
        return modules::Conv1dModule({dims[1], dims[0], dims[2], 1, int(dims[2] / 2)})
            .build(context, input, weights, modules::Conv1dLayout::ChannelsLast).tensor;
    }

    // Instance normalization over the time axis, two-pass like the export.
    ggml_tensor * inorm(core::ModuleBuildContext &, ggml_tensor * x, const modules::NormWeights & weights,
                        int64_t channels, int64_t length) const {
        auto * ctx = ctx_;
        const double inv = 1.0 / static_cast<double>(length);
        auto * mean = ggml_scale(ctx, ggml_sum_rows(ctx, ggml_cont(ctx, ggml_transpose(ctx, x))), inv);
        auto * centered = ggml_sub(ctx, x, ggml_reshape_2d(ctx, mean, channels, 1));
        auto * variance = ggml_scale(ctx, ggml_sum_rows(ctx, ggml_cont(ctx, ggml_transpose(ctx, ggml_sqr(ctx, centered)))), inv);
        auto * denom = ggml_sqrt(ctx, ggml_add(ctx, variance, w_.eps.tensor));
        auto * normalized = ggml_div(ctx, centered, ggml_reshape_2d(ctx, denom, channels, 1));
        return ggml_add(ctx, ggml_mul(ctx, normalized, ggml_reshape_2d(ctx, weights.weight->tensor, channels, 1)),
                        ggml_reshape_2d(ctx, weights.bias->tensor, channels, 1));
    }

    ggml_tensor * ln_channels(core::ModuleBuildContext & context, ggml_tensor * x,
                              const modules::NormWeights & weights, int64_t channels, int64_t length) const {
        return modules::LayerNormModule({channels, kEps})
            .build(context, core::wrap_tensor(x, core::TensorShape::from_dims({1, length, channels})), weights)
            .tensor;
    }

    ggml_tensor * activate(core::ModuleBuildContext & context, ggml_tensor * x,
                            const modules::ChannelAffineWeights * affine = nullptr) const {
        auto value = core::wrap_tensor(x, core::TensorShape::from_dims({1, x->ne[1], x->ne[0]}));
        if (affine) {
            value = modules::MulModule(true).build(context, value, affine->scale);
            value = modules::AddModule(false, true).build(context, value, affine->bias);
        }
        return modules::LeakyReluModule({0.2F}).build(context, value).tensor;
    }

    ggml_tensor * residual_sum(core::ModuleBuildContext & context, ggml_tensor * x, ggml_tensor * skip) const {
        const auto shape = core::TensorShape::from_dims({1, x->ne[1], x->ne[0]});
        auto sum = modules::ResidualAddModule().build(context, core::wrap_tensor(x, shape), core::wrap_tensor(skip, shape));
        return modules::ScaleBiasModule({kDamp, 0}).build(context, sum).tensor;
    }

    ggml_tensor * depthwise(core::ModuleBuildContext & context, ggml_tensor * x,
                            const modules::DepthwiseConv1dWeights & weights, int dilation = 1) const {
        const auto taps = weights.weight.shape.last_dim();
        const modules::TransposeModule swap({{0, 2, 1, 3}, 3});
        auto input = core::wrap_tensor(x, core::TensorShape::from_dims({1, x->ne[1], x->ne[0]}));
        auto conv = modules::DepthwiseConv1dModule({x->ne[0], taps, 1, int(taps / 2) * dilation, dilation})
            .build(context, swap.build(context, input), weights);
        return ggml_cont(context.ggml, swap.build(context, conv).tensor);
    }

    // mesm uses 1e-5 throughout its spectral head. build_vocos_backbone fixes epsilon at 1e-6.
    void build_head(core::ModuleBuildContext & context, ggml_tensor * input) {
        const auto length = input->ne[1];
        const auto width = w_.head.embed.weight.shape.at(0);
        auto * state = temporal_projection(context, input, w_.head.embed);
        state = ln_channels(context, state, w_.head.input_norm, width, length);
        const auto shape = core::TensorShape::from_dims({1, length, width});
        for (size_t i = 0; i < w_.head.blocks.size(); ++i) {
            const auto & block = w_.head.blocks[i];
            const auto hidden = block.expansion.weight.shape.at(0);
            auto * x = depthwise(context, state, block.depthwise);
            x = ln_channels(context, x, block.norm, width, length);
            x = project(context, x, block.expansion, width, hidden, length);
            x = project(context, gelu(context, x), block.projection, hidden, width, length);
            auto scaled = modules::MulModule(true).build(context, core::wrap_tensor(x, shape), block.gamma);
            state = modules::ResidualAddModule().build(context, core::wrap_tensor(state, shape), scaled).tensor;
        }
        state = ln_channels(context, state, w_.head.final_norm, width, length);
        head_out_ = ggml_cont(ctx_, project(context, state, w_.head.head, width, w_.head.head.weight.shape.at(0), length));
        if (w_.architecture == Architecture::Phonon)
            scalar_out_ = ggml_cont(ctx_, project(context, state, w_.head_scalar, width, 96, length));
    }

    void prepare_indices(core::ModuleBuildContext & context, int64_t frames) {
        up_index_ = core::make_tensor(context, GGML_TYPE_I32, core::TensorShape::from_dims({2 * frames}));
        conv_index_ = core::make_tensor(context, GGML_TYPE_I32, core::TensorShape::from_dims({2 * frames}));
        ggml_set_input(up_index_.tensor);
        ggml_set_input(conv_index_.tensor);
        for (auto & tap : tap_indices_) {
            tap = core::make_tensor(context, GGML_TYPE_I32, core::TensorShape::from_dims({frames}));
            ggml_set_input(tap.tensor);
        }
    }

    void finish_build(int64_t frames, int64_t tokens = 0) {
        for (auto * tensor : {energy_out_, f0_out_, head_out_, scalar_out_, trunk_out_}) {
            if (!tensor) continue;
            ggml_set_output(tensor);
            ggml_build_forward_expand(graph_.graph(), tensor);
        }
        graph_.allocate();
        frames_ = frames;
        phonon_tokens_ = tokens;
        ++builds_;
    }

    // Nearest 2x upsample along time via a gathered row index.
    ggml_tensor * upsample(ggml_tensor * x) const { return ggml_get_rows(ctx_, x, up_index_.tensor); }

    // Depthwise transposed convolution k3 stride 2 with output_padding 1, in the
    // phasing the kernel admits: out[2t] = w1*x[t], out[2t+1] = w0*x[t+1] + w2*x[t].
    ggml_tensor * conv_transpose_dw(core::ModuleBuildContext & context, ggml_tensor * x,
                                    const core::TensorValue & columns, ggml_tensor * bias,
                                    core::TensorValue zero, int64_t channels, int64_t length) const {
        auto * ctx = context.ggml;
        const auto column = [&](int k) {
            return ggml_cont(ctx, ggml_view_2d(ctx, columns.tensor, channels, 1, columns.tensor->nb[1],
                                static_cast<size_t>(k) * channels * sizeof(float)));
        };
        // x lives at frame resolution; the interleave below produces the 2x grid.
        const int64_t src_len = x->ne[1];
        auto * even = ggml_mul(ctx, x, column(1));
        auto * head_view = ggml_cont(ctx, ggml_view_2d(ctx, x, channels, src_len - 1, x->nb[1], x->nb[1]));

        auto * shifted = ggml_cont(ctx, ggml_concat(ctx, head_view, zero.tensor, 1));
        auto * odd = ggml_add(ctx, ggml_mul(ctx, shifted, column(0)), ggml_mul(ctx, x, column(2)));

        auto * interleaved = ggml_concat(ctx, even, odd, 1);
        (void)length;
        return ggml_add(ctx, ggml_get_rows(ctx, interleaved, conv_index_.tensor), bias);
    }

    ggml_tensor * gelu(core::ModuleBuildContext & context, ggml_tensor * x) const {
        return modules::GeluModule({modules::GeluApproximation::ExactErf})
            .build(context, core::wrap_tensor(x, core::TensorShape::from_dims({1, x->ne[1], x->ne[0]})))
            .tensor;
    }

    // Single-channel k3 stride-2 convolution (output_padding 1) over the padded
    // input, gathered with per-tap row indices: out[j] = b + sum_k w[k] * x[2j + k].
    ggml_tensor * conv_scalar(core::ModuleBuildContext & context, ggml_tensor * x, ggml_tensor * weight,
                              ggml_tensor * bias) const {
        auto * ctx = context.ggml;
        auto * padded = ggml_pad_ext(ctx, x, 0, 0, 1, 1, 0, 0, 0, 0);
        ggml_tensor * out = nullptr;
        for (int k = 0; k < 3; ++k) {
            auto * term = ggml_mul(ctx, ggml_get_rows(ctx, padded, tap_indices_[static_cast<size_t>(k)].tensor),
                                   ggml_view_1d(ctx, weight, 1, static_cast<size_t>(k) * sizeof(float)));
            out = out == nullptr ? term : ggml_add(ctx, out, term);
        }
        return ggml_add(ctx, out, bias);
    }

    ggml_tensor * concat_channels(core::ModuleBuildContext & context, std::initializer_list<ggml_tensor *> parts) const {
        auto * ctx = context.ggml;
        auto it = parts.begin();
        auto * joined = *it++;
        for (; it != parts.end(); ++it) joined = ggml_concat(ctx, joined, *it, 0);
        return joined;
    }

    ggml_tensor * up_stage(core::ModuleBuildContext & context, ggml_tensor * front, int64_t frames) {
        const auto doubled = frames * 2;
        const bool gup = w_.architecture == Architecture::HeartV2G;
        const auto normalize = [&](ggml_tensor * x, const modules::NormWeights & norm, int64_t width, int64_t length) {
            return gup ? ln_channels(context, x, norm, width, length) : inorm(context, x, norm, width, length);
        };
        auto * skip = project(context, upsample(front), w_.up_skip, w_.up_channels, w_.up_out, doubled);
        auto * pre = activate(context, normalize(front, w_.up_pre_norm, w_.up_channels, frames));
        auto * transposed = conv_transpose_dw(context, pre, w_.up_deconv, w_.up_deconv_bias, w_.zero_up, w_.up_channels, frames);
        auto * projected = temporal_projection(context, transposed, w_.up_conv_in);
        const auto apply = [&](ggml_tensor * x, const PreNormConv & layer) {
            auto * y = normalize(x, layer.norm, w_.up_out, doubled);
            return temporal_projection(context, activate(context, y), layer.conv);
        };
        auto * residual = residual_sum(context, apply(projected, w_.up_res[0]), skip);
        auto * body = apply(residual, w_.up_res[1]);
        return residual_sum(context, apply(body, w_.up_res[2]), residual);
    }

    void build(int64_t frames) {
        reset();
        auto context = graph_.build_context();
        ctx_ = context.ggml;
        features_ = core::make_tensor(context, GGML_TYPE_F32, core::TensorShape::from_dims({frames, kFeatures}));
        ggml_set_input(features_.tensor);
        hidden_ = core::make_tensor(context, GGML_TYPE_F32, core::TensorShape::from_dims({frames, w_.hidden_channels}));
        ggml_set_input(hidden_.tensor);
        prepare_indices(context, frames);

        // Source summary and the 192-channel front at frame resolution.
        auto * src = project(context, features_.tensor, w_.src, kFeatures, narrow_width, frames);
        auto * front = inorm(context, hidden_.tensor, w_.front_norm1, w_.up_channels, frames);
        front = activate(context, front);
        front = temporal_projection(context, front, w_.front_conv1);
        front = inorm(context, front, w_.front_norm2, w_.up_channels, frames);
        front = activate(context, front);
        front = temporal_projection(context, front, w_.front_conv2);
        front = residual_sum(context, front, hidden_.tensor);

        build_heart(context, src, up_stage(context, front, frames), frames);
    }

    void build_heart(core::ModuleBuildContext & context, ggml_tensor * src, ggml_tensor * wide_up, int64_t frames) {
        const auto doubled = 2 * frames;

        // Scalar heads at 2x resolution, folded back to frame resolution.
        auto * scalar0 = conv_scalar(context, project(context, wide_up, w_.scalar0_proj, w_.up_out, 1, doubled),
                                     w_.scalar0_down, w_.scalar0_down_bias);
        // The 2x-rate scalar1 projection is the vocoder's F0 curve (q5).
        auto * f0 = ggml_mul(ctx_, project(context, wide_up, w_.scalar1_proj, w_.up_out, 1, doubled), w_.gain.tensor);
        f0_out_ = ggml_cont(ctx_, f0);
        auto * scalar1 = conv_scalar(context, f0, w_.scalar1_down, w_.scalar1_down_bias);

        build_trunk(context, features_.tensor, src, scalar1, scalar0, frames);
    }

    // v2g front: the decoder performs the frame expansion itself. run_v2g feeds
    // the gathered frame-level features/hidden, the three per-frame position
    // scalars and the token-mean hidden; this builds the gfront, the four gup
    // bottleneck blocks, the mid convolutions, the two-path upsample, the scalar
    // F0 heads, the norm-free trunk and the shared ConvNeXt head.
    void build_v2g(int64_t frames) {
        reset();
        auto context = graph_.build_context();
        ctx_ = context.ggml;
        features_ = core::make_tensor(context, GGML_TYPE_F32, core::TensorShape::from_dims({frames, kFeatures}));
        ggml_set_input(features_.tensor);
        hidden_ = core::make_tensor(context, GGML_TYPE_F32, core::TensorShape::from_dims({frames, w_.hidden_channels}));
        ggml_set_input(hidden_.tensor);
        scalar_in_ = core::make_tensor(context, GGML_TYPE_F32, core::TensorShape::from_dims({frames, 3}));
        ggml_set_input(scalar_in_.tensor);
        token_mean_ = core::make_tensor(context, GGML_TYPE_F32, core::TensorShape::from_dims({frames, w_.hidden_channels}));
        ggml_set_input(token_mean_.tensor);
        prepare_indices(context, frames);

        // Source summary and the gfront over [gathered hidden | scalars | mean].
        auto * src = project(context, features_.tensor, w_.src, kFeatures, narrow_width, frames);
        auto * gfront_in = concat_channels(context, {hidden_.tensor, scalar_in_.tensor, token_mean_.tensor});
        auto * front = project(context, gfront_in, w_.gfront, 2 * w_.hidden_channels + 3, w_.up_channels, frames);

        // Four bottleneck blocks: x + down(gelu(up(ln(dw(x))))). The depthwise
        // convolutions are dilated 1/2/4/8 (a WaveNet-style stack).
        static const int64_t kDilations[4] = {1, 2, 4, 8};
        auto * stage = front;
        for (int block = 0; block < 4; ++block) {
            const auto index = static_cast<size_t>(block);
            auto * conv = depthwise(context, stage, w_.gup_dw[index],
                                    kDilations[block]);
            conv = ln_channels(context, conv, w_.gup_norm[index], w_.up_channels, frames);
            conv = project(context, conv, w_.gup_up[index], w_.up_channels, w_.gup_ffn, frames);
            conv = gelu(context, conv);
            conv = project(context, conv, w_.gup_down[index], w_.gup_ffn, w_.up_channels, frames);
            stage = ggml_add(ctx_, stage, conv);
        }

        // Mid convolutions with a scaled residual.
        auto * mid = stage;
        for (const auto & layer : w_.gup_mid) {
            mid = ln_channels(context, mid, layer.norm, w_.up_channels, frames);
            mid = temporal_projection(context, activate(context, mid), layer.conv);
        }
        auto * wide_in = residual_sum(context, mid, stage);
        build_heart(context, src, up_stage(context, wide_in, frames), frames);
    }

    DecoderResult execute(int64_t frames) {
        std::vector<int32_t> up_index(static_cast<size_t>(2 * frames)), conv_index(static_cast<size_t>(2 * frames));
        for (int64_t t = 0; t < frames; ++t) {
            up_index[static_cast<size_t>(2 * t)] = static_cast<int32_t>(t);
            up_index[static_cast<size_t>(2 * t + 1)] = static_cast<int32_t>(t);
            conv_index[static_cast<size_t>(2 * t)] = static_cast<int32_t>(t);
            conv_index[static_cast<size_t>(2 * t + 1)] = static_cast<int32_t>(frames + t);
        }
        core::write_tensor_i32(up_index_, up_index);
        core::write_tensor_i32(conv_index_, conv_index);
        for (int k = 0; k < 3; ++k) {
            std::vector<int32_t> taps(static_cast<size_t>(frames));
            for (int64_t j = 0; j < frames; ++j) taps[static_cast<size_t>(j)] = static_cast<int32_t>(2 * j + k);
            core::write_tensor_i32(tap_indices_[static_cast<size_t>(k)], taps);
        }
        graph_.compute();
        DecoderResult result;
        result.frames = frames;
        const auto read = [](ggml_tensor * tensor, std::vector<float> & data) {
            core::read_tensor_f32_into(tensor, data);
            finite(data);
        };
        read(head_out_, result.head);
        if (w_.architecture == Architecture::Phonon) {
            read(scalar_out_, result.head_scalar);
            read(energy_out_, result.energy);
            read(trunk_out_, result.trunk);
        } else {
            read(f0_out_, result.f0);
        }
        return result;
    }

    DecoderResult run(const DecoderInput & input) {
        if (w_.architecture == Architecture::Phonon) return run_phonon(input);
        if (w_.architecture == Architecture::HeartV2G) return run_v2g(input);
        const auto frames = static_cast<int64_t>(input.features.size()) / kFeatures;
        if (frames < 1 || input.features.size() != static_cast<size_t>(frames) * kFeatures ||
            input.hidden.size() != static_cast<size_t>(frames) * w_.hidden_channels)
            throw std::invalid_argument("invalid mesm-tts decoder input shape");
        finite(input.features);
        finite(input.hidden);
        if (frames_ != frames) build(frames);
        core::write_tensor_f32(features_, input.features);
        core::write_tensor_f32(hidden_, input.hidden);
        return execute(frames);
    }

    void build_trunk(core::ModuleBuildContext & context, ggml_tensor * features, ggml_tensor * summary,
                     ggml_tensor * first, ggml_tensor * second, int64_t frames, int64_t tokens = 0) {
        const bool normalized = w_.architecture != Architecture::HeartV2G;
        const auto block = [&](ggml_tensor * input, const ResidualWeights & layer, int64_t width,
                               int64_t out, bool upsample_time) {
            const auto length = upsample_time ? 2 * frames : frames;
            auto * skip = project(context, upsample_time ? upsample(input) : input, layer.skip, width, out, length);
            auto * body = normalized ? inorm(context, input, layer.norm1, width, frames) : input;
            body = activate(context, body, &layer.affine1);
            if (upsample_time)
                body = conv_transpose_dw(context, body, w_.trunk_deconv, w_.trunk_deconv_bias, w_.zero_wide, width, frames);
            body = temporal_projection(context, body, layer.conv1);
            if (normalized) body = inorm(context, body, layer.norm2, out, length);
            body = activate(context, body, normalized ? &layer.affine2 : nullptr);
            return residual_sum(context, temporal_projection(context, body, layer.conv2), skip);
        };
        auto * stream = block(concat_channels(context, {features, first, second}), w_.initial, w_.trunk_input, w_.trunk_channels_out, false);
        auto * concat = concat_channels(context, {stream, summary, first, second});
        for (size_t i = 0; i < w_.blocks.size(); ++i) {
            stream = block(concat, w_.blocks[i], w_.concat_channels, w_.trunk_channels_out, false);
            concat = concat_channels(context, {stream, summary, first, second});
        }
        auto * output = block(concat, w_.wide, w_.concat_channels, w_.head_input_channels, true);
        if (w_.architecture == Architecture::Phonon) trunk_out_ = ggml_cont(ctx_, output);
        build_head(context, output);
        finish_build(frames, tokens);
    }

    void build_phonon(int64_t frames, int64_t tokens) {
        reset();
        auto context = graph_.build_context();
        ctx_ = context.ggml;
        hidden_ = core::make_tensor(context, GGML_TYPE_F32, core::TensorShape::from_dims({frames, w_.hidden_channels}));
        ggml_set_input(hidden_.tensor);
        hidden_pre_ = core::make_tensor(context, GGML_TYPE_F32, core::TensorShape::from_dims({frames, w_.hidden_channels}));
        ggml_set_input(hidden_pre_.tensor);
        token_features_ = core::make_tensor(context, GGML_TYPE_F32, core::TensorShape::from_dims({tokens, w_.content_proj_in}));
        ggml_set_input(token_features_.tensor);
        frame_index_ = core::make_tensor(context, GGML_TYPE_I32, core::TensorShape::from_dims({frames}));
        ggml_set_input(frame_index_.tensor);
        timing_in_ = core::make_tensor(context, GGML_TYPE_F32, core::TensorShape::from_dims({frames, 3}));
        ggml_set_input(timing_in_.tensor);
        pos_in_ = core::make_tensor(context, GGML_TYPE_F32, core::TensorShape::from_dims({frames}));
        ggml_set_input(pos_in_.tensor);
        prepare_indices(context, frames);
        const int64_t doubled = 2 * frames;

        // Front: conv k3 -> norm -> leaky -> conv k3 -> residual (the pre-norm
        // BiLSTM output) -> damp.
        auto * front = temporal_projection(context, hidden_.tensor, w_.front_conv1);
        front = activate(context, inorm(context, front, w_.front_norm2, w_.hidden_channels, frames));
        front = temporal_projection(context, front, w_.front_conv2);
        front = residual_sum(context, front, hidden_pre_.tensor);

        auto * wide = up_stage(context, front, frames);

        // Scalar heads at 2x resolution: a gated log-energy and a mean, folded
        // back to frame resolution as (channel, parity) pairs.
        auto * energy = ggml_mul(ctx_, project(context, wide, w_.scalar0_proj, w_.up_out, 1, doubled),
                                 w_.gain.tensor);
        energy_out_ = ggml_cont(ctx_, energy); // The post-gain scalar the carved vocoder consumes.
        auto * mask = ggml_relu(ctx_, ggml_sgn(ctx_, ggml_sub(ctx_, energy, w_.clip10.tensor)));
        // max(energy, 10) without ggml_clamp: clamp returns a view of its input
        // and clobbers the shared buffer in place.
        auto * clipped = ggml_add(ctx_, ggml_relu(ctx_, ggml_sub(ctx_, energy, w_.clip10.tensor)), w_.clip10.tensor);
        auto * gated_log = ggml_mul(ctx_, mask,
            ggml_log(ctx_, ggml_div(ctx_, clipped, w_.div180.tensor)));
        auto * scalar1_raw = project(context, wide, w_.scalar1_proj, w_.up_out, 1, doubled);
        auto * mean = ggml_div(ctx_, scalar1_raw, w_.div8.tensor);
        const auto pair = [&](ggml_tensor * scalar) {
            // {1, 2F} -> {2, F} view: column f holds the (even, odd) pair.
            return ggml_view_2d(ctx_, scalar, 2, frames, 2 * sizeof(float), 0);
        };
        auto * folded =
            concat_channels(context, {pair(mask), pair(gated_log), pair(mean)});

        // Linear-phase position encoding: ((600f + 300 - 960) / 1920) * 2pi.
        auto * phase = ggml_scale(ctx_, pos_in_.tensor, 600.0F);
        phase = ggml_add(ctx_, phase, w_.phase300.tensor);
        phase = ggml_sub(ctx_, phase, w_.phase960.tensor);
        phase = ggml_div(ctx_, phase, w_.phase1920.tensor);
        phase = ggml_scale(ctx_, phase, 6.2831855F);
        auto * positions = concat_channels(context, {
            ggml_reshape_2d(ctx_, ggml_sin(ctx_, phase), 1, frames),
            ggml_reshape_2d(ctx_, ggml_cos(ctx_, phase), 1, frames)});

        // Content path: project the token features to 128 channels, gather to
        // frames and concatenate [content | timing | position | scalars].
        auto * content = project(context, token_features_.tensor, w_.phonon_content_proj, w_.content_proj_in, w_.content_out,
                                 tokens);
        auto * gathered = ggml_get_rows(ctx_, content, frame_index_.tensor);
        auto * concat = concat_channels(context, {gathered, timing_in_.tensor, positions, folded});
        auto * mixed = project(context, concat, w_.phonon_content_conv, w_.content_concat, w_.hidden_channels, frames);

        // Content BiLSTM (the wnet residual source), then the decoder WaveNet
        // stack: dilated depthwise conv, norm, FFN, residual; a final norm.
        auto sequence = modules::BidirectionalLSTMModule(
                              modules::LSTMSequenceConfig{w_.hidden_channels, w_.content_hidden})
                            .build(context,
                                   core::wrap_tensor(mixed, core::TensorShape::from_dims({frames, w_.hidden_channels})),
                                   w_.phonon_zero_hidden, w_.phonon_zero_hidden, w_.phonon_zero_hidden,
                                   w_.phonon_zero_hidden, w_.phonon_content_lstm)
                            .sequence;
        auto * stream2 = core::wrap_tensor(ggml_cont(ctx_, sequence.tensor), sequence.shape).tensor;
        const std::array<int64_t, 4> dilations{1, 2, 4, 8};
        for (int block = 0; block < 4; ++block) {
            auto * conv = depthwise(context, stream2, w_.phonon_wnet_dw[static_cast<size_t>(block)],
                                    dilations[static_cast<size_t>(block)]);
            auto * normalized = ln_channels(context, conv, w_.phonon_wnet_norm[static_cast<size_t>(block)],
                                            w_.hidden_channels, frames);
            auto * ffn = project(context, gelu(context,
                                 project(context, normalized, w_.phonon_wnet_up[static_cast<size_t>(block)],
                                         w_.hidden_channels, w_.phonon_wnet_ffn, frames)),
                w_.phonon_wnet_down[static_cast<size_t>(block)], w_.phonon_wnet_ffn, w_.hidden_channels, frames);
            stream2 = ggml_add(ctx_, stream2, ffn);
        }
        // The final norm's output is the trunk's input (zW), not the residual.
        stream2 = ln_channels(context, stream2, w_.phonon_wnet_out_norm, w_.hidden_channels, frames);

        // Trunk: two 1x1 projections of the wnet output, the summary, the
        // stride-2 smoothings of the raw scalars, then the 66/322-channel
        // residual blocks (each re-concatenating the summary and scalars).
        auto * proj0 = project(context, stream2, w_.phonon_src0, w_.hidden_channels, w_.src_out, frames);
        auto * proj1 = project(context, stream2, w_.phonon_src1, w_.hidden_channels, w_.src_out, frames);
        auto * summary_in = concat_channels(context, {proj1, proj0});
        auto * summary = project(context, summary_in, w_.phonon_summary, 2 * w_.src_out, w_.summary_ch, frames);
        auto * mean_down = conv_scalar(context, scalar1_raw, w_.phonon_smooth0.tensor, w_.phonon_smooth0_bias);
        auto * energy_down = conv_scalar(context, energy, w_.phonon_smooth1.tensor, w_.phonon_smooth1_bias);
        build_trunk(context, summary_in, summary, energy_down, mean_down, frames, tokens);
    }

    DecoderResult run_phonon(const DecoderInput & input) {
        const int64_t tokens = static_cast<int64_t>(input.features.size()) / w_.content_proj_in;
        const int64_t frames = input.frames;
        if (tokens < 1 || frames < 1 || input.features.size() != static_cast<size_t>(tokens) * w_.content_proj_in ||
            input.hidden.size() != static_cast<size_t>(frames) * w_.hidden_channels ||
            input.hidden_pre.size() != static_cast<size_t>(frames) * w_.hidden_channels ||
            input.frame_index.size() != static_cast<size_t>(frames) ||
            input.timing.size() != static_cast<size_t>(frames) * 3)
            throw std::invalid_argument("invalid mesm-tts Phonon decoder input shape");
        finite(input.features);
        finite(input.hidden);
        finite(input.hidden_pre);
        finite(input.timing);
        for (const auto index : input.frame_index)
            if (index < 0 || index >= tokens) throw std::invalid_argument("mesm-tts frame index out of range");
        if (frames_ != frames || phonon_tokens_ != tokens) build_phonon(frames, tokens);
        core::write_tensor_f32(hidden_, input.hidden);
        core::write_tensor_f32(hidden_pre_, input.hidden_pre);
        core::write_tensor_f32(token_features_, input.features);
        core::write_tensor_i32(frame_index_, input.frame_index);
        core::write_tensor_f32(timing_in_, input.timing);
        std::vector<float> positions(static_cast<size_t>(frames));
        for (int64_t f = 0; f < frames; ++f) positions[static_cast<size_t>(f)] = static_cast<float>(f);
        core::write_tensor_f32(pos_in_, positions);
        return execute(frames);
    }

    // v2g run: build the frame expansion on the CPU (the text side already
    // applied speed and rounded the durations), then drive build_v2g's graph.
    DecoderResult run_v2g(const DecoderInput & input) {
        const int64_t tokens = static_cast<int64_t>(input.durations.size());
        const int64_t frames = input.frames;
        if (tokens < 1 || frames < 1 || input.features.size() != static_cast<size_t>(tokens) * kFeatures ||
            input.hidden.size() != static_cast<size_t>(tokens) * static_cast<size_t>(w_.hidden_channels))
            throw std::invalid_argument("invalid mesm-tts v2g decoder input shape");
        finite(input.features);
        finite(input.hidden);
        // Cumulative durations give the frame->token map and each token's start.
        std::vector<int64_t> ends(static_cast<size_t>(tokens), 0);
        int64_t total = 0;
        for (int64_t t = 0; t < tokens; ++t) {
            const int64_t duration = input.durations[static_cast<size_t>(t)];
            if (duration < 1) throw std::invalid_argument("mesm-tts v2g durations must be at least one");
            total += duration;
            ends[static_cast<size_t>(t)] = total;
        }
        if (total != frames) throw std::invalid_argument("mesm-tts v2g durations do not sum to the frame count");
        std::vector<float> mean_hidden(static_cast<size_t>(w_.hidden_channels), 0.0F);
        for (int64_t t = 0; t < tokens; ++t)
            for (int64_t c = 0; c < w_.hidden_channels; ++c)
                mean_hidden[static_cast<size_t>(c)] += input.hidden[static_cast<size_t>(t) * w_.hidden_channels + c];
        const float inverse_tokens = 1.0F / static_cast<float>(tokens);
        for (float & value : mean_hidden) value *= inverse_tokens;
        std::vector<float> gathered_features(static_cast<size_t>(frames) * kFeatures);
        std::vector<float> gathered_hidden(static_cast<size_t>(frames) * w_.hidden_channels);
        std::vector<float> scalars(static_cast<size_t>(frames) * 3);
        std::vector<float> token_mean(static_cast<size_t>(frames) * w_.hidden_channels);
        int64_t token = 0;
        for (int64_t f = 0; f < frames; ++f) {
            while (token < tokens && ends[static_cast<size_t>(token)] <= f) ++token;
            const int64_t duration = input.durations[static_cast<size_t>(token)];
            const int64_t start = ends[static_cast<size_t>(token)] - duration;
            const float position = static_cast<float>(f - start);
            scalars[static_cast<size_t>(f) * 3 + 0] = (position + 0.5F) / static_cast<float>(duration);
            scalars[static_cast<size_t>(f) * 3 + 1] = static_cast<float>(duration) / 10.0F;
            scalars[static_cast<size_t>(f) * 3 + 2] = 1.0F / static_cast<float>(duration);
            for (int64_t c = 0; c < kFeatures; ++c)
                gathered_features[static_cast<size_t>(f) * kFeatures + c] =
                    input.features[static_cast<size_t>(token) * kFeatures + c];
            for (int64_t c = 0; c < w_.hidden_channels; ++c) {
                const auto index = static_cast<size_t>(f) * w_.hidden_channels + c;
                gathered_hidden[index] = input.hidden[static_cast<size_t>(token) * w_.hidden_channels + c];
                token_mean[index] = mean_hidden[static_cast<size_t>(c)];
            }
        }
        if (frames_ != frames) build_v2g(frames);
        core::write_tensor_f32(features_, gathered_features);
        core::write_tensor_f32(hidden_, gathered_hidden);
        core::write_tensor_f32(scalar_in_, scalars);
        core::write_tensor_f32(token_mean_, token_mean);
        return execute(frames);
    }

  private:
    DecoderWeights w_;
    core::PreparedGraph graph_;
    ggml_context * ctx_ = nullptr;
    core::TensorValue features_, hidden_, up_index_, conv_index_;
    std::array<core::TensorValue, 3> tap_indices_{};
    core::TensorValue scalar_in_, token_mean_;
    int64_t phonon_tokens_ = 0;
    core::TensorValue token_features_, frame_index_, timing_in_, pos_in_;
    core::TensorValue hidden_pre_;
    ggml_tensor * head_out_ = nullptr, * f0_out_ = nullptr, * scalar_out_ = nullptr;
    ggml_tensor * energy_out_ = nullptr, * trunk_out_ = nullptr;
    int64_t frames_ = 0;
    size_t builds_ = 0;
};

Decoder::Decoder(const ModelAssets & model, const core::ExecutionContext & execution)
    : impl_(std::make_unique<Impl>(model, execution)) {}
Decoder::~Decoder() = default;
DecoderResult Decoder::run(const DecoderInput & input) { return impl_->run(input); }
void Decoder::reset() { impl_->reset(); }
size_t Decoder::graph_builds() const { return impl_->graph_builds(); }

}  // namespace engine::community_models::mesm_tts
