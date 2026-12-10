#include "engine/models/cohere_asr2/model.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"

namespace engine::models::cohere_asr2 {

std::pair<core::TensorValue, core::TensorValue> build_alignment_head(core::ModuleBuildContext & ctx,
    const Config & c, const AlignmentWeights & w, const core::TensorValue & timestamp_states,
    const core::TensorValue & boundary_states, const core::TensorValue & features,
    const core::TensorValue & mask, const core::TensorValue & inverse_count) {
    using core::TensorShape;
    const int64_t batch = features.shape.dims[0];
    const int64_t frames = features.shape.dims[1];
    auto ctc = modules::LinearModule({c.encoder_width, c.alignment_vocab_size, true}).build(ctx, timestamp_states, w.ctc);
    auto x = modules::LinearModule({c.encoder_width, c.boundary_width, true}).build(ctx, boundary_states, w.encoder_projection);
    x = core::reshape_tensor(ctx, x, TensorShape::from_dims({batch, frames / 8, 1, c.boundary_width}));
    x = modules::RepeatModule({TensorShape::from_dims({batch, frames / 8, 8, c.boundary_width})}).build(ctx, x);
    const auto subframes = core::reshape_tensor(ctx, w.subframes, TensorShape::from_dims({1, 1, 8, c.boundary_width}));
    x = modules::AddModule(false, true).build(ctx, x, subframes);
    x = core::reshape_tensor(ctx, x, TensorShape::from_dims({batch, frames, c.boundary_width}));
    x = modules::TransposeModule({{0, 2, 1}, 3}).build(ctx, x);
    const auto mel = modules::TransposeModule({{0, 2, 1}, 3}).build(ctx, features);
    x = modules::AddModule().build(ctx, x,
        modules::Conv1dModule({128, c.boundary_width, 5, 1, 2}).build(ctx, mel, w.mel_projection));
    for (size_t i = 0; i < w.blocks.size(); ++i) {
        const auto residual = x;
        // PyTorch's masked GroupNorm reduces over channels and valid time,
        // excluding padded frames from both moments and masking after affine.
        auto masked = modules::MulModule(true).build(ctx, x, mask);
        auto mean = modules::ReduceSumModule({2}).build(ctx, masked);
        mean = modules::ReduceSumModule({1}).build(ctx, mean);
        mean = modules::MulModule().build(ctx, mean, inverse_count);
        auto centered = modules::AddModule(false, true).build(ctx, x, modules::ScaleBiasModule({-1.0f}).build(ctx, mean));
        auto variance = modules::MulModule().build(ctx, centered, centered);
        variance = modules::MulModule(true).build(ctx, variance, mask);
        variance = modules::ReduceSumModule({2}).build(ctx, variance);
        variance = modules::ReduceSumModule({1}).build(ctx, variance);
        variance = modules::MulModule().build(ctx, variance, inverse_count);
        auto denominator = modules::SqrtModule().build(ctx, modules::ScaleBiasModule({1.0f, 1e-5f}).build(ctx, variance));
        denominator = modules::RepeatModule({centered.shape}).build(ctx, denominator);
        x = core::wrap_tensor(ggml_div(ctx.ggml, centered.tensor, denominator.tensor), centered.shape, GGML_TYPE_F32);
        const auto & b = w.blocks[i];
        const auto scale = core::reshape_tensor(ctx, *b.norm.weight, TensorShape::from_dims({1, c.boundary_width, 1}));
        const auto bias = core::reshape_tensor(ctx, *b.norm.bias, TensorShape::from_dims({1, c.boundary_width, 1}));
        x = modules::AddModule(false, true).build(ctx, modules::MulModule(true).build(ctx, x, scale), bias);
        x = modules::MulModule(true).build(ctx, x, mask);
        const int dilation = static_cast<int>(c.boundary_dilations[i]);
        x = modules::Conv1dModule({c.boundary_width, c.boundary_width, c.boundary_kernel, 1,
            dilation * static_cast<int>(c.boundary_kernel / 2), dilation}).build(ctx, x, b.conv);
        x = modules::GeluModule().build(ctx, x);
        x = modules::Conv1dModule({c.boundary_width, c.boundary_width, 1}).build(ctx, x, b.pointwise);
        x = modules::AddModule().build(ctx, residual, x);
    }
    x = modules::Conv1dModule({c.boundary_width, 2, 1}).build(ctx, x, w.classifier);
    x = modules::MulModule(true).build(ctx, x, mask);
    x = modules::TransposeModule({{0, 2, 1}, 3}).build(ctx, x);
    return {ctc, core::ensure_backend_addressable_layout(ctx, x)};
}

}  // namespace engine::models::cohere_asr2
