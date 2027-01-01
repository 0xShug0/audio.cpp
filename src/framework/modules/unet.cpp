#include "engine/framework/modules/unet.h"

#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"

#include <stdexcept>
#include <vector>

namespace engine::modules {

core::TensorValue UNetResBlock2dModule::build(
    core::ModuleBuildContext & ctx, const core::TensorValue & input, const core::TensorValue & embedding,
    const UNetResBlock2dWeights & weights) const {
    core::validate_rank_between(input, 4, 4, "U-Net residual input");
    const int64_t batch = input.shape.dims[0];
    const int64_t in = input.shape.dims[1];
    const int64_t out = weights.in_conv.weight.shape.dims[0];
    const bool affine = config_.conditioning == UNetConditioning::ShiftScaleAfterNorm;
    if (embedding.shape.prefix_elements() != batch) {
        throw std::invalid_argument("U-Net requires one conditioning vector per batch item");
    }
    auto h = GroupNormModule({in, config_.groups, config_.epsilon}).build(ctx, input, weights.in_norm);
    h = SiluModule().build(ctx, h);
    h = Conv2dModule({in, out, 3, 3, 1, 1, 1, 1}).build(ctx, h, weights.in_conv);
    const auto projection = LinearModule({embedding.shape.last_dim(), affine ? 2 * out : out, true})
        .build(ctx, embedding, weights.projection);
    const GroupNormModule norm({out, config_.groups, config_.epsilon});
    if (affine) {
        h = norm.build(ctx, h, weights.out_norm);
        auto * g = ctx.ggml;
        // The two projections are interleaved per batch row. SCALE requires
        // packed channel planes, even for a single conditioning vector.
        const size_t stride = out * sizeof(float);
        const auto channels = [&](size_t offset) {
            auto * rows = ggml_view_2d(g, projection.tensor, out, batch, 2 * stride, offset);
            if (!ggml_is_contiguous(rows)) rows = ggml_cont(g, rows);
            return ggml_reshape_4d(g, rows, 1, 1, out, batch);
        };
        auto * shift = channels(0);
        auto * scale = ggml_scale_bias(g, channels(stride), 1.0f, 1.0f);
        h = core::wrap_tensor(ggml_add(g, ggml_mul(g, h.tensor, scale), shift), h.shape);
    } else {
        auto bias = core::reshape_tensor(ctx, projection, core::TensorShape::from_dims({batch, out, 1, 1}));
        h = AddModule().build(ctx, h, RepeatModule({h.shape}).build(ctx, bias));
        h = norm.build(ctx, h, weights.out_norm);
    }
    h = SiluModule().build(ctx, h);
    h = Conv2dModule({out, out, 3, 3, 1, 1, 1, 1}).build(ctx, h, weights.out_conv);
    auto residual = input;
    if (weights.skip) residual = Conv2dModule({in, out, 1, 1}).build(ctx, input, *weights.skip);
    return AddModule().build(ctx, residual, h);
}

core::TensorValue UNetModule::build(
    core::ModuleBuildContext & ctx, core::TensorValue x, const UNetStages & stages) const {
    if (!config_.levels || !stages.encoder || !stages.middle || !stages.decoder) {
        throw std::invalid_argument("U-Net requires paired stages and a bottleneck");
    }
    core::validate_rank_between(x, 3, 4, "U-Net input");
    std::vector<core::TensorValue> skips;
    skips.reserve(config_.levels);
    for (size_t i = 0; i < config_.levels; ++i) {
        x = stages.encoder(i, x);
        skips.push_back(x);
        if (stages.downsample) x = stages.downsample(i, x);
    }
    x = stages.middle(x);
    for (size_t i = 0; i < config_.levels; ++i) {
        if (stages.upsample) x = stages.upsample(i, x);
        const auto & skip = skips.back();
        if (config_.skip == UNetSkip::Add) {
            core::validate_shape(x, skip.shape, "additive U-Net skip");
            x = AddModule().build(ctx, x, skip);
        } else {
            x = ConcatModule({1}).build(ctx, x, skip);
        }
        skips.pop_back();
        x = stages.decoder(i, x);
    }
    return x;
}

}  // namespace engine::modules
