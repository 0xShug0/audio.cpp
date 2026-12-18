#pragma once

#include "engine/framework/assets/resource_bundle.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/weight_binding.h"

#include <memory>
#include <string>
#include <vector>

namespace engine::community_models::speaker_encoders {
using core::ModuleBuildContext;
using core::TensorShape;
using core::TensorValue;
using core::ensure_backend_addressable_layout;
using core::reshape_tensor;
namespace binding = modules::binding;
constexpr auto f32 = assets::TensorStorageType::F32;

struct Assets {
    std::string family;
    assets::ResourceBundle resources;
    std::shared_ptr<const assets::TensorSource> source;
};

struct Encoder {
    virtual ~Encoder() = default;
    virtual std::vector<float> features(const std::vector<float> & mono) const = 0;
    virtual TensorValue build(ModuleBuildContext & ctx, const TensorValue & input) const = 0;

    int64_t feature_width;
    modules::LinearWeights head;
};

std::unique_ptr<Encoder> bind_redimnet(core::BackendWeightStore &, const assets::TensorSource &, core::BackendType);
std::unique_ptr<Encoder> bind_wespeaker(core::BackendWeightStore &, const assets::TensorSource &);

// The exported convolutions project FP32 patches with filters on the left.
// Conv2dModule's standard lowering reverses the operands. ReDimNet additionally
// batches independent groups of non-overlapping patches.
inline TensorValue project_patches(ModuleBuildContext & ctx, const TensorValue & x,
                                   const modules::Conv2dWeights & weights, int stride = 1, int groups = 1) {
    const auto [out, in, kf, kt] = weights.weight.shape.dims;
    const auto input = reshape_tensor(ctx, x, TensorShape::from_dims({groups, in, x.shape.at(2), x.shape.at(3)}));
    auto * col = ggml_im2col(ctx.ggml, weights.weight.tensor, input.tensor, groups > 1 ? kt : stride,
                             groups > 1 ? kf : stride, groups > 1 ? 0 : kt / 2, groups > 1 ? 0 : kf / 2,
                             1, 1, true, GGML_TYPE_F32);
    const auto [depth, time, freq, batch] = col->ne;
    const auto rows = time * freq;
    auto columns = core::wrap_tensor(col, TensorShape::from_dims({batch, freq, time, depth}));
    auto patches = reshape_tensor(ctx, columns, TensorShape::from_dims({groups, rows, depth}));
    auto filters = reshape_tensor(ctx, weights.weight, TensorShape::from_dims({groups, out / groups, depth}));
    auto rhs = modules::TransposeModule({{0, 2, 1}, 3}).build(ctx, filters);
    auto y = modules::MatMulModule().build(ctx, patches, rhs);
    y = modules::TransposeModule({{1, 0, 2}, 3}).build(ctx, y);
    // Materialize even singleton groups. Eliding this copy slows WeSpeaker on Vulkan.
    y.tensor = ggml_cont(ctx.ggml, y.tensor);
    y = reshape_tensor(ctx, y, TensorShape::from_dims({rows, out}));
    y = modules::AddModule(false, true).build(ctx, y, *weights.bias);
    y = modules::TransposeModule({{1, 0}, 2}).build(ctx, y);
    return reshape_tensor(ctx, ensure_backend_addressable_layout(ctx, y), TensorShape::from_dims({1, out, freq, time}));
}

// Sample variance uses N-1. WeightedStatisticsModule computes population moments.
inline modules::WeightedStatisticsOutputs frame_statistics(ModuleBuildContext & ctx, const TensorValue & x, float eps) {
    auto mean = modules::ReduceMeanModule({-1}).build(ctx, x);
    auto repeated = modules::RepeatModule({x.shape}).build(ctx, mean);
    auto diff = core::wrap_tensor(ggml_sub(ctx.ggml, x.tensor, repeated.tensor), x.shape);
    auto squared = modules::MulModule().build(ctx, diff, diff);
    auto ss = modules::ReduceSumModule({-1}).build(ctx, squared);
    auto variance = modules::ScaleBiasModule({1.f / (x.shape.last_dim() - 1), eps}).build(ctx, ss);
    return {mean, modules::SqrtModule().build(ctx, variance)};
}
}  // namespace engine::community_models::speaker_encoders
