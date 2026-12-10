#pragma once
#include "engine/framework/modules/streaming_conv_modules.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/norm_modules.h"

namespace engine::modules {
enum class ConvNeXtActivation { Gelu, Silu };
// Vocos/F5-style non-causal ConvNeXt, logical [batch, frames, channels].
struct ConvNeXt1dWeights {
    DepthwiseConv1dWeights depthwise;
    NormWeights norm;
    LinearWeights expansion;
    LinearWeights projection;
    core::TensorValue gamma;
    // ConvNeXtV2 global response normalization, before the output projection.
    core::TensorValue response_gamma{}, response_beta{};
};
// Optional BF16 autocast preserves F32 normalization and residual arithmetic.
core::TensorValue build_convnext1d(
    core::ModuleBuildContext & ctx, const core::TensorValue & input,
    const ConvNeXt1dWeights & weights, bool bf16_autocast = false,
    ConvNeXtActivation activation = ConvNeXtActivation::Gelu);
}
