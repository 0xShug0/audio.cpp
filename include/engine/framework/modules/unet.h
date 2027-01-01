#pragma once

#include "engine/framework/modules/conv_modules.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/norm_modules.h"

#include <functional>
#include <optional>

namespace engine::modules {

enum class UNetConditioning { AddBeforeNorm, ShiftScaleAfterNorm };

struct UNetResBlock2dConfig {
    int64_t groups;
    float epsilon;
    UNetConditioning conditioning;
};

struct UNetResBlock2dWeights {
    NormWeights in_norm, out_norm;
    Conv2dWeights in_conv, out_conv;
    LinearWeights projection;
    std::optional<Conv2dWeights> skip;
};

class UNetResBlock2dModule {
public:
    explicit UNetResBlock2dModule(UNetResBlock2dConfig config) : config_(config) {}
    // The activated embedding is shared across all blocks at a diffusion step.
    core::TensorValue build(core::ModuleBuildContext & ctx, const core::TensorValue & input,
        const core::TensorValue & embedding, const UNetResBlock2dWeights & weights) const;

private:
    UNetResBlock2dConfig config_;
};

enum class UNetSkip { Concat, Add };

struct UNetConfig {
    size_t levels;
    UNetSkip skip = UNetSkip::Concat;
};

// Builders run only during graph construction. Encoder and decoder indices
// follow checkpoint order (shallow to deep and deep to shallow respectively).
// Leave sampling empty for blocks that already change resolution internally.
struct UNetStages {
    using Stage = std::function<core::TensorValue(size_t, core::TensorValue)>;
    Stage encoder;
    Stage downsample;
    std::function<core::TensorValue(core::TensorValue)> middle;
    Stage upsample;
    Stage decoder;
};

class UNetModule {
public:
    explicit UNetModule(UNetConfig config) : config_(config) {}
    core::TensorValue build(core::ModuleBuildContext & ctx, core::TensorValue input, const UNetStages & stages) const;

private:
    UNetConfig config_;
};

}  // namespace engine::modules
