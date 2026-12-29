#pragma once

#include "engine/framework/core/module.h"

#include <cstdint>
#include <optional>

namespace engine::modules {

struct LinearConfig {
    int64_t in_features = 0;
    int64_t out_features = 0;
    bool use_bias = true;
    ggml_prec precision = GGML_PREC_DEFAULT;
    bool cuda_nvfp4_f16_activation_lowering = false;
    bool vulkan_f32_activation_lowering = false;
    bool cuda_f16_output = false;
    bool metal_f32_activation_lowering = false;
    bool vulkan_q4_0_f32_activation_lowering = false;
    // Project each matrix in a rank-3/4 input with the same weights instead of flattening its rows.
    bool preserve_batch_dims = false;
    bool metal_q8_0_pair_lowering = false;
};

struct LinearWeights {
    core::TensorValue weight;
    std::optional<core::TensorValue> bias;
    // Optional [rank, in] factor applied before weight [out, rank].
    std::optional<core::TensorValue> input_factor = std::nullopt;
};

class LinearModule {
public:
    explicit LinearModule(LinearConfig config);

    const LinearConfig & config() const noexcept;
    const core::ModuleSchema & schema() const noexcept;

    core::TensorValue build(
        core::ModuleBuildContext & ctx,
        const core::TensorValue & input,
        const LinearWeights & weights) const;

    static const core::ModuleSchema & static_schema() noexcept;

private:
    LinearConfig config_;
};

}  // namespace engine::modules
