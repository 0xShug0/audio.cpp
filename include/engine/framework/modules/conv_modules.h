#pragma once

#include "engine/framework/core/module.h"
#include "engine/framework/modules/conv1d_direct.h"

#include <cstdint>
#include <optional>

namespace engine::modules {

enum class Conv1dLayout { ChannelsFirst, ChannelsLast };
enum class Conv1dImpl { Default, PerTap, Direct };

struct Conv1dDirectConfig {
    conv1d_direct::Isa isa = conv1d_direct::Isa::Off;
    // Extra zero frames gathered in addition to symmetric padding.
    int64_t pad_left = 0;
    int64_t pad_right = 0;
    // Leaky ReLU on fresh input and on the biased result before residual addition.
    float pre_slope = 1.0F;
    float post_slope = 1.0F;
};

struct Conv1dConfig {
    int64_t in_channels = 0;
    int64_t out_channels = 0;
    int64_t kernel_size = 0;
    int stride = 1;
    int padding = 0;
    int dilation = 1;
    bool use_bias = true;
    // Preserve BF16 convolution and bias rounding, with F32 graph outputs.
    bool bf16_compute = false;
    Conv1dImpl impl = Conv1dImpl::Default;
    Conv1dDirectConfig direct_config{};
};

struct Conv1dWeights {
    core::TensorValue weight;
    std::optional<core::TensorValue> bias;
};

class Conv1dModule {
public:
    explicit Conv1dModule(Conv1dConfig config);

    const Conv1dConfig & config() const noexcept;
    const core::ModuleSchema & schema() const noexcept;

    core::TensorValue build(
        core::ModuleBuildContext & ctx,
        const core::TensorValue & input,
        const Conv1dWeights & weights) const;

    // Direct, channels-first, single sequence. History is already activated.
    core::TensorValue build_with_history(core::ModuleBuildContext & ctx, const core::TensorValue & input,
        const Conv1dWeights & weights, const std::optional<core::TensorValue> & history,
        const std::optional<core::TensorValue> & residual = std::nullopt) const;

    // ChannelsLast uses [batch, frames, channels] for activations only.
    core::TensorValue build(core::ModuleBuildContext & ctx, const core::TensorValue & input,
        const Conv1dWeights & weights, Conv1dLayout layout) const;

    static const core::ModuleSchema & static_schema() noexcept;

private:
    core::TensorValue build_direct(core::ModuleBuildContext & ctx, ggml_tensor * x,
        const Conv1dWeights & weights, ggml_tensor * history, ggml_tensor * residual) const;

    Conv1dConfig config_;
};

enum class Conv2dLayout { ChannelsFirst, ChannelsLast };

enum class Conv2dImpl { Default, ChannelFast, Direct };

struct Conv2dConfig {
    int64_t in_channels = 0;
    int64_t out_channels = 0;
    int64_t kernel_height = 0;
    int64_t kernel_width = 0;
    int stride_height = 1;
    int stride_width = 1;
    int padding_height = 0;
    int padding_width = 0;
    int dilation_height = 1;
    int dilation_width = 1;
    bool use_bias = true;
    bool cuda_fast_lowering = false;
    bool cuda_large_shape_lowering = false;
    bool cuda_tile_f16_accum_output_lowering = false;
    bool cuda_cudnn = false;
    bool cuda_f16_output = false;
    // Metal: FP32 per-tap GEMMs avoid materializing large im2col buffers.
    bool metal_per_tap = false;
    // Opt-in implicit GEMM for Vulkan, CUDA/HIP with F16 weights, or Metal with IC divisible by 32.
    bool implicit_gemm = false;
    // Channel-fast lowering for ChannelsLast activations, where supported.
    Conv2dImpl impl = Conv2dImpl::Default;
};

struct Conv2dWeights {
    core::TensorValue weight;
    std::optional<core::TensorValue> bias;
};

class Conv2dModule {
public:
    explicit Conv2dModule(Conv2dConfig config);
    Conv2dModule(Conv2dConfig config, bool cuda_cudnn, bool cuda_f16_output = false);
    Conv2dModule(Conv2dConfig config, bool cuda_cudnn, bool cuda_f16_output, bool metal_per_tap);

    const Conv2dConfig & config() const noexcept;
    bool uses_implicit_gemm(core::BackendType backend, ggml_type input, ggml_type weight) const noexcept;
    const core::ModuleSchema & schema() const noexcept;

    core::TensorValue build(
        core::ModuleBuildContext & ctx,
        const core::TensorValue & input,
        const Conv2dWeights & weights) const;

    // Explicit activation layout; weight layout is unchanged. ChannelsLast uses BHWC.
    core::TensorValue build(core::ModuleBuildContext & ctx, const core::TensorValue & input,
        const Conv2dWeights & weights, Conv2dLayout layout) const;

    static const core::ModuleSchema & static_schema() noexcept;

private:
    Conv2dConfig config_;
};

struct Conv3dConfig {
    int64_t in_channels = 0;
    int64_t out_channels = 0;
    int64_t kernel_depth = 0;
    int64_t kernel_height = 0;
    int64_t kernel_width = 0;
    int stride_depth = 1;
    int stride_height = 1;
    int stride_width = 1;
    int padding_depth = 0;
    int padding_height = 0;
    int padding_width = 0;
    int dilation_depth = 1;
    int dilation_height = 1;
    int dilation_width = 1;
    bool use_bias = true;
    bool cuda_fast_lowering = false;
    bool cuda_large_shape_lowering = false;
    bool cuda_tile_f16_accum_output_lowering = false;
    // Explicit cuDNN lowering: CUDA, F16 weights, F16/F32 input, F32 output by default.
    // Requires GGML_CUDA_CUDNN_CONV3D in the selected backend. No execution fallback.
    bool cuda_cudnn = false;
    // Round after optional F32 channel bias, keeping F32 storage. Requires cuda_cudnn.
    bool cuda_bf16_round = false;
    // The convolution result is F16; add optional channel bias in F32, then store F16.
    // Requires cuda_cudnn; excludes cuda_bf16_round.
    bool cuda_f16_output = false;
    // Kernel storage is already O,D,H,W,I; logical weight shape stays unchanged.
    // The caller owns packing and weight lifetime. Requires cuda_cudnn.
    bool cuda_prepacked_weights = false;
    // Replicate depth borders while packing for cuDNN. Right = 2*padding_depth-left.
    // -1 keeps ordinary zero padding. Requires cuda_cudnn.
    int cuda_replicate_depth_left = -1;
    // CUDA F16 weights, F32 activations, stride-one 3x3x3 or 7x7x7 with same padding.
    bool implicit_gemm = false;
    // Metal equivalent; separate opt-in so existing renderer selections stay unchanged.
    bool metal_implicit_gemm = false;
};

struct Conv3dWeights {
    core::TensorValue weight;
    std::optional<core::TensorValue> bias;
};

class Conv3dModule {
public:
    explicit Conv3dModule(Conv3dConfig config);

    const Conv3dConfig & config() const noexcept;
    const core::ModuleSchema & schema() const noexcept;

    core::TensorValue build(
        core::ModuleBuildContext & ctx,
        const core::TensorValue & input,
        const Conv3dWeights & weights) const;

    static const core::ModuleSchema & static_schema() noexcept;

private:
    Conv3dConfig config_;
};

struct CausalConv2dConfig {
    Conv2dConfig conv;
    int64_t pad_left = 0;
    int64_t pad_right = 0;
    int64_t pad_top = 0;
    int64_t pad_bottom = 0;
};

class CausalConv2dModule {
public:
    explicit CausalConv2dModule(CausalConv2dConfig config);

    const CausalConv2dConfig & config() const noexcept;
    const core::ModuleSchema & schema() const noexcept;

    core::TensorValue build(
        core::ModuleBuildContext & ctx,
        const core::TensorValue & input,
        const Conv2dWeights & weights) const;

    static const core::ModuleSchema & static_schema() noexcept;

private:
    CausalConv2dConfig config_;
};

struct SameWidthCausalConv2dConfig {
    int64_t in_channels = 0;
    int64_t out_channels = 0;
    int64_t kernel_size = 0;
    bool use_bias = true;
};

class SameWidthCausalConv2dModule {
public:
    explicit SameWidthCausalConv2dModule(SameWidthCausalConv2dConfig config);

    const SameWidthCausalConv2dConfig & config() const noexcept;
    const core::ModuleSchema & schema() const noexcept;

    core::TensorValue build(
        core::ModuleBuildContext & ctx,
        const core::TensorValue & input,
        const Conv2dWeights & weights) const;

    static const core::ModuleSchema & static_schema() noexcept;

private:
    SameWidthCausalConv2dConfig config_;
};

struct PixelNormCausalConv2dResBlockConfig {
    int64_t in_channels = 0;
    int64_t out_channels = 0;
    int64_t kernel_size = 3;
    int pixel_norm_axis = 1;
    float pixel_norm_eps = 1e-6f;
};

struct PixelNormCausalConv2dResBlockWeights {
    Conv2dWeights conv1;
    Conv2dWeights conv2;
    std::optional<Conv2dWeights> shortcut;
};

class PixelNormCausalConv2dResBlockModule {
public:
    explicit PixelNormCausalConv2dResBlockModule(PixelNormCausalConv2dResBlockConfig config);

    const PixelNormCausalConv2dResBlockConfig & config() const noexcept;
    const core::ModuleSchema & schema() const noexcept;

    core::TensorValue build(
        core::ModuleBuildContext & ctx,
        const core::TensorValue & input,
        const PixelNormCausalConv2dResBlockWeights & weights) const;

    static const core::ModuleSchema & static_schema() noexcept;

private:
    PixelNormCausalConv2dResBlockConfig config_;
};

struct CausalConv2dUpsampleConfig {
    int64_t channels = 0;
    int64_t kernel_size = 3;
    int64_t scale_height = 2;
    int64_t scale_width = 2;
    int64_t crop_top = 1;
    int64_t crop_bottom = 0;
};

class CausalConv2dUpsampleModule {
public:
    explicit CausalConv2dUpsampleModule(CausalConv2dUpsampleConfig config);

    const CausalConv2dUpsampleConfig & config() const noexcept;
    const core::ModuleSchema & schema() const noexcept;

    core::TensorValue build(
        core::ModuleBuildContext & ctx,
        const core::TensorValue & input,
        const Conv2dWeights & weights) const;

    static const core::ModuleSchema & static_schema() noexcept;

private:
    CausalConv2dUpsampleConfig config_;
};

struct DepthwiseConv2dConfig {
    int64_t channels = 0;
    int64_t kernel_height = 0;
    int64_t kernel_width = 0;
    int stride_height = 1;
    int stride_width = 1;
    int padding_height = 0;
    int padding_width = 0;
    int dilation_height = 1;
    int dilation_width = 1;
    bool use_bias = true;
    // Channel-fast lowering for ChannelsLast activations, where supported.
    Conv2dImpl impl = Conv2dImpl::Default;
};

class DepthwiseConv2dModule {
public:
    explicit DepthwiseConv2dModule(DepthwiseConv2dConfig config);

    const DepthwiseConv2dConfig & config() const noexcept;
    const core::ModuleSchema & schema() const noexcept;

    core::TensorValue build(
        core::ModuleBuildContext & ctx,
        const core::TensorValue & input,
        const Conv2dWeights & weights) const;

    // Explicit activation layout; weight layout is unchanged. ChannelsLast uses BHWC.
    core::TensorValue build(core::ModuleBuildContext & ctx, const core::TensorValue & input,
        const Conv2dWeights & weights, Conv2dLayout layout) const;

    static const core::ModuleSchema & static_schema() noexcept;

private:
    DepthwiseConv2dConfig config_;
};

enum class ConvTranspose1dImpl { Default, Direct };

struct ConvTranspose1dDirectConfig {
    conv1d_direct::Isa isa = conv1d_direct::Isa::Off;
    int64_t pad_right = 0;  // zero input frames after the current sequence
    int64_t crop_left = 0;  // extra output samples removed in addition to symmetric padding
    int64_t crop_right = 0;
    float pre_slope = 1.0F;
};

struct ConvTranspose1dConfig {
    int64_t in_channels = 0;
    int64_t out_channels = 0;
    int64_t kernel_size = 0;
    int stride = 1;
    int padding = 0;
    int dilation = 1;
    bool use_bias = true;
    ConvTranspose1dImpl impl = ConvTranspose1dImpl::Default;
    ConvTranspose1dDirectConfig direct_config{};
};

struct ConvTranspose1dWeights {
    core::TensorValue weight;
    std::optional<core::TensorValue> bias;
    std::optional<core::TensorValue> col2im_matrix = std::nullopt;
};

bool is_conv_transpose1d_col2im_fast_path_eligible(
    const core::ModuleBuildContext & ctx,
    const ConvTranspose1dConfig & config) noexcept;

class ConvTranspose1dModule {
public:
    explicit ConvTranspose1dModule(ConvTranspose1dConfig config);

    const ConvTranspose1dConfig & config() const noexcept;
    const core::ModuleSchema & schema() const noexcept;

    core::TensorValue build(
        core::ModuleBuildContext & ctx,
        const core::TensorValue & input,
        const ConvTranspose1dWeights & weights) const;

    // Direct paths consume caller-selected input history without updating it.
    core::TensorValue build_with_history(core::ModuleBuildContext & ctx, const core::TensorValue & input,
        const ConvTranspose1dWeights & weights, const std::optional<core::TensorValue> & history) const;

    // ChannelsLast uses [batch, frames, channels] for activations only.
    core::TensorValue build(core::ModuleBuildContext & ctx, const core::TensorValue & input,
        const ConvTranspose1dWeights & weights, Conv1dLayout layout) const;

    static const core::ModuleSchema & static_schema() noexcept;

private:
    ConvTranspose1dConfig config_;
};

}  // namespace engine::modules
