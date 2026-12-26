#pragma once

#include "engine/framework/core/execution_context.h"
#include "engine/framework/core/module.h"
#include "engine/framework/modules/conv_modules.h"

#include <ggml.h>

#include <cstdint>
#include <deque>
#include <string_view>
#include <vector>

// CPU kernels that replace chains of ggml nodes in the Zipformer2 encoder. They repeat the arithmetic of the chain value by
// value and in the same order, so on x86-64 the output has the same bits. An exception is a ggml with Apple's Accelerate:
// its mean, in BiasNorm, sums in single precision. Only the Swoosh activations also have a faster version.
namespace engine::community_models::tinyasr::kernels {

enum class Isa {
    Off,    // the ggml graph
    Exact,  // portable C++
    Avx2,   // vector math in the Swoosh activations, within 2^-22 * max(1, |y|) of the exact value; the rest is exact
};

// Resolves the session option auto|off|exact|avx2. auto: exact on an x86-64 CPU, or avx2 if the session runs on the CPU
// implementation optimized_v1, which trades exact results for speed as well; off elsewhere. std::invalid_argument for
// another value and for a version that cannot run.
Isa select(std::string_view policy, const core::ExecutionContext & execution);
Isa select(std::string_view policy, core::BackendType backend, std::string_view implementation);

enum class Swoosh { Left, Right };

struct Im2col {
    int64_t kernel_width, kernel_height, stride_width, stride_height, padding_width, padding_height;
};

// swoosh(x + bias) in place: x must be contiguous and have no other consumer. bias: [x->ne[0]] or null.
ggml_tensor * swoosh(ggml_context * ctx, ggml_tensor * x, ggml_tensor * bias, Swoosh kind, Isa isa);

// original + (values - original) * scale, scale: [original->ne[0]]. Row i of the output takes row i / factor of x:
// factor > 1 upsamples it by repetition.
ggml_tensor * bypass(ggml_context * ctx, ggml_tensor * original, ggml_tensor * x, ggml_tensor * scale, int64_t factor);

// The same with values = x / rms(x - bias) * exp(log_scale), the BiasNorm of each row. Without `original` the
// normalized rows are the output. log_scale is read when the graph runs.
ggml_tensor * bias_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * bias, const float * log_scale,
                        ggml_tensor * original = nullptr, ggml_tensor * scale = nullptr);

// The end of the convolution module: swoosh_r((causal + causal_bias) + (chunk + chunk_bias) * edge), transposed from
// [frames, 1, channels] (ggml order) to [channels, 1, frames]. `edges` holds the tables [channels, kernel] of the first
// and of the last frames; edge is 1 plus their values there, 1 elsewhere. It is read when the graph runs.
ggml_tensor * convolution_output(ggml_context * ctx, ggml_tensor * causal, ggml_tensor * causal_bias,
                                 ggml_tensor * chunk, ggml_tensor * chunk_bias, const std::vector<float> * edges,
                                 Isa isa);

// ggml_im2col for a 2D kernel without dilation, split by output rows instead of input channels.
ggml_tensor * im2col(ggml_context * ctx, ggml_tensor * x, const Im2col * shape);

// The channels-last CPU path of Conv2dModule without the bias; no dilation. x: [1, height, width, channels].
// The graph reads its entry of `shapes` when it runs.
core::TensorValue convolution2d(core::ModuleBuildContext & ctx, const core::TensorValue & x,
                                const modules::Conv2dConfig & config, const core::TensorValue & weight,
                                std::deque<Im2col> & shapes);

}  // namespace engine::community_models::tinyasr::kernels
