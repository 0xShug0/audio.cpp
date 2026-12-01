#pragma once

// Direct F32 Conv1d / ConvTranspose1d on CPU without im2col, for vocoders with narrow channels.
//
// ggml_conv_1d builds an im2col matrix [T_out, IC * K] and multiplies it with the weights. For HiFi-GAN style decoders
// (8-64 channels, thousands of samples, kernels 3-11 with dilation 1/3/5) the copy, the asymmetric pad before it and the
// short dot products of the GEMM fallback cost more than the arithmetic. Here a ggml custom op computes tiles of
// 8 output channels x 48 output samples in registers: for every input channel and tap it loads 48 consecutive input
// samples and broadcasts 8 weights. The input of a tile is gathered once into a small buffer that already holds the
// left state, the zero padding and the input activation, so pad, concat and the pre-activation need no graph nodes;
// bias, a post-activation and a residual add are applied when the tile is stored.
//
// Opt-out: ENGINE_CONV1D_DIRECT=0 (any model falls back to its ggml_conv_1d path). ENGINE_CONV1D_DIRECT=avx2|scalar
// forces a narrower kernel (for tests). Enabled by default on x86-64 with AVX2+FMA or AVX-512F.

#include <ggml.h>

#include <cstdint>
#include <vector>

namespace engine::modules::conv1d_direct {

// Output channels per packed weight group.
constexpr int64_t kGroup = 8;

// True when the CPU has a kernel for the direct path and ENGINE_CONV1D_DIRECT is not 0.
bool enabled();

// The kernel in use: "avx512", "avx2", "scalar" or "off".
const char * isa();

// Conv1d weight [OC][IC][K] (PyTorch order; the ggml kernel ne = {K, IC, OC}) -> [ceil(OC/8)][IC][K][8], zero-padded.
std::vector<float> pack_weight(const float * weight, int64_t out_channels, int64_t in_channels, int64_t kernel);

// ConvTranspose1d weight [IC][OC][K] (PyTorch order; the ggml kernel ne = {K, OC, IC}) with stride s -> the weights of
// its polyphase form: [ceil(OC/8)][IC][ceil(K/s)][8][16], lane l of tap j holding w[ic][oc][j*s + l % s] (zero past K).
// Needs 16 % s == 0.
std::vector<float> pack_transposed_weight(const float * weight, int64_t in_channels, int64_t out_channels,
                                          int64_t kernel, int64_t stride);

struct Params {
    int64_t in_channels = 0;
    int64_t out_channels = 0;
    int64_t kernel = 1;
    int64_t dilation = 1;
    int64_t pad_left = 0;     // zero frames before the state (or before x without a state)
    int64_t pad_right = 0;    // zero frames after x
    float pre_slope = 1.0F;   // leaky ReLU applied to x (not to the state) before the convolution; 1 = none
    float post_slope = 1.0F;  // leaky ReLU applied after the bias, before the residual; 1 = none
    // ConvTranspose1d (pack_transposed_weight): stride > 1 or transposed = true. The output is the window
    // [out_begin, out_begin + out_length) of the full transposed convolution of concat(state, x) followed by pad_right
    // zero frames; pad_left and dilation are unused.
    bool transposed = false;
    int64_t stride = 1;
    int64_t out_begin = 0;
    int64_t out_length = 0;
};

// Conv1d (stride 1): y [T_out, OC] = post(conv(pad(concat(state, pre(x)))) + bias) + residual,
// T_out = pad_left + S + T + pad_right - (K - 1) * dilation.
// x [T, IC] f32 with contiguous rows (time fastest), state [S, IC] or null, packed_weight from pack_weight (any shape
// with the right element count), bias [OC] (any shape) or null, residual [T_out, OC] or null.
// ConvTranspose1d (params->transposed): y [out_length, OC], packed_weight from pack_transposed_weight.
// `params` is read when the graph runs: it must outlive the graph.
ggml_tensor * conv(ggml_context * ctx, ggml_tensor * x, ggml_tensor * state, ggml_tensor * packed_weight,
                   ggml_tensor * bias, ggml_tensor * residual, const Params * params);

// The WaveNet gate: y [T, C] = tanh(x[:, :C] + cond[:C]) * sigmoid(x[:, C:] + cond[C:]) for x [T, 2C] with
// contiguous rows and cond [2C] (contiguous, any shape) or null. One op instead of add + tanh + sigmoid + mul, with
// vectorized exp (max error ~1.5 ulp, ported from ggml); tanh = (1 - e) / (1 + e), e = exp(-2|x|): absolute error
// below 1e-7.
ggml_tensor * gate_tanh_sigmoid(ggml_context * ctx, ggml_tensor * x, ggml_tensor * cond);

}  // namespace engine::modules::conv1d_direct
