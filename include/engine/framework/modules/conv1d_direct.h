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
// The op runs only on the ggml CPU backend and is chosen per session: a model resolves the policy of its session
// (usually a session option declared in its model spec) with select(policy, backend type) and puts the resulting kernel
// into every Params and gate call. On any other backend `auto` resolves to Isa::Off and the model keeps its
// ggml_conv_1d graph; a forced kernel on a non-CPU backend, or one the CPU lacks, is an error. `auto` picks AVX-512F or
// AVX2+FMA on x86-64 (checked at run time) and Isa::Off elsewhere, where im2col + GEMM beats the scalar loop.

#include <ggml.h>

#include <cstdint>
#include <string_view>
#include <vector>

namespace engine::core {
enum class BackendType;
}

namespace engine::modules::conv1d_direct {

// Output channels per packed weight group.
constexpr int64_t kGroup = 8;

// The kernel an op runs with. Off: the model keeps its ggml graph and does not call the op.
enum class Isa { Off, Scalar, Avx2, Avx512 };

// What a model asks for: Auto (the widest kernel of this CPU on a CPU session, otherwise off), Off, or one kernel.
enum class Policy { Auto, Off, Scalar, Avx2, Avx512 };

// "auto", "off", "scalar", "avx2", "avx512"; throws std::invalid_argument otherwise.
Policy parse_policy(std::string_view value);

// True when this build and this CPU can run `isa` (Off and Scalar always).
bool cpu_supports(Isa isa);

// The kernel for a session whose graphs run on `backend`: Auto gives the widest supported kernel on the CPU backend and
// Off on any other backend; a forced kernel throws std::invalid_argument on a non-CPU backend or when the CPU lacks it.
Isa select(Policy policy, core::BackendType backend);

// "avx512", "avx2", "scalar" or "off".
const char * isa_name(Isa isa);

// Conv1d weight [OC][IC][K] (PyTorch order; the ggml kernel ne = {K, IC, OC}) -> [ceil(OC/8)][IC][K][8], zero-padded.
std::vector<float> pack_weight(const float * weight, int64_t out_channels, int64_t in_channels, int64_t kernel);

// ConvTranspose1d weight [IC][OC][K] (PyTorch order; the ggml kernel ne = {K, OC, IC}) with stride s -> the weights of
// its polyphase form: [ceil(OC/8)][IC][ceil(K/s)][8][16], lane l of tap j holding w[ic][oc][j*s + l % s] (zero past K).
// Needs 16 % s == 0.
std::vector<float> pack_transposed_weight(const float * weight, int64_t in_channels, int64_t out_channels,
                                          int64_t kernel, int64_t stride);

// Binding and graph construction must use the same session ISA and stride.
bool uses_transposed_lanes(Isa isa, int64_t stride);
std::vector<float> pack_transposed_weight(const float * weight, int64_t in_channels, int64_t out_channels,
                                          int64_t kernel, int64_t stride, Isa isa);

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
    // The kernel from select(); Isa::Off is rejected by conv().
    Isa isa = Isa::Off;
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
// `isa` is the kernel from select() (not Off).
ggml_tensor * gate_tanh_sigmoid(ggml_context * ctx, ggml_tensor * x, ggml_tensor * cond, Isa isa);

}  // namespace engine::modules::conv1d_direct
