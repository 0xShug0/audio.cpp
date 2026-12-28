#include "engine/community_models/tinyasr/encoder_kernels.h"

#include "engine/framework/modules/structural_modules.h"

#include <ggml-backend.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
#include <immintrin.h>
#define TINYASR_KERNELS_X86 1
#endif

namespace engine::community_models::tinyasr::kernels {
namespace {

// Where auto uses the kernels: the platform on which they were measured and give the bits of the graph.
#if defined(TINYASR_KERNELS_X86) && !defined(__APPLE__)
constexpr bool kAutomatic = true;
#else
constexpr bool kAutomatic = false;
#endif

struct SwooshShape {
    float shift;
    float constant;
};

constexpr SwooshShape kLeft{-4.0F, -0.035F};
constexpr SwooshShape kRight{-1.0F, -0.313261687F};

// This file is compiled without floating-point contraction: the separate roundings of the ggml nodes are kept.
inline float swoosh_value(float x, const SwooshShape & shape) {
    const float shifted = x + shape.shift;
    const float softplus = shifted > 20.0F ? shifted : std::log(1.0F + std::exp(shifted));
    return (softplus + x * -0.08F) + shape.constant;
}

// x and out may be the same row; bias may be null.
using SwooshRow = void (*)(const float * x, const float * bias, float * out, int64_t count, const SwooshShape & shape);

void swoosh_row_exact(const float * x, const float * bias, float * out, int64_t count, const SwooshShape & shape) {
    for (int64_t i = 0; i < count; ++i) {
        out[i] = swoosh_value(bias != nullptr ? x[i] + bias[i] : x[i], shape);
    }
}

#ifdef TINYASR_KERNELS_X86

// softplus(u) = max(u, 0) + log1p(z), z = exp(-|u|). Polynomials of Cephes expf and logf; z above sqrt(2) - 1 goes
// through log1p(z) = log(2) + log1p((z - 1) / 2). The tail of a row goes through the same code, so the split between
// threads does not matter.
constexpr float kMaxExponent = 87.0F;  // exp(-87) is still a normal number
constexpr float kLog2Inverse = 1.44269504F, kLog2High = 0.693359375F, kLog2Low = -2.12194440E-4F, kLog2 = 0.693147181F;
constexpr float kSplit = 0.414213562F;
constexpr float kExp[] = {1.9875691500E-4F, 1.3981999507E-3F, 8.3334519073E-3F,
                          4.1665795894E-2F, 1.6666665459E-1F, 5.0000001201E-1F};
constexpr float kLog[] = {7.0376836292E-2F, -1.1514610310E-1F, 1.1676998740E-1F, -1.2420140846E-1F, 1.4249322787E-1F,
                          -1.6668057665E-1F, 2.0000714765E-1F, -2.4999993993E-1F, 3.3333331174E-1F};

__attribute__((target("avx2,fma"))) inline __m256 swoosh_avx2(__m256 x, const SwooshShape & shape) {
    const __m256 one = _mm256_set1_ps(1.0F), half = _mm256_set1_ps(0.5F), zero = _mm256_setzero_ps();
    const __m256 u = _mm256_add_ps(x, _mm256_set1_ps(shape.shift));
    const __m256 v = _mm256_sub_ps(
        zero, _mm256_min_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0F), u), _mm256_set1_ps(kMaxExponent)));
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(v, _mm256_set1_ps(kLog2Inverse)),
                                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(kLog2Low), _mm256_fnmadd_ps(n, _mm256_set1_ps(kLog2High), v));
    __m256 p = _mm256_set1_ps(kExp[0]);
    for (int i = 1; i < 6; ++i) p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(kExp[i]));
    p = _mm256_add_ps(_mm256_fmadd_ps(_mm256_mul_ps(r, r), p, r), one);
    const __m256i power = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
    const __m256 z = _mm256_mul_ps(p, _mm256_castsi256_ps(power));
    const __m256 large = _mm256_cmp_ps(z, _mm256_set1_ps(kSplit), _CMP_GT_OQ);
    const __m256 f = _mm256_blendv_ps(z, _mm256_mul_ps(_mm256_sub_ps(z, one), half), large);
    const __m256 f2 = _mm256_mul_ps(f, f);
    __m256 q = _mm256_set1_ps(kLog[0]);
    for (int i = 1; i < 9; ++i) q = _mm256_fmadd_ps(q, f, _mm256_set1_ps(kLog[i]));
    q = _mm256_fmadd_ps(_mm256_mul_ps(f2, f), q, _mm256_fnmadd_ps(half, f2, f));
    q = _mm256_add_ps(q, _mm256_and_ps(large, _mm256_set1_ps(kLog2)));
    // The second operand of max is returned for a NaN.
    const __m256 softplus = _mm256_add_ps(_mm256_max_ps(zero, u), q);
    return _mm256_add_ps(_mm256_fmadd_ps(x, _mm256_set1_ps(-0.08F), softplus), _mm256_set1_ps(shape.constant));
}

__attribute__((target("avx2,fma"))) void swoosh_row_avx2(const float * x, const float * bias, float * out,
                                                         int64_t count, const SwooshShape & shape) {
    alignas(32) static constexpr int32_t kMask[16] = {-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0};
    int64_t i = 0;
    for (; i + 8 <= count; i += 8) {
        __m256 value = _mm256_loadu_ps(x + i);
        if (bias != nullptr) value = _mm256_add_ps(value, _mm256_loadu_ps(bias + i));
        _mm256_storeu_ps(out + i, swoosh_avx2(value, shape));
    }
    if (i < count) {
        const __m256i mask = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(kMask + 8 - (count - i)));
        __m256 value = _mm256_maskload_ps(x + i, mask);
        if (bias != nullptr) value = _mm256_add_ps(value, _mm256_maskload_ps(bias + i, mask));
        _mm256_maskstore_ps(out + i, mask, swoosh_avx2(value, shape));
    }
}

#endif

bool cpu_supports(Isa isa) {
#ifdef TINYASR_KERNELS_X86
    __builtin_cpu_init();
    if (isa == Isa::Avx2) return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
    return isa == Isa::Off || isa == Isa::Exact;
}

// The items of one thread, in blocks that keep two threads off the same cache line.
std::pair<int64_t, int64_t> thread_range(int64_t count, int64_t block, int ith, int nth) {
    const int64_t blocks = (count + block - 1) / block;
    return {std::min(blocks * ith / nth * block, count), std::min(blocks * (ith + 1) / nth * block, count)};
}

const float * floats(const ggml_tensor * tensor) {
    return static_cast<const float *>(tensor->data);
}

// Every kernel starts with this. GCC 13 makes ggml's repacked Q4_0 products for AVX2 return with the upper halves of
// the registers in use: a function that takes a 256-bit argument leaves vzeroupper to its caller, and here the caller
// ends in a tail call. Clang 18 emits it. SSE code, such as the exact rows in a build for any x86-64, is several times
// slower until something clears them.
#ifdef TINYASR_KERNELS_X86
__attribute__((target("avx"))) void zero_upper() { _mm256_zeroupper(); }
void clear_upper_halves() {
    if (__builtin_cpu_supports("avx")) zero_upper();
}
#else
void clear_upper_halves() {}
#endif

template <SwooshRow Row>
void swoosh_op(ggml_tensor * dst, int ith, int nth, void * userdata) {
    clear_upper_halves();
    const auto & shape = *static_cast<const SwooshShape *>(userdata);
    const float * bias = dst->src[1] != nullptr ? floats(dst->src[1]) : nullptr;
    auto * values = static_cast<float *>(dst->data);
    const int64_t width = dst->ne[0];
    const auto [begin, end] = thread_range(ggml_nelements(dst), 16, ith, nth);
    for (int64_t i = begin; i < end;) {
        const int64_t column = i % width;
        const int64_t count = std::min(width - column, end - i);
        Row(values + i, bias != nullptr ? bias + column : nullptr, values + i, count, shape);
        i += count;
    }
}

const float * row(const ggml_tensor * tensor, int64_t index) {
    return floats(tensor) + index * tensor->ne[0];
}

void bypass_row(const float * original, const float * x, const float * scale, float * out, int64_t width) {
    for (int64_t i = 0; i < width; ++i) {
        out[i] = original[i] + (x[i] - original[i]) * scale[i];
    }
}

void bypass_op(ggml_tensor * dst, int ith, int nth, void * userdata) {
    clear_upper_halves();
    const auto factor = static_cast<int64_t>(reinterpret_cast<std::intptr_t>(userdata));
    const auto [begin, end] = thread_range(ggml_nrows(dst), 1, ith, nth);
    for (int64_t i = begin; i < end; ++i) {
        bypass_row(row(dst->src[0], i), row(dst->src[1], i / factor), floats(dst->src[2]),
                   static_cast<float *>(dst->data) + i * dst->ne[0], dst->ne[0]);
    }
}

void bias_norm_op(ggml_tensor * dst, int ith, int nth, void * userdata) {
    clear_upper_halves();
    const float scale = std::exp(*static_cast<const float *>(userdata));
    const float * bias = floats(dst->src[1]);
    const int64_t width = dst->ne[0];
    const auto [begin, end] = thread_range(ggml_nrows(dst), 1, ith, nth);
    for (int64_t i = begin; i < end; ++i) {
        const float * x = row(dst->src[0], i);
        auto * out = static_cast<float *>(dst->data) + i * width;
        double sum = 0.0;  // like ggml_mean without Accelerate
        for (int64_t k = 0; k < width; ++k) {
            const float centered = x[k] - bias[k];
            sum += static_cast<double>(centered * centered);
        }
        const float rms = std::sqrt(static_cast<float>(sum) / static_cast<float>(width));
        for (int64_t k = 0; k < width; ++k) {
            out[k] = x[k] / rms * scale;
        }
        if (dst->src[2] != nullptr) {
            bypass_row(row(dst->src[2], i), out, floats(dst->src[3]), out, width);
        }
    }
}

template <SwooshRow Row>
void convolution_output_op(ggml_tensor * dst, int ith, int nth, void * userdata) {
    clear_upper_halves();
    constexpr int64_t kBlock = 16;
    const auto & edges = *static_cast<const std::vector<float> *>(userdata);
    const int64_t channels = dst->ne[0];
    const int64_t frames = dst->ne[2];
    const auto kernel = static_cast<int64_t>(edges.size()) / (2 * channels);
    const float * causal_bias = floats(dst->src[1]);
    const float * chunk_bias = floats(dst->src[3]);
    auto * out = static_cast<float *>(dst->data);
    const auto [begin, end] = thread_range(frames, kBlock, ith, nth);
    for (int64_t first = begin; first < end; first += kBlock) {
        const int64_t last = std::min(first + kBlock, end);
        for (int64_t channel = 0; channel < channels; ++channel) {
            const float * causal = floats(dst->src[0]) + channel * frames;
            const float * chunk = floats(dst->src[2]) + channel * frames;
            const float * left = edges.data() + channel * kernel;
            const float * right = left + channels * kernel;
            for (int64_t t = first; t < last; ++t) {
                float value = chunk[t] + chunk_bias[channel];
                if (t < kernel || t >= frames - kernel) {
                    float edge = 0.0F;
                    if (t < kernel) edge += left[t];
                    if (t >= frames - kernel) edge += right[t - (frames - kernel)];
                    value *= 1.0F + edge;
                }
                out[t * channels + channel] = (causal[t] + causal_bias[channel]) + value;
            }
        }
        Row(out + first * channels, nullptr, out + first * channels, (last - first) * channels, kRight);
    }
}

void im2col_op(ggml_tensor * dst, int ith, int nth, void * userdata) {
    clear_upper_halves();
    const auto & shape = *static_cast<const Im2col *>(userdata);
    const auto * x = dst->src[0];
    const int64_t width = x->ne[0], height = x->ne[1], channels = x->ne[2];
    const auto [begin, end] = thread_range(dst->ne[1] * dst->ne[2], 1, ith, nth);
    for (int64_t i = begin; i < end; ++i) {
        auto * out = static_cast<float *>(dst->data) + i * dst->ne[0];
        const int64_t left = i % dst->ne[1] * shape.stride_width - shape.padding_width;
        const int64_t top = i / dst->ne[1] * shape.stride_height - shape.padding_height;
        for (int64_t channel = 0; channel < channels; ++channel) {
            const float * plane = floats(x) + channel * height * width;
            for (int64_t v = top; v < top + shape.kernel_height; ++v) {
                for (int64_t u = left; u < left + shape.kernel_width; ++u) {
                    *out++ = v < 0 || v >= height || u < 0 || u >= width ? 0.0F : plane[v * width + u];
                }
            }
        }
    }
}

bool contiguous_f32(const ggml_tensor * tensor) {
    return tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor);
}

bool is_vector(const ggml_tensor * tensor, int64_t size) {
    return contiguous_f32(tensor) && ggml_nelements(tensor) == size;
}

template <size_t Count>
ggml_tensor * custom(ggml_context * ctx, std::array<int64_t, 4> ne, std::array<ggml_tensor *, Count> sources,
                     ggml_custom_op_t function, void * userdata) {
    return ggml_custom_4d(ctx, GGML_TYPE_F32, ne[0], ne[1], ne[2], ne[3], sources.data(), static_cast<int>(Count),
                          function, GGML_N_TASKS_MAX, userdata);
}

}  // namespace

Isa select(std::string_view policy, const core::ExecutionContext & execution) {
    return select(policy, execution.backend_type(), ggml_backend_get_impl(execution.backend()));
}

Isa select(std::string_view policy, core::BackendType backend, std::string_view implementation) {
    if (policy == "off") {
        return Isa::Off;
    }
    if (policy == "auto") {
        if (backend != core::BackendType::Cpu || !kAutomatic) {
            return Isa::Off;
        }
        return implementation == "optimized_v1" && cpu_supports(Isa::Avx2) ? Isa::Avx2 : Isa::Exact;
    }
    const auto option = "tinyasr.encoder_kernels=" + std::string(policy);
    if (policy != "exact" && policy != "avx2") {
        throw std::invalid_argument(option + " is not auto, off, exact or avx2");
    }
    const auto isa = policy == "exact" ? Isa::Exact : Isa::Avx2;
    if (backend != core::BackendType::Cpu) {
        throw std::invalid_argument(option + " needs the CPU backend");
    }
    if (!cpu_supports(isa)) {
        throw std::invalid_argument(option + " is not supported by this CPU or build");
    }
    return isa;
}

ggml_tensor * swoosh(ggml_context * ctx, ggml_tensor * x, ggml_tensor * bias, Swoosh kind,
                     [[maybe_unused]] Isa isa) {
    GGML_ASSERT(contiguous_f32(x) && (bias == nullptr || is_vector(bias, x->ne[0])));
    ggml_custom_op_t function = swoosh_op<swoosh_row_exact>;
#ifdef TINYASR_KERNELS_X86
    if (isa == Isa::Avx2) function = swoosh_op<swoosh_row_avx2>;
#endif
    const auto & shape = kind == Swoosh::Left ? kLeft : kRight;
    return ggml_custom_inplace(ctx, x, &bias, bias != nullptr ? 1 : 0, function, GGML_N_TASKS_MAX,
                               const_cast<SwooshShape *>(&shape));
}

ggml_tensor * bypass(ggml_context * ctx, ggml_tensor * original, ggml_tensor * x, ggml_tensor * scale, int64_t factor) {
    GGML_ASSERT(contiguous_f32(original) && contiguous_f32(x) && is_vector(scale, original->ne[0]));
    GGML_ASSERT(factor > 0 && x->ne[0] == original->ne[0] &&
                ggml_nrows(x) == (ggml_nrows(original) + factor - 1) / factor);
    return custom<3>(ctx, {original->ne[0], original->ne[1], original->ne[2], original->ne[3]}, {original, x, scale},
                     bypass_op, reinterpret_cast<void *>(static_cast<std::intptr_t>(factor)));
}

ggml_tensor * bias_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * bias, const float * log_scale,
                        ggml_tensor * original, ggml_tensor * scale) {
    GGML_ASSERT(contiguous_f32(x) && is_vector(bias, x->ne[0]));
    const std::array<int64_t, 4> shape{x->ne[0], x->ne[1], x->ne[2], x->ne[3]};
    auto * userdata = const_cast<float *>(log_scale);
    if (original == nullptr) {
        return custom<2>(ctx, shape, {x, bias}, bias_norm_op, userdata);
    }
    GGML_ASSERT(contiguous_f32(original) && ggml_are_same_shape(original, x) && is_vector(scale, x->ne[0]));
    return custom<4>(ctx, shape, {x, bias, original, scale}, bias_norm_op, userdata);
}

ggml_tensor * convolution_output(ggml_context * ctx, ggml_tensor * causal, ggml_tensor * causal_bias,
                                 ggml_tensor * chunk, ggml_tensor * chunk_bias, const std::vector<float> * edges,
                                 [[maybe_unused]] Isa isa) {
    const int64_t frames = causal->ne[0];
    const int64_t channels = ggml_nrows(causal);
    GGML_ASSERT(contiguous_f32(causal) && contiguous_f32(chunk) && chunk->ne[0] == frames &&
                ggml_nrows(chunk) == channels && is_vector(causal_bias, channels) && is_vector(chunk_bias, channels));
    GGML_ASSERT(!edges->empty() && static_cast<int64_t>(edges->size()) % (2 * channels) == 0);
    ggml_custom_op_t function = convolution_output_op<swoosh_row_exact>;
#ifdef TINYASR_KERNELS_X86
    if (isa == Isa::Avx2) function = convolution_output_op<swoosh_row_avx2>;
#endif
    return custom<4>(ctx, {channels, 1, frames, 1}, {causal, causal_bias, chunk, chunk_bias}, function,
                     const_cast<std::vector<float> *>(edges));
}

ggml_tensor * im2col(ggml_context * ctx, ggml_tensor * x, const Im2col * shape) {
    GGML_ASSERT(contiguous_f32(x) && x->ne[3] == 1);
    const int64_t columns = (x->ne[0] + 2 * shape->padding_width - shape->kernel_width) / shape->stride_width + 1;
    const int64_t rows = (x->ne[1] + 2 * shape->padding_height - shape->kernel_height) / shape->stride_height + 1;
    return custom<1>(ctx, {x->ne[2] * shape->kernel_height * shape->kernel_width, columns, rows, 1}, {x}, im2col_op,
                     const_cast<Im2col *>(shape));
}

core::TensorValue convolution2d(core::ModuleBuildContext & ctx, const core::TensorValue & x,
                                const modules::Conv2dConfig & config, const core::TensorValue & weight,
                                std::deque<Im2col> & shapes) {
    if (config.dilation_height != 1 || config.dilation_width != 1) {
        throw std::invalid_argument("the TinyASR convolution kernel has no dilation");
    }
    const auto planes = core::ensure_backend_addressable_layout(
        ctx, modules::TransposeModule({{0, 3, 1, 2}, 4}).build(ctx, x));
    shapes.push_back({config.kernel_width, config.kernel_height, config.stride_width, config.stride_height,
                      config.padding_width, config.padding_height});
    auto * columns = im2col(ctx.ggml, planes.tensor, &shapes.back());
    auto * y = ggml_mul_mat(ctx.ggml, ggml_reshape_2d(ctx.ggml, weight.tensor, columns->ne[0], config.out_channels),
                            ggml_reshape_2d(ctx.ggml, columns, columns->ne[0], ggml_nrows(columns)));
    return core::wrap_tensor(
        ggml_reshape_4d(ctx.ggml, y, config.out_channels, columns->ne[1], columns->ne[2], 1),
        core::TensorShape::from_dims({1, columns->ne[2], columns->ne[1], config.out_channels}), GGML_TYPE_F32);
}

}  // namespace engine::community_models::tinyasr::kernels
