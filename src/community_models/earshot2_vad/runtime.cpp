// Native C++ port of the Earshot 2 VAD network (https://github.com/pykeio/earshot,
// MIT OR Apache-2.0). The arithmetic follows upstream src/lib.rs, src/predictor
// and src/preprocess. The network is fixed point and exact. The float front end
// repeats the operations of upstream's scalar FloatPreprocessor in the same
// order, so scores equal that path bit for bit.
//
// The kernels live in kernels.inc and are compiled once per instruction set
// (baseline SSE2 or NEON, AVX2, AVX-512) and picked at run time. All of them,
// every compiler and every thread count give the same bits. That needs strict
// IEEE arithmetic: this file must be built without fused multiply-add
// contraction (-ffp-contract=off, set in CMakeLists.txt) and without fast-math.

#include "engine/community_models/earshot2_vad/runtime.h"

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/debug/trace.h"
#include "engine/framework/io/filesystem.h"
#include "engine/framework/runtime/options.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <stdexcept>
#include <string_view>

#if defined(_MSC_VER) && !defined(__clang__)
#pragma fp_contract(off)
#endif

#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
#define EARSHOT_SSE2 1
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
// AVX2 and AVX-512 kernels are compiled for their targets and picked at run time.
#define EARSHOT_X86_DISPATCH 1
#endif
#elif defined(__ARM_NEON) || defined(_M_ARM64)
#include <arm_neon.h>
#define EARSHOT_NEON 1
#endif

#if defined(EARSHOT_X86_DISPATCH) && defined(__clang__)
#define EARSHOT_PUSH_AVX2 _Pragma("clang attribute push(__attribute__((target(\"avx2\"))), apply_to = function)")
#define EARSHOT_PUSH_AVX512 \
    _Pragma("clang attribute push(__attribute__((target(\"avx2,avx512f,avx512bw,avx512vnni\"))), apply_to = function)")
#define EARSHOT_POP_TARGET _Pragma("clang attribute pop")
#elif defined(EARSHOT_X86_DISPATCH) && defined(__GNUC__)
#define EARSHOT_PUSH_AVX2 _Pragma("GCC push_options") _Pragma("GCC target(\"avx2\")")
#define EARSHOT_PUSH_AVX512 _Pragma("GCC push_options") _Pragma("GCC target(\"avx2,avx512f,avx512bw,avx512vnni\")")
#define EARSHOT_POP_TARGET _Pragma("GCC pop_options")
#else
// MSVC compiles AVX intrinsics without target flags.
#define EARSHOT_PUSH_AVX2
#define EARSHOT_PUSH_AVX512
#define EARSHOT_POP_TARGET
#endif

// The vector wrappers must inline into each kernel so they are compiled for its
// instruction set.
#if defined(_MSC_VER) && !defined(__clang__)
#define EARSHOT_INLINE __forceinline
#elif defined(__GNUC__)
#define EARSHOT_INLINE inline __attribute__((always_inline))
#else
#define EARSHOT_INLINE inline
#endif

// Put before a loop that must stay a loop (see conv_layer1() in kernels.inc).
#if defined(__clang__)
#define EARSHOT_KEEP_LOOP _Pragma("clang loop unroll(disable)")
#elif defined(__GNUC__)
#define EARSHOT_KEEP_LOOP _Pragma("GCC unroll 1")
#else
#define EARSHOT_KEEP_LOOP
#endif

namespace engine::community_models::earshot2_vad {
namespace {

constexpr float kPreEmphasis = 0.97f;
constexpr float kFrac1Sqrt2 = 0.70710678118654752440f;
constexpr float kHalfSqrt3 = 0.8660254f;
constexpr int32_t kLog2Sub2Offset = (127 << 16) + (2 << 16);  // float bits >> 7 to log2(x) - 2 in Q16
constexpr int32_t kFeatureMinQ16 = -40 * 65536;
constexpr int64_t kContextPad = 32;  // values the first conv layer may read past a [3, 40] context

// What the recurrence of one HRU layer needs for one frame: the matrix
// products with the layer input, which do not depend on the layer's state.
struct alignas(64) RnnDrive {
    int32_t gate[kGates];   // Q22 gate rows
    int16_t cand[kHidden];  // Q15 candidate rows
};

// ---------------------------------------------------------------- weights

template <typename T>
void copy_tensor(
    const assets::TensorSource & source,
    std::string_view name,
    std::string_view dtype,
    size_t count,
    T * out) {
    const auto raw = source.require_tensor_data(name);
    if (raw.metadata.dtype != dtype) {
        throw std::runtime_error(
            "Earshot 2 VAD tensor " + std::string(name) + " has dtype " + raw.metadata.dtype +
            ", expected " + std::string(dtype) + " (not an Earshot 2 weight file?)");
    }
    if (raw.bytes.size() != count * sizeof(T)) {
        throw std::runtime_error("Earshot 2 VAD tensor size mismatch: " + std::string(name));
    }
    std::memcpy(out, raw.bytes.data(), raw.bytes.size());
}

template <typename T, size_t N>
void copy_tensor(const assets::TensorSource & source, std::string_view name, std::string_view dtype, std::array<T, N> & out) {
    copy_tensor(source, name, dtype, N, out.data());
}

template <typename T>
std::vector<T> read_tensor(const assets::TensorSource & source, std::string_view name, std::string_view dtype, size_t count) {
    std::vector<T> out(count);
    copy_tensor(source, name, dtype, count, out.data());
    return out;
}

// Two int16 values as one int32 lane: a in the low half.
int32_t pair16(int a, int b) {
    return static_cast<int32_t>(static_cast<uint32_t>(static_cast<uint16_t>(a)) |
                                (static_cast<uint32_t>(static_cast<uint16_t>(b)) << 16));
}

// rows is [row_count, in_dim]; see EarshotRnnLayer for the pairs layout.
void fill_pairs(const int8_t * rows, int64_t row_count, int64_t in_dim, int64_t row_offset, int64_t total_rows,
                int16_t * pairs) {
    for (int64_t r = 0; r < row_count; ++r) {
        for (int64_t i = 0; i < in_dim; ++i) {
            pairs[((i / 2) * total_rows + row_offset + r) * 2 + (i % 2)] = rows[r * in_dim + i];
        }
    }
}

template <int64_t InDim>
void load_rnn_layer(const assets::TensorSource & source, const std::string & prefix, EarshotRnnLayer<InDim> & layer) {
    const auto gate = read_tensor<int8_t>(source, prefix + "_gate", "I8", static_cast<size_t>(kGates * InDim));
    const auto weight = read_tensor<int8_t>(source, prefix + "_weight", "I8", static_cast<size_t>(kHidden * InDim));
    fill_pairs(gate.data(), kGates, InDim, 0, kRnnRows, layer.pairs.data());
    fill_pairs(weight.data(), kHidden, InDim, kGates, kRnnRows, layer.pairs.data());
    const auto u = read_tensor<int8_t>(source, prefix + "_u", "I8", static_cast<size_t>(kHidden));
    std::copy(u.begin(), u.end(), layer.u.begin());
    const auto rate = read_tensor<int16_t>(source, prefix + "_rate", "I16", static_cast<size_t>(kGates));
    for (size_t i = 0; i < rate.size(); ++i) {
        layer.rate[i] = pair16(rate[i], 0);
    }
    copy_tensor(source, prefix + "_h0", "I16", layer.h0);
}

std::shared_ptr<const EarshotWeights> load_earshot_weights(const std::filesystem::path & checkpoint_path) {
    const auto source = assets::open_tensor_source(checkpoint_path);
    auto loaded = std::make_shared<EarshotWeights>();
    EarshotWeights & weights = *loaded;

    copy_tensor(*source, "hann_window", "F32", weights.hann);
    copy_tensor(*source, "fft_radix8_re", "F32", weights.radix8_re);
    copy_tensor(*source, "fft_radix8_im", "F32", weights.radix8_im);
    copy_tensor(*source, "fft_radix4_48_re", "F32", weights.radix4_48_re);
    copy_tensor(*source, "fft_radix4_48_im", "F32", weights.radix4_48_im);
    copy_tensor(*source, "fft_radix4_12_re", "F32", weights.radix4_12_re);
    copy_tensor(*source, "fft_radix4_12_im", "F32", weights.radix4_12_im);
    copy_tensor(*source, "fft_unpack_re", "F32", static_cast<size_t>(kPacked), weights.unpack_re.data());
    copy_tensor(*source, "fft_unpack_im", "F32", static_cast<size_t>(kPacked), weights.unpack_im.data());
    const auto rise = read_tensor<float>(*source, "mel_rise", "F32", static_cast<size_t>(kBins));
    const auto segments = read_tensor<int32_t>(*source, "mel_segments", "I32", static_cast<size_t>(kMels + 2));
    for (size_t i = 0; i < segments.size(); ++i) {
        if (segments[i] < 0 || segments[i] > kBins || (i > 0 && segments[i] < segments[i - 1])) {
            throw std::runtime_error("Earshot 2 VAD mel segments are out of range");
        }
    }
    for (int64_t batch = 0; batch < kMelBatches; ++batch) {
        int32_t groups = 0;
        for (int64_t s = 4 * batch; s < std::min<int64_t>(4 * batch + 4, kMels + 1); ++s) {
            groups = std::max(groups, (segments[static_cast<size_t>(s + 1)] - segments[static_cast<size_t>(s)] + 3) / 4);
        }
        weights.mel_batch_groups[static_cast<size_t>(batch)] = groups;
        for (int32_t group = 0; group < groups; ++group) {
            for (int64_t s = 4 * batch; s < 4 * batch + 4; ++s) {
                // Lanes past the end of the segment, and whole groups past it, get zeros.
                std::array<float, 8> coeffs{};
                int32_t offset = 0;
                if (s <= kMels && segments[static_cast<size_t>(s)] + 4 * group < segments[static_cast<size_t>(s + 1)]) {
                    offset = segments[static_cast<size_t>(s)] + 4 * group;
                    for (int32_t lane = 0; lane < 4 && offset + lane < segments[static_cast<size_t>(s + 1)]; ++lane) {
                        coeffs[static_cast<size_t>(lane)] = 1.0f;
                        coeffs[static_cast<size_t>(4 + lane)] = rise[static_cast<size_t>(offset + lane)];
                    }
                }
                weights.mel_offsets.push_back(offset);
                weights.mel_coeffs.insert(weights.mel_coeffs.end(), coeffs.begin(), coeffs.end());
            }
        }
    }
    copy_tensor(*source, "sigmoid_table", "I32", weights.sigmoid);

    const auto norm_weight = read_tensor<int16_t>(*source, "norm_weight", "I16", static_cast<size_t>(kMels));
    const auto norm_bias = read_tensor<int16_t>(*source, "norm_bias", "I16", static_cast<size_t>(kMels));
    for (size_t i = 0; i < static_cast<size_t>(kMels); ++i) {
        weights.norm_weight[i] = pair16(norm_weight[i], 0);
        weights.norm_round[i] = static_cast<int32_t>(norm_weight[i]) * 32768 + 32768;
        weights.norm_bias[i] = norm_bias[i];
        // The norm of a zero feature is just minus the bias.
        weights.norm_zero[i] = static_cast<int16_t>(std::clamp(-static_cast<int32_t>(norm_bias[i]), -32768, 32767));
    }

    const auto kernel1 = read_tensor<int8_t>(*source, "layer1_kernel", "I8", 9);
    for (size_t kh = 0; kh < 3; ++kh) {
        weights.layer1_k01[kh] = pair16(kernel1[kh * 3], kernel1[kh * 3 + 1]);
        weights.layer1_k2[kh] = pair16(kernel1[kh * 3 + 2], 0);
    }
    const auto weight1 = read_tensor<int8_t>(*source, "layer1_weight", "I8", static_cast<size_t>(kConvChannels));
    const auto bias1 = read_tensor<int8_t>(*source, "layer1_bias", "I8", static_cast<size_t>(kConvChannels));
    for (size_t c = 0; c < static_cast<size_t>(kConvChannels); ++c) {
        // A channel scales the pooled max when its weight is positive and the pooled min otherwise.
        weights.layer1_weight[c] = pair16(std::max<int>(weight1[c], 0), std::min<int>(weight1[c], 0));
        weights.layer1_bias[c] = static_cast<int32_t>(bias1[c]) * 32768;
    }
    const auto load_separable = [&source](const std::string & prefix, int16_t * kernel, int16_t * pairs) {
        const auto taps = read_tensor<int8_t>(*source, prefix + "_kernel", "I8", static_cast<size_t>(3 * kConvChannels));
        std::copy(taps.begin(), taps.end(), kernel);
        const auto weight =
            read_tensor<int8_t>(*source, prefix + "_weight", "I8", static_cast<size_t>(kConvChannels * kConvChannels));
        fill_pairs(weight.data(), kConvChannels, kConvChannels, 0, kConvChannels, pairs);
    };
    load_separable("layer2", weights.layer2_kernel.data(), weights.layer2_pairs.data());
    load_separable("layer3", weights.layer3_kernel.data(), weights.layer3_pairs.data());
    const auto bias2 = read_tensor<int8_t>(*source, "layer2_bias", "I8", static_cast<size_t>(kConvChannels));
    for (size_t c = 0; c < static_cast<size_t>(kConvChannels); ++c) {
        weights.layer2_bias[c] = static_cast<int16_t>(static_cast<int32_t>(bias2[c]) * 256);
    }

    load_rnn_layer(*source, "rnn1", weights.rnn1);
    load_rnn_layer(*source, "rnn2", weights.rnn2);

    // head1_weight is [state, hidden]; as pairs it is [state / 2, hidden, 2].
    const auto head1 = read_tensor<int8_t>(*source, "head1_weight", "I8", static_cast<size_t>(2 * kHidden * kHeadHidden));
    for (int64_t k = 0; k < 2 * kHidden; ++k) {
        for (int64_t j = 0; j < kHeadHidden; ++j) {
            weights.head1_pairs[static_cast<size_t>(((k / 2) * kHeadHidden + j) * 2 + (k % 2))] =
                head1[static_cast<size_t>(k * kHeadHidden + j)];
        }
    }
    const auto head1_bias = read_tensor<int8_t>(*source, "head1_bias", "I8", static_cast<size_t>(kHeadHidden));
    const auto head2 = read_tensor<int8_t>(*source, "head2_weight", "I8", static_cast<size_t>(kHeadHidden));
    for (size_t j = 0; j < static_cast<size_t>(kHeadHidden); ++j) {
        weights.head1_bias[j] = static_cast<int32_t>(head1_bias[j]) * 32768;
        weights.head2_weight[j] = pair16(head2[j], 0);
    }
    int8_t head2_bias = 0;
    copy_tensor(*source, "head2_bias", "I8", 1, &head2_bias);
    weights.head2_bias = static_cast<int32_t>(head2_bias) * 32768;
    return loaded;
}

std::string cache_key(const std::filesystem::path & path) {
    std::error_code ec;
    const auto canonical = std::filesystem::weakly_canonical(path, ec);
    return ec ? path.lexically_normal().string() : canonical.string();
}

// Upstream Score::as_q15 and as_f32: a sigmoid by table lookup with linear
// interpolation. The result is a Q15 value, so the float is exact.
float score_from_raw(const EarshotWeights & w, int32_t raw) {
    const uint32_t x = raw < 0 ? 0u - static_cast<uint32_t>(raw) : static_cast<uint32_t>(raw);
    const uint32_t i = x >> 18;
    uint32_t y = static_cast<uint32_t>(w.sigmoid[kSigmoidSize - 1]);
    if (i + 1 < static_cast<uint32_t>(kSigmoidSize)) {
        const uint32_t a = static_cast<uint32_t>(w.sigmoid[i]);
        const uint32_t b = static_cast<uint32_t>(w.sigmoid[i + 1]);
        const uint32_t frac = x & ((1u << 18) - 1u);
        y = a + (((b - a) * frac + (1u << 17)) >> 18);
    }
    return static_cast<float>(raw < 0 ? 32768u - y : y) * (1.0f / 32768.0f);
}

struct Kernels {
    const char * name;
    float (*emphasis)(const float * x, float prev, float * even, float * odd);
    void (*features)(const EarshotWeights & w, const float * even, const float * odd, int16_t * out);
    void (*conv)(const EarshotWeights & w, const int16_t * context, int16_t * out);
    void (*gemm)(const int16_t * x, int64_t frames, int64_t in_dim, const int16_t * pairs, RnnDrive * out);
    void (*scan)(const RnnDrive * drive, int64_t frames, const int16_t * u, const int32_t * rate, int16_t * state,
                 int16_t * out);
    void (*head)(const EarshotWeights & w, const int16_t * h1, const int16_t * h2, int64_t frames, int32_t * raw);
};
#define EARSHOT_KERNELS(ns) {#ns, ns::emphasis, ns::features, ns::conv_stack, ns::rnn_gemm, ns::rnn_scan, ns::head}

// ------------------------------------------------ baseline (SSE2, NEON or scalar)

namespace baseline {
#include "kernels.inc"
}  // namespace baseline

const Kernels kBaselineKernels = EARSHOT_KERNELS(baseline);

#if defined(EARSHOT_X86_DISPATCH)
// ------------------------------------------------ AVX2

EARSHOT_PUSH_AVX2
namespace avx2 {

struct F8 {
    static constexpr int64_t kWidth = 8;
    __m256 v;
    static EARSHOT_INLINE F8 load(const float * p) { return {_mm256_loadu_ps(p)}; }
    EARSHOT_INLINE void store(float * p) const { _mm256_storeu_ps(p, v); }
    static EARSHOT_INLINE F8 set1(float x) { return {_mm256_set1_ps(x)}; }
    static EARSHOT_INLINE F8 zero() { return {_mm256_setzero_ps()}; }
    static EARSHOT_INLINE F8 neg(const F8 & a) { return {_mm256_xor_ps(a.v, _mm256_set1_ps(-0.0f))}; }
    static EARSHOT_INLINE F8 reverse(const F8 & a) {
        return {_mm256_permutevar8x32_ps(a.v, _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0))};
    }
    static EARSHOT_INLINE F8 zero_nan(const F8 & a) { return {_mm256_and_ps(a.v, _mm256_cmp_ps(a.v, a.v, _CMP_ORD_Q))}; }
    static EARSHOT_INLINE F8 clamp(const F8 & a, const F8 & lo, const F8 & hi) {
        return {_mm256_min_ps(_mm256_max_ps(a.v, lo.v), hi.v)};
    }
    // (prev[7], cur[0], ..., cur[6])
    static EARSHOT_INLINE F8 shift_in(const F8 & prev, const F8 & cur) {
        const __m256i rotate = _mm256_setr_epi32(7, 0, 1, 2, 3, 4, 5, 6);
        return {_mm256_blend_ps(_mm256_permutevar8x32_ps(cur.v, rotate), _mm256_permutevar8x32_ps(prev.v, rotate), 1)};
    }
    static EARSHOT_INLINE void deinterleave(const float * p, F8 & even, F8 & odd) {
        const __m256 lo = _mm256_loadu_ps(p);
        const __m256 hi = _mm256_loadu_ps(p + 8);
        // The shuffles work in 128-bit halves; the permute puts the halves in order.
        even.v = _mm256_castpd_ps(
            _mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(lo, hi, _MM_SHUFFLE(2, 0, 2, 0))), 0xD8));
        odd.v = _mm256_castpd_ps(
            _mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(lo, hi, _MM_SHUFFLE(3, 1, 3, 1))), 0xD8));
    }
    friend EARSHOT_INLINE F8 operator+(const F8 & a, const F8 & b) { return {_mm256_add_ps(a.v, b.v)}; }
    friend EARSHOT_INLINE F8 operator-(const F8 & a, const F8 & b) { return {_mm256_sub_ps(a.v, b.v)}; }
    friend EARSHOT_INLINE F8 operator*(const F8 & a, const F8 & b) { return {_mm256_mul_ps(a.v, b.v)}; }
    // out[8 * l + r] = v[r] lane l: an 8x8 transpose.
    static EARSHOT_INLINE void store_transposed8(F8 * v, float * out) {
        const __m256 t0 = _mm256_unpacklo_ps(v[0].v, v[1].v);
        const __m256 t1 = _mm256_unpackhi_ps(v[0].v, v[1].v);
        const __m256 t2 = _mm256_unpacklo_ps(v[2].v, v[3].v);
        const __m256 t3 = _mm256_unpackhi_ps(v[2].v, v[3].v);
        const __m256 t4 = _mm256_unpacklo_ps(v[4].v, v[5].v);
        const __m256 t5 = _mm256_unpackhi_ps(v[4].v, v[5].v);
        const __m256 t6 = _mm256_unpacklo_ps(v[6].v, v[7].v);
        const __m256 t7 = _mm256_unpackhi_ps(v[6].v, v[7].v);
        const __m256 u0 = _mm256_shuffle_ps(t0, t2, 0x44);
        const __m256 u1 = _mm256_shuffle_ps(t0, t2, 0xEE);
        const __m256 u2 = _mm256_shuffle_ps(t1, t3, 0x44);
        const __m256 u3 = _mm256_shuffle_ps(t1, t3, 0xEE);
        const __m256 u4 = _mm256_shuffle_ps(t4, t6, 0x44);
        const __m256 u5 = _mm256_shuffle_ps(t4, t6, 0xEE);
        const __m256 u6 = _mm256_shuffle_ps(t5, t7, 0x44);
        const __m256 u7 = _mm256_shuffle_ps(t5, t7, 0xEE);
        _mm256_storeu_ps(out, _mm256_permute2f128_ps(u0, u4, 0x20));
        _mm256_storeu_ps(out + 8, _mm256_permute2f128_ps(u1, u5, 0x20));
        _mm256_storeu_ps(out + 16, _mm256_permute2f128_ps(u2, u6, 0x20));
        _mm256_storeu_ps(out + 24, _mm256_permute2f128_ps(u3, u7, 0x20));
        _mm256_storeu_ps(out + 32, _mm256_permute2f128_ps(u0, u4, 0x31));
        _mm256_storeu_ps(out + 40, _mm256_permute2f128_ps(u1, u5, 0x31));
        _mm256_storeu_ps(out + 48, _mm256_permute2f128_ps(u2, u6, 0x31));
        _mm256_storeu_ps(out + 56, _mm256_permute2f128_ps(u3, u7, 0x31));
    }
};

// The plain sum of a mel segment in the low half and its slope-weighted sum in
// the high half; see P4 in kernels.inc.
struct P8 {
    __m256 v;
    static EARSHOT_INLINE P8 zero() { return {_mm256_setzero_ps()}; }
    static EARSHOT_INLINE P8 dup(const float * p) { return {_mm256_broadcast_ps(reinterpret_cast<const __m128 *>(p))}; }
    static EARSHOT_INLINE P8 load(const float * p) { return {_mm256_loadu_ps(p)}; }
    friend EARSHOT_INLINE P8 operator+(const P8 & a, const P8 & b) { return {_mm256_add_ps(a.v, b.v)}; }
    friend EARSHOT_INLINE P8 operator*(const P8 & a, const P8 & b) { return {_mm256_mul_ps(a.v, b.v)}; }
    // hadd adds neighbours inside each half, so two rounds give (0 + 1) + (2 + 3).
    static EARSHOT_INLINE void lane_sums(P8 * s, float * all, float * rising) {
        const __m256 sums = _mm256_hadd_ps(_mm256_hadd_ps(s[0].v, s[1].v), _mm256_hadd_ps(s[2].v, s[3].v));
        _mm_storeu_ps(all, _mm256_castps256_ps128(sums));
        _mm_storeu_ps(rising, _mm256_extractf128_ps(sums, 1));
    }
};

struct I8 {
    static constexpr int kLanes = 8;
    using Half = I8;
    static constexpr int kNarrowIn = 2;
    // Fewer than SSE2: with three-operand instructions the products of a pass
    // are all in registers at once.
    static constexpr int kSums = 6;
    static constexpr bool kFusedDpw = false;
    __m256i v;
    static EARSHOT_INLINE I8 load(const void * p) { return {_mm256_loadu_si256(static_cast<const __m256i *>(p))}; }
    EARSHOT_INLINE void store(void * p) const { _mm256_storeu_si256(static_cast<__m256i *>(p), v); }
    static EARSHOT_INLINE I8 zero() { return {_mm256_setzero_si256()}; }
    static EARSHOT_INLINE I8 set1_32(int32_t x) { return {_mm256_set1_epi32(x)}; }
    template <int I>
    static EARSHOT_INLINE I8 bcast_lane(const I8 & a) { return {_mm256_permutevar8x32_epi32(a.v, _mm256_set1_epi32(I))}; }
    static EARSHOT_INLINE I8 next_lane(const I8 & a, const I8 & next) {
        return {_mm256_permutevar8x32_epi32(_mm256_blend_epi32(a.v, next.v, 1), _mm256_setr_epi32(1, 2, 3, 4, 5, 6, 7, 0))};
    }
    static EARSHOT_INLINE I8 madd(const I8 & a, const I8 & b) { return {_mm256_madd_epi16(a.v, b.v)}; }
    static EARSHOT_INLINE I8 dpw(const I8 & acc, const I8 & a, const I8 & b) {
        return {_mm256_add_epi32(acc.v, _mm256_madd_epi16(a.v, b.v))};
    }
    static EARSHOT_INLINE I8 add32(const I8 & a, const I8 & b) { return {_mm256_add_epi32(a.v, b.v)}; }
    static EARSHOT_INLINE I8 sub32(const I8 & a, const I8 & b) { return {_mm256_sub_epi32(a.v, b.v)}; }
    static EARSHOT_INLINE I8 srai32(const I8 & a, int n) { return {_mm256_srai_epi32(a.v, n)}; }
    static EARSHOT_INLINE I8 slli32(const I8 & a, int n) { return {_mm256_slli_epi32(a.v, n)}; }
    static EARSHOT_INLINE I8 and_(const I8 & a, const I8 & b) { return {_mm256_and_si256(a.v, b.v)}; }
    static EARSHOT_INLINE I8 or_(const I8 & a, const I8 & b) { return {_mm256_or_si256(a.v, b.v)}; }
    static EARSHOT_INLINE I8 packs32(const I8 & lo, const I8 & hi) { return {_mm256_packs_epi32(lo.v, hi.v)}; }
    static EARSHOT_INLINE I8 unpacklo16(const I8 & a, const I8 & b) { return {_mm256_unpacklo_epi16(a.v, b.v)}; }
    static EARSHOT_INLINE I8 unpackhi16(const I8 & a, const I8 & b) { return {_mm256_unpackhi_epi16(a.v, b.v)}; }
    static EARSHOT_INLINE I8 unpacklo32(const I8 & a, const I8 & b) { return {_mm256_unpacklo_epi32(a.v, b.v)}; }
    static EARSHOT_INLINE I8 unpackhi32(const I8 & a, const I8 & b) { return {_mm256_unpackhi_epi32(a.v, b.v)}; }
    static EARSHOT_INLINE I8 max16(const I8 & a, const I8 & b) { return {_mm256_max_epi16(a.v, b.v)}; }
    static EARSHOT_INLINE I8 min16(const I8 & a, const I8 & b) { return {_mm256_min_epi16(a.v, b.v)}; }
    static EARSHOT_INLINE I8 adds16(const I8 & a, const I8 & b) { return {_mm256_adds_epi16(a.v, b.v)}; }
    static EARSHOT_INLINE I8 max32(const I8 & a, const I8 & b) { return {_mm256_max_epi32(a.v, b.v)}; }
    static EARSHOT_INLINE I8 clamp_q15(const I8 & a) {
        return {_mm256_min_epi32(_mm256_max_epi32(a.v, _mm256_setzero_si256()), _mm256_set1_epi32(32767))};
    }
    static EARSHOT_INLINE I8 sat16(const I8 & a) {
        return {_mm256_min_epi32(_mm256_max_epi32(a.v, _mm256_set1_epi32(-32768)), _mm256_set1_epi32(32767))};
    }
    // The pack works in 128-bit halves; the permute puts the values in order.
    static EARSHOT_INLINE Half narrow(const I8 * a) {
        return {_mm256_permute4x64_epi64(_mm256_packs_epi32(a[0].v, a[1].v), 0xD8)};
    }
    static EARSHOT_INLINE int32_t hsum32(const I8 & a) {
        __m128i s = _mm_add_epi32(_mm256_castsi256_si128(a.v), _mm256_extracti128_si256(a.v, 1));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
        return _mm_cvtsi128_si32(s);
    }
};

#define EARSHOT_VF F8
#define EARSHOT_VFB F8
#define EARSHOT_VP P8
#define EARSHOT_VI I8
#include "kernels.inc"
#undef EARSHOT_VF
#undef EARSHOT_VFB
#undef EARSHOT_VP
#undef EARSHOT_VI

}  // namespace avx2
EARSHOT_POP_TARGET

const Kernels kAvx2Kernels = EARSHOT_KERNELS(avx2);

// ------------------------------------------------ AVX-512 (F, BW, VNNI)

EARSHOT_PUSH_AVX512
namespace avx512 {

struct F16 {
    static constexpr int64_t kWidth = 16;
    __m512 v;
    static EARSHOT_INLINE F16 load(const float * p) { return {_mm512_loadu_ps(p)}; }
    EARSHOT_INLINE void store(float * p) const { _mm512_storeu_ps(p, v); }
    static EARSHOT_INLINE F16 set1(float x) { return {_mm512_set1_ps(x)}; }
    static EARSHOT_INLINE F16 zero() { return {_mm512_setzero_ps()}; }
    static EARSHOT_INLINE F16 neg(const F16 & a) {
        return {_mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(a.v), _mm512_set1_epi32(INT32_MIN)))};
    }
    static EARSHOT_INLINE F16 reverse(const F16 & a) {
        return {_mm512_permutexvar_ps(_mm512_setr_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0), a.v)};
    }
    static EARSHOT_INLINE F16 zero_nan(const F16 & a) {
        return {_mm512_maskz_mov_ps(_mm512_cmp_ps_mask(a.v, a.v, _CMP_ORD_Q), a.v)};
    }
    static EARSHOT_INLINE F16 clamp(const F16 & a, const F16 & lo, const F16 & hi) {
        return {_mm512_min_ps(_mm512_max_ps(a.v, lo.v), hi.v)};
    }
    // (prev[15], cur[0], ..., cur[14])
    static EARSHOT_INLINE F16 shift_in(const F16 & prev, const F16 & cur) {
        return {_mm512_castsi512_ps(_mm512_alignr_epi32(_mm512_castps_si512(cur.v), _mm512_castps_si512(prev.v), 15))};
    }
    static EARSHOT_INLINE void deinterleave(const float * p, F16 & even, F16 & odd) {
        const __m512 lo = _mm512_loadu_ps(p);
        const __m512 hi = _mm512_loadu_ps(p + 16);
        even.v = _mm512_permutex2var_ps(
            lo, _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30), hi);
        odd.v = _mm512_permutex2var_ps(
            lo, _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31), hi);
    }
    friend EARSHOT_INLINE F16 operator+(const F16 & a, const F16 & b) { return {_mm512_add_ps(a.v, b.v)}; }
    friend EARSHOT_INLINE F16 operator-(const F16 & a, const F16 & b) { return {_mm512_sub_ps(a.v, b.v)}; }
    friend EARSHOT_INLINE F16 operator*(const F16 & a, const F16 & b) { return {_mm512_mul_ps(a.v, b.v)}; }
    // 4x4 transpose inside each 128-bit chunk.
    static EARSHOT_INLINE void transpose_chunks(const F16 * v, __m512 * t) {
        const __m512 a = _mm512_unpacklo_ps(v[0].v, v[1].v);
        const __m512 b = _mm512_unpackhi_ps(v[0].v, v[1].v);
        const __m512 c = _mm512_unpacklo_ps(v[2].v, v[3].v);
        const __m512 d = _mm512_unpackhi_ps(v[2].v, v[3].v);
        t[0] = _mm512_shuffle_ps(a, c, 0x44);
        t[1] = _mm512_shuffle_ps(a, c, 0xEE);
        t[2] = _mm512_shuffle_ps(b, d, 0x44);
        t[3] = _mm512_shuffle_ps(b, d, 0xEE);
    }
    // out[8 * l + r] = v[r] lane l. After the chunk transposes, chunk c of
    // lo[j] holds lane 4c + j of v[0..3] and hi[j] the same lane of v[4..7];
    // the output is those chunks in the order of the lane, lo before hi.
    static EARSHOT_INLINE void store_transposed8(F16 * v, float * out) {
        __m512 lo[4];
        __m512 hi[4];
        transpose_chunks(v, lo);
        transpose_chunks(v + 4, hi);
        for (int j = 0; j < 4; j += 2) {
            // Chunks (lo c0, lo c1, hi c0, hi c1) and (lo c2, lo c3, hi c2, hi c3) of lanes j and j + 1.
            const __m512 a01 = _mm512_shuffle_f32x4(lo[j], hi[j], _MM_SHUFFLE(1, 0, 1, 0));
            const __m512 a23 = _mm512_shuffle_f32x4(lo[j], hi[j], _MM_SHUFFLE(3, 2, 3, 2));
            const __m512 b01 = _mm512_shuffle_f32x4(lo[j + 1], hi[j + 1], _MM_SHUFFLE(1, 0, 1, 0));
            const __m512 b23 = _mm512_shuffle_f32x4(lo[j + 1], hi[j + 1], _MM_SHUFFLE(3, 2, 3, 2));
            // Lanes 4c + j and 4c + j + 1 for c = 0..3: 16 values each.
            _mm512_storeu_ps(out + 8 * j, _mm512_shuffle_f32x4(a01, b01, _MM_SHUFFLE(2, 0, 2, 0)));
            _mm512_storeu_ps(out + 8 * (4 + j), _mm512_shuffle_f32x4(a01, b01, _MM_SHUFFLE(3, 1, 3, 1)));
            _mm512_storeu_ps(out + 8 * (8 + j), _mm512_shuffle_f32x4(a23, b23, _MM_SHUFFLE(2, 0, 2, 0)));
            _mm512_storeu_ps(out + 8 * (12 + j), _mm512_shuffle_f32x4(a23, b23, _MM_SHUFFLE(3, 1, 3, 1)));
        }
    }
};

struct I16 {
    static constexpr int kLanes = 16;
    using Half = avx2::I8;
    static constexpr int kNarrowIn = 1;
    static constexpr int kSums = 12;
    static constexpr bool kFusedDpw = true;
    __m512i v;
    static EARSHOT_INLINE I16 load(const void * p) { return {_mm512_loadu_si512(p)}; }
    EARSHOT_INLINE void store(void * p) const { _mm512_storeu_si512(p, v); }
    static EARSHOT_INLINE I16 zero() { return {_mm512_setzero_si512()}; }
    static EARSHOT_INLINE I16 set1_32(int32_t x) { return {_mm512_set1_epi32(x)}; }
    template <int I>
    static EARSHOT_INLINE I16 bcast_lane(const I16 & a) { return {_mm512_permutexvar_epi32(_mm512_set1_epi32(I), a.v)}; }
    template <int I>
    static EARSHOT_INLINE I16 bcast_lane(const avx2::I8 & a) {
        return {_mm512_permutexvar_epi32(_mm512_set1_epi32(I), _mm512_castsi256_si512(a.v))};
    }
    static EARSHOT_INLINE I16 next_lane(const I16 & a, const I16 & next) { return {_mm512_alignr_epi32(next.v, a.v, 1)}; }
    static EARSHOT_INLINE I16 madd(const I16 & a, const I16 & b) { return {_mm512_madd_epi16(a.v, b.v)}; }
    static EARSHOT_INLINE I16 dpw(const I16 & acc, const I16 & a, const I16 & b) {
        return {_mm512_dpwssd_epi32(acc.v, a.v, b.v)};
    }
    static EARSHOT_INLINE I16 add32(const I16 & a, const I16 & b) { return {_mm512_add_epi32(a.v, b.v)}; }
    static EARSHOT_INLINE I16 sub32(const I16 & a, const I16 & b) { return {_mm512_sub_epi32(a.v, b.v)}; }
    static EARSHOT_INLINE I16 srai32(const I16 & a, int n) { return {_mm512_srai_epi32(a.v, static_cast<unsigned>(n))}; }
    static EARSHOT_INLINE I16 slli32(const I16 & a, int n) { return {_mm512_slli_epi32(a.v, static_cast<unsigned>(n))}; }
    static EARSHOT_INLINE I16 and_(const I16 & a, const I16 & b) { return {_mm512_and_si512(a.v, b.v)}; }
    static EARSHOT_INLINE I16 or_(const I16 & a, const I16 & b) { return {_mm512_or_si512(a.v, b.v)}; }
    static EARSHOT_INLINE I16 packs32(const I16 & lo, const I16 & hi) { return {_mm512_packs_epi32(lo.v, hi.v)}; }
    static EARSHOT_INLINE I16 unpacklo16(const I16 & a, const I16 & b) { return {_mm512_unpacklo_epi16(a.v, b.v)}; }
    static EARSHOT_INLINE I16 unpackhi16(const I16 & a, const I16 & b) { return {_mm512_unpackhi_epi16(a.v, b.v)}; }
    static EARSHOT_INLINE I16 unpacklo32(const I16 & a, const I16 & b) { return {_mm512_unpacklo_epi32(a.v, b.v)}; }
    static EARSHOT_INLINE I16 unpackhi32(const I16 & a, const I16 & b) { return {_mm512_unpackhi_epi32(a.v, b.v)}; }
    static EARSHOT_INLINE I16 max16(const I16 & a, const I16 & b) { return {_mm512_max_epi16(a.v, b.v)}; }
    static EARSHOT_INLINE I16 min16(const I16 & a, const I16 & b) { return {_mm512_min_epi16(a.v, b.v)}; }
    static EARSHOT_INLINE I16 max32(const I16 & a, const I16 & b) { return {_mm512_max_epi32(a.v, b.v)}; }
    static EARSHOT_INLINE I16 clamp_q15(const I16 & a) {
        return {_mm512_min_epi32(_mm512_max_epi32(a.v, _mm512_setzero_si512()), _mm512_set1_epi32(32767))};
    }
    static EARSHOT_INLINE I16 sat16(const I16 & a) {
        return {_mm512_min_epi32(_mm512_max_epi32(a.v, _mm512_set1_epi32(-32768)), _mm512_set1_epi32(32767))};
    }
    static EARSHOT_INLINE Half narrow(const I16 * a) { return {_mm512_cvtsepi32_epi16(a[0].v)}; }
    static EARSHOT_INLINE int32_t hsum32(const I16 & a) { return _mm512_reduce_add_epi32(a.v); }
};

#define EARSHOT_VF F16
#define EARSHOT_VFB avx2::F8
#define EARSHOT_VP avx2::P8
#define EARSHOT_VI I16
#include "kernels.inc"
#undef EARSHOT_VF
#undef EARSHOT_VFB
#undef EARSHOT_VP
#undef EARSHOT_VI

}  // namespace avx512
EARSHOT_POP_TARGET

const Kernels kAvx512Kernels = EARSHOT_KERNELS(avx512);

struct CpuFeatures {
    bool avx2 = false;
    bool avx512 = false;  // F, BW and VNNI, with OS support for the ZMM state
};

CpuFeatures detect_cpu() {
    CpuFeatures cpu;
#if defined(_MSC_VER)
    int info[4];
    __cpuid(info, 0);
    if (info[0] < 7) {
        return cpu;
    }
    __cpuid(info, 1);
    const bool osxsave = (info[2] & (1 << 27)) != 0 && (info[2] & (1 << 28)) != 0;
    if (!osxsave) {
        return cpu;
    }
    const unsigned long long xcr0 = _xgetbv(0);
    __cpuidex(info, 7, 0);
    cpu.avx2 = (info[1] & (1 << 5)) != 0 && (xcr0 & 0x6) == 0x6;
    const bool f = (info[1] & (1 << 16)) != 0;
    const bool bw = (info[1] & (1 << 30)) != 0;
    const bool vnni = (info[2] & (1 << 11)) != 0;
    cpu.avx512 = cpu.avx2 && f && bw && vnni && (xcr0 & 0xE6) == 0xE6;
#else
    __builtin_cpu_init();
    cpu.avx2 = __builtin_cpu_supports("avx2");
    cpu.avx512 = cpu.avx2 && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
                 __builtin_cpu_supports("avx512vnni");
#endif
    return cpu;
}

// CPU support is fixed for the process; which set a session uses is not.
const CpuFeatures & cpu_features() {
    static const CpuFeatures cpu = detect_cpu();
    return cpu;
}
#endif  // EARSHOT_X86_DISPATCH

// Takes a resolved set; resolve_earshot_isa() has checked CPU support.
const Kernels & kernels_for(EarshotIsa isa) {
    switch (isa) {
#if defined(EARSHOT_X86_DISPATCH)
    case EarshotIsa::Avx512:
        return kAvx512Kernels;
    case EarshotIsa::Avx2:
        return kAvx2Kernels;
#endif
    case EarshotIsa::Baseline:
        return kBaselineKernels;
    default:
        throw std::logic_error("Earshot 2 VAD kernel set not resolved");
    }
}

}  // namespace

// ---------------------------------------------------------------- assets

EarshotAssetPaths resolve_earshot_assets(const std::filesystem::path & model_path) {
    EarshotAssetPaths paths;
    if (engine::io::is_existing_file(model_path)) {
        paths.checkpoint_path = std::filesystem::weakly_canonical(model_path);
        paths.model_root = paths.checkpoint_path.parent_path();
        return paths;
    }
    if (!engine::io::is_existing_directory(model_path)) {
        throw std::runtime_error("Earshot 2 VAD model path does not exist: " + model_path.string());
    }
    const auto checkpoint = model_path / kWeightFile;
    if (!engine::io::is_existing_file(checkpoint)) {
        throw std::runtime_error("Earshot 2 VAD weights not found: " + checkpoint.string());
    }
    paths.model_root = std::filesystem::weakly_canonical(model_path);
    paths.checkpoint_path = std::filesystem::weakly_canonical(checkpoint);
    return paths;
}

std::shared_ptr<const EarshotWeights> load_earshot_weights_cached(const std::filesystem::path & checkpoint_path) {
    static std::mutex mutex;
    static std::unordered_map<std::string, std::weak_ptr<const EarshotWeights>> cache;
    const auto key = cache_key(checkpoint_path);
    std::lock_guard<std::mutex> lock(mutex);
    if (const auto it = cache.find(key); it != cache.end()) {
        if (auto existing = it->second.lock()) {
            return existing;
        }
    }
    auto loaded = load_earshot_weights(checkpoint_path);
    cache[key] = loaded;
    return loaded;
}

// ---------------------------------------------------------------- options

EarshotSegmenterConfig earshot_config_from_options(
    const std::unordered_map<std::string, std::string> & options,
    const EarshotSegmenterConfig * fallback) {
    EarshotSegmenterConfig config = fallback != nullptr ? *fallback : EarshotSegmenterConfig{};
    const auto frames_from_ms = [](int ms, const char * name) {
        if (ms < 0) {
            throw std::runtime_error(std::string("Earshot 2 VAD ") + name + " must be >= 0");
        }
        return static_cast<int>((static_cast<int64_t>(ms) * kSampleRate / 1000 + kFrameSize - 1) / kFrameSize);
    };
    const auto probability = [](float value, const char * name) {
        if (!(value >= 0.0f && value <= 1.0f)) {
            throw std::runtime_error(std::string("Earshot 2 VAD ") + name + " must be in [0, 1]");
        }
        return value;
    };
    if (const auto value = runtime::parse_finite_float_option(options, {"earshot2_vad.threshold", "threshold"})) {
        config.threshold = probability(*value, "threshold");
    }
    if (const auto value = runtime::parse_finite_float_option(options, {"earshot2_vad.neg_threshold", "neg_threshold"})) {
        config.neg_threshold = probability(*value, "neg_threshold");
    }
    if (const auto value =
            runtime::parse_finite_float_option(options, {"earshot2_vad.smoothing_factor", "smoothing_factor"})) {
        if (!(*value >= 0.0f && *value < 1.0f)) {
            throw std::runtime_error("Earshot 2 VAD smoothing_factor must be in [0, 1)");
        }
        config.smoothing_factor = *value;
    }
    if (const auto value = runtime::parse_int_option(options, {"earshot2_vad.speech_pad_ms", "speech_pad_ms"})) {
        config.preroll_frames = frames_from_ms(*value, "speech_pad_ms");
    }
    if (const auto value =
            runtime::parse_int_option(options, {"earshot2_vad.min_speech_duration_ms", "min_speech_duration_ms"})) {
        config.min_duration_frames = frames_from_ms(*value, "min_speech_duration_ms");
    }
    if (const auto value =
            runtime::parse_int_option(options, {"earshot2_vad.min_silence_duration_ms", "min_silence_duration_ms"})) {
        config.end_delay_frames = std::max(1, frames_from_ms(*value, "min_silence_duration_ms"));
    }
    if (const auto value = runtime::parse_int_option(options, {"earshot2_vad.start_delay_ms", "start_delay_ms"})) {
        config.start_delay_frames = std::max(1, frames_from_ms(*value, "start_delay_ms"));
    }
    if (const auto value =
            runtime::find_option(options, {"earshot2_vad.keep_trailing_segment", "keep_trailing_segment"})) {
        config.keep_trailing_segment = runtime::parse_bool_option(*value, "keep_trailing_segment");
    }
    return config;
}

// ---------------------------------------------------------------- kernel set

EarshotIsa resolve_earshot_isa(EarshotIsa requested) {
    bool avx2 = false;
    bool avx512 = false;
#if defined(EARSHOT_X86_DISPATCH)
    avx2 = cpu_features().avx2;
    avx512 = cpu_features().avx512;
#endif
    switch (requested) {
    case EarshotIsa::Auto:
        return avx512 ? EarshotIsa::Avx512 : avx2 ? EarshotIsa::Avx2 : EarshotIsa::Baseline;
    case EarshotIsa::Baseline:
        return requested;
    case EarshotIsa::Avx2:
    case EarshotIsa::Avx512:
        if (requested == EarshotIsa::Avx2 ? avx2 : avx512) {
            return requested;
        }
        throw std::runtime_error(std::string("Earshot 2 VAD: isa '") + earshot_isa_name(requested) +
                                 "' is not supported by this build or CPU");
    }
    throw std::runtime_error("Earshot 2 VAD: unknown isa");
}

const char * earshot_isa_name(EarshotIsa isa) {
    switch (isa) {
    case EarshotIsa::Auto:
        return "auto";
    case EarshotIsa::Baseline:
        return "baseline";
    case EarshotIsa::Avx2:
        return "avx2";
    case EarshotIsa::Avx512:
        return "avx512";
    }
    return "unknown";
}

const char * earshot_kernel_name(EarshotIsa isa) {
    return kernels_for(resolve_earshot_isa(isa)).name;
}

EarshotIsa earshot_isa_from_options(const std::unordered_map<std::string, std::string> & options) {
    const auto plan = runtime::parse_exec_plan(options, "earshot2_vad.exec_plan",
                                               {{"detector", "native", {{"native", {core::BackendType::Cpu}, {}, {}, {"isa"}}}}});
    const auto & params = plan.at("detector").params;
    const auto isa = params.find("isa");
    if (isa == params.end()) {
        return resolve_earshot_isa(EarshotIsa::Auto);
    }
    constexpr const char * kIsaError = "earshot2_vad.exec_plan.detector.params.isa must be auto, baseline, avx2 or avx512";
    if (!isa->second.is_string()) {
        throw std::runtime_error(kIsaError);
    }
    for (const auto requested : {EarshotIsa::Auto, EarshotIsa::Baseline, EarshotIsa::Avx2, EarshotIsa::Avx512}) {
        if (isa->second.as_string() == earshot_isa_name(requested)) {
            return resolve_earshot_isa(requested);
        }
    }
    throw std::runtime_error(kIsaError);
}

// ---------------------------------------------------------------- detector

struct EarshotDetector::State {
    // The pre-emphasised window: 384 even samples and 384 odd samples.
    alignas(64) std::array<float, kPacked> even{};
    alignas(64) std::array<float, kPacked> odd{};
    float prev_sample = 0.0f;
    // Normalised features of the last three frames, oldest first.
    alignas(64) std::array<int16_t, kContextFrames * kMels + kContextPad> context{};
    alignas(64) std::array<int16_t, 2 * kHidden> hidden{};  // layer 1 then layer 2
};

EarshotDetector::EarshotDetector(std::shared_ptr<const EarshotWeights> weights, EarshotIsa isa)
    : weights_(std::move(weights)),
      isa_(resolve_earshot_isa(isa)),
      state_(std::make_unique<State>()) {
    if (!weights_) {
        throw std::runtime_error("Earshot 2 VAD detector requires weights");
    }
    reset();
}

EarshotDetector::~EarshotDetector() = default;
EarshotDetector::EarshotDetector(EarshotDetector &&) noexcept = default;
EarshotDetector & EarshotDetector::operator=(EarshotDetector &&) noexcept = default;

const char * EarshotDetector::kernel_name() const {
    return kernels_for(isa_).name;
}

void EarshotDetector::reset() {
    const auto & w = *weights_;
    auto & s = *state_;
    s = State{};
    for (int64_t frame = 0; frame < kContextFrames; ++frame) {
        std::copy(w.norm_zero.begin(), w.norm_zero.end(), s.context.begin() + frame * kMels);
    }
    std::copy(w.rnn1.h0.begin(), w.rnn1.h0.end(), s.hidden.begin());
    std::copy(w.rnn2.h0.begin(), w.rnn2.h0.end(), s.hidden.begin() + kHidden);
}

float EarshotDetector::predict(const float * frame) {
    const auto & w = *weights_;
    const Kernels & k = kernels_for(isa_);
    auto & s = *state_;
    constexpr int64_t kNew = kPacked - kFrameSize / 2;
    std::memmove(s.even.data(), s.even.data() + kFrameSize / 2, kNew * sizeof(float));
    std::memmove(s.odd.data(), s.odd.data() + kFrameSize / 2, kNew * sizeof(float));
    s.prev_sample = k.emphasis(frame, s.prev_sample, s.even.data() + kNew, s.odd.data() + kNew);
    std::memmove(s.context.data(), s.context.data() + kMels, (kContextFrames - 1) * kMels * sizeof(int16_t));
    k.features(w, s.even.data(), s.odd.data(), s.context.data() + (kContextFrames - 1) * kMels);
    alignas(64) int16_t rnn_input[kRnnInput];
    k.conv(w, s.context.data(), rnn_input);
    RnnDrive drive;
    int16_t * h1 = s.hidden.data();
    int16_t * h2 = s.hidden.data() + kHidden;
    k.gemm(rnn_input, 1, kRnnInput, w.rnn1.pairs.data(), &drive);
    k.scan(&drive, 1, w.rnn1.u.data(), w.rnn1.rate.data(), h1, nullptr);
    k.gemm(h1, 1, kHidden, w.rnn2.pairs.data(), &drive);
    k.scan(&drive, 1, w.rnn2.u.data(), w.rnn2.rate.data(), h2, nullptr);
    int32_t raw = 0;
    k.head(w, h1, h2, 1, &raw);
    return score_from_raw(w, raw);
}

namespace {

constexpr int64_t kBlock = 4096;  // frames per block; bounds the scratch memory
constexpr int64_t kTile = 64;     // frames one thread takes at a time

// Features, convolutions and layer-1 matrix products of frames [begin, end)
// (at most kTile). A frame's window covers the two frames before it and its
// context the two feature rows before it, so the tile starts four frames early.
// Frames before the start of the audio are zeros, and their feature rows the
// normalised zero row, as in a fresh detector.
void drive_tile(const EarshotWeights & w, const Kernels & k, const float * samples, int64_t begin, int64_t end,
                RnnDrive * out) {
    constexpr int64_t kNew = kPacked - kFrameSize / 2;
    alignas(64) float even[kPacked] = {};
    alignas(64) float odd[kPacked] = {};
    alignas(64) int16_t rows[(kTile + kContextFrames - 1) * kMels + kContextPad];
    alignas(64) int16_t rnn_input[kTile * kRnnInput];
    const int64_t count = end - begin;
    const int64_t first_row = begin - (kContextFrames - 1);
    const int64_t first = std::max<int64_t>(0, first_row - (kContextFrames - 1));
    float prev = first > 0 ? baseline::quantize_sample(samples[first * kFrameSize - 1]) : 0.0f;
    for (int64_t frame = first_row; frame < 0; ++frame) {
        std::copy(w.norm_zero.begin(), w.norm_zero.end(), rows + (frame - first_row) * kMels);
    }
    for (int64_t frame = first; frame < end; ++frame) {
        std::memmove(even, even + kFrameSize / 2, kNew * sizeof(float));
        std::memmove(odd, odd + kFrameSize / 2, kNew * sizeof(float));
        prev = k.emphasis(samples + frame * kFrameSize, prev, even + kNew, odd + kNew);
        if (frame >= first_row) {
            k.features(w, even, odd, rows + (frame - first_row) * kMels);
        }
    }
    std::memset(rows + (count + kContextFrames - 1) * kMels, 0, kContextPad * sizeof(int16_t));
    for (int64_t i = 0; i < count; ++i) {
        k.conv(w, rows + i * kMels, rnn_input + i * kRnnInput);
    }
    k.gemm(rnn_input, count, kRnnInput, w.rnn1.pairs.data(), out);
}

}  // namespace

std::vector<float> score_earshot_frames(
    const std::shared_ptr<const EarshotWeights> & weights,
    const float * samples,
    int64_t sample_count,
    int threads,
    EarshotIsa isa) {
    if (!weights) {
        throw std::runtime_error("Earshot 2 VAD scoring requires weights");
    }
    const auto & w = *weights;
    const Kernels & k = kernels_for(resolve_earshot_isa(isa));
    debug::timing_log_scalar("earshot2_vad.kernel", std::string_view(k.name));
    const int64_t frame_count = sample_count / kFrameSize;
    std::vector<float> scores(static_cast<size_t>(frame_count), 0.0f);
    if (frame_count == 0) {
        return scores;
    }
    threads = std::max(1, threads);
    double frontend_ms = 0.0;
    double rnn_ms = 0.0;

    // Within a block, everything that depends only on a frame's input runs in
    // parallel over tiles of frames: the front end, the convolutions, both
    // layers' matrix products and the output head. Only the two recurrences
    // run in order, and they are a few vector operations per frame.
    const int64_t block_frames = std::min(kBlock, frame_count);
    std::vector<RnnDrive> drive(static_cast<size_t>(block_frames));
    std::vector<int16_t> h1(static_cast<size_t>(block_frames * kHidden));
    std::vector<int16_t> h2(static_cast<size_t>(block_frames * kHidden));
    alignas(64) int16_t state1[kHidden];
    alignas(64) int16_t state2[kHidden];
    std::copy(w.rnn1.h0.begin(), w.rnn1.h0.end(), state1);
    std::copy(w.rnn2.h0.begin(), w.rnn2.h0.end(), state2);

    for (int64_t block = 0; block < frame_count; block += kBlock) {
        const int64_t count = std::min(kBlock, frame_count - block);
        const int64_t tiles = (count + kTile - 1) / kTile;
#ifdef _OPENMP
        const bool parallel = threads > 1 && count >= 4 * kTile;
#endif
        auto mark = std::chrono::steady_clock::now();
#ifdef _OPENMP
#pragma omp parallel num_threads(threads) if (parallel)
#endif
        {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (int64_t t = 0; t < tiles; ++t) {
                const int64_t begin = t * kTile;
                const int64_t n = std::min(kTile, count - begin);
                drive_tile(w, k, samples, block + begin, block + begin + n, drive.data() + begin);
            }
#ifdef _OPENMP
#pragma omp single
#endif
            {
                frontend_ms += debug::elapsed_ms(mark);
                mark = std::chrono::steady_clock::now();
                k.scan(drive.data(), count, w.rnn1.u.data(), w.rnn1.rate.data(), state1, h1.data());
            }
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (int64_t t = 0; t < tiles; ++t) {
                const int64_t begin = t * kTile;
                const int64_t n = std::min(kTile, count - begin);
                k.gemm(h1.data() + begin * kHidden, n, kHidden, w.rnn2.pairs.data(), drive.data() + begin);
            }
#ifdef _OPENMP
#pragma omp single
#endif
            k.scan(drive.data(), count, w.rnn2.u.data(), w.rnn2.rate.data(), state2, h2.data());
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (int64_t t = 0; t < tiles; ++t) {
                const int64_t begin = t * kTile;
                const int64_t n = std::min(kTile, count - begin);
                int32_t raw[kTile];
                k.head(w, h1.data() + begin * kHidden, h2.data() + begin * kHidden, n, raw);
                for (int64_t i = 0; i < n; ++i) {
                    scores[static_cast<size_t>(block + begin + i)] = score_from_raw(w, raw[i]);
                }
            }
        }
        rnn_ms += debug::elapsed_ms(mark);
    }
    if (debug::timing_log_enabled()) {
        debug::timing_log_scalar("earshot2_vad.offline.frames", frame_count);
        debug::timing_log_scalar("earshot2_vad.offline.frontend_ms", frontend_ms);
        debug::timing_log_scalar("earshot2_vad.offline.rnn_ms", rnn_ms);
    }
    return scores;
}

// ---------------------------------------------------------------- segmenter

EarshotSegmenter::EarshotSegmenter(EarshotSegmenterConfig config)
    : config_(config) {
    config_.start_delay_frames = std::max(1, config_.start_delay_frames);
    config_.end_delay_frames = std::max(1, config_.end_delay_frames);
    // A segment must not need a higher score to stay open than it needed to start:
    // lowering only the threshold would otherwise cut every segment into pieces.
    config_.neg_threshold = std::min(config_.neg_threshold, config_.threshold);
}

EarshotSegmenter::Update EarshotSegmenter::push(float raw_score) {
    Update update;
    smoothed_ = config_.smoothing_factor * smoothed_ + (1.0f - config_.smoothing_factor) * raw_score;
    const bool is_voice = state_ == State::Voice ? smoothed_ >= config_.neg_threshold : smoothed_ >= config_.threshold;
    switch (state_) {
        case State::Silence:
            if (is_voice) {
                state_ = State::PendingStart;
                voice_frames_ = 1;
                score_sum_ = raw_score;
                score_count_ = 1;
            }
            break;
        case State::PendingStart:
            if (is_voice) {
                ++voice_frames_;
                score_sum_ += raw_score;
                ++score_count_;
                if (voice_frames_ >= config_.start_delay_frames) {
                    state_ = State::Voice;
                    // Upstream formula: preroll frames before the first voiced frame of
                    // this run. Upstream lets that reach back into the previous segment;
                    // here a segment never starts before the last reported one ended.
                    start_ = std::max<int64_t>(
                        last_end_, n_frames_ + 1 - voice_frames_ - static_cast<int64_t>(config_.preroll_frames));
                    silence_frames_ = 0;
                    start_reported_ = false;
                }
            } else {
                state_ = State::Silence;
            }
            break;
        case State::Voice:
            score_sum_ += raw_score;
            ++score_count_;
            silence_frames_ = is_voice ? 0 : silence_frames_ + 1;
            if (silence_frames_ >= config_.end_delay_frames) {
                state_ = State::Silence;
                if (n_frames_ > start_ && n_frames_ - start_ >= config_.min_duration_frames) {
                    update.finished = EarshotFrameSegment{
                        start_, n_frames_, static_cast<float>(score_sum_ / static_cast<double>(score_count_))};
                    last_end_ = n_frames_;
                }
                start_reported_ = false;
            }
            break;
    }
    ++n_frames_;
    // Announce the start as soon as the segment would be reported if the input ended now
    // (the finish() rule); a later close by silence can only make it longer.
    if (state_ == State::Voice && !start_reported_ && n_frames_ > start_ &&
        n_frames_ - start_ >= config_.min_duration_frames) {
        start_reported_ = true;
        update.started_frame = start_;
    }
    return update;
}

std::optional<EarshotFrameSegment> EarshotSegmenter::finish() {
    std::optional<EarshotFrameSegment> out;
    if (state_ == State::Voice && config_.keep_trailing_segment && n_frames_ > start_ &&
        n_frames_ - start_ >= config_.min_duration_frames) {
        out = EarshotFrameSegment{
            start_, n_frames_, static_cast<float>(score_sum_ / static_cast<double>(score_count_))};
    }
    state_ = State::Silence;
    start_reported_ = false;
    return out;
}

std::vector<EarshotFrameSegment> segment_earshot_scores(
    const std::vector<float> & scores,
    const EarshotSegmenterConfig & config) {
    EarshotSegmenter segmenter(config);
    std::vector<EarshotFrameSegment> segments;
    for (const float score : scores) {
        if (auto update = segmenter.push(score); update.finished) {
            segments.push_back(*update.finished);
        }
    }
    if (auto last = segmenter.finish()) {
        segments.push_back(*last);
    }
    return segments;
}

}  // namespace engine::community_models::earshot2_vad
