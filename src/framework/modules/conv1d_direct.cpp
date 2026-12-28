#include "engine/framework/modules/conv1d_direct.h"

#include "engine/framework/core/module.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
#include <immintrin.h>
#define ENGINE_CONV1D_DIRECT_X86 1
#endif

namespace engine::modules::conv1d_direct {
namespace {

constexpr int64_t kTile = 48;   // output samples of one tile: 3 AVX-512 vectors, 6 AVX2 vectors
constexpr int64_t kLanes = 16;  // lanes of one packed transposed-weight row

bool has_avx2() {
#ifdef ENGINE_CONV1D_DIRECT_X86
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
    return false;
#endif
}

bool has_avx512() {
#ifdef ENGINE_CONV1D_DIRECT_X86
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512f");
#else
    return false;
#endif
}

// A 64-byte aligned per-thread scratch buffer for the gathered input of a tile. Over-allocated and aligned by
// hand: std::aligned_alloc is missing on MSVC and on macOS before 10.15.
struct Scratch {
    std::unique_ptr<float[]> storage;
    float * data = nullptr;
    size_t size = 0;
    float * get(size_t n) {
        if (n > size) {
            size = (n + 1023) / 1024 * 1024;
            storage.reset(new float[size + 16]);
            const auto addr = reinterpret_cast<std::uintptr_t>(storage.get());
            data = reinterpret_cast<float *>((addr + 63) & ~static_cast<std::uintptr_t>(63));
        }
        return data;
    }
};

thread_local Scratch tl_scratch;

inline float leaky(float v, float slope) {
    // the same expression as ggml's leaky_relu
    return ((v > 0.0F) ? v : 0.0F) + slope * ((v < 0.0F) ? v : 0.0F);
}

// The operands of one op, resolved from dst->src.
struct Operands {
    const Params * p = nullptr;
    const ggml_tensor * x = nullptr;
    const ggml_tensor * state = nullptr;
    const float * weight = nullptr;
    const float * bias = nullptr;
    const ggml_tensor * residual = nullptr;
    int64_t T = 0;      // frames of x
    int64_t S = 0;      // frames of the state
    int64_t taps = 0;   // K, or ceil(K / stride) for the transposed form
    int64_t step = 0;   // the distance between taps in the gathered buffer: dilation, or stride
    int64_t span = 0;   // (taps - 1) * step
    int64_t shift = 0;  // transposed: out_begin % stride, the columns computed before the first output
    int64_t base = 0;   // transposed: the full-output index of tile column 0 of tile 0
};

// ---- vector helpers for the gather and the store (the tile kernels are below) ----

// dst[i] = pre(src[i]) for i < n: a copy, or leaky ReLU with `slope` (slope == 1: a plain copy).
void copy_act_scalar(const float * src, float * dst, int64_t n, float slope) {
    if (slope == 1.0F) {
        std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(float));
        return;
    }
    for (int64_t i = 0; i < n; ++i) {
        dst[i] = leaky(src[i], slope);
    }
}

// y[i] = post(a[i] + b) (+ r[i]): the store of one row of a tile.
void store_row_scalar(const float * a, float * y, const float * r, int64_t n, float b, float slope) {
    for (int64_t i = 0; i < n; ++i) {
        float v = a[i] + b;
        if (slope != 1.0F) {
            v = leaky(v, slope);
        }
        y[i] = r == nullptr ? v : v + r[i];
    }
}

// out[c] = src[c / s] for c < n (s = 1, 2, 4 or 8); src has (n + s - 1) / s values and 16 readable floats past them.
void repeat_scalar(const float * src, float * out, int64_t n, int64_t s) {
    for (int64_t c = 0; c < n; ++c) {
        out[c] = src[c / s];
    }
}

#ifdef ENGINE_CONV1D_DIRECT_X86

// leaky ReLU as ggml computes it: x > 0 ? x : 0 + slope * (x < 0 ? x : 0), i.e. slope * x where x < 0
__attribute__((target("avx512f"))) inline __m512 leaky512(__m512 v, __m512 slope) {
    return _mm512_mask_mul_ps(v, _mm512_cmp_ps_mask(v, _mm512_setzero_ps(), _CMP_LT_OQ), v, slope);
}

__attribute__((target("avx2,fma"))) inline __m256 leaky256(__m256 v, __m256 slope) {
    return _mm256_blendv_ps(v, _mm256_mul_ps(v, slope), _mm256_cmp_ps(v, _mm256_setzero_ps(), _CMP_LT_OQ));
}

__attribute__((target("avx512f"))) void copy_act_avx512(const float * src, float * dst, int64_t n, float slope) {
    if (slope == 1.0F) {
        std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(float));
        return;
    }
    const __m512 vs = _mm512_set1_ps(slope);
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(dst + i, leaky512(_mm512_loadu_ps(src + i), vs));
    }
    if (i < n) {
        const __mmask16 m = static_cast<__mmask16>((1U << (n - i)) - 1U);
        _mm512_mask_storeu_ps(dst + i, m, leaky512(_mm512_maskz_loadu_ps(m, src + i), vs));
    }
}

__attribute__((target("avx2,fma"))) void copy_act_avx2(const float * src, float * dst, int64_t n, float slope) {
    if (slope == 1.0F) {
        std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(float));
        return;
    }
    const __m256 vs = _mm256_set1_ps(slope);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, leaky256(_mm256_loadu_ps(src + i), vs));
    }
    for (; i < n; ++i) {
        dst[i] = leaky(src[i], slope);
    }
}

__attribute__((target("avx512f"))) void store_row_avx512(const float * a, float * y, const float * r, int64_t n, float b,
                                                       float slope) {
    const __m512 vb = _mm512_set1_ps(b);
    const __m512 vs = _mm512_set1_ps(slope);
    const bool act = slope != 1.0F;
    for (int64_t i = 0; i < n; i += 16) {
        const __mmask16 m = n - i >= 16 ? static_cast<__mmask16>(0xFFFF) : static_cast<__mmask16>((1U << (n - i)) - 1U);
        __m512 v = _mm512_add_ps(_mm512_maskz_loadu_ps(m, a + i), vb);
        if (act) {
            v = leaky512(v, vs);
        }
        if (r != nullptr) {
            v = _mm512_add_ps(v, _mm512_maskz_loadu_ps(m, r + i));
        }
        _mm512_mask_storeu_ps(y + i, m, v);
    }
}

__attribute__((target("avx2,fma"))) void store_row_avx2(const float * a, float * y, const float * r, int64_t n, float b,
                                                      float slope) {
    const __m256 vb = _mm256_set1_ps(b);
    const __m256 vs = _mm256_set1_ps(slope);
    const bool act = slope != 1.0F;
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_add_ps(_mm256_loadu_ps(a + i), vb);
        if (act) {
            v = leaky256(v, vs);
        }
        if (r != nullptr) {
            v = _mm256_add_ps(v, _mm256_loadu_ps(r + i));
        }
        _mm256_storeu_ps(y + i, v);
    }
    store_row_scalar(a + i, y + i, r == nullptr ? nullptr : r + i, n - i, b, slope);
}

__attribute__((target("avx512f"))) void repeat_avx512(const float * src, float * out, int64_t n, int64_t s) {
    alignas(64) int32_t lanes[16];
    for (int l = 0; l < 16; ++l) {
        lanes[l] = static_cast<int32_t>(l / s);
    }
    const __m512i idx = _mm512_load_si512(lanes);
    const int64_t per = 16 / s;
    int64_t c = 0;
    for (; c + 16 <= n; c += 16) {
        _mm512_storeu_ps(out + c, _mm512_permutexvar_ps(idx, _mm512_loadu_ps(src + (c / 16) * per)));
    }
    repeat_scalar(src + c / s, out + c, n - c, s);
}

__attribute__((target("avx2,fma"))) void repeat_avx2(const float * src, float * out, int64_t n, int64_t s) {
    alignas(32) int32_t lanes[8];
    for (int l = 0; l < 8; ++l) {
        lanes[l] = static_cast<int32_t>(l / s);
    }
    const __m256i idx = _mm256_load_si256(reinterpret_cast<const __m256i *>(lanes));
    const int64_t per = 8 / s;
    int64_t c = 0;
    for (; c + 8 <= n; c += 8) {
        _mm256_storeu_ps(out + c, _mm256_permutevar8x32_ps(_mm256_loadu_ps(src + (c / 8) * per), idx));
    }
    repeat_scalar(src + c / s, out + c, n - c, s);
}

#endif

void copy_act(Isa isa, const float * src, float * dst, int64_t n, float slope) {
#ifdef ENGINE_CONV1D_DIRECT_X86
    if (isa == Isa::Avx512) {
        return copy_act_avx512(src, dst, n, slope);
    }
    if (isa == Isa::Avx2) {
        return copy_act_avx2(src, dst, n, slope);
    }
#endif
    copy_act_scalar(src, dst, n, slope);
}

void store_row(Isa isa, const float * a, float * y, const float * r, int64_t n, float b, float slope) {
#ifdef ENGINE_CONV1D_DIRECT_X86
    if (isa == Isa::Avx512) {
        return store_row_avx512(a, y, r, n, b, slope);
    }
    if (isa == Isa::Avx2) {
        return store_row_avx2(a, y, r, n, b, slope);
    }
#endif
    store_row_scalar(a, y, r, n, b, slope);
}

void repeat(Isa isa, const float * src, float * out, int64_t n, int64_t s) {
#ifdef ENGINE_CONV1D_DIRECT_X86
    if (isa == Isa::Avx512 && 16 % s == 0) {
        return repeat_avx512(src, out, n, s);
    }
    if (isa == Isa::Avx2 && 8 % s == 0) {
        return repeat_avx2(src, out, n, s);
    }
#endif
    repeat_scalar(src, out, n, s);
}

// One input row of the virtual input [pad_left zeros][state][pre(x)][pad_right zeros...]; columns [v0, v0 + n),
// zero past the end.
void gather_row(Isa isa, const Operands & o, int64_t ci, int64_t v0, int64_t n, float * out) {
    const Params & p = *o.p;
    const int64_t l0 = p.pad_left;
    const int64_t l1 = l0 + o.S;
    const int64_t l2 = l1 + o.T;
    const float * xs = reinterpret_cast<const float *>(static_cast<const char *>(o.x->data) + ci * o.x->nb[1]);
    const float * ss = o.state == nullptr
                           ? nullptr
                           : reinterpret_cast<const float *>(static_cast<const char *>(o.state->data) + ci * o.state->nb[1]);
    int64_t c = 0;
    for (; c < n && v0 + c < l0; ++c) {
        out[c] = 0.0F;
    }
    for (; c < n && v0 + c < l1; ++c) {
        out[c] = ss[v0 + c - l0];
    }
    const int64_t x_end = std::min(n, l2 - v0);
    if (c < x_end) {
        copy_act(isa, xs + (v0 + c - l1), out + c, x_end - c, p.pre_slope);
        c = x_end;
    }
    if (c < n) {
        std::memset(out + c, 0, static_cast<size_t>(n - c) * sizeof(float));
    }
}

// The transposed form: the input repeated `stride` times, xr[q] = xin[q / stride] for 0 <= q < len * stride, where xin is
// concat(state, pre(x)) and len = S + T (the pad_right zeros and anything outside are zero); columns [q0, q0 + n),
// q0 a multiple of the stride. `tmp` holds n / stride + 32 floats.
void gather_row_repeated(Isa isa, const Operands & o, int64_t ci, int64_t q0, int64_t n, float * out, float * tmp) {
    const int64_t s = o.p->stride;
    const int64_t i0 = q0 >= 0 ? q0 / s : -((-q0) / s);  // exact: q0 % s == 0
    const int64_t m = (n + s - 1) / s;
    // the plain row: virtual index v = i (pad_left of the transposed form is unused, so l0 = 0)
    Operands plain = o;
    Params pp = *o.p;
    pp.pad_left = 0;
    plain.p = &pp;
    gather_row(isa, plain, ci, i0, m, tmp);
    std::memset(tmp + m, 0, 16 * sizeof(float));
    repeat(isa, tmp, out, n, s);
}

// ---- the tile kernels: acc[8][kTile] = sum over ci, k of w[ci][k][row] * buf[ci][col + k * step] ----
//
// Why not ggml_conv_1d. ggml_conv_1d is im2col + mul_mat: it copies the input into [T_out, IC * K] and multiplies
// that with the weights [OC, IC * K]. For HiFi-GAN style decoders (8-128 channels, kernels 3-11, dilation 1/3/5,
// thousands of samples) the arithmetic is small and the time goes elsewhere:
//   - copies: im2col writes the input K times, and the asymmetric pad of a streaming state (concat + ggml_pad_ext)
//     copies it once more before that;
//   - the GEMM fallback: ggml-cpu hands an F32 mul_mat to its fast GEMM (tinyBLAS, llamafile sgemm) only when
//     K = IC * kernel is a multiple of 16 (AVX-512; 8 with AVX2) and the output length is a multiple of 4. Otherwise
//     it calls ggml_vec_dot_f32 once per output element: a dot product of a few dozen floats, mostly loop overhead.
//     Decoder and flow shapes have K = 24..176 and windows or text lengths of any size, so most of them land there.
// Profile of GigaEdge TTS on the ggml_conv_1d path (perf, 1 thread, one long phrase, Xeon Gold 5412U): im2col 25 % of
// the samples, ggml_vec_dot_f32 22.5 %, tinyBLAS 15.5 %, pad 10 %, add 6 %, conv_transpose_1d 4 %, for about 620 M
// multiply-adds per 32-frame decoder window. With these kernels the convolutions take about half of the samples at
// ~160 GFLOPS per core (close to the FMA peak) and the whole synthesis is 6x faster on one thread.
// To spot the same pattern in another model: ggml_compute_forward_im2col_f32, ggml_compute_forward_pad_f32 and
// ggml_vec_dot_f32 (called from ggml_compute_forward_mul_mat, not from tinyBLAS) at the top of a CPU profile, with the
// model's FLOPs far below what the cores can do; or check whether IC * kernel % 16 == 0 and T_out % 4 == 0.

void tile_scalar(const float * buf, int64_t ld, const float * wg, int64_t IC, int64_t K, int64_t D, bool lanes,
                 float * acc) {
    std::fill(acc, acc + kGroup * kTile, 0.0F);
    const int64_t wstep = lanes ? kGroup * kLanes : kGroup;
    for (int64_t ci = 0; ci < IC; ++ci) {
        for (int64_t k = 0; k < K; ++k) {
            const float * xp = buf + ci * ld + k * D;
            const float * w = wg + (ci * K + k) * wstep;
            for (int64_t j = 0; j < kGroup; ++j) {
                for (int64_t i = 0; i < kTile; ++i) {
                    const float wv = lanes ? w[j * kLanes + i % kLanes] : w[j];
                    acc[j * kTile + i] += wv * xp[i];
                }
            }
        }
    }
}

#ifdef ENGINE_CONV1D_DIRECT_X86

template <bool kLaneWeights>
__attribute__((target("avx512f,fma"))) void tile_avx512(const float * buf, int64_t ld, const float * wg, int64_t IC,
                                                        int64_t K, int64_t D, float * acc) {
    __m512 a[kGroup][3];
#pragma GCC unroll 8
    for (int j = 0; j < kGroup; ++j) {
        a[j][0] = _mm512_setzero_ps();
        a[j][1] = _mm512_setzero_ps();
        a[j][2] = _mm512_setzero_ps();
    }
    const float * w = wg;
    for (int64_t ci = 0; ci < IC; ++ci) {
        const float * row = buf + ci * ld;
        for (int64_t k = 0; k < K; ++k) {
            const float * xp = row + k * D;
            const __m512 x0 = _mm512_loadu_ps(xp);
            const __m512 x1 = _mm512_loadu_ps(xp + 16);
            const __m512 x2 = _mm512_loadu_ps(xp + 32);
#pragma GCC unroll 8
            for (int j = 0; j < kGroup; ++j) {
                const __m512 b = kLaneWeights ? _mm512_loadu_ps(w + j * kLanes) : _mm512_set1_ps(w[j]);
                a[j][0] = _mm512_fmadd_ps(b, x0, a[j][0]);
                a[j][1] = _mm512_fmadd_ps(b, x1, a[j][1]);
                a[j][2] = _mm512_fmadd_ps(b, x2, a[j][2]);
            }
            w += kLaneWeights ? kGroup * kLanes : kGroup;
        }
    }
#pragma GCC unroll 8
    for (int j = 0; j < kGroup; ++j) {
        _mm512_storeu_ps(acc + j * kTile, a[j][0]);
        _mm512_storeu_ps(acc + j * kTile + 16, a[j][1]);
        _mm512_storeu_ps(acc + j * kTile + 32, a[j][2]);
    }
}

// AVX2: 16 registers -> 4 rows x 3 vectors of 8 per pass; 2 row halves x 2 column halves per tile.
template <bool kLaneWeights>
__attribute__((target("avx2,fma"))) void tile_avx2(const float * buf, int64_t ld, const float * wg, int64_t IC,
                                                  int64_t K, int64_t D, float * acc) {
    const int64_t wstep = kLaneWeights ? kGroup * kLanes : kGroup;
    for (int half = 0; half < 2; ++half) {
        for (int cols = 0; cols < 2; ++cols) {
            __m256 a[4][3];
#pragma GCC unroll 4
            for (int j = 0; j < 4; ++j) {
                a[j][0] = _mm256_setzero_ps();
                a[j][1] = _mm256_setzero_ps();
                a[j][2] = _mm256_setzero_ps();
            }
            const float * w = wg + half * 4 * (kLaneWeights ? kLanes : 1);
            for (int64_t ci = 0; ci < IC; ++ci) {
                const float * row = buf + ci * ld + cols * 24;
                for (int64_t k = 0; k < K; ++k) {
                    const float * xp = row + k * D;
                    const __m256 x0 = _mm256_loadu_ps(xp);
                    const __m256 x1 = _mm256_loadu_ps(xp + 8);
                    const __m256 x2 = _mm256_loadu_ps(xp + 16);
#pragma GCC unroll 4
                    for (int j = 0; j < 4; ++j) {
                        // lane weights: 8 % stride == 0, so lanes 0-7 of the 16-lane row fit every 8-column vector
                        const __m256 b = kLaneWeights ? _mm256_loadu_ps(w + j * kLanes) : _mm256_broadcast_ss(w + j);
                        a[j][0] = _mm256_fmadd_ps(b, x0, a[j][0]);
                        a[j][1] = _mm256_fmadd_ps(b, x1, a[j][1]);
                        a[j][2] = _mm256_fmadd_ps(b, x2, a[j][2]);
                    }
                    w += wstep;
                }
            }
#pragma GCC unroll 4
            for (int j = 0; j < 4; ++j) {
                float * out = acc + (half * 4 + j) * kTile + cols * 24;
                _mm256_storeu_ps(out, a[j][0]);
                _mm256_storeu_ps(out + 8, a[j][1]);
                _mm256_storeu_ps(out + 16, a[j][2]);
            }
        }
    }
}

#endif

void run_tile(Isa isa, const float * buf, int64_t ld, const float * wg, int64_t IC, int64_t K, int64_t D, bool lanes,
              float * acc) {
#ifdef ENGINE_CONV1D_DIRECT_X86
    if (isa == Isa::Avx512) {
        lanes ? tile_avx512<true>(buf, ld, wg, IC, K, D, acc) : tile_avx512<false>(buf, ld, wg, IC, K, D, acc);
        return;
    }
    if (isa == Isa::Avx2) {
        lanes ? tile_avx2<true>(buf, ld, wg, IC, K, D, acc) : tile_avx2<false>(buf, ld, wg, IC, K, D, acc);
        return;
    }
#endif
    tile_scalar(buf, ld, wg, IC, K, D, lanes, acc);
}

void compute(ggml_tensor * dst, int ith, int nth, void * userdata) {
    Operands o;
    o.p = static_cast<const Params *>(userdata);
    const Params & p = *o.p;
    const ggml_tensor * w = dst->src[1];
    o.x = dst->src[0];
    o.state = dst->src[2] == w ? nullptr : dst->src[2];
    o.weight = static_cast<const float *>(w->data);
    o.bias = dst->src[3] == w ? nullptr : static_cast<const float *>(dst->src[3]->data);
    o.residual = dst->src[4] == w ? nullptr : dst->src[4];
    o.T = o.x->ne[0];
    o.S = o.state == nullptr ? 0 : o.state->ne[0];
    const bool lanes = p.transposed;
    if (lanes) {
        o.taps = (p.kernel + p.stride - 1) / p.stride;
        o.step = p.stride;
        o.shift = p.out_begin % p.stride;
        o.base = p.out_begin - o.shift;
    } else {
        o.taps = p.kernel;
        o.step = p.dilation;
    }
    o.span = (o.taps - 1) * o.step;
    const int64_t T_out = dst->ne[0];
    const int64_t OC = dst->ne[1];
    const int64_t IC = p.in_channels;
    const int64_t columns = T_out + o.shift;  // tile columns, the first `shift` of them before the output
    const int64_t n_tb = (columns + kTile - 1) / kTile;
    const int64_t n_groups = (OC + kGroup - 1) / kGroup;
    // Narrow inputs: gather several tiles at once (up to ~32 KB) so the span of the taps is gathered less often, but
    // keep at least one unit of work per thread. The result does not depend on the chunking.
    const int64_t fit = (8192 / std::max<int64_t>(1, IC) - o.span) / kTile;
    const int64_t chunk = std::max<int64_t>(1, std::min<int64_t>({8, fit, n_tb * n_groups / nth}));
    const int64_t n_chunks = (n_tb + chunk - 1) / chunk;
    const int64_t n_units = n_chunks * n_groups;
    const int64_t per = (n_units + nth - 1) / nth;
    const int64_t first = std::min<int64_t>(n_units, static_cast<int64_t>(ith) * per);
    const int64_t last = std::min<int64_t>(n_units, first + per);
    if (first >= last) {
        return;
    }
    const Isa isa = p.isa;
    const int64_t width = chunk * kTile + o.span;
    const int64_t ld = (width + 15) / 16 * 16;
    const int64_t tmp_size = lanes ? width / p.stride + 48 : 0;
    float * buf = tl_scratch.get(static_cast<size_t>(IC * ld + kGroup * kTile + tmp_size));
    float * acc = buf + IC * ld;
    float * tmp = acc + kGroup * kTile;
    const int64_t group_weights = IC * o.taps * kGroup * (lanes ? kLanes : 1);
    float * out = static_cast<float *>(dst->data);
    const int64_t ld_out = dst->nb[1] / static_cast<int64_t>(sizeof(float));
    int64_t gathered = -1;
    for (int64_t unit = first; unit < last; ++unit) {
        const int64_t ch = unit / n_groups;
        const int64_t group = unit % n_groups;
        const int64_t c0 = ch * chunk * kTile;
        if (ch != gathered) {
            const int64_t cols = std::min(width, (columns - c0) + o.span);
            for (int64_t ci = 0; ci < IC; ++ci) {
                float * row = buf + ci * ld;
                if (lanes) {
                    gather_row_repeated(isa, o, ci, o.base + c0 - o.span, cols, row, tmp);
                } else {
                    gather_row(isa, o, ci, c0, cols, row);
                }
                if (cols < ld) {
                    std::memset(row + cols, 0, static_cast<size_t>(ld - cols) * sizeof(float));
                }
            }
            gathered = ch;
        }
        const int64_t co0 = group * kGroup;
        const int64_t rows = std::min(kGroup, OC - co0);
        const float * wg = o.weight + group * group_weights;
        for (int64_t sub = 0; sub < chunk; ++sub) {
            const int64_t t0 = c0 + sub * kTile;
            if (t0 >= columns) {
                break;
            }
            run_tile(isa, buf + sub * kTile, ld, wg, IC, o.taps, o.step, lanes, acc);
            // store: column i of the tile is output t0 + i - shift
            const int64_t i0 = std::max<int64_t>(0, o.shift - t0);
            const int64_t i1 = std::min<int64_t>(kTile, columns - t0);
            for (int64_t j = 0; j < rows; ++j) {
                const int64_t co = co0 + j;
                const int64_t at = t0 + i0 - o.shift;
                const float * r = o.residual == nullptr
                                      ? nullptr
                                      : reinterpret_cast<const float *>(static_cast<const char *>(o.residual->data) +
                                                                        co * o.residual->nb[1]) +
                                            at;
                store_row(isa, acc + j * kTile + i0, out + co * ld_out + at, r, i1 - i0,
                          o.bias == nullptr ? 0.0F : o.bias[co], p.post_slope);
            }
        }
    }
}

// ---- the WaveNet gate ----

void gate_row_scalar(const float * a, const float * b, float ca, float cb, float * y, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        y[i] = std::tanh(a[i] + ca) * (1.0F / (1.0F + std::exp(-(b[i] + cb))));
    }
}

#ifdef ENGINE_CONV1D_DIRECT_X86

// ggml_v_expf (ggml-cpu/vec.h, adapted there from Arm optimized routines): max error 1.45 + 0.5 ulp
__attribute__((target("avx512f"))) inline __m512 exp512(__m512 x) {
    const __m512 r = _mm512_set1_ps(0x1.8p23f);
    const __m512 z = _mm512_fmadd_ps(x, _mm512_set1_ps(0x1.715476p+0f), r);
    const __m512 n = _mm512_sub_ps(z, r);
    const __m512 b = _mm512_fnmadd_ps(n, _mm512_set1_ps(0x1.7f7d1cp-20f),
                                      _mm512_fnmadd_ps(n, _mm512_set1_ps(0x1.62e4p-1f), x));
    const __mmask16 d = _mm512_cmp_ps_mask(_mm512_abs_ps(n), _mm512_set1_ps(192), _CMP_GT_OQ);
    const __m512 u = _mm512_mul_ps(b, b);
    const __m512 j = _mm512_fmadd_ps(
        _mm512_fmadd_ps(_mm512_fmadd_ps(_mm512_set1_ps(0x1.0e4020p-7f), b, _mm512_set1_ps(0x1.573e2ep-5f)), u,
                        _mm512_fmadd_ps(_mm512_set1_ps(0x1.555e66p-3f), b, _mm512_set1_ps(0x1.fffdb6p-2f))),
        u, _mm512_fmadd_ps(_mm512_set1_ps(0x1.ffffecp-1f), b, _mm512_set1_ps(1.0F)));
    const __m512 res = _mm512_scalef_ps(j, n);
    if (_mm512_kortestz(d, d)) {
        return res;
    }
    const __m512 zero = _mm512_setzero_ps();
    const __m512 alt = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(n, zero, _CMP_LE_OQ), _mm512_set1_ps(INFINITY), zero);
    return _mm512_mask_blend_ps(d, res, alt);
}

__attribute__((target("avx2,fma"))) inline __m256 exp256(__m256 x) {
    const __m256 r = _mm256_set1_ps(0x1.8p23f);
    const __m256 z = _mm256_fmadd_ps(x, _mm256_set1_ps(0x1.715476p+0f), r);
    const __m256 n = _mm256_sub_ps(z, r);
    const __m256 b = _mm256_fnmadd_ps(n, _mm256_set1_ps(0x1.7f7d1cp-20f),
                                      _mm256_fnmadd_ps(n, _mm256_set1_ps(0x1.62e4p-1f), x));
    const __m256i e = _mm256_slli_epi32(_mm256_castps_si256(z), 23);
    const __m256 k = _mm256_castsi256_ps(_mm256_add_epi32(e, _mm256_castps_si256(_mm256_set1_ps(1))));
    const __m256i c = _mm256_castps_si256(
        _mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.f), n), _mm256_set1_ps(126), _CMP_GT_OQ));
    const __m256 u = _mm256_mul_ps(b, b);
    const __m256 j = _mm256_fmadd_ps(
        _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_set1_ps(0x1.0e4020p-7f), b, _mm256_set1_ps(0x1.573e2ep-5f)), u,
                        _mm256_fmadd_ps(_mm256_set1_ps(0x1.555e66p-3f), b, _mm256_set1_ps(0x1.fffdb6p-2f))),
        u, _mm256_mul_ps(_mm256_set1_ps(0x1.ffffecp-1f), b));
    if (!_mm256_movemask_ps(_mm256_castsi256_ps(c))) {
        return _mm256_fmadd_ps(j, k, k);
    }
    const __m256i g = _mm256_and_si256(_mm256_castps_si256(_mm256_cmp_ps(n, _mm256_setzero_ps(), _CMP_LE_OQ)),
                                       _mm256_set1_epi32(static_cast<int>(0x82000000u)));
    const __m256 s1 = _mm256_castsi256_ps(_mm256_add_epi32(g, _mm256_set1_epi32(0x7f000000)));
    const __m256 s2 = _mm256_castsi256_ps(_mm256_sub_epi32(e, g));
    const __m256i d = _mm256_castps_si256(
        _mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.f), n), _mm256_set1_ps(192), _CMP_GT_OQ));
    return _mm256_or_ps(
        _mm256_and_ps(_mm256_castsi256_ps(d), _mm256_mul_ps(s1, s1)),
        _mm256_andnot_ps(_mm256_castsi256_ps(d),
                         _mm256_or_ps(_mm256_and_ps(_mm256_castsi256_ps(c), _mm256_mul_ps(_mm256_fmadd_ps(s2, j, s2), s1)),
                                      _mm256_andnot_ps(_mm256_castsi256_ps(c), _mm256_fmadd_ps(k, j, k)))));
}

__attribute__((target("avx512f"))) inline __m512 gate512(__m512 a, __m512 b) {
    const __m512 one = _mm512_set1_ps(1.0F);
    // tanh(a) = sign(a) (1 - e) / (1 + e), e = exp(-2|a|)
    const __m512 e = exp512(_mm512_mul_ps(_mm512_abs_ps(a), _mm512_set1_ps(-2.0F)));
    __m512 t = _mm512_div_ps(_mm512_sub_ps(one, e), _mm512_add_ps(one, e));
    t = _mm512_castsi512_ps(_mm512_or_si512(_mm512_castps_si512(t),
                                            _mm512_and_si512(_mm512_castps_si512(a), _mm512_set1_epi32(INT32_MIN))));
    const __m512 s = _mm512_div_ps(one, _mm512_add_ps(one, exp512(_mm512_sub_ps(_mm512_setzero_ps(), b))));
    return _mm512_mul_ps(t, s);
}

__attribute__((target("avx2,fma"))) inline __m256 gate256(__m256 a, __m256 b) {
    const __m256 one = _mm256_set1_ps(1.0F);
    const __m256 sign = _mm256_set1_ps(-0.0F);
    const __m256 e = exp256(_mm256_mul_ps(_mm256_andnot_ps(sign, a), _mm256_set1_ps(-2.0F)));
    __m256 t = _mm256_div_ps(_mm256_sub_ps(one, e), _mm256_add_ps(one, e));
    t = _mm256_or_ps(t, _mm256_and_ps(a, sign));
    const __m256 s = _mm256_div_ps(one, _mm256_add_ps(one, exp256(_mm256_sub_ps(_mm256_setzero_ps(), b))));
    return _mm256_mul_ps(t, s);
}

__attribute__((target("avx512f"))) void gate_row_avx512(const float * a, const float * b, float ca, float cb, float * y,
                                                      int64_t n) {
    const __m512 va = _mm512_set1_ps(ca);
    const __m512 vb = _mm512_set1_ps(cb);
    for (int64_t i = 0; i < n; i += 16) {
        const __mmask16 m = n - i >= 16 ? static_cast<__mmask16>(0xFFFF) : static_cast<__mmask16>((1U << (n - i)) - 1U);
        const __m512 x = _mm512_add_ps(_mm512_maskz_loadu_ps(m, a + i), va);
        const __m512 z = _mm512_add_ps(_mm512_maskz_loadu_ps(m, b + i), vb);
        _mm512_mask_storeu_ps(y + i, m, gate512(x, z));
    }
}

__attribute__((target("avx2,fma"))) void gate_row_avx2(const float * a, const float * b, float ca, float cb, float * y,
                                                     int64_t n) {
    const __m256 va = _mm256_set1_ps(ca);
    const __m256 vb = _mm256_set1_ps(cb);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(y + i, gate256(_mm256_add_ps(_mm256_loadu_ps(a + i), va), _mm256_add_ps(_mm256_loadu_ps(b + i), vb)));
    }
    if (i < n) {
        alignas(32) float ta[8] = {}, tb[8] = {}, ty[8];
        std::memcpy(ta, a + i, static_cast<size_t>(n - i) * sizeof(float));
        std::memcpy(tb, b + i, static_cast<size_t>(n - i) * sizeof(float));
        _mm256_store_ps(ty, gate256(_mm256_add_ps(_mm256_load_ps(ta), va), _mm256_add_ps(_mm256_load_ps(tb), vb)));
        std::memcpy(y + i, ty, static_cast<size_t>(n - i) * sizeof(float));
    }
}

#endif

void compute_gate(ggml_tensor * dst, int ith, int nth, void * userdata) {
    const ggml_tensor * x = dst->src[0];
    const float * cond = dst->src[1] == x ? nullptr : static_cast<const float *>(dst->src[1]->data);
    const int64_t T = dst->ne[0];
    const int64_t C = dst->ne[1];
    const Isa isa = *static_cast<const Isa *>(userdata);
    for (int64_t c = ith; c < C; c += nth) {
        const auto * a = reinterpret_cast<const float *>(static_cast<const char *>(x->data) + c * x->nb[1]);
        const auto * b = reinterpret_cast<const float *>(static_cast<const char *>(x->data) + (c + C) * x->nb[1]);
        auto * y = reinterpret_cast<float *>(static_cast<char *>(dst->data) + c * dst->nb[1]);
        const float ca = cond == nullptr ? 0.0F : cond[c];
        const float cb = cond == nullptr ? 0.0F : cond[c + C];
#ifdef ENGINE_CONV1D_DIRECT_X86
        if (isa == Isa::Avx512) {
            gate_row_avx512(a, b, ca, cb, y, T);
            continue;
        }
        if (isa == Isa::Avx2) {
            gate_row_avx2(a, b, ca, cb, y, T);
            continue;
        }
#endif
        (void) isa;
        gate_row_scalar(a, b, ca, cb, y, T);
    }
}

}  // namespace

ggml_tensor * gate_tanh_sigmoid(ggml_context * ctx, ggml_tensor * x, ggml_tensor * cond, Isa isa) {
    // the op data: a pointer to a constant that outlives every graph
    static constexpr Isa kIsas[] = {Isa::Off, Isa::Scalar, Isa::Avx2, Isa::Avx512};
    if (isa == Isa::Off) {
        throw std::runtime_error("conv1d_direct: gate called with the direct path off");
    }
    if (x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || x->ne[1] % 2 != 0 || x->ne[2] * x->ne[3] != 1) {
        throw std::runtime_error("conv1d_direct: gate input must be F32 [T, 2C] with contiguous rows");
    }
    if (cond != nullptr && (cond->type != GGML_TYPE_F32 || ggml_nelements(cond) != x->ne[1] || !ggml_is_contiguous(cond))) {
        throw std::runtime_error("conv1d_direct: gate condition must be F32 [2C]");
    }
    ggml_tensor * args[] = {x, cond != nullptr ? cond : x};
    return ggml_custom_4d(ctx, GGML_TYPE_F32, x->ne[0], x->ne[1] / 2, 1, 1, args, 2, compute_gate, GGML_N_TASKS_MAX,
                          const_cast<Isa *>(&kIsas[static_cast<int>(isa)]));
}

Policy parse_policy(std::string_view value) {
    if (value == "auto") {
        return Policy::Auto;
    }
    if (value == "off") {
        return Policy::Off;
    }
    if (value == "scalar") {
        return Policy::Scalar;
    }
    if (value == "avx2") {
        return Policy::Avx2;
    }
    if (value == "avx512") {
        return Policy::Avx512;
    }
    throw std::invalid_argument("conv1d_direct: unknown policy '" + std::string(value) +
                                "' (auto, off, scalar, avx2, avx512)");
}

bool cpu_supports(Isa isa) {
    switch (isa) {
    case Isa::Avx512:
        return has_avx512();
    case Isa::Avx2:
        return has_avx2();
    default:
        return true;
    }
}

Isa select(Policy policy, core::BackendType backend) {
    const bool cpu = backend == core::BackendType::Cpu;
    switch (policy) {
    case Policy::Off:
        return Isa::Off;
    case Policy::Auto:
        // No vector kernel for this CPU: im2col + GEMM is faster than the scalar loop.
        if (!cpu) {
            return Isa::Off;
        }
        return has_avx512() ? Isa::Avx512 : has_avx2() ? Isa::Avx2 : Isa::Off;
    default:
        break;
    }
    const Isa isa = policy == Policy::Avx512 ? Isa::Avx512 : policy == Policy::Avx2 ? Isa::Avx2 : Isa::Scalar;
    if (!cpu) {
        throw std::invalid_argument(std::string("conv1d_direct: ") + isa_name(isa) +
                                    " is a CPU kernel; the session does not run on the CPU backend (use auto or off)");
    }
    if (!cpu_supports(isa)) {
        throw std::invalid_argument(std::string("conv1d_direct: this CPU or build has no ") + isa_name(isa) + " kernel");
    }
    return isa;
}

const char * isa_name(Isa isa) {
    switch (isa) {
    case Isa::Avx512:
        return "avx512";
    case Isa::Avx2:
        return "avx2";
    case Isa::Scalar:
        return "scalar";
    default:
        return "off";
    }
}

std::vector<float> pack_weight(const float * weight, int64_t out_channels, int64_t in_channels, int64_t kernel) {
    const int64_t groups = (out_channels + kGroup - 1) / kGroup;
    std::vector<float> out(static_cast<size_t>(groups * in_channels * kernel * kGroup), 0.0F);
    for (int64_t o = 0; o < out_channels; ++o) {
        for (int64_t i = 0; i < in_channels; ++i) {
            for (int64_t k = 0; k < kernel; ++k) {
                out[static_cast<size_t>((((o / kGroup) * in_channels + i) * kernel + k) * kGroup + o % kGroup)] =
                    weight[(o * in_channels + i) * kernel + k];
            }
        }
    }
    return out;
}

bool uses_transposed_lanes(Isa isa, int64_t stride) {
    return stride > 0 && kLanes % stride == 0 && (isa != Isa::Avx2 || 8 % stride == 0);
}

std::vector<float> pack_transposed_weight(const float * weight, int64_t in_channels, int64_t out_channels,
                                          int64_t kernel, int64_t stride, Isa isa) {
    if (uses_transposed_lanes(isa, stride))
        return pack_transposed_weight(weight, in_channels, out_channels, kernel, stride);

    // Pack one stride-one output channel per phase when SIMD lanes cannot repeat the stride.
    if (stride <= 0 || kernel <= 0 || kernel % stride != 0)
        throw std::invalid_argument("Direct polyphase convolution requires a kernel divisible by the stride");
    const auto taps = kernel / stride;
    const auto groups = (out_channels * stride + kGroup - 1) / kGroup;
    std::vector<float> packed(groups * in_channels * taps * kGroup, 0.0F);
    for (int64_t oc = 0; oc < out_channels; ++oc) {
        for (int64_t ic = 0; ic < in_channels; ++ic) {
            const auto * w = weight + (ic * out_channels + oc) * kernel;
            for (int64_t k = 0; k < kernel; ++k) {
                const auto channel = oc * stride + k % stride;
                // Cross-correlation reads the oldest input first.
                const auto tap = taps - 1 - k / stride;
                const auto row = (channel / kGroup * in_channels + ic) * taps + tap;
                packed[row * kGroup + channel % kGroup] = w[k];
            }
        }
    }
    return packed;
}

std::vector<float> pack_transposed_weight(const float * weight, int64_t in_channels, int64_t out_channels,
                                          int64_t kernel, int64_t stride) {
    if (stride <= 0 || kLanes % stride != 0) {
        throw std::runtime_error("conv1d_direct: transposed stride must divide 16");
    }
    const int64_t taps = (kernel + stride - 1) / stride;
    const int64_t groups = (out_channels + kGroup - 1) / kGroup;
    std::vector<float> out(static_cast<size_t>(groups * in_channels * taps * kGroup * kLanes), 0.0F);
    for (int64_t o = 0; o < out_channels; ++o) {
        for (int64_t i = 0; i < in_channels; ++i) {
            for (int64_t t = 0; t < taps; ++t) {
                // packed tap t reads the gathered input (taps - 1 - t) * stride columns back: kernel tap j = taps - 1 - t
                const int64_t j = taps - 1 - t;
                for (int64_t l = 0; l < kLanes; ++l) {
                    const int64_t k = j * stride + l % stride;
                    if (k >= kernel) {
                        continue;
                    }
                    out[static_cast<size_t>(((((o / kGroup) * in_channels + i) * taps + t) * kGroup + o % kGroup) *
                                                kLanes +
                                            l)] = weight[(i * out_channels + o) * kernel + k];
                }
            }
        }
    }
    return out;
}

ggml_tensor * conv(ggml_context * ctx, ggml_tensor * x, ggml_tensor * state, ggml_tensor * packed_weight,
                   ggml_tensor * bias, ggml_tensor * residual, const Params * params) {
    const Params & p = *params;
    if (p.isa == Isa::Off) {
        throw std::runtime_error("conv1d_direct: called with the direct path off (Params::isa)");
    }
    if (x->type != GGML_TYPE_F32 || packed_weight->type != GGML_TYPE_F32 || x->ne[1] != p.in_channels ||
        x->nb[0] != sizeof(float) || (x->ne[2] * x->ne[3]) != 1) {
        throw std::runtime_error("conv1d_direct: x must be F32 [T, IC] with contiguous rows");
    }
    if (state != nullptr && (state->type != GGML_TYPE_F32 || state->ne[1] != p.in_channels || state->nb[0] != sizeof(float))) {
        throw std::runtime_error("conv1d_direct: state must be F32 [S, IC]");
    }
    const int64_t S = state == nullptr ? 0 : state->ne[0];
    int64_t T_out = 0;
    int64_t weights = 0;
    const int64_t groups = (p.out_channels + kGroup - 1) / kGroup;
    if (p.transposed) {
        if (!uses_transposed_lanes(p.isa, p.stride)) {
            throw std::runtime_error("conv1d_direct: unsupported transposed stride");
        }
        const int64_t full = (S + x->ne[0] + p.pad_right - 1) * p.stride + p.kernel;
        if (p.out_begin < 0 || p.out_length <= 0 || p.out_begin + p.out_length > full) {
            throw std::runtime_error("conv1d_direct: transposed output window out of range");
        }
        T_out = p.out_length;
        weights = groups * p.in_channels * ((p.kernel + p.stride - 1) / p.stride) * kGroup * kLanes;
    } else {
        T_out = p.pad_left + S + x->ne[0] + p.pad_right - (p.kernel - 1) * p.dilation;
        weights = groups * p.in_channels * p.kernel * kGroup;
    }
    if (T_out <= 0) {
        throw std::runtime_error("conv1d_direct: empty output");
    }
    if (ggml_nelements(packed_weight) != weights || !ggml_is_contiguous(packed_weight)) {
        throw std::runtime_error("conv1d_direct: packed weight size mismatch");
    }
    if (bias != nullptr && (bias->type != GGML_TYPE_F32 || ggml_nelements(bias) != p.out_channels ||
                            !ggml_is_contiguous(bias))) {
        throw std::runtime_error("conv1d_direct: bias must be F32 [OC]");
    }
    if (residual != nullptr && (residual->type != GGML_TYPE_F32 || residual->ne[0] != T_out ||
                                residual->ne[1] != p.out_channels || residual->nb[0] != sizeof(float))) {
        throw std::runtime_error("conv1d_direct: residual must be F32 [T_out, OC]");
    }
    // absent operands are marked by the weight tensor, which can never be one of them
    ggml_tensor * args[] = {x, packed_weight, state != nullptr ? state : packed_weight,
                            bias != nullptr ? bias : packed_weight, residual != nullptr ? residual : packed_weight};
    return ggml_custom_4d(ctx, GGML_TYPE_F32, T_out, p.out_channels, 1, 1, args, 5, compute, GGML_N_TASKS_MAX,
                          const_cast<Params *>(params));
}

}  // namespace engine::modules::conv1d_direct
