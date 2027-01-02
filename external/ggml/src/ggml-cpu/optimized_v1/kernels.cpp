#include "kernels.h"
#ifdef GGML_USE_CPU_REPACK
#include "ggml-backend-impl.h"
#include "ggml-cpp.h"
#endif
#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "ggml-quants.h"
#include "vec.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

#if defined(GGML_CPU_OPTIMIZED_V1_SUPPORTED) && defined(GGML_CPU_OPTIMIZED_V1_AMX) && defined(__linux__)
#include <cpuid.h>
#include <sys/syscall.h>
#include <unistd.h>
#define OPTIMIZED_V1_AMX
#endif

#if defined(__APPLE__) && defined(__aarch64__)
#define OPTIMIZED_V1_APPLE_ARM64 1
#endif

#if defined(GGML_CPU_OPTIMIZED_V1_SUPPORTED)
#include <immintrin.h>
#define OPTIMIZED_V1_X86
#define AVX2 __attribute__((target("avx2,fma")))
#define AVX512 __attribute__((target("avx512f,fma")))
#if defined(GGML_CPU_OPTIMIZED_LIBMVEC) && defined(__GLIBC__) && defined(__x86_64__)
#if __GLIBC_PREREQ(2, 35)
#define OPTIMIZED_V1_LIBMVEC
#include <dlfcn.h>
// Loaded only when optimized_v1 is explicitly initialized.
struct vector_math_library {
    void * handle = nullptr;
    __m256 (*tanh8)(__m256) = nullptr;
    __m256 (*exp8)(__m256) = nullptr;
    __m512 (*tanh16)(__m512) = nullptr;
    __m512 (*exp16)(__m512) = nullptr;
    ~vector_math_library() { if (handle) dlclose(handle); }
};
static vector_math_library vector_math;
#endif
#endif
#endif

namespace ggml_optimized_v1 {
bool initialize_vector_math() {
#ifdef OPTIMIZED_V1_LIBMVEC
    static const bool loaded = [] {
        vector_math.handle = dlopen("libmvec.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!vector_math.handle) {
            GGML_LOG_ERROR("CPU: optimized_v1 cannot load libmvec.so.1: %s\n", dlerror());
            return false;
        }
        vector_math.tanh8 = reinterpret_cast<decltype(vector_math.tanh8)>(dlsym(vector_math.handle, "_ZGVdN8v_tanhf"));
        vector_math.exp8 = reinterpret_cast<decltype(vector_math.exp8)>(dlsym(vector_math.handle, "_ZGVdN8v_expf"));
        vector_math.tanh16 = reinterpret_cast<decltype(vector_math.tanh16)>(dlsym(vector_math.handle, "_ZGVeN16v_tanhf"));
        vector_math.exp16 = reinterpret_cast<decltype(vector_math.exp16)>(dlsym(vector_math.handle, "_ZGVeN16v_expf"));
        if (!vector_math.tanh8 || !vector_math.exp8 || !vector_math.tanh16 || !vector_math.exp16) {
            GGML_LOG_ERROR("CPU: optimized_v1 libmvec.so.1 is missing required vector math symbols\n");
            return false;
        }
        return true;
    }();
    return loaded;
#else
    return true;
#endif
}

bool available() {
#ifdef OPTIMIZED_V1_X86
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#elif defined(OPTIMIZED_V1_APPLE_ARM64)
    return true;
#else
    return false;
#endif
}
bool has_avx512() {
#ifdef OPTIMIZED_V1_X86
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512f");
#else
    return false;
#endif
}

// AMX-INT8 tiles: CPUID leaf 7 AMX-TILE and AMX-INT8, the AVX-512 features of the VNNI Q8_0 kernel (its quantized
// activations, scales and epilogue are reused), and the kernel's permission for the tile data state (Linux).
bool has_amx() {
#ifdef OPTIMIZED_V1_AMX
    static const bool usable = [] {
        __builtin_cpu_init();
        unsigned a = 0, b = 0, c = 0, d = 0;
        if (!__get_cpuid_count(7, 0, &a, &b, &c, &d) || !((d >> 24) & 1) || !((d >> 25) & 1)) return false;
        if (!__builtin_cpu_supports("avx512f") || !__builtin_cpu_supports("avx512bw") ||
            !__builtin_cpu_supports("avx512vnni") || !__builtin_cpu_supports("f16c")) return false;
        return syscall(SYS_arch_prctl, 0x1023 /* ARCH_REQ_XCOMP_PERM */, 18 /* XFEATURE_XTILEDATA */) == 0;
    }();
    return usable;
#else
    return false;
#endif
}

bool supports(const ggml_tensor * t, bool avx512) {
    if (!t->data || t->extra || (t->buffer && !ggml_backend_buffer_is_host(t->buffer))) return false;
    for (const auto * src : t->src)
        if (src && (!src->data || src->extra || (src->buffer && !ggml_backend_buffer_is_host(src->buffer)))) return false;
#ifdef OPTIMIZED_V1_APPLE_ARM64
    switch (t->op) {
        case GGML_OP_CONT:
        case GGML_OP_DUP:
        case GGML_OP_CPY:
            break;

        case GGML_OP_CONCAT:
            if (t->type != GGML_TYPE_F32 ||
                (t->op_params[0] != 1 && t->op_params[0] != 2) ||
                ggml_nbytes(t) < 384 * 1024) {
                return false;
            }
            break;

        default:
            return false;
    }
#endif
    if (t->op == GGML_OP_CONCAT && t->src[0] && t->src[1] && ggml_is_contiguous(t) &&
        t->type == t->src[0]->type && t->type == t->src[1]->type && ggml_blck_size(t->type) == 1 &&
        (ggml_type_size(t->type) == 2 || ggml_type_size(t->type) == 4) &&
        t->src[0]->nb[0] == ggml_type_size(t->type) && t->src[1]->nb[0] == ggml_type_size(t->type)) return true;
    if ((t->op == GGML_OP_CONT || t->op == GGML_OP_DUP || t->op == GGML_OP_CPY) && t->src[0] &&
        t->type == t->src[0]->type && ggml_blck_size(t->type) == 1 &&
        (ggml_type_size(t->type) == 2 || ggml_type_size(t->type) == 4) &&
        ((ggml_is_contiguous(t) && t->src[0]->nb[0] > ggml_type_size(t->type)) ||
         (ggml_is_contiguous(t->src[0]) && !ggml_is_contiguous(t)))) {
        const auto src = reinterpret_cast<uintptr_t>(t->src[0]->data), dst = reinterpret_cast<uintptr_t>(t->data);
        return src + ggml_nbytes(t->src[0]) <= dst || dst + ggml_nbytes(t) <= src;
    }
#ifdef OPTIMIZED_V1_X86
    if (t->op == GGML_OP_IM2COL)
        return avx512 && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl") &&
            ((t->type == GGML_TYPE_F16 && t->src[0]->type == GGML_TYPE_F16 &&
              (t->src[1]->type == GGML_TYPE_F32 || t->src[1]->type == GGML_TYPE_F16)) ||
             (t->type == GGML_TYPE_F32 && t->src[1]->type == GGML_TYPE_F32)) && ggml_is_contiguous(t) &&
            t->src[1]->nb[0] == ggml_type_size(t->src[1]->type);
#endif
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || !t->src[0])
        return false;
#ifdef OPTIMIZED_V1_X86
    if (t->op == GGML_OP_FLASH_ATTN_EXT) {
        const auto * q = t->src[0], * k = t->src[1], * v = t->src[2], * mask = t->src[3];
        float bias, cap;
        std::memcpy(&bias, t->op_params + 1, sizeof(float));
        std::memcpy(&cap, t->op_params + 2, sizeof(float));
        return avx512 && __builtin_cpu_supports("f16c") && q->type == GGML_TYPE_F32 &&
            k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16 &&
            (q->ne[0] == 64 || q->ne[0] == 128) && v->ne[0] == q->ne[0] &&
            q->ne[1] >= 8 && q->ne[1] <= 64 && k->ne[1] <= 4096 && q->nb[0] == sizeof(float) &&
            k->nb[0] == sizeof(ggml_fp16_t) && v->nb[0] == sizeof(ggml_fp16_t) &&
            (!mask || mask->type == GGML_TYPE_F16) && !t->src[4] &&
            bias == 0 && cap == 0 && t->op_params[3] == GGML_PREC_F32;
    }
    if (t->op == GGML_OP_MUL_MAT && t->src[0]->type == GGML_TYPE_F16)
        return avx512 && __builtin_cpu_supports("f16c") && t->op_params[1] == GGML_HINT_NONE &&
            t->src[0]->nb[0] == sizeof(ggml_fp16_t) && ggml_is_contiguous(t->src[1]) &&
            (t->src[1]->type == GGML_TYPE_F32 || t->src[1]->type == GGML_TYPE_F16) &&
            t->src[0]->ne[1] >= 256 && t->src[1]->ne[1] >= 96 && t->src[0]->ne[0] >= 128 &&
            t->src[0]->ne[0] % 16 != 0;
    if (t->op == GGML_OP_MUL_MAT && t->src[0]->type == GGML_TYPE_Q8_0)
        return avx512 && __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("avx512bw") &&
            __builtin_cpu_supports("f16c") &&
            !t->src[0]->extra && t->op_params[1] == GGML_HINT_NONE && t->src[1]->type == GGML_TYPE_F32 &&
            (t->src[1]->ne[1] == 1 || t->src[1]->ne[1] >= 32) && t->src[0]->nb[0] == sizeof(block_q8_0) && t->src[1]->nb[0] == sizeof(float);
    if (t->op == GGML_OP_MUL_MAT && t->src[0]->type == GGML_TYPE_BF16)
        return avx512 && __builtin_cpu_supports("avx512bf16") && t->op_params[1] == GGML_HINT_NONE &&
            t->src[1]->type == GGML_TYPE_F32 && t->src[0]->nb[0] == sizeof(ggml_bf16_t) &&
            t->src[1]->nb[0] == sizeof(float) && (t->src[1]->ne[1] == 1 || t->src[1]->ne[1] >= 32);
    if (t->op == GGML_OP_MUL_MAT_ACC) {
        const auto output = reinterpret_cast<uintptr_t>(t->data);
        for (const auto * operand : {t->src[0], t->src[1]}) {
            const auto input = reinterpret_cast<uintptr_t>(operand->data);
            if (input < output + ggml_nbytes(t) && output < input + ggml_nbytes(operand)) return false;
        }
        return uses_f32_panels(t) && !t->src[0]->extra && t->src[1]->type == GGML_TYPE_F32 &&
            t->src[0]->nb[0] == sizeof(float) && t->src[1]->nb[0] == sizeof(float) &&
            t->ne[2] == 1 && t->ne[3] == 1;
    }
#else
    GGML_UNUSED(avx512);
#endif
    if (t->op == GGML_OP_CONV_TRANSPOSE_1D)
        return (t->src[0]->type == GGML_TYPE_F16 || t->src[0]->type == GGML_TYPE_F32) &&
            t->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous(t->src[0]) && ggml_is_contiguous(t->src[1]) &&
            t->src[0]->ne[3] == 1 && t->src[1]->ne[2] == 1 && t->src[1]->ne[3] == 1;
    if (t->op == GGML_OP_ADD && t->ne[0] <= 256 && ggml_nrows(t) >= 32 && t->src[0]->type == GGML_TYPE_F32 && t->src[1]->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(t->src[0]) && ggml_is_contiguous(t->src[1]) &&
        ggml_are_same_shape(t, t->src[0]) && ggml_are_same_shape(t, t->src[1])) {
        const auto dst = reinterpret_cast<uintptr_t>(t->data);
        for (const auto * src : {t->src[0], t->src[1]}) {
            const auto input = reinterpret_cast<uintptr_t>(src->data);
            if (input != dst && input < dst + ggml_nbytes(t) && dst < input + ggml_nbytes(src)) return false;
        }
        return true;
    }
    if (t->src[0]->type != GGML_TYPE_F32) return false;
#ifdef OPTIMIZED_V1_LIBMVEC
    if (t->op == GGML_OP_UNARY && t->src[0]->nb[0] == sizeof(float) && ggml_nelements(t) >= 512) {
        const auto op = ggml_get_unary_op(t);
        if (op != GGML_UNARY_OP_TANH && op != GGML_UNARY_OP_SIGMOID &&
            !(op == GGML_UNARY_OP_GELU && ggml_nrows(t) <= 4 && t->ne[0] >= 1024)) return false;
        const auto src = reinterpret_cast<uintptr_t>(t->src[0]->data), dst = reinterpret_cast<uintptr_t>(t->data);
        return (src == dst && ggml_is_contiguous(t->src[0])) ||
            src + ggml_nbytes(t->src[0]) <= dst || dst + ggml_nbytes(t) <= src;
    }
#endif
    if (t->op == GGML_OP_NORM || t->op == GGML_OP_RMS_NORM || t->op == GGML_OP_GROUP_NORM) {
        if (!ggml_is_contiguous(t->src[0])) return false;
        return t->op != GGML_OP_GROUP_NORM || (t->op_params[0] > 0 && t->op_params[0] <= t->ne[2] &&
            (t->op_params[0] - 1) * ((t->ne[2] + t->op_params[0] - 1) / t->op_params[0]) < t->ne[2]);
    }
    if (t->op == GGML_OP_MUL_MAT) {
        if (t->op_params[1] != GGML_HINT_NONE) return false;
        // Preserve the existing native dispatch for large-weight small-N products.
        if (t->src[1]->ne[1] > 1 && t->src[1]->ne[1] < 96 && ggml_nbytes(t->src[0]) > 1024 * 1024) return false;
        return t->src[1]->type == GGML_TYPE_F32 && t->src[0]->nb[0] == sizeof(float) &&
            t->src[1]->nb[0] == sizeof(float);
    }
    if (t->op == GGML_OP_CONV_2D || t->op == GGML_OP_CONV_2D_DW)
        return t->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous(t->src[0]) &&
            ggml_is_contiguous(t->src[1]) && (t->op != GGML_OP_CONV_2D || t->op_params[8] == 0);
    return false;
}

// Split rows across the existing worker pool, including strided input views.
// Each row is one or two bulk copies; no value conversion or scalar dispatch.
static void concat(ggml_tensor * dst, kernel & state, int ith, int nth) {
    const int axis = state.params[0];
    const size_t bytes = ggml_type_size(dst->type);
    const int64_t rows = ggml_nrows(dst);
    auto * output = static_cast<char *>(dst->data);
    for (int64_t row = rows * ith / nth; row < rows * (ith + 1) / nth; ++row) {
        int64_t index[4] = {0, row % dst->ne[1], row / dst->ne[1] % dst->ne[2], row / dst->ne[1] / dst->ne[2]};
        auto * out = output + row * dst->ne[0] * bytes;
        if (axis == 0) {
            for (int part = 0; part < 2; ++part) {
                const auto * src = dst->src[part];
                const auto * input = static_cast<const char *>(src->data) +
                    index[1] * src->nb[1] + index[2] * src->nb[2] + index[3] * src->nb[3];
                std::memcpy(out, input, src->ne[0] * bytes);
                out += src->ne[0] * bytes;
            }
        } else {
            const int part = index[axis] >= dst->src[0]->ne[axis];
            if (part) index[axis] -= dst->src[0]->ne[axis];
            const auto * src = dst->src[part];
            const auto * input = static_cast<const char *>(src->data) +
                index[1] * src->nb[1] + index[2] * src->nb[2] + index[3] * src->nb[3];
            std::memcpy(out, input, dst->ne[0] * bytes);
        }
    }
}

// Tile either side of a noncontiguous copy, preserving element bits. A
// contiguous source can also be reshaped into destination rows with bulk copies.
template <typename T>
static void reorder(ggml_tensor * dst, int ith, int nth) {
    const auto * src = dst->src[0];
    const bool write_contiguous = ggml_is_contiguous(dst);
    const auto * layout = write_contiguous ? src : dst;
    const int64_t width = layout->ne[0], rows = ggml_nrows(layout);
    auto * out = static_cast<char *>(dst->data);
    const auto * input = static_cast<const char *>(src->data);
    if (!write_contiguous && dst->nb[0] == sizeof(T)) {
        for (int64_t row = rows * ith / nth; row < rows * (ith + 1) / nth; ++row) {
            const size_t offset = row % dst->ne[1] * dst->nb[1] + row / dst->ne[1] % dst->ne[2] * dst->nb[2] +
                row / dst->ne[1] / dst->ne[2] * dst->nb[3];
            std::memcpy(out + offset, input + row * width * sizeof(T), width * sizeof(T));
        }
        return;
    }
    const int64_t blocks = (width + 31) / 32, jobs = ((rows + 31) / 32) * blocks;
    for (int64_t job = jobs * ith / nth; job < jobs * (ith + 1) / nth; ++job) {
        const int64_t x = job % blocks * 32, row = job / blocks * 32;
        const int64_t nx = std::min<int64_t>(32, width - x), ny = std::min<int64_t>(32, rows - row);
        size_t offsets[32];
        for (int64_t y = 0; y < ny; ++y) {
            const int64_t i = row + y;
            offsets[y] = i % layout->ne[1] * layout->nb[1] + i / layout->ne[1] % layout->ne[2] * layout->nb[2] +
                i / layout->ne[1] / layout->ne[2] * layout->nb[3];
        }
        T tile[32][32];
        if (write_contiguous) {
            for (int64_t k = 0; k < nx; ++k) for (int64_t y = 0; y < ny; ++y)
                std::memcpy(&tile[y][k], input + offsets[y] + (x + k) * src->nb[0], sizeof(T));
            for (int64_t y = 0; y < ny; ++y)
                std::memcpy(out + ((row + y) * width + x) * sizeof(T), tile[y], nx * sizeof(T));
        } else {
            for (int64_t y = 0; y < ny; ++y)
                std::memcpy(tile[y], input + ((row + y) * width + x) * sizeof(T), nx * sizeof(T));
            for (int64_t k = 0; k < nx; ++k) for (int64_t y = 0; y < ny; ++y)
                std::memcpy(out + offsets[y] + (x + k) * dst->nb[0], &tile[y][k], sizeof(T));
        }
    }
}

#ifdef OPTIMIZED_V1_X86
// Whole patch rows belong to one worker: adjacent channels never ping-pong
// their small output spans between cores. Padding and conversion stay exact.
template<class T>
__attribute__((target("avx512f,avx512bw,avx512vl")))
static void im2col(ggml_tensor * dst, kernel & state, int ith, int nth) {
    const auto * w = dst->src[0]; const auto * x = dst->src[1];
    const bool spatial = state.params[6] == 1;
    const int64_t kw = w->ne[0], kh = spatial ? w->ne[1] : 1;
    const int64_t iw = x->ne[0], ih = spatial ? x->ne[1] : 1, ic = spatial ? x->ne[2] : x->ne[1];
    const int64_t ow = dst->ne[1], oh = spatial ? dst->ne[2] : 1;
    const int64_t batches = spatial ? x->ne[3] : x->ne[2], rows = batches * ow * oh;
    auto * output = static_cast<T *>(dst->data);
    for (int64_t row = rows * ith / nth; row < rows * (ith + 1) / nth; ++row) {
        const int64_t ox = row % ow, oy = row / ow % oh, batch = row / ow / oh;
        auto * patch = output + row * ic * kh * kw;
        std::memset(patch, 0, ic * kh * kw * sizeof(T));
        for (int64_t ci = 0; ci < ic; ++ci) for (int64_t ky = 0; ky < kh; ++ky) {
            const int64_t y = spatial ? oy * state.params[1] + ky * state.params[5] - state.params[3] : 0;
            if (y < 0 || y >= ih) continue;
            const auto * input = static_cast<const char *>(x->data) +
                batch * x->nb[spatial ? 3 : 2] + ci * x->nb[spatial ? 2 : 1] + (spatial ? y * x->nb[1] : 0);
            auto * target = patch + (ci * kh + ky) * kw;
            const int64_t base = ox * state.params[0] - state.params[2], dilation = state.params[4];
            if constexpr (sizeof(T) == sizeof(float)) {
                const auto * values = reinterpret_cast<const float *>(input);
                if (dilation == 1) {
                    const int64_t begin = std::max<int64_t>(0, -base), end = std::min(kw, iw - base);
                    if (begin < end) std::memcpy(target + begin, values + base + begin, (end - begin) * sizeof(float));
                } else for (int64_t tap = 0; tap < kw; ++tap) {
                    const int64_t pos = base + tap * dilation;
                    if (pos >= 0 && pos < iw) target[tap] = values[pos];
                }
            } else for (int64_t tap = 0; tap < kw; tap += 16) {
                const int64_t count = std::min<int64_t>(16, kw - tap);
                if (dilation == 1) {
                    const int64_t first = base + tap, begin = std::max<int64_t>(0, -first), end = std::min(count, iw - first);
                    if (begin >= end) continue;
                    const int64_t length = end - begin;
                    if (x->type == GGML_TYPE_F16) {
                        const auto mask = (__mmask16)((1u << length) - 1);
                        const auto values = _mm256_maskz_loadu_epi16(mask, reinterpret_cast<const ggml_fp16_t *>(input) + first + begin);
                        _mm256_mask_storeu_epi16(target + tap + begin, mask, values);
                    }
                    else {
                        const auto mask = (__mmask16)((1u << length) - 1);
                        const auto values = _mm512_maskz_loadu_ps(mask, reinterpret_cast<const float *>(input) + first + begin);
                        const auto halves = _mm512_cvtps_ph(values, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                        _mm256_mask_storeu_epi16(target + tap + begin, mask, halves);
                    }
                } else if (x->type == GGML_TYPE_F16) {
                    for (int64_t j = 0; j < count; ++j) {
                        const int64_t pos = base + (tap + j) * dilation;
                        if (pos >= 0 && pos < iw) target[tap + j] = reinterpret_cast<const ggml_fp16_t *>(input)[pos];
                    }
                } else {
                    alignas(64) float temp[16] = {};
                    for (int64_t j = 0; j < count; ++j) {
                        const int64_t pos = base + (tap + j) * dilation;
                        if (pos >= 0 && pos < iw) temp[j] = reinterpret_cast<const float *>(input)[pos];
                    }
                    const auto halves = _mm512_cvtps_ph(_mm512_loadu_ps(temp), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                    _mm256_mask_storeu_epi16(target + tap, (__mmask16)((1u << count) - 1), halves);
                }
            }
        }
    }
}

// Four output rows share quantized activation loads. Signed-byte handling,
// block scales and the eight-lane reduction follow GGML's Q8_0 dot contract.
__attribute__((target("avx512f,avx512bw,avx512vnni,fma,f16c")))
static void gemv_q8(ggml_tensor * dst, kernel & state, int ith, int nth) {
    const auto * a = dst->src[0]; const auto * b = dst->src[1];
    const int64_t m = a->ne[1], k = a->ne[0], nb = k / QK8_0;
    auto * inputs = reinterpret_cast<block_q8_0 *>(state.quantized_inputs->data());
    const auto quantize = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
    for (int64_t row = ith; row < ggml_nrows(b); row += nth) {
        const int64_t i2 = row % b->ne[2], i3 = row / b->ne[2];
        const auto * input = reinterpret_cast<const float *>(static_cast<const char *>(b->data) + i2 * b->nb[2] + i3 * b->nb[3]);
        quantize(input, inputs + row * nb, k);
    }
    ggml_barrier(state.pool);
    const int64_t blocks = (m + 3) / 4, jobs = blocks * dst->ne[2] * dst->ne[3];
    for (int64_t job = jobs * ith / nth; job < jobs * (ith + 1) / nth; ++job) {
        const int64_t first = job % blocks * 4, i2 = job / blocks % dst->ne[2], i3 = job / blocks / dst->ne[2];
        const int64_t active = std::min<int64_t>(4, m - first);
        const auto * base = static_cast<const char *>(a->data) +
            i2 / (dst->ne[2] / a->ne[2]) * a->nb[2] + i3 / (dst->ne[3] / a->ne[3]) * a->nb[3];
        const block_q8_0 * weights[4];
        for (int r = 0; r < 4; ++r) weights[r] = reinterpret_cast<const block_q8_0 *>(
            base + (first + std::min<int64_t>(r, active - 1)) * a->nb[1]);
        const auto * input = inputs + (i3 * b->ne[2] + i2) * nb;
        __m512 acc[2] = {_mm512_setzero_ps(), _mm512_setzero_ps()};
        const auto zero = _mm512_setzero_si512();
        const __m512i scale_indices[2] = {
            _mm512_setr_epi32(0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1),
            _mm512_setr_epi32(2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3)};
        for (int64_t block = 0; block < nb; ++block) {
            const auto bytes = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(input[block].qs));
            const auto values = _mm512_inserti64x4(_mm512_castsi256_si512(bytes), bytes, 1);
            const float scale = _cvtsh_ss(input[block].d);
            const auto half_scales = _mm_set_epi16(0,0,0,0, weights[3][block].d,
                weights[2][block].d, weights[1][block].d, weights[0][block].d);
            const auto row_scales = _mm_mul_ps(_mm_set1_ps(scale), _mm_cvtph_ps(half_scales));
            const auto all_scales = _mm512_broadcast_f32x4(row_scales);
            for (int pair = 0; pair < 2; ++pair) {
                const auto * w0 = weights[pair * 2] + block;
                const auto * w1 = weights[pair * 2 + 1] + block;
                const auto weights_q = _mm512_inserti64x4(_mm512_castsi256_si512(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w0->qs))),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w1->qs)), 1);
                const auto negative = _mm512_cmp_epi8_mask(weights_q, zero, _MM_CMPINT_LT);
                const auto signed_values = _mm512_mask_sub_epi8(values, negative, zero, values);
                const auto dots = _mm512_dpbusd_epi32(zero, _mm512_abs_epi8(weights_q), signed_values);
                const auto scales = _mm512_permutexvar_ps(scale_indices[pair], all_scales);
                acc[pair] = _mm512_fmadd_ps(scales, _mm512_cvtepi32_ps(dots), acc[pair]);
            }
        }
        alignas(64) float sums[32];
        _mm512_storeu_ps(sums, acc[0]); _mm512_storeu_ps(sums + 16, acc[1]);
        auto * output = reinterpret_cast<float *>(static_cast<char *>(dst->data) + i2 * dst->nb[2] + i3 * dst->nb[3]);
        for (int64_t r = 0; r < active; ++r) {
            auto sum = _mm_add_ps(_mm_loadu_ps(sums + r * 8 + 4), _mm_loadu_ps(sums + r * 8));
            sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
            sum = _mm_add_ss(sum, _mm_movehdup_ps(sum));
            output[first + r] = _mm_cvtss_f32(sum);
        }
    }
}

#ifdef GGML_USE_CPU_REPACK
// An upload-time layout for 32 output channels. It has exactly the original
// Q8_0 byte size; set_tensor repacks each upload, so weight updates stay coherent.
// The VNNI kernel stores weight bytes offset by 128, the AVX2 kernel stores them signed:
// each has its own buffer type, and the buffer type selects the kernel.
static ggml_backend_buffer_type_t packed_q8_type(bool vnni);

namespace packed_q8 {
    struct packed_block { ggml_half d[32]; uint8_t qs[8][128]; };
    struct column_scale { float d; int32_t correction; };
    // VNNI multiplies unsigned bytes by signed bytes. Add 128 to each
    // weight at upload and subtract 128 * sum(input) once per block.
    static_assert(sizeof(packed_block) == 32 * sizeof(block_q8_0), "Q8_0 panel size");

    template<int N>
    __attribute__((target("avx512f,avx512bw,avx512vnni,fma,f16c"))) static void tile(const packed_block * weights, const block_q8_0 * inputs,
                                     const column_scale * scales, int64_t blocks, int64_t column,
                                     char * dst, size_t stride, int64_t row) {
        __m512 sums[N][2];
        for (int c = 0; c < N; ++c) {
            sums[c][0] = sums[c][1] = _mm512_setzero_ps();
        }
        for (int64_t k = 0; k < blocks; ++k) {
            __m512i dots[N][2];
            for (int c = 0; c < N; ++c)
                dots[c][0] = dots[c][1] = _mm512_set1_epi32(scales[(column + c) * blocks + k].correction);
            #pragma GCC unroll 8
            for (int group = 0; group < 8; ++group) {
                const auto left = _mm512_loadu_si512(weights[k].qs[group]);
                const auto right = _mm512_loadu_si512(weights[k].qs[group] + 64);
                #pragma GCC unroll 6
                for (int c = 0; c < N; ++c) {
                    int32_t value;
                    memcpy(&value, inputs[(column + c) * blocks + k].qs + group * 4, sizeof(value));
                    const auto x = _mm512_set1_epi32(value);
                    dots[c][0] = _mm512_dpbusd_epi32(dots[c][0], left, x);
                    dots[c][1] = _mm512_dpbusd_epi32(dots[c][1], right, x);
                }
            }
            const auto d0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) weights[k].d));
            const auto d1 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (weights[k].d + 16)));
            for (int c = 0; c < N; ++c) {
                const auto d = _mm512_set1_ps(scales[(column + c) * blocks + k].d);
                const __m512 scales[2] = {_mm512_mul_ps(d0, d), _mm512_mul_ps(d1, d)};
                for (int half = 0; half < 2; ++half) {
                    sums[c][half] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dots[c][half]), scales[half], sums[c][half]);
                }
            }
        }
        for (int c = 0; c < N; ++c) {
            auto * out = (float *) (dst + (column + c) * stride) + row;
            _mm512_storeu_ps(out, sums[c][0]);
            _mm512_storeu_ps(out + 16, sums[c][1]);
        }
    }

    // Without VNNI: |weight| * (input with the sign of the weight) keeps every pair sum of VPMADDUBSW
    // within 16 bits (2 * 128 * 127), so the integer block sums are exact, as in the VNNI kernel.
    // Two halves of 16 channels: eight accumulators for four columns fit the 16 registers.
    template<int N>
    __attribute__((target("avx2,fma,f16c"))) static void tile_avx2(const packed_block * weights, const block_q8_0 * inputs,
                                     const column_scale * scales, int64_t blocks, int64_t column,
                                     char * dst, size_t stride, int64_t row) {
        const auto ones = _mm256_set1_epi16(1);
        for (int half = 0; half < 2; ++half) {
            __m256 sums[N][2];
            for (int c = 0; c < N; ++c) sums[c][0] = sums[c][1] = _mm256_setzero_ps();
            for (int64_t k = 0; k < blocks; ++k) {
                __m256i dots[N][2];
                for (int c = 0; c < N; ++c) dots[c][0] = dots[c][1] = _mm256_setzero_si256();
                for (int group = 0; group < 8; ++group) {
                    const auto * w = weights[k].qs[group] + half * 64;
                    const auto left = _mm256_loadu_si256((const __m256i *) w), right = _mm256_loadu_si256((const __m256i *) (w + 32));
                    const auto left_abs = _mm256_abs_epi8(left), right_abs = _mm256_abs_epi8(right);
                    #pragma GCC unroll 4
                    for (int c = 0; c < N; ++c) {
                        int32_t value;
                        memcpy(&value, inputs[(column + c) * blocks + k].qs + group * 4, sizeof(value));
                        const auto x = _mm256_set1_epi32(value);
                        dots[c][0] = _mm256_add_epi32(dots[c][0], _mm256_madd_epi16(_mm256_maddubs_epi16(left_abs, _mm256_sign_epi8(x, left)), ones));
                        dots[c][1] = _mm256_add_epi32(dots[c][1], _mm256_madd_epi16(_mm256_maddubs_epi16(right_abs, _mm256_sign_epi8(x, right)), ones));
                    }
                }
                const auto d0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (weights[k].d + half * 16)));
                const auto d1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (weights[k].d + half * 16 + 8)));
                #pragma GCC unroll 4
                for (int c = 0; c < N; ++c) {
                    const auto d = _mm256_set1_ps(scales[(column + c) * blocks + k].d);
                    sums[c][0] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dots[c][0]), _mm256_mul_ps(d0, d), sums[c][0]);
                    sums[c][1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dots[c][1]), _mm256_mul_ps(d1, d), sums[c][1]);
                }
            }
            for (int c = 0; c < N; ++c) {
                auto * out = (float *) (dst + (column + c) * stride) + row + half * 16;
                _mm256_storeu_ps(out, sums[c][0]);
                _mm256_storeu_ps(out + 8, sums[c][1]);
            }
        }
    }

    static size_t input_stride(const ggml_tensor * b) {
        const size_t count = ggml_nelements(b) / QK8_0;
        return GGML_PAD(GGML_PAD(count * sizeof(block_q8_0), 64) + count * sizeof(column_scale), 64);
    }

    static void compute(ggml_tensor * op, int ith, int nth, void * data) {
        auto & state = *static_cast<kernel *>(data);
        if (ith == 0) state.executions->fetch_add(1, std::memory_order_relaxed);
        const auto * a = op->src[0];
        const auto * b = op->src[1];
        const bool vnni = a->buffer->buft == packed_q8_type(true);
        const int64_t width = vnni ? 6 : 4;  // columns per tile
        const int64_t blocks = a->ne[0] / QK8_0, columns = ggml_nrows(b), panels = a->ne[1] / 32;
        // Small decode batches are cheaper to quantize independently than to
        // synchronize all workers. Larger batches keep shared quantization.
        const bool private_inputs = columns <= 6;
        auto * inputs = reinterpret_cast<block_q8_0 *>(state.quantized_inputs->data() +
            (private_inputs ? ith * input_stride(b) : 0));
        auto * scales = (column_scale *) ((char *) inputs + GGML_PAD(columns * blocks * sizeof(block_q8_0), 64));
        const auto quantize = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
        for (int64_t col = private_inputs ? 0 : ith; col < columns;
             col += private_inputs ? 1 : nth) {
            const int64_t i1 = col % b->ne[1], i2 = col / b->ne[1] % b->ne[2], i3 = col / (b->ne[1] * b->ne[2]);
            const auto * x = (const float *) ((const char *) b->data + i1 * b->nb[1] + i2 * b->nb[2] + i3 * b->nb[3]);
            quantize(x, inputs + col * blocks, a->ne[0]);
            for (int64_t k = 0; k < blocks; ++k) {
                const auto & block = inputs[col * blocks + k];
                int sum = 0;
                if (vnni) for (int i = 0; i < QK8_0; ++i) sum += block.qs[i];
                scales[col * blocks + k] = {GGML_FP16_TO_FP32(block.d), -128 * sum};
            }
        }
        if (!private_inputs) ggml_barrier(state.pool);
        // Broadcast only the weight matrix; each activation batch retains its strides.
        const int64_t chunks = (b->ne[1] + width - 1) / width;
        const int64_t jobs = panels * chunks * b->ne[2] * b->ne[3];
        for (int64_t job = ith; job < jobs; job += nth) {
            const int64_t panel = job % panels, chunk = job / panels % chunks;
            const int64_t batch = job / (panels * chunks), col = chunk * width;
            const int64_t i2 = batch % b->ne[2], i3 = batch / b->ne[2];
            auto * out = (char *) op->data + i2 * op->nb[2] + i3 * op->nb[3];
            const auto * w = (const packed_block *) a->data + panel * blocks;
            const auto * x = inputs + batch * b->ne[1] * blocks;
            const auto * s = scales + batch * b->ne[1] * blocks;
            if (!vnni) {
                switch (std::min<int64_t>(4, b->ne[1] - col)) {
#define Q8_TILE(N) case N: tile_avx2<N>(w, x, s, blocks, col, out, op->nb[1], panel * 32); break;
                    Q8_TILE(1) Q8_TILE(2) Q8_TILE(3) Q8_TILE(4)
#undef Q8_TILE
                }
                continue;
            }
            switch (std::min<int64_t>(6, b->ne[1] - col)) {
#define Q8_TILE(N) case N: tile<N>(w, x, s, blocks, col, out, op->nb[1], panel * 32); break;
                Q8_TILE(1) Q8_TILE(2) Q8_TILE(3) Q8_TILE(4) Q8_TILE(5) Q8_TILE(6)
#undef Q8_TILE
            }
        }
    }

    static void upload(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t data_size) {
        GGML_ASSERT(offset == 0);
        GGML_ASSERT(data_size == ggml_nbytes(tensor));
        const auto * original = (const block_q8_0 *) data;
        auto * packed = (packed_block *) tensor->data;
        const int64_t blocks = tensor->ne[0] / QK8_0;
        const uint8_t offset_bit = buffer->buft == packed_q8_type(true) ? 0x80 : 0;
        for (int64_t panel = 0; panel < tensor->ne[1] / 32; ++panel) {
            for (int64_t k = 0; k < blocks; ++k) {
                auto & out = packed[panel * blocks + k];
                for (int row = 0; row < 32; ++row) {
                    const auto & in = original[(panel * 32 + row) * blocks + k];
                    out.d[row] = in.d;
                    for (int group = 0; group < 8; ++group)
                        for (int j = 0; j < 4; ++j)
                            out.qs[group][row * 4 + j] = (uint8_t) in.qs[group * 4 + j] ^ offset_bit;
                }
            }
        }
    }
} // namespace packed_q8

// Private to optimized_v1. Never advertise this layout through the CPU
// extra-buffer list, which is probed by models using ordinary repacking.
static ggml_backend_buffer_type_t packed_q8_type(bool vnni) {
    static auto types = [] {
        auto t = *ggml_backend_cpu_buffer_type();
        t.iface.is_host = nullptr;
        std::array<ggml_backend_buffer_type, 2> out{t, t};
        out[0].iface.get_name = [](ggml_backend_buffer_type_t) { return "CPU_V1_Q8_AVX2"; };
        out[1].iface.get_name = [](ggml_backend_buffer_type_t) { return "CPU_V1_Q8"; };
        return out;
    }();
    return &types[vnni];
}

bool is_packed_q8(const ggml_tensor * w) {
    return w->buffer && (w->buffer->buft == packed_q8_type(true) || w->buffer->buft == packed_q8_type(false));
}

void prepare_packed_q8(ggml_tensor * node, kernel & state, int threads, std::vector<uint8_t> & scratch) {
    const auto * b = node->src[1];
    GGML_ASSERT(node->op == GGML_OP_MUL_MAT && b->type == GGML_TYPE_F32 && b->nb[0] == sizeof(float));
    const size_t copies = ggml_nrows(b) <= 6 ? threads : 1;
    scratch.resize(std::max(scratch.size(), copies * packed_q8::input_stride(b)));
    state.quantized_inputs = &scratch;
    const ggml_custom_op_params params{packed_q8::compute, GGML_N_TASKS_MAX, &state};
    node->op = GGML_OP_CUSTOM;
    std::memcpy(node->op_params, &params, sizeof(params));
}

// The context allocator skips tensors that already have storage.
ggml_backend_buffer_t alloc_weights(ggml_backend_t backend, ggml_context * ctx,
                                    ggml_tensor * const * weights, size_t count, bool vnni) {
    auto * type = packed_q8_type(vnni);
    const auto alignment = ggml_backend_buft_get_alignment(type);
    std::vector<ggml_tensor *> packed;
    size_t bytes = 0;
    for (size_t i = 0; i < count; ++i) {
        auto * w = weights[i];
        if (w->type != GGML_TYPE_Q8_0 || ggml_n_dims(w) != 2 || w->ne[1] % 32 ||
            w->view_src || !ggml_is_contiguous(w)) continue;
        packed.push_back(w);
        bytes += GGML_PAD(ggml_backend_buft_get_alloc_size(type, w), alignment);
    }
    if (packed.empty()) return ggml_backend_alloc_ctx_tensors(ctx, backend);

    ggml_backend_buffer_ptr buffer(ggml_backend_buft_alloc_buffer(type, bytes));
    if (!buffer) return nullptr;
    buffer->iface.set_tensor = packed_q8::upload;
    buffer->iface.get_tensor = nullptr;
    buffer->iface.cpy_tensor = nullptr;
    auto alloc = ggml_tallocr_new(buffer.get());
    for (auto * w : packed) {
        if (ggml_tallocr_alloc(&alloc, w) != GGML_STATUS_SUCCESS) return nullptr;
        w->extra = type;
    }
    if (!ggml_backend_alloc_ctx_tensors_from_buft_size(ctx, ggml_backend_get_default_buffer_type(backend)))
        return buffer.release();
    auto * plain = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!plain) return nullptr;
    ggml_backend_buffer_t buffers[] = {plain, buffer.release()};
    return ggml_backend_multi_buffer_alloc_buffer(buffers, 2);
}
#endif

// Blocked Q8 matrix products: each integer accumulator lane owns one output
// channel. Sum one quantization block in integers before applying its scales.
__attribute__((target("avx512f,avx512bw,avx512vnni,fma,f16c")))
static void gemm_q8(ggml_tensor * dst, kernel & state, int ith, int nth) {
    const auto * a = dst->src[0]; const auto * b = dst->src[1];
    const int64_t m = a->ne[1], n = b->ne[1], k = a->ne[0], nb = k / QK8_0;
    auto * inputs = reinterpret_cast<block_q8_0 *>(state.quantized_inputs->data());
    const auto quantize = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
    for (int64_t row = ith; row < ggml_nrows(b); row += nth) {
        const int64_t i1 = row % n, i2 = row / n % b->ne[2], i3 = row / n / b->ne[2];
        const auto * input = reinterpret_cast<const float *>(static_cast<const char *>(b->data) +
            i1 * b->nb[1] + i2 * b->nb[2] + i3 * b->nb[3]);
        quantize(input, inputs + row * nb, k);
    }
    ggml_barrier(state.pool);
    auto * packed = state.quantized_weights->data() + static_cast<size_t>(ith) * k * 16;
    auto * weight_scales = state.quantized_scales->data() + static_cast<size_t>(ith) * nb * 16;
    const int64_t tiles = (m + 15) / 16, jobs = tiles * dst->ne[2] * dst->ne[3];
    const auto zero = _mm512_setzero_si512();
    for (int64_t job = jobs * ith / nth; job < jobs * (ith + 1) / nth; ++job) {
        const int64_t first = job % tiles * 16, i2 = job / tiles % dst->ne[2], i3 = job / tiles / dst->ne[2];
        const int64_t active = std::min<int64_t>(16, m - first);
        const auto * base = static_cast<const char *>(a->data) +
            i2 / (dst->ne[2] / a->ne[2]) * a->nb[2] + i3 / (dst->ne[3] / a->ne[3]) * a->nb[3];
        for (int64_t block = 0; block < nb; ++block) for (int r = 0; r < 16; ++r) {
            const auto * w = reinterpret_cast<const block_q8_0 *>(base +
                (first + std::min<int64_t>(r, active - 1)) * a->nb[1]) + block;
            weight_scales[block * 16 + r] = _cvtsh_ss(w->d);
            for (int group = 0; group < 8; ++group)
                std::memcpy(packed + (block * 8 + group) * 64 + r * 4, w->qs + group * 4, 4);
        }
        for (int64_t column = 0; column < n; column += 4) {
            const int columns = static_cast<int>(std::min<int64_t>(4, n - column));
            const auto * input = inputs + ((i3 * b->ne[2] + i2) * n + column) * nb;
            __m512 acc[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
            for (int64_t block = 0; block < nb; ++block) {
                __m512i dots[4] = {zero, zero, zero, zero};
                for (int group = 0; group < 8; ++group) {
                    const auto weights = _mm512_loadu_si512(packed + (block * 8 + group) * 64);
                    const auto negative = _mm512_cmp_epi8_mask(weights, zero, _MM_CMPINT_LT);
                    const auto absolute = _mm512_abs_epi8(weights);
                    for (int c = 0; c < columns; ++c) {
                        int32_t bytes;
                        std::memcpy(&bytes, input[c * nb + block].qs + group * 4, 4);
                        const auto values = _mm512_set1_epi32(bytes);
                        const auto signed_values = _mm512_mask_sub_epi8(values, negative, zero, values);
                        dots[c] = _mm512_dpbusd_epi32(dots[c], absolute, signed_values);
                    }
                }
                const auto scales = _mm512_loadu_ps(weight_scales + block * 16);
                for (int c = 0; c < columns; ++c) {
                    const auto scale = _mm512_mul_ps(scales, _mm512_set1_ps(_cvtsh_ss(input[c * nb + block].d)));
                    acc[c] = _mm512_fmadd_ps(scale, _mm512_cvtepi32_ps(dots[c]), acc[c]);
                }
            }
            for (int c = 0; c < columns; ++c) {
                auto * output = reinterpret_cast<float *>(static_cast<char *>(dst->data) +
                    (column + c) * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3]);
                _mm512_mask_storeu_ps(output + first, static_cast<__mmask16>((1U << active) - 1), acc[c]);
            }
        }
    }
}

#ifdef OPTIMIZED_V1_AMX
// The tile palette of GGML's AMX matrix products (amx/mmq.cpp): tmm0-1 8 x 64 bytes, tmm2-3 16 x 32 bytes, tmm4-7
// 16 x 64 bytes. Using the same layout lets this kernel and GGML's AMX code share a thread's configuration.
struct alignas(64) amx_tile_config {
    uint8_t palette_id = 1, start_row = 0, reserved[14] = {};
    uint16_t colsb[16] = {64, 64, 32, 32, 64, 64, 64, 64};
    uint8_t rows[16] = {8, 8, 16, 16, 16, 16, 16, 16};
};

// Scale one stored integer tile into the F32 accumulators exactly as gemm_q8 does: (weight scale * activation scale) *
// sum + accumulator. The tile holds columns half * 16.. and output channels channels * 16...
__attribute__((target("avx512f,fma,f16c")))
static inline void amx_scale_tile(float * acc, const int32_t * tile, const float * weight_scales, const block_q8_0 * input,
                                  int64_t nb, int half, int channels, int columns) {
    const auto weight_scale = _mm512_loadu_ps(weight_scales);
    for (int c = half * 16; c < std::min(half * 16 + 16, columns); ++c) {
        const auto factor = _mm512_mul_ps(weight_scale, _mm512_set1_ps(_cvtsh_ss(input[c * nb].d)));
        float * out = acc + c * 32 + channels * 16;
        _mm512_store_ps(out, _mm512_fmadd_ps(factor,
            _mm512_cvtepi32_ps(_mm512_load_si512(tile + (c - half * 16) * 16)), _mm512_load_ps(out)));
    }
}

// AMX-INT8 tier of gemm_q8. It uses the same quantized activations, the same exact integer sum per 32-value block
// and the same float scaling and accumulation order, so its output equals gemm_q8 bit for bit.
// All workers first quantize the activations and pack this execution's weights: 16 rows of one Q8_0 block form one
// 8 x 64-byte tile in the VNNI layout, and their scales are stored as F32. Each job then covers 32 output channels and
// a range of columns: per block, four TDPBSSD products of 16 x 16 tiles, whose integer sums are scaled into F32
// accumulators. Packed weights are scratch of this execution only.
__attribute__((target("avx512f,avx512bw,avx512vnni,fma,f16c,amx-tile,amx-int8")))
static void gemm_q8_amx(ggml_tensor * dst, kernel & state, int ith, int nth) {
    const auto * a = dst->src[0]; const auto * b = dst->src[1];
    const int64_t m = a->ne[1], n = b->ne[1], k = a->ne[0], nb = k / QK8_0;
    const int64_t m_tiles = (m + 31) / 32 * 2, weight_batches = a->ne[2] * a->ne[3];
    auto * inputs = reinterpret_cast<block_q8_0 *>(state.quantized_inputs->data());
    const auto quantize = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
    for (int64_t row = ith; row < ggml_nrows(b); row += nth) {
        const int64_t i1 = row % n, i2 = row / n % b->ne[2], i3 = row / n / b->ne[2];
        const auto * input = reinterpret_cast<const float *>(static_cast<const char *>(b->data) +
            i1 * b->nb[1] + i2 * b->nb[2] + i3 * b->nb[3]);
        quantize(input, inputs + row * nb, k);
    }
    uint8_t * packed = state.quantized_weights->data();
    float * weight_scales = state.quantized_scales->data();
    for (int64_t job = ith; job < weight_batches * m_tiles; job += nth) {
        const int64_t tile = job % m_tiles, i2 = job / m_tiles % a->ne[2], i3 = job / m_tiles / a->ne[2];
        const auto * base = static_cast<const char *>(a->data) + i2 * a->nb[2] + i3 * a->nb[3];
        uint8_t * out = packed + job * nb * 512;
        float * scales = weight_scales + job * nb * 16;
        for (int r = 0; r < 16; ++r) {
            const auto * w = reinterpret_cast<const block_q8_0 *>(base + std::min<int64_t>(tile * 16 + r, m - 1) * a->nb[1]);
            for (int64_t block = 0; block < nb; ++block) {
                scales[block * 16 + r] = _cvtsh_ss(w[block].d);
                for (int group = 0; group < 8; ++group)
                    std::memcpy(out + block * 512 + group * 64 + r * 4, w[block].qs + group * 4, 4);
            }
        }
    }
    ggml_barrier(state.pool);

    const amx_tile_config config;
    _tile_loadconfig(&config);
    alignas(64) int32_t sums[2][4][16 * 16];  // two blocks in flight: tiles of block i are stored while block i - 1 is scaled
    alignas(64) float acc[32 * 32];  // [column][output channel]
    const int64_t pairs = m_tiles / 2, groups = (n + 31) / 32, batches = dst->ne[2] * dst->ne[3];
    // Split columns only as far as needed to give every worker several jobs; weights stay packed for all of them.
    const int64_t chunks = std::min<int64_t>(groups, std::max<int64_t>(1, (4 * nth + pairs * batches - 1) / (pairs * batches)));
    const int64_t chunk_groups = (groups + chunks - 1) / chunks, jobs = pairs * chunks * batches;
    const size_t stride = static_cast<size_t>(nb) * sizeof(block_q8_0);
    for (int64_t job = jobs * ith / nth; job < jobs * (ith + 1) / nth; ++job) {
        const int64_t pair = job % pairs, chunk = job / pairs % chunks, batch = job / pairs / chunks;
        const int64_t i2 = batch % dst->ne[2], i3 = batch / dst->ne[2];
        const int64_t wb = i2 / (dst->ne[2] / a->ne[2]) + i3 / (dst->ne[3] / a->ne[3]) * a->ne[2];
        const uint8_t * w0 = packed + (wb * m_tiles + pair * 2) * nb * 512;
        const uint8_t * w1 = w0 + nb * 512;
        const float * s[2] = {weight_scales + (wb * m_tiles + pair * 2) * nb * 16, weight_scales + (wb * m_tiles + pair * 2 + 1) * nb * 16};
        const int64_t first = pair * 32, active = std::min<int64_t>(32, m - first);
        const __mmask16 masks[2] = {
            static_cast<__mmask16>(active >= 16 ? 0xffff : (1U << active) - 1),
            static_cast<__mmask16>(active <= 16 ? 0 : active >= 32 ? 0xffff : (1U << (active - 16)) - 1)};
        const int64_t end = std::min<int64_t>(n, (chunk + 1) * chunk_groups * 32);
        for (int64_t column = chunk * chunk_groups * 32; column < end; column += 32) {
            const int columns = static_cast<int>(std::min<int64_t>(32, n - column));
            const auto * input = inputs + ((i3 * b->ne[2] + i2) * n + column) * nb;
            for (int i = 0; i < 32 * 32; i += 16) _mm512_store_ps(acc + i, _mm512_setzero_ps());
            const auto scale = [&](const int32_t * tile, int half, int channels, int64_t block) {
                amx_scale_tile(acc, tile, s[channels] + block * 16, input + block, nb, half, channels, columns);
            };
            int current = 0;
            for (int64_t block = 0; block < nb; ++block, current ^= 1) {
                // Rows past the last column read the plan's padding or the next batch; they are never stored.
                const int previous = current ^ 1;
                _tile_loadd(0, w0 + block * 512, 64);
                _tile_zero(4);
                _tile_loadd(2, input[block].qs, stride);
                if (block) scale(sums[previous][0], 0, 0, block - 1);
                _tile_dpbssd(4, 2, 0);
                _tile_stored(4, sums[current][0], 64);
                _tile_zero(5);
                _tile_loadd(3, input[16 * nb + block].qs, stride);
                if (block) scale(sums[previous][1], 1, 0, block - 1);
                _tile_dpbssd(5, 3, 0);
                _tile_stored(5, sums[current][1], 64);
                _tile_loadd(1, w1 + block * 512, 64);
                _tile_zero(6);
                if (block) scale(sums[previous][2], 0, 1, block - 1);
                _tile_dpbssd(6, 2, 1);
                _tile_stored(6, sums[current][2], 64);
                _tile_zero(7);
                if (block) scale(sums[previous][3], 1, 1, block - 1);
                _tile_dpbssd(7, 3, 1);
                _tile_stored(7, sums[current][3], 64);
            }
            const int last = current ^ 1;
            scale(sums[last][0], 0, 0, nb - 1);
            scale(sums[last][1], 1, 0, nb - 1);
            scale(sums[last][2], 0, 1, nb - 1);
            scale(sums[last][3], 1, 1, nb - 1);
            for (int c = 0; c < columns; ++c) {
                auto * output = reinterpret_cast<float *>(static_cast<char *>(dst->data) +
                    (column + c) * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3]) + first;
                _mm512_mask_storeu_ps(output, masks[0], _mm512_load_ps(acc + c * 32));
                if (masks[1]) _mm512_mask_storeu_ps(output + 16, masks[1], _mm512_load_ps(acc + c * 32 + 16));
            }
        }
    }
}
#endif

// Pair-packed weights make each BF16 dot-product lane one output channel.
// Activations use GGML's conversion once per execution, shared across workers.
// The input scratch is shared by serialized operations in a prepared plan.
__attribute__((target("avx512f,avx512bf16")))
static void gemm_bf16(ggml_tensor * dst, kernel & state, int ith, int nth) {
    const auto * a = dst->src[0]; const auto * b = dst->src[1];
    const int64_t m = a->ne[1], n = b->ne[1], k = a->ne[0], depth = (k + 1) / 2 * 2;
    auto * inputs = state.bf16_inputs->data();
    for (int64_t row = ith; row < ggml_nrows(b); row += nth) {
        const int64_t col = row % n, i2 = row / n % b->ne[2], i3 = row / n / b->ne[2];
        const auto * source = reinterpret_cast<const float *>(reinterpret_cast<const char *>(b->data) +
            col * b->nb[1] + i2 * b->nb[2] + i3 * b->nb[3]);
        ggml_fp32_to_bf16_row(source, inputs + row * depth, k);
        if (depth != k) inputs[row * depth + k].bits = 0;
    }
    ggml_barrier(state.pool);
    if (n == 1) {
        const int64_t blocks = (m + 3) / 4, jobs = blocks * dst->ne[2] * dst->ne[3];
        for (int64_t job = jobs * ith / nth; job < jobs * (ith + 1) / nth; ++job) {
            const int64_t first = job % blocks * 4, i2 = job / blocks % dst->ne[2], i3 = job / blocks / dst->ne[2];
            const auto * base = reinterpret_cast<const char *>(a->data) +
                i2 / (dst->ne[2] / a->ne[2]) * a->nb[2] + i3 / (dst->ne[3] / a->ne[3]) * a->nb[3];
            const auto * input = inputs + (i3 * b->ne[2] + i2) * depth;
            const int64_t active = std::min<int64_t>(4, m - first);
            const ggml_bf16_t * rows[4];
            for (int r = 0; r < 4; ++r) rows[r] = reinterpret_cast<const ggml_bf16_t *>(
                base + (first + std::min<int64_t>(r, active - 1)) * a->nb[1]);
            __m512 low[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
            __m512 high[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
            int64_t p = 0;
            for (; p + 64 <= k; p += 64) {
                const auto x0 = (__m512bh)_mm512_loadu_si512(input + p);
                const auto x1 = (__m512bh)_mm512_loadu_si512(input + p + 32);
                for (int r = 0; r < 4; ++r) {
                    low[r] = _mm512_dpbf16_ps(low[r], (__m512bh)_mm512_loadu_si512(rows[r] + p), x0);
                    high[r] = _mm512_dpbf16_ps(high[r], (__m512bh)_mm512_loadu_si512(rows[r] + p + 32), x1);
                }
            }
            auto * out = reinterpret_cast<float *>(reinterpret_cast<char *>(dst->data) + i2 * dst->nb[2] + i3 * dst->nb[3]);
            for (int64_t r = 0; r < active; ++r) {
                double sum = static_cast<double>(_mm512_reduce_add_ps(low[r])) + _mm512_reduce_add_ps(high[r]);
                for (int64_t tail = p; tail < k; ++tail)
                    sum += static_cast<double>(ggml_bf16_to_fp32(rows[r][tail]) * ggml_bf16_to_fp32(input[tail]));
                out[first + r] = static_cast<float>(sum);
            }
        }
        return;
    }
    const int64_t blocks = (m + 15) / 16, batches = dst->ne[2] * dst->ne[3];
    const int64_t splits = std::min<int64_t>((n + 5) / 6, (nth + blocks * batches - 1) / (blocks * batches));
    const int64_t span = (n + splits - 1) / splits;
    auto * panel = state.bf16_weights.data() + static_cast<size_t>(ith) * depth * 16;
    for (int64_t job = ith; job < blocks * splits * batches; job += nth) {
        int64_t q = job;
        const int64_t first = q % blocks * 16; q /= blocks;
        const int64_t start = q % splits * span; q /= splits;
        const int64_t i2 = q % dst->ne[2], i3 = q / dst->ne[2];
        const auto * ap = reinterpret_cast<const char *>(a->data) +
            i2 / (dst->ne[2] / a->ne[2]) * a->nb[2] + i3 / (dst->ne[3] / a->ne[3]) * a->nb[3];
        const int64_t active = std::min<int64_t>(16, m - first);
        for (int64_t p = 0; p < depth; p += 2) for (int r = 0; r < 16; ++r) {
            const auto * source = reinterpret_cast<const ggml_bf16_t *>(ap + (first + std::min<int64_t>(r, active - 1)) * a->nb[1]);
            panel[p * 16 + r * 2].bits = r < active ? source[p].bits : 0;
            panel[p * 16 + r * 2 + 1].bits = r < active && p + 1 < k ? source[p + 1].bits : 0;
        }
        for (int64_t col = start; col < std::min(n, start + span); col += 6) {
            const int64_t count = std::min<int64_t>(6, std::min(n, start + span) - col);
            __m512 sums[6] = {};
            for (int64_t p = 0; p < depth; p += 2) {
                const auto weights = (__m512bh)_mm512_loadu_si512(panel + p * 16);
                for (int j = 0; j < 6; ++j) {
                    uint32_t pair;
                    const int64_t row = (i3 * b->ne[2] + i2) * n + col + std::min<int64_t>(j, count - 1);
                    std::memcpy(&pair, inputs + row * depth + p, sizeof(pair));
                    sums[j] = _mm512_dpbf16_ps(sums[j], weights, (__m512bh)_mm512_set1_epi32(pair));
                }
            }
            for (int64_t j = 0; j < count; ++j) {
                auto * out = reinterpret_cast<float *>(reinterpret_cast<char *>(dst->data) +
                    (col + j) * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3]) + first;
                _mm512_mask_storeu_ps(out, (__mmask16)((1u << active) - 1), sums[j]);
            }
        }
    }
}

// Reduction widths not divisible by 16 miss native SGEMM's fast path.
// Packed panels preserve native FP16 input rounding.
__attribute__((target("avx512f,f16c,fma")))
static void gemm_f16(ggml_tensor * dst, kernel & state, int ith, int nth) {
    const auto * a = dst->src[0]; const auto * b = dst->src[1];
    const int64_t m = a->ne[1], n = b->ne[1], depth = a->ne[0];
    auto * inputs = state.rounded_inputs->data();
    for (int64_t row = ith; row < ggml_nrows(b); row += nth) {
        if (b->type == GGML_TYPE_F16)
            ggml_fp16_to_fp32_row(static_cast<const ggml_fp16_t *>(b->data) + row * depth, inputs + row * depth, depth);
        else {
            auto * halves = state.fp16_inputs.data() + ith * depth;
            ggml_fp32_to_fp16_row(static_cast<const float *>(b->data) + row * depth, halves, depth);
            ggml_fp16_to_fp32_row(halves, inputs + row * depth, depth);
        }
    }
    ggml_barrier(state.pool);
    const int64_t blocks = (m + 15) / 16, batches = dst->ne[2] * dst->ne[3];
    const int64_t splits = std::min<int64_t>((n + 11) / 12, (nth + blocks * batches - 1) / (blocks * batches));
    const int64_t span = (n + splits - 1) / splits;
    auto * panel = state.fp16_weights.data() + static_cast<size_t>(ith) * std::min<int64_t>(depth, 256) * 16;
    for (int64_t job = ith; job < blocks * splits * batches; job += nth) {
        int64_t q = job;
        const int64_t first = q % blocks * 16; q /= blocks;
        const int64_t start = q % splits * span; q /= splits;
        const int64_t i2 = q % dst->ne[2], i3 = q / dst->ne[2];
        const auto * ap = reinterpret_cast<const char *>(a->data) +
            i2 / (dst->ne[2] / a->ne[2]) * a->nb[2] + i3 / (dst->ne[3] / a->ne[3]) * a->nb[3];
        const int64_t active = std::min<int64_t>(16, m - first);
        for (int64_t offset = 0; offset < depth; offset += 256) {
            const int64_t size = std::min<int64_t>(256, depth - offset);
            for (int r = 0; r < 16; ++r) {
                const auto * source = reinterpret_cast<const ggml_fp16_t *>(ap + (first + std::min<int64_t>(r, active - 1)) * a->nb[1]);
                for (int64_t p = 0; p < size; ++p) panel[p * 16 + r] = r < active ? source[offset + p] : ggml_fp16_t{};
            }
            for (int64_t col = start; col < std::min(n, start + span); col += 12) {
                const int64_t count = std::min<int64_t>(12, std::min(n, start + span) - col);
                __m512 sums[12] = {};
                if (offset) for (int64_t j = 0; j < count; ++j) {
                    const auto * out = reinterpret_cast<const float *>(reinterpret_cast<const char *>(dst->data) +
                        (col + j) * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3]) + first;
                    sums[j] = _mm512_maskz_loadu_ps((__mmask16)((1u << active) - 1), out);
                }
                for (int64_t p = 0; p < size; ++p) {
                    const auto weights = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(panel + p * 16)));
                    for (int j = 0; j < 12; ++j) {
                        const int64_t row = (i3 * b->ne[2] + i2) * n + col + std::min<int64_t>(j, count - 1);
                        sums[j] = _mm512_fmadd_ps(weights, _mm512_set1_ps(inputs[row * depth + offset + p]), sums[j]);
                    }
                }
                for (int64_t j = 0; j < count; ++j) {
                    auto * out = reinterpret_cast<float *>(reinterpret_cast<char *>(dst->data) +
                        (col + j) * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3]) + first;
                    _mm512_mask_storeu_ps(out, (__mmask16)((1u << active) - 1), sums[j]);
                }
            }
        }
    }
}

#if defined(GGML_USE_LLAMAFILE) && defined(__AVX512F__)
static constexpr int native_f32_lanes = 16;
#elif defined(GGML_USE_LLAMAFILE) && (defined(__AVX__) || defined(__AVX2__))
static constexpr int native_f32_lanes = 8;
#else
static constexpr int native_f32_lanes = 0;
#endif

// Row counts not divisible by four use ggml_vec_dot_f32 rounding.
// The 2x3 tile requires 24 accumulator registers, so keep it on AVX-512.
// Share each pair of input rows across three columns while retaining GGML's
// four independent partial sums and native horizontal reduction per output.
#if defined(__AVX512F__)
static inline void dot_tile_2x3(float * out, size_t stride, const char * a, size_t as,
                         const char * b, size_t bs, int64_t depth) {
    GGML_F32_VEC sums[3][2][GGML_F32_ARR] = {};
    for (int64_t k = 0; k < depth; k += GGML_F32_STEP) {
        for (int g = 0; g < GGML_F32_ARR; ++g) {
            const auto offset = k + g * GGML_F32_EPR;
            const auto x = GGML_F32_VEC_LOAD(reinterpret_cast<const float *>(a) + offset);
            const auto y = GGML_F32_VEC_LOAD(reinterpret_cast<const float *>(a + as) + offset);
            for (int j = 0; j < 3; ++j) {
                const auto v = GGML_F32_VEC_LOAD(reinterpret_cast<const float *>(b + j * bs) + offset);
                sums[j][0][g] = GGML_F32_VEC_FMA(sums[j][0][g], x, v);
                sums[j][1][g] = GGML_F32_VEC_FMA(sums[j][1][g], y, v);
            }
        }
    }
    for (int j = 0; j < 3; ++j) {
        for (int r = 0; r < 2; ++r) {
            GGML_F32_VEC_REDUCE(out[j * stride + r], sums[j][r]);
        }
    }
}

static void dot_tile_4x6(ggml_tensor * dst, int64_t im, int64_t col, int64_t i2, int64_t i3,
                         const char * ap, const char * bp) {
    const auto * a = dst->src[0];
    const auto * b = dst->src[1];
    auto * out = reinterpret_cast<float *>(static_cast<char *>(dst->data) +
        col * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3]) + im;
    const size_t stride = dst->nb[1] / sizeof(float);
    for (int j = 0; j < 6; j += 3)
        for (int r = 0; r < 4; r += 2)
            dot_tile_2x3(out + j * stride + r, stride, ap + (im + r) * a->nb[1], a->nb[1],
                         bp + (col + j) * b->nb[1], b->nb[1], a->ne[0]);
}
#define DOT_TILE(W) \
    if (W == 16 && m % 4 != 0 && rows == 4 && cols == 6 && depth % GGML_F32_STEP == 0) { \
        dot_tile_4x6(dst, im, col, i2, i3, ap, bp); \
        continue; \
    }
#else
#define DOT_TILE(W)
#endif

// Vectorize the reduction dimension, retaining independent F32 partial sums.
// Output tiles reuse input vectors without changing the native reduction tree.
// Two AVX2 halves preserve a native 16-lane reduction when AVX2 is selected.
#define GEMM(NAME, ATTR, V, W, LOAD, FMA, ADD, REDUCE) \
ATTR static void NAME(ggml_tensor * dst, kernel &, int ith, int nth) { \
    const auto * a = dst->src[0]; const auto * b = dst->src[1]; \
    const int64_t m = a->ne[1], n = b->ne[1], depth = a->ne[0]; \
    const int64_t mb = (m + 3) / 4, nb = (n + 5) / 6; \
    constexpr int groups = native_f32_lanes > W ? native_f32_lanes / W : 1; \
    const bool sgemm = native_f32_lanes != 0 && n >= 2 && m % 4 == 0 && \
        depth % (W * groups) == 0 && ggml_is_contiguous(b); \
    const int64_t total = mb * nb * dst->ne[2] * dst->ne[3]; \
    for (int64_t job = total * ith / nth; job < total * (ith + 1) / nth; ++job) { \
        int64_t q = job; const int64_t col = q % nb * 6; q /= nb; \
        const int64_t im = q % mb * 4; q /= mb; \
        const int64_t i2 = q % dst->ne[2], i3 = q / dst->ne[2]; \
        const auto * ap = reinterpret_cast<const char *>(a->data) + \
            i2 / (dst->ne[2] / a->ne[2]) * a->nb[2] + i3 / (dst->ne[3] / a->ne[3]) * a->nb[3]; \
        const auto * bp = reinterpret_cast<const char *>(b->data) + i2 * b->nb[2] + i3 * b->nb[3]; \
        const int rows = std::min<int64_t>(4, m - im), cols = std::min<int64_t>(6, n - col); \
        if (sgemm) { \
            V sums[6][4][groups] = {}; \
            for (int64_t k = 0; k < depth; k += W * groups) { \
                _Pragma("GCC unroll 2") \
                for (int g = 0; g < groups; ++g) { \
                    V av[4]; \
                    for (int r = 0; r < 4; ++r) av[r] = LOAD(reinterpret_cast<const float *>(ap + (im + r) * a->nb[1]) + k + g * W); \
                    _Pragma("GCC unroll 6") \
                    for (int j = 0; j < 6; ++j) { \
                        const V bv = LOAD(reinterpret_cast<const float *>(bp + (col + std::min(j, cols - 1)) * b->nb[1]) + k + g * W); \
                        _Pragma("GCC unroll 4") \
                        for (int r = 0; r < 4; ++r) sums[j][r][g] = FMA(av[r], bv, sums[j][r][g]); \
                    } \
                } \
            } \
            _Pragma("GCC unroll 6") \
            for (int j = 0; j < 6; ++j) if (j < cols) { \
                auto * out = reinterpret_cast<float *>(reinterpret_cast<char *>(dst->data) + (col + j) * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3]); \
                _Pragma("GCC unroll 4") \
                for (int r = 0; r < 4; ++r) { \
                    V sum = sums[j][r][0]; \
                    if constexpr (groups == 2) sum = ADD(sums[j][r][1], sum); \
                    out[im + r] = REDUCE(sum); \
                } \
            } \
        } else { \
            DOT_TILE(W) \
            for (int j = 0; j < cols; ++j) { \
                auto * out = reinterpret_cast<float *>(reinterpret_cast<char *>(dst->data) + (col + j) * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3]); \
                const auto * rhs = reinterpret_cast<const float *>(bp + (col + j) * b->nb[1]); \
                for (int r = 0; r < rows; ++r) ggml_vec_dot_f32(depth, out + im + r, 0, reinterpret_cast<const float *>(ap + (im + r) * a->nb[1]), 0, rhs, 0, 1); \
            } \
        } \
    } \
}
AVX2 static float reduce_f32_avx2(__m256 x) {
    __m128 v = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    v = _mm_add_ps(v, _mm_movehl_ps(v, v));
    return _mm_cvtss_f32(_mm_add_ss(v, _mm_movehdup_ps(v)));
}
GEMM(gemm_avx2, AVX2, __m256, 8, _mm256_loadu_ps, _mm256_fmadd_ps, _mm256_add_ps, reduce_f32_avx2)
GEMM(gemm_avx512, AVX512, __m512, 16, _mm512_loadu_ps, _mm512_fmadd_ps, _mm512_add_ps, _mm512_reduce_add_ps)
#undef GEMM

#undef DOT_TILE

// Transpose four rows and four coefficients in registers.
// Blocked stores avoid revisiting each cache line for every output channel.
AVX2 static void pack_f32_panels(float * packed, const char * source, size_t stride,
                                 int64_t rows, int64_t depth, int lanes, int ith, int nth) {
    const int64_t panels = (rows + lanes - 1) / lanes;
    for (int64_t panel = ith; panel < panels; panel += nth) {
        for (int r = 0; r < lanes; r += 4) {
            const float * input[4];
            for (int j = 0; j < 4; ++j)
                input[j] = panel * lanes + r + j < rows
                    ? reinterpret_cast<const float *>(source + (panel * lanes + r + j) * stride) : nullptr;
            int64_t k = 0;
            for (; k + 4 <= depth; k += 4) {
                auto a = input[0] ? _mm_loadu_ps(input[0] + k) : _mm_setzero_ps();
                auto b = input[1] ? _mm_loadu_ps(input[1] + k) : _mm_setzero_ps();
                auto c = input[2] ? _mm_loadu_ps(input[2] + k) : _mm_setzero_ps();
                auto d = input[3] ? _mm_loadu_ps(input[3] + k) : _mm_setzero_ps();
                _MM_TRANSPOSE4_PS(a, b, c, d);
                auto * out = packed + (panel * depth + k) * lanes + r;
                _mm_storeu_ps(out, a); _mm_storeu_ps(out + lanes, b);
                _mm_storeu_ps(out + 2 * lanes, c); _mm_storeu_ps(out + 3 * lanes, d);
            }
            for (; k < depth; ++k)
                for (int j = 0; j < 4; ++j)
                    packed[(panel * depth + k) * lanes + r + j] = input[j] ? input[j][k] : 0.f;
        }
    }
}

// Short reductions spend a substantial fraction of their time horizontally
// reducing scalar outputs. Pack output-channel panels instead and reuse each
// loaded panel for up to twelve columns. Refresh weights on every execution, including
// mutable weights; the prepared plan owns only scratch, not a value cache.
#define PANEL_CASE(NAME, N) case N: NAME##_tile<Accumulate, N>(output, dst->nb[1], input, b->nb[1], weights, depth); break;
#define PANEL_GEMM(NAME, ATTR, V, W, ColumnsPerTile, ZERO, LOAD, SET, FMA, ADD, STORE) \
template<bool Accumulate, int Columns> ATTR static void NAME##_tile( \
    float * output, size_t output_stride, const char * input, size_t input_stride, \
    const float * packed, int64_t depth) { \
    V sums[Columns]; \
    _Pragma("GCC unroll 12") \
    for (int j = 0; j < Columns; ++j) sums[j] = ZERO(); \
    for (int64_t k = 0; k < depth; ++k) { \
        const V weights = LOAD(packed + k * W); \
        _Pragma("GCC unroll 12") \
        for (int j = 0; j < Columns; ++j) \
            sums[j] = FMA(weights, SET(*reinterpret_cast<const float *>(input + j * input_stride + k * sizeof(float))), sums[j]); \
    } \
    _Pragma("GCC unroll 12") \
    for (int j = 0; j < Columns; ++j) { \
        auto * out = reinterpret_cast<float *>(reinterpret_cast<char *>(output) + j * output_stride); \
        if constexpr (Accumulate) STORE(out, ADD(LOAD(out), sums[j])); \
        else STORE(out, sums[j]); \
    } \
} \
template<bool Accumulate = false> ATTR static void NAME(ggml_tensor * dst, kernel & state, int ith, int nth) { \
    const auto * a = dst->src[0]; const auto * b = dst->src[1]; \
    const int64_t m = a->ne[1], n = b->ne[1], depth = a->ne[0], panels = m / W; \
    auto * packed = reinterpret_cast<float *>(GGML_PAD(reinterpret_cast<uintptr_t>(state.weights.data()), 64)); \
    pack_f32_panels(packed, static_cast<const char *>(a->data), a->nb[1], m, depth, W, ith, nth); \
    ggml_barrier(state.pool); \
    const int64_t columns = panels * ((n + ColumnsPerTile - 1) / ColumnsPerTile) >= nth ? ColumnsPerTile : 6; \
    const int64_t blocks = (n + columns - 1) / columns, total = panels * blocks * dst->ne[2] * dst->ne[3]; \
    for (int64_t job = total * ith / nth; job < total * (ith + 1) / nth; ++job) { \
        int64_t q = job; const int64_t col = q % blocks * columns; q /= blocks; \
        const int64_t panel = q % panels; q /= panels; \
        const int64_t i2 = q % dst->ne[2], i3 = q / dst->ne[2]; \
        const auto * input = static_cast<const char *>(b->data) + col * b->nb[1] + i2 * b->nb[2] + i3 * b->nb[3]; \
        auto * output = reinterpret_cast<float *>(static_cast<char *>(dst->data) + col * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3]) + panel * W; \
        const auto * weights = packed + panel * depth * W; \
        switch (std::min<int64_t>(columns, n - col)) { \
            PANEL_CASE(NAME, 1) PANEL_CASE(NAME, 2) PANEL_CASE(NAME, 3) PANEL_CASE(NAME, 4) \
            PANEL_CASE(NAME, 5) PANEL_CASE(NAME, 6) PANEL_CASE(NAME, 7) PANEL_CASE(NAME, 8) \
            PANEL_CASE(NAME, 9) PANEL_CASE(NAME, 10) PANEL_CASE(NAME, 11) PANEL_CASE(NAME, 12) \
        } \
    } \
}
PANEL_GEMM(panel_gemm_avx2, AVX2, __m256, 8, 6, _mm256_setzero_ps, _mm256_loadu_ps, _mm256_set1_ps,
    _mm256_fmadd_ps, _mm256_add_ps, _mm256_storeu_ps)
PANEL_GEMM(panel_gemm_avx512, AVX512, __m512, 16, 12, _mm512_setzero_ps, _mm512_loadu_ps, _mm512_set1_ps,
    _mm512_fmadd_ps, _mm512_add_ps, _mm512_storeu_ps)
#undef PANEL_GEMM
#undef PANEL_CASE

#define CONV(NAME, ATTR, V, W, ZERO, LOAD, SET, FMA, STORE) \
ATTR static void NAME(ggml_tensor * dst, const kernel & state, int ith, int nth) { \
    const auto * weights = dst->src[0]; const auto * input = dst->src[1]; \
    const bool dw = state.op == GGML_OP_CONV_2D_DW; \
    const int64_t kw = weights->ne[0], kh = weights->ne[1], ic = input->ne[2], oc = dst->ne[2]; \
    const int64_t iw = input->ne[0], ih = input->ne[1], ow = dst->ne[0], oh = dst->ne[1]; \
    const int sx = state.params[0], sy = state.params[1], px = state.params[2], py = state.params[3]; \
    const int dx = state.params[4], dy = state.params[5]; \
    const int64_t channel_tile = dw ? 1 : 4, blocks = (oc + channel_tile - 1) / channel_tile; \
    const auto * src = static_cast<const float *>(input->data); \
    const auto * w = static_cast<const float *>(weights->data); \
    auto * out = static_cast<float *>(dst->data); \
    const int64_t jobs = dst->ne[3] * blocks; \
    for (int64_t job = jobs * ith / nth; job < jobs * (ith + 1) / nth; ++job) { \
        const int64_t co = job % blocks * channel_tile, batch = job / blocks; \
        for (int64_t y = 0; y < oh; ++y) for (int64_t x = 0; x < ow; x += W) { \
        const int64_t active = std::min(channel_tile, oc - co), lanes = std::min<int64_t>(W, ow - x); \
        V accum[4] = {ZERO(), ZERO(), ZERO(), ZERO()}; \
        for (int64_t ci = dw ? co : 0; ci < (dw ? co + 1 : ic); ++ci) \
            for (int64_t ky = 0; ky < kh; ++ky) { \
                const int64_t iy = y * sy + ky * dy - py; \
                if (iy < 0 || iy >= ih) continue; \
                for (int64_t kx = 0; kx < kw; ++kx) { \
                    const int64_t ix = x * sx + kx * dx - px; \
                    const auto * row = src + (batch * ic + ci) * iw * ih + iy * iw; \
                    V values; \
                    if (sx == 1 && ix >= 0 && ix + W <= iw) values = LOAD(row + ix); \
                    else { alignas(64) float tail[W] = {}; \
                        for (int64_t lane = 0; lane < lanes; ++lane) { \
                            const int64_t pos = ix + lane * sx; if (pos >= 0 && pos < iw) tail[lane] = row[pos]; \
                        } values = LOAD(tail); \
                    } \
                    for (int64_t c = 0; c < active; ++c) { \
                        const int64_t offset = dw ? ((co + c) * kh + ky) * kw + kx : \
                            (((co + c) * ic + ci) * kh + ky) * kw + kx; \
                        accum[c] = FMA(values, SET(w[offset]), accum[c]); \
                    } \
                } \
            } \
        for (int64_t c = 0; c < active; ++c) { \
            auto * target = out + ((batch * oc + co + c) * oh + y) * ow + x; \
            if (lanes == W) STORE(target, accum[c]); \
            else { alignas(64) float tail[W]; STORE(tail, accum[c]); std::memcpy(target, tail, lanes * sizeof(float)); } \
        } \
        } \
    } \
}
CONV(conv_avx2, AVX2, __m256, 8, _mm256_setzero_ps, _mm256_loadu_ps, _mm256_set1_ps, _mm256_fmadd_ps, _mm256_storeu_ps)
CONV(conv_avx512, AVX512, __m512, 16, _mm512_setzero_ps, _mm512_loadu_ps, _mm512_set1_ps, _mm512_fmadd_ps, _mm512_storeu_ps)
#undef CONV

// High-reduction convolutions pack one six-position patch tile per worker and
// reuse it over output-channel blocks. The weight panel is refreshed in parallel
// once per execution, then shared read-only. This avoids re-gathering each patch
// for every output channel and never creates the complete im2col matrix.
#define PACKED_CONV(NAME, ATTR, V, W, ZERO, LOAD, SET, FMA, STORE) \
ATTR static void NAME(ggml_tensor * dst, kernel & state, int ith, int nth) { \
    const auto * w = dst->src[0]; const auto * x = dst->src[1]; \
    const int64_t kw = w->ne[0], kh = w->ne[1], ic = w->ne[2], oc = w->ne[3], depth = kw * kh * ic; \
    const int64_t iw = x->ne[0], ih = x->ne[1], ow = dst->ne[0], oh = dst->ne[1], positions = ow * oh; \
    const int64_t blocks = (oc + W - 1) / W, tiles = (positions + 5) / 6; \
    const auto * source_w = static_cast<const float *>(w->data); \
    for (int64_t block = ith; block < blocks; block += nth) \
        for (int64_t r = 0; r < W; ++r) for (int64_t k = 0; k < depth; ++k) \
            state.weights[(block * depth + k) * W + r] = block * W + r < oc ? source_w[(block * W + r) * depth + k] : 0.0f; \
    ggml_barrier(state.pool); \
    auto * patch = state.packing.data() + static_cast<size_t>(ith) * depth * 6; \
    auto * output = static_cast<float *>(dst->data); \
    const auto * input = static_cast<const float *>(x->data); \
    const int64_t jobs = dst->ne[3] * tiles; \
    for (int64_t job = jobs * ith / nth; job < jobs * (ith + 1) / nth; ++job) { \
        const int64_t batch = job / tiles, start = job % tiles * 6, count = std::min<int64_t>(6, positions - start); \
        for (int j = 0; j < 6; ++j) { \
            const int64_t pos = start + std::min<int64_t>(j, count - 1), ox = pos % ow, oy = pos / ow; \
            for (int64_t ci = 0; ci < ic; ++ci) for (int64_t ky = 0; ky < kh; ++ky) for (int64_t kx = 0; kx < kw; ++kx) { \
                const int64_t iy = oy * state.params[1] + ky * state.params[5] - state.params[3]; \
                const int64_t ix = ox * state.params[0] + kx * state.params[4] - state.params[2]; \
                patch[j * depth + (ci * kh + ky) * kw + kx] = iy >= 0 && iy < ih && ix >= 0 && ix < iw \
                    ? input[((batch * ic + ci) * ih + iy) * iw + ix] : 0.0f; \
            } \
        } \
        for (int64_t block = 0; block < blocks; ++block) { \
            V r0 = ZERO(), r1 = ZERO(), r2 = ZERO(), r3 = ZERO(), r4 = ZERO(), r5 = ZERO(); \
            for (int64_t k = 0; k < depth; ++k) { \
                const V weights = LOAD(state.weights.data() + (block * depth + k) * W); \
                r0 = FMA(weights, SET(patch[k]), r0); r1 = FMA(weights, SET(patch[depth + k]), r1); \
                r2 = FMA(weights, SET(patch[2 * depth + k]), r2); r3 = FMA(weights, SET(patch[3 * depth + k]), r3); \
                r4 = FMA(weights, SET(patch[4 * depth + k]), r4); r5 = FMA(weights, SET(patch[5 * depth + k]), r5); \
            } \
            const V accum[6] = {r0, r1, r2, r3, r4, r5}; \
            for (int64_t j = 0; j < count; ++j) { \
                alignas(64) float values[W]; STORE(values, accum[j]); \
                for (int64_t r = 0; r < std::min<int64_t>(W, oc - block * W); ++r) \
                    output[(batch * oc + block * W + r) * positions + start + j] = values[r]; \
            } \
        } \
    } \
}
PACKED_CONV(packed_conv_avx2, AVX2, __m256, 8, _mm256_setzero_ps, _mm256_loadu_ps, _mm256_set1_ps, _mm256_fmadd_ps, _mm256_storeu_ps)
PACKED_CONV(packed_conv_avx512, AVX512, __m512, 16, _mm512_setzero_ps, _mm512_loadu_ps, _mm512_set1_ps, _mm512_fmadd_ps, _mm512_storeu_ps)
#undef PACKED_CONV

// Output-channel panels reuse each input across six output positions. A tap's
// channel reduction is completed before adding overlapping contributions.
#define CONV_TRANSPOSE(NAME, ATTR, V, W, ZERO, LOAD, SET, FMA, ADD, STORE) \
ATTR static void NAME(ggml_tensor * dst, kernel & state, int ith, int nth) { \
    const auto * w = dst->src[0]; const auto * x = dst->src[1]; \
    const int64_t kw = w->ne[0], oc = w->ne[1], ic = w->ne[2], width = x->ne[0], out_width = dst->ne[0]; \
    const int64_t blocks = (oc + W - 1) / W, stride = state.params[0]; \
    for (int64_t job = ith; job < kw * blocks; job += nth) { \
        const int64_t tap = job / blocks, first = job % blocks * W; \
        for (int64_t ci = 0; ci < ic; ++ci) for (int r = 0; r < W; ++r) { \
            float value = 0; \
            if (first + r < oc) { \
                const int64_t index = (ci * oc + first + r) * kw + tap; \
                value = w->type == GGML_TYPE_F32 ? static_cast<const float *>(w->data)[index] : \
                    GGML_COMPUTE_FP16_TO_FP32(static_cast<const ggml_fp16_t *>(w->data)[index]); \
            } \
            state.weights[(job * ic + ci) * W + r] = value; \
        } \
    } \
    for (int64_t ci = ith; ci < ic; ci += nth) { \
        const auto * input = reinterpret_cast<const float *>(static_cast<const char *>(x->data) + ci * x->nb[1]); \
        if (w->type == GGML_TYPE_F16) { \
            ggml_fp32_to_fp16_row(input, state.fp16_inputs.data() + ci * width, width); \
            ggml_fp16_to_fp32_row(state.fp16_inputs.data() + ci * width, state.inputs.data() + ci * width, width); \
        } else std::memcpy(state.inputs.data() + ci * width, input, width * sizeof(float)); \
    } \
    ggml_barrier(state.pool); \
    const int64_t tiles = ((out_width + stride - 1) / stride + 5) / 6, jobs = blocks * stride * tiles; \
    for (int64_t job = jobs * ith / nth; job < jobs * (ith + 1) / nth; ++job) { \
        const int64_t block = job / tiles / stride, phase = job / tiles % stride, start = job % tiles * 6; \
        const int64_t count = std::min<int64_t>(6, (out_width - phase + stride - 1) / stride - start); \
        if (count <= 0) continue; \
        V total[6] = {ZERO(), ZERO(), ZERO(), ZERO(), ZERO(), ZERO()}; \
        for (int64_t tap = kw - 1; tap >= 0; --tap) { \
            if (tap % stride != phase) continue; \
            int64_t positions[6]; bool valid[6]; bool any = false; \
            for (int j = 0; j < 6; ++j) { \
                const int64_t offset = phase + (start + std::min<int64_t>(j, count - 1)) * stride - tap; \
                valid[j] = offset >= 0 && offset % stride == 0 && offset / stride < width; \
                positions[j] = valid[j] ? offset / stride : 0; any |= valid[j]; \
            } \
            if (!any) continue; \
            V sums[6] = {ZERO(), ZERO(), ZERO(), ZERO(), ZERO(), ZERO()}; \
            for (int64_t ci = 0; ci < ic; ++ci) { \
                const V weights = LOAD(state.weights.data() + ((tap * blocks + block) * ic + ci) * W); \
                for (int j = 0; j < 6; ++j) \
                    sums[j] = FMA(weights, SET(valid[j] ? state.inputs[ci * width + positions[j]] : 0.0f), sums[j]); \
            } \
            for (int j = 0; j < 6; ++j) total[j] = ADD(total[j], sums[j]); \
        } \
        auto * output = static_cast<float *>(dst->data); \
        for (int64_t j = 0; j < count; ++j) { \
            alignas(64) float values[W]; STORE(values, total[j]); \
            for (int64_t r = 0; r < std::min<int64_t>(W, oc - block * W); ++r) \
                output[(block * W + r) * out_width + phase + (start + j) * stride] = values[r]; \
        } \
    } \
}
CONV_TRANSPOSE(conv_transpose_avx2, AVX2, __m256, 8, _mm256_setzero_ps, _mm256_loadu_ps, _mm256_set1_ps, _mm256_fmadd_ps, _mm256_add_ps, _mm256_storeu_ps)
CONV_TRANSPOSE(conv_transpose_avx512, AVX512, __m512, 16, _mm512_setzero_ps, _mm512_loadu_ps, _mm512_set1_ps, _mm512_fmadd_ps, _mm512_add_ps, _mm512_storeu_ps)
#undef CONV_TRANSPOSE

// Double accumulation preserves GGML's reduction precision. Squaring and the
// centering/scaling operations intentionally round in F32.
AVX2 static double statistics(const float * x, float * y, int64_t n, float mean, bool variance, bool rms) {
    __m256d lo = _mm256_setzero_pd(), hi = _mm256_setzero_pd();
    const __m256 center = _mm256_set1_ps(mean);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        if (variance && !rms) { v = _mm256_sub_ps(v, center); _mm256_storeu_ps(y + i, v); }
        if (variance) v = _mm256_mul_ps(v, v);
        lo = _mm256_add_pd(lo, _mm256_cvtps_pd(_mm256_castps256_ps128(v)));
        hi = _mm256_add_pd(hi, _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1)));
    }
    double sum[8]; _mm256_storeu_pd(sum, lo); _mm256_storeu_pd(sum + 4, hi);
    double result = 0; for (double v : sum) result += v;
    for (; i < n; ++i) {
        float v = x[i]; if (variance && !rms) { v -= mean; y[i] = v; }
        result += variance ? static_cast<double>(v * v) : static_cast<double>(v);
    }
    return result;
}
AVX2 static void scale(const float * x, float * y, int64_t n, float value) {
    const auto factor = _mm256_set1_ps(value);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), factor));
    for (; i < n; ++i) y[i] = x[i] * value;
}

static void norm(ggml_tensor * dst, kernel & state, int ith, int nth) {
    auto * out = static_cast<float *>(dst->data);
    const auto * input = static_cast<const float *>((state.affine_input ? state.affine_input : dst->src[0])->data);
    const float * affine_scale = nullptr, * affine_bias = nullptr;
    if (state.affine_scale) {
        affine_scale = static_cast<const float *>(state.affine_scale->data);
        affine_bias = static_cast<const float *>(state.affine_bias->data);
        const auto first = reinterpret_cast<uintptr_t>(out), last = first + ggml_nbytes(dst);
        const auto weight = reinterpret_cast<uintptr_t>(affine_scale), bias = reinterpret_cast<uintptr_t>(affine_bias);
        const size_t size = dst->ne[0] * sizeof(float);
        if ((first < weight + size && weight < last) || (first < bias + size && bias < last)) {
            // Explicit in-place outputs may share scale/bias storage. Snapshot
            // before normalization writes output; allocation stays plan-owned.
            for (int64_t i = dst->ne[0] * ith / nth; i < dst->ne[0] * (ith + 1) / nth; ++i) {
                state.affine_values[i] = affine_scale[i];
                state.affine_values[dst->ne[0] + i] = affine_bias[i];
            }
            ggml_barrier(state.pool);
            affine_scale = state.affine_values.data();
            affine_bias = affine_scale + dst->ne[0];
        }
    }
    float eps; std::memcpy(&eps, state.params + (state.op == GGML_OP_GROUP_NORM ? 1 : 0), sizeof(eps));
    const bool rms = state.op == GGML_OP_RMS_NORM;
    const int64_t groups = state.op == GGML_OP_GROUP_NORM ? state.params[0] : dst->ne[1] * dst->ne[2];
    const int64_t per = state.op == GGML_OP_GROUP_NORM ? (dst->ne[2] + groups - 1) / groups : 1;
    const int64_t total = groups * dst->ne[3];
    const auto bounds = [&](int64_t row) {
        if (state.op != GGML_OP_GROUP_NORM) return std::pair<int64_t, int64_t>{row * dst->ne[0], dst->ne[0]};
        const int64_t group = row % groups, batch = row / groups;
        const int64_t channels = std::min(per, dst->ne[2] - group * per);
        return std::pair<int64_t, int64_t>{(batch * dst->ne[2] + group * per) * dst->ne[0] * dst->ne[1], channels * dst->ne[0] * dst->ne[1]};
    };
    if (total >= nth || bounds(0).second <= 4096) {
        for (int64_t row = ith; row < total; row += nth) {
            const auto span = bounds(row); const int64_t begin = span.first, n = span.second;
            const double sum = rms ? 0 : statistics(input + begin, nullptr, n, 0, false, false);
            const float mean = rms ? 0 : (state.op == GGML_OP_GROUP_NORM
                ? static_cast<float>(sum / n) : static_cast<float>(sum) / n);
            const double squares = statistics(input + begin, out + begin, n, mean, true, rms);
            const float variance = state.op == GGML_OP_GROUP_NORM ? static_cast<float>(squares / n) : static_cast<float>(squares) / n;
            scale(rms ? input + begin : out + begin, out + begin, n, 1.0f / std::sqrt(variance + eps));
            if (affine_scale) {
                ggml_vec_mul_f32(n, out + begin, out + begin, affine_scale);
                ggml_vec_add_f32(n, out + begin, out + begin, affine_bias);
            }
        }
    } else {
        // Large groups must use all threads, not just one thread per group.
        for (int64_t row = 0; row < total; ++row) {
            const auto span = bounds(row); const int64_t n = span.second;
            const int64_t begin = span.first + n * ith / nth, count = n * (ith + 1) / nth - n * ith / nth;
            state.reductions[ith] = rms ? 0 : statistics(input + begin, nullptr, count, 0, false, false);
            ggml_barrier(state.pool);
            if (ith == 0) {
                double sum = 0; for (int i = 0; i < nth; ++i) sum += state.reductions[i];
                state.reductions[2 * nth] = rms ? 0 : (state.op == GGML_OP_GROUP_NORM
                    ? static_cast<float>(sum / n) : static_cast<float>(sum) / n);
            }
            ggml_barrier(state.pool);
            state.reductions[nth + ith] = statistics(input + begin, out + begin, count,
                static_cast<float>(state.reductions[2 * nth]), true, rms);
            ggml_barrier(state.pool);
            if (ith == 0) {
                double sum = 0; for (int i = 0; i < nth; ++i) sum += state.reductions[nth + i];
                const float variance = state.op == GGML_OP_GROUP_NORM ? static_cast<float>(sum / n) : static_cast<float>(sum) / n;
                state.reductions[2 * nth + 1] = 1.0f / std::sqrt(variance + eps);
            }
            ggml_barrier(state.pool);
            scale(rms ? input + begin : out + begin, out + begin, count, static_cast<float>(state.reductions[2 * nth + 1]));
            if (affine_scale) {
                const auto offset = n * ith / nth;
                ggml_vec_mul_f32(count, out + begin, out + begin, affine_scale + offset);
                ggml_vec_add_f32(count, out + begin, out + begin, affine_bias + offset);
            }
            ggml_barrier(state.pool);
        }
    }
}
#endif

#ifdef OPTIMIZED_V1_X86
// Bulk queries share each K/V load. Scores, probabilities and value accumulators
// remain FP32, as in the explicit QK/softmax/PV attention graph. Scratch is
// bounded by the dispatch window. Single-token decode
// and the native large-query tiler keep their existing dispatch.
template<int D, int Q = prefill_rows(D)>
__attribute__((target("avx512f,f16c,fma")))
static void attention_prefill(ggml_tensor * dst, kernel & state, int ith, int nth) {
    const auto * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * mask = dst->src[3];
    const int64_t keys = k->ne[1], tiles = (q->ne[1] + Q - 1) / Q;
    float scale;
    std::memcpy(&scale, state.params, sizeof(scale));
    float * scores = state.inputs.data() + static_cast<size_t>(ith) * Q * keys;
    for (int64_t job = ith; job < tiles * q->ne[2] * q->ne[3]; job += nth) {
        const int64_t time = job % tiles * Q, head = job / tiles % q->ne[2], batch = job / tiles / q->ne[2];
        const int rows = std::min<int64_t>(Q, q->ne[1] - time);
        const auto * kd = static_cast<const char *>(k->data) + head / (q->ne[2] / k->ne[2]) * k->nb[2] +
            batch / (q->ne[3] / k->ne[3]) * k->nb[3];
        const auto * vd = static_cast<const char *>(v->data) + head / (q->ne[2] / v->ne[2]) * v->nb[2] +
            batch / (q->ne[3] / v->ne[3]) * v->nb[3];
        __m512 queries[Q][D / 16], accum[Q][D / 16];
        const ggml_fp16_t * masks[Q];
        int64_t count[Q], length = 0;
        float maxima[Q];
        for (int r = 0; r < Q; ++r) {
            const int row = std::min(r, rows - 1);
            const auto * input = reinterpret_cast<const float *>(static_cast<const char *>(q->data) +
                (time + row) * q->nb[1] + head * q->nb[2] + batch * q->nb[3]);
            for (int d = 0; d < D / 16; ++d) {
                queries[r][d] = _mm512_loadu_ps(input + 16 * d);
                accum[r][d] = _mm512_setzero_ps();
            }
            masks[r] = mask ? reinterpret_cast<const ggml_fp16_t *>(static_cast<const char *>(mask->data) +
                (time + row) * mask->nb[1] + head % mask->ne[2] * mask->nb[2] + batch % mask->ne[3] * mask->nb[3]) : nullptr;
            count[r] = keys;
            if (mask) while (count[r] && masks[r][count[r] - 1] == 0xfc00) --count[r];
            length = std::max(length, count[r]);
            maxima[r] = -INFINITY;
        }
        for (int64_t key = 0; key < length; ++key) {
            __m512 dot[Q];
            for (int r = 0; r < Q; ++r) dot[r] = _mm512_setzero_ps();
            const auto * input = reinterpret_cast<const ggml_fp16_t *>(kd + key * k->nb[1]);
            for (int d = 0; d < D / 16; ++d) {
                const auto w = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(input + 16 * d)));
                for (int r = 0; r < Q; ++r) dot[r] = _mm512_fmadd_ps(queries[r][d], w, dot[r]);
            }
            for (int r = 0; r < Q; ++r) {
                const bool visible = key < count[r] && (!masks[r] || masks[r][key] != 0xfc00);
                const float score = visible ? _mm512_reduce_add_ps(dot[r]) * scale +
                    (masks[r] ? _cvtsh_ss(masks[r][key]) : 0.f) : -INFINITY;
                scores[r * keys + key] = score;
                maxima[r] = std::max(maxima[r], score);
            }
        }
        for (int r = 0; r < Q; ++r) {
            float * p = scores + r * keys;
            if (count[r]) {
                const float sum = ggml_vec_soft_max_f32(static_cast<int>(count[r]), p, p, maxima[r]);
                ggml_vec_scale_f32(static_cast<int>(count[r]), p, 1.f / sum);
            }
            std::fill(p + count[r], p + length, 0.f);
        }
        for (int64_t key = 0; key < length; ++key) {
            bool visible[Q], full = true;
            for (int r = 0; r < Q; ++r) {
                visible[r] = key < count[r] && (!masks[r] || masks[r][key] != 0xfc00);
                full = full && visible[r];
            }
            const auto * input = reinterpret_cast<const ggml_fp16_t *>(vd + key * v->nb[1]);
            if (full) {
                // Most causal-prefix keys serve every query in the tile.
                for (int d = 0; d < D / 16; ++d) {
                    const auto w = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(input + 16 * d)));
                    for (int r = 0; r < Q; ++r)
                        accum[r][d] = _mm512_fmadd_ps(_mm512_set1_ps(scores[r * keys + key]), w, accum[r][d]);
                }
            } else {
                // Exclude masked V values rather than multiplying them by
                // zero: unused cache rows may contain nonfinite values.
                for (int r = 0; r < Q; ++r) if (visible[r]) {
                    const auto probability = _mm512_set1_ps(scores[r * keys + key]);
                    for (int d = 0; d < D / 16; ++d) {
                        const auto w = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(input + 16 * d)));
                        accum[r][d] = _mm512_fmadd_ps(probability, w, accum[r][d]);
                    }
                }
            }
        }
        for (int r = 0; r < rows; ++r) {
            auto * output = reinterpret_cast<float *>(static_cast<char *>(dst->data) +
                head * dst->nb[1] + (time + r) * dst->nb[2] + batch * dst->nb[3]);
            for (int d = 0; d < D / 16; ++d) _mm512_storeu_ps(output + 16 * d, accum[r][d]);
        }
    }
}
#endif

#ifdef OPTIMIZED_V1_X86
// Match glibc's FMA sinf polynomial and rounding on the interval that needs
// no range reduction. libmvec sinf has different rounding on these inputs.
AVX512 static void snake_sin_f32(float * values, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m512d x = _mm512_cvtps_pd(_mm256_loadu_ps(values + i));
        const __mmask8 small = _mm512_cmp_pd_mask(_mm512_abs_pd(x), _mm512_set1_pd(0.75), _CMP_LT_OQ);
        const __m512d t = _mm512_maskz_mov_pd(small, x);
        const __m512d t2 = _mm512_mul_pd(t, t);
        const __m512d t3 = _mm512_mul_pd(t2, t);
        const __m512d t5 = _mm512_mul_pd(t3, t2);
        const __m512d lo = _mm512_fmadd_pd(t3, _mm512_set1_pd(-0x1.555545995a603p-3), t);
        const __m512d hi = _mm512_fmadd_pd(t2, _mm512_set1_pd(-0x1.994eb3774cf24p-13),
                                               _mm512_set1_pd(0x1.1107605230bc4p-7));
        _mm256_storeu_ps(values + i, _mm512_cvtpd_ps(_mm512_mask_mov_pd(x, small, _mm512_fmadd_pd(t5, hi, lo))));
        unsigned remaining = 0xffu ^ small;
        while (remaining) {
            const int lane = __builtin_ctz(remaining);
            values[i + lane] = sinf(values[i + lane]);
            remaining &= remaining - 1;
        }
    }
    ggml_vec_sin_f32(n - i, values + i, values + i);
}
#endif

// Execute the existing primitive arithmetic on cache-sized spans. Parameter
// indexing follows GGML repeat broadcasting.
static void snake(ggml_tensor * dst, kernel & state, int ith, int nth) {
    const auto * x = state.snake_input;
    ggml_tensor alpha_copy = *state.snake_alpha, scale_copy = *state.snake_scale;
    const auto * alpha = &alpha_copy;
    const auto * scale = &scale_copy;
    const auto begin = reinterpret_cast<uintptr_t>(dst->data), end = begin + ggml_nbytes(dst);
    bool snapshot = false;
    for (const auto * t : {alpha, scale}) {
        const auto address = reinterpret_cast<uintptr_t>(t->data);
        snapshot = snapshot || (begin < address + ggml_nbytes(t) && address < end);
    }
    if (snapshot) {
        const int64_t na = ggml_nelements(alpha), nb = ggml_nelements(scale);
        for (int64_t i = (na + nb) * ith / nth; i < (na + nb) * (ith + 1) / nth; ++i)
            state.snake_values[i] = i < na ? static_cast<const float *>(alpha->data)[i] : static_cast<const float *>(scale->data)[i - na];
        ggml_barrier(state.pool);
        alpha_copy.data = state.snake_values.data();
        scale_copy.data = state.snake_values.data() + na;
    }
    // Channels-last Snake is [1, channels, time, batch] in GGML. Fold the
    // singleton axis into channels so the same vector loop processes a whole row.
    ggml_tensor channels_last;
    if (x->ne[0] == 1 && x->ne[1] > 1 && x->ne[2] * x->ne[3] >= nth &&
        alpha->ne[1] == x->ne[1] && scale->ne[1] == x->ne[1]) {
        channels_last = *x;
        for (auto * t : {&channels_last, &alpha_copy, &scale_copy}) {
            t->ne[0] = t->ne[1];
            t->ne[1] = 1;
        }
        x = &channels_last;
    }
    const int64_t width = x->ne[0], blocks = (width + 255) / 256;
    const int64_t jobs = blocks * ggml_nrows(x);
    alignas(64) float values[256], repeated[256];
    const auto * source = static_cast<const float *>(x->data);
    auto * output = static_cast<float *>(dst->data);
    for (int64_t job = jobs * ith / nth; job < jobs * (ith + 1) / nth; ++job) {
        const int64_t row = job / blocks, start = job % blocks * 256, end = std::min(width, start + 256);
        const int64_t i1 = row % x->ne[1], i2 = row / x->ne[1] % x->ne[2], i3 = row / x->ne[1] / x->ne[2];
        const auto * a = reinterpret_cast<const float *>(static_cast<const char *>(alpha->data) +
            i1 % alpha->ne[1] * alpha->nb[1] + i2 % alpha->ne[2] * alpha->nb[2] + i3 % alpha->ne[3] * alpha->nb[3]);
        const auto * b = reinterpret_cast<const float *>(static_cast<const char *>(scale->data) +
            i1 % scale->ne[1] * scale->nb[1] + i2 % scale->ne[2] * scale->nb[2] + i3 % scale->ne[3] * scale->nb[3]);
        for (int64_t pos = start; pos < end;) {
            int64_t count = end - pos;
            if (alpha->ne[0] != 1) count = std::min(count, alpha->ne[0] - pos % alpha->ne[0]);
            if (scale->ne[0] != 1) count = std::min(count, scale->ne[0] - pos % scale->ne[0]);
            const auto * input = source + row * width + pos;
            if (alpha->ne[0] == 1) {
                std::memcpy(values, input, count * sizeof(float));
                ggml_vec_scale_f32(count, values, a[0]);
            } else ggml_vec_mul_f32(count, values, input, a + pos % alpha->ne[0]);
#ifdef OPTIMIZED_V1_X86
            if (state.avx512 && count >= 8) snake_sin_f32(values, count);
            else
#endif
                ggml_vec_sin_f32(count, values, values);
            ggml_vec_mul_f32(count, values, values, values);
            const auto * factor = b + pos % scale->ne[0];
            if (scale->ne[0] == 1) { ggml_vec_set_f32(count, repeated, b[0]); factor = repeated; }
            if (state.snake_scale_op == GGML_OP_DIV) ggml_vec_div_f32(count, values, values, factor);
            else ggml_vec_mul_f32(count, values, values, factor);
            ggml_vec_add_f32(count, output + row * width + pos, input, values);
            pos += count;
        }
    }
}

// Preserve the existing bias-add and activation arithmetic, but execute both
// on cache-sized spans without materializing an extra full-sized activation.
static void bias_unary(ggml_tensor * dst, kernel & state, int ith, int nth) {
    const auto * x = state.bias_input;
    const int64_t width = x->ne[0];
    const auto * bias = static_cast<const float *>(state.bias->data);
    auto * output = static_cast<float *>(dst->data);
    const auto begin = reinterpret_cast<uintptr_t>(dst->data), end = begin + ggml_nbytes(dst);
    const auto address = reinterpret_cast<uintptr_t>(bias);
    if (begin < address + ggml_nbytes(state.bias) && address < end) {
        for (int64_t i = width * ith / nth; i < width * (ith + 1) / nth; ++i)
            (*state.bias_snapshot)[i] = bias[i];
        ggml_barrier(state.pool);
        bias = state.bias_snapshot->data();
    }
    const auto * input = static_cast<const float *>(x->data);
    const int64_t blocks = (width + 1023) / 1024, jobs = ggml_nrows(x) * blocks;
    alignas(64) float values[1024];
    for (int64_t job = jobs * ith / nth; job < jobs * (ith + 1) / nth; ++job) {
        const int64_t row = job / blocks, offset = job % blocks * 1024;
        const int count = static_cast<int>(std::min<int64_t>(1024, width - offset));
        ggml_vec_add_f32(count, values, input + row * width + offset, bias + offset);
        ggml_vec_silu_f32(count, output + row * width + offset, values);
    }
}

#ifdef OPTIMIZED_V1_LIBMVEC
// Preserve GGML's FP16 GELU table and saturation, but convert/gather eight
// entries together. Each 32-bit gather reads a pair of table half values.
__attribute__((target("avx2,f16c")))
static void gelu_lut8(int n, float * output, const float * input) {
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const auto x = _mm256_loadu_ps(input + i);
        const auto low = _mm256_cmp_ps(x, _mm256_set1_ps(-10.f), _CMP_LE_OQ);
        const auto high = _mm256_cmp_ps(x, _mm256_set1_ps(10.f), _CMP_GE_OQ);
        const auto safe = _mm256_blendv_ps(x, _mm256_setzero_ps(), _mm256_or_ps(low, high));
        const auto index = _mm256_cvtepu16_epi32(_mm256_cvtps_ph(safe, _MM_FROUND_TO_NEAREST_INT));
        const auto word = _mm256_i32gather_epi32(reinterpret_cast<const int *>(ggml_table_gelu_f16),
            _mm256_srli_epi32(index, 1), 4);
        const auto shift = _mm256_slli_epi32(_mm256_and_si256(index, _mm256_set1_epi32(1)), 4);
        const auto bits = _mm256_and_si256(_mm256_srlv_epi32(word, shift), _mm256_set1_epi32(0xffff));
        const auto half = _mm_packus_epi32(_mm256_castsi256_si128(bits), _mm256_extracti128_si256(bits, 1));
        auto y = _mm256_cvtph_ps(half);
        y = _mm256_blendv_ps(y, x, high);
        y = _mm256_blendv_ps(y, _mm256_setzero_ps(), low);
        _mm256_storeu_ps(output + i, y);
    }
    ggml_vec_gelu_f32(n - i, output + i, input + i);
}

#define VECTOR_UNARY(NAME, ATTR, V, W, LOAD, STORE, ONE, ZERO, SUB, ADD, DIV, TANH, EXP) \
ATTR static void NAME(int n, float * output, const float * input, bool sigmoid) { \
    int i = 0; \
    for (; i + W <= n; i += W) { \
        const V x = LOAD(input + i); \
        const V value = sigmoid ? DIV(ONE(1.0f), ADD(ONE(1.0f), EXP(SUB(ZERO(), x)))) : TANH(x); \
        STORE(output + i, value); \
    } \
    if (sigmoid) ggml_vec_sigmoid_f32(n - i, output + i, input + i); \
    else ggml_vec_tanh_f32(n - i, output + i, input + i); \
}
VECTOR_UNARY(unary_avx2, AVX2, __m256, 8, _mm256_loadu_ps, _mm256_storeu_ps, _mm256_set1_ps,
    _mm256_setzero_ps, _mm256_sub_ps, _mm256_add_ps, _mm256_div_ps, vector_math.tanh8, vector_math.exp8)
VECTOR_UNARY(unary_avx512, AVX512, __m512, 16, _mm512_loadu_ps, _mm512_storeu_ps, _mm512_set1_ps,
    _mm512_setzero_ps, _mm512_sub_ps, _mm512_add_ps, _mm512_div_ps, vector_math.tanh16, vector_math.exp16)
#undef VECTOR_UNARY
#endif

void compute(ggml_tensor * dst, int ith, int nth, void * data) {
    auto & state = *static_cast<kernel *>(data);
    if (ith == 0) state.executions->fetch_add(1, std::memory_order_relaxed);
#ifdef OPTIMIZED_V1_LIBMVEC
    if (state.op == GGML_OP_UNARY && !state.bias_input) {
        const auto * src = dst->src[0];
        const int64_t width = src->ne[0], blocks = (width + 255) / 256;
        const int64_t jobs = ggml_nrows(src) * blocks;
        for (int64_t job = jobs * ith / nth; job < jobs * (ith + 1) / nth; ++job) {
            const int64_t row = job / blocks, col = job % blocks * 256;
            const auto * input = reinterpret_cast<const float *>(static_cast<const char *>(src->data) +
                row % src->ne[1] * src->nb[1] + row / src->ne[1] % src->ne[2] * src->nb[2] +
                row / src->ne[1] / src->ne[2] * src->nb[3]) + col;
            auto * output = static_cast<float *>(dst->data) + row * width + col;
            const int n = static_cast<int>(std::min<int64_t>(256, width - col));
            if (state.params[0] == GGML_UNARY_OP_GELU) {
                if (__builtin_cpu_supports("f16c")) gelu_lut8(n, output, input);
                else ggml_vec_gelu_f32(n, output, input);
            }
            else if (state.avx512) unary_avx512(n, output, input, state.params[0] == GGML_UNARY_OP_SIGMOID);
            else unary_avx2(n, output, input, state.params[0] == GGML_UNARY_OP_SIGMOID);
        }
        return;
    }
#endif
    if (state.op == GGML_OP_ADD && !state.bias_input) {
        const int64_t total = ggml_nelements(dst), blocks = (total + 255) / 256;
        const auto * a = static_cast<const float *>(dst->src[0]->data);
        const auto * b = static_cast<const float *>(dst->src[1]->data);
        auto * output = static_cast<float *>(dst->data);
        // Flatten contiguous equal-shaped inputs: no row indexing or idle
        // workers for wide, short residuals, and no broadcast arithmetic.
        for (int64_t block = blocks * ith / nth; block < blocks * (ith + 1) / nth; ++block) {
            const int64_t start = block * 256;
            ggml_vec_add_f32(std::min<int64_t>(256, total - start), output + start, a + start, b + start);
        }
        return;
    }
    if (state.bias_input) { bias_unary(dst, state, ith, nth); return; }
    if (state.op == GGML_OP_SNAKE_1D) { snake(dst, state, ith, nth); return; }
    if (state.op == GGML_OP_CONCAT) { concat(dst, state, ith, nth); return; }
    if (state.op == GGML_OP_CONT || state.op == GGML_OP_DUP || state.op == GGML_OP_CPY) {
        if (ggml_type_size(dst->type) == 2) reorder<uint16_t>(dst, ith, nth);
        else reorder<uint32_t>(dst, ith, nth);
        return;
    }
#ifdef OPTIMIZED_V1_X86
    switch (state.op) {
        case GGML_OP_FLASH_ATTN_EXT:
            if (dst->src[0]->ne[0] == 64) attention_prefill<64>(dst, state, ith, nth);
            else attention_prefill<128>(dst, state, ith, nth);
            break;
        case GGML_OP_IM2COL:
            if (dst->type == GGML_TYPE_F32) im2col<float>(dst, state, ith, nth);
            else im2col<ggml_fp16_t>(dst, state, ith, nth);
            break;
        case GGML_OP_MUL_MAT_ACC:
            if (state.avx512) panel_gemm_avx512<true>(dst, state, ith, nth);
            else panel_gemm_avx2<true>(dst, state, ith, nth);
            break;
        case GGML_OP_MUL_MAT:
            if (dst->src[0]->type == GGML_TYPE_F32 && !state.weights.empty()) {
                if (state.avx512) panel_gemm_avx512(dst, state, ith, nth);
                else panel_gemm_avx2(dst, state, ith, nth);
                break;
            }
            if (dst->src[0]->type == GGML_TYPE_F16) { gemm_f16(dst, state, ith, nth); break; }
            if (dst->src[0]->type == GGML_TYPE_Q8_0) {
                if (dst->src[1]->ne[1] == 1) gemv_q8(dst, state, ith, nth);
#ifdef OPTIMIZED_V1_AMX
                else if (state.amx) gemm_q8_amx(dst, state, ith, nth);
#endif
                else gemm_q8(dst, state, ith, nth);
                break;
            }
            if (dst->src[0]->type == GGML_TYPE_BF16) { gemm_bf16(dst, state, ith, nth); break; }
            if (state.avx512 && native_f32_lanes != 8) gemm_avx512(dst, state, ith, nth); else gemm_avx2(dst, state, ith, nth);
            break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            if (state.avx512) conv_transpose_avx512(dst, state, ith, nth); else conv_transpose_avx2(dst, state, ith, nth);
            break;
        case GGML_OP_CONV_2D:
            if (!state.weights.empty()) {
                if (state.avx512) packed_conv_avx512(dst, state, ith, nth); else packed_conv_avx2(dst, state, ith, nth);
                break;
            }
            // Low-reduction convolution shares the spatial-vectorized path.
            [[fallthrough]];
        case GGML_OP_CONV_2D_DW:
            if (state.avx512) conv_avx512(dst, state, ith, nth); else conv_avx2(dst, state, ith, nth);
            break;
        case GGML_OP_NORM:
        case GGML_OP_RMS_NORM:
        case GGML_OP_GROUP_NORM: norm(dst, state, ith, nth); break;
        default: GGML_ABORT("invalid optimized_v1 kernel");
    }
#else
    GGML_UNUSED(dst); GGML_UNUSED(nth);
    GGML_ABORT("optimized_v1 requires AVX2/FMA");
#endif
}
} // namespace ggml_optimized_v1
