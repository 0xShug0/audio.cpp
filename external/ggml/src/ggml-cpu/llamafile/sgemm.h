#pragma once
#include <stdint.h>
#include <stdbool.h>

#if defined(__VXE__) || defined(__VXE2__)
#include <vecintrin.h>
#endif

#ifdef _MSC_VER
#define NOINLINE __declspec(noinline)
#else
#define NOINLINE __attribute__((__noinline__))
#endif

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_context;
struct ggml_tensor;

bool llamafile_sgemm(const struct ggml_compute_params * params, int64_t, int64_t, int64_t,
                     const void *, int64_t, const void *, int64_t, void *, int64_t,
                     int, int, int, bool allow_bf16);

struct ggml_tensor * llamafile_conv_1d_bf16(
        struct ggml_context * ctx, struct ggml_tensor * weights, struct ggml_tensor * input);

#ifdef __cplusplus
}
#endif
