#pragma once

#include "ggml.h"
#include "ggml-cpu.h"
#include <atomic>
#include <vector>

namespace ggml_optimized_v1 {

// Per-plan storage. No tensor values are cached across executions.
struct kernel {
    ggml_op op;
    const ggml_tensor * bias_input = nullptr;
    const ggml_tensor * bias = nullptr;
    std::vector<float> * bias_snapshot = nullptr;
    const ggml_tensor * affine_input = nullptr;
    const ggml_tensor * affine_scale = nullptr;
    const ggml_tensor * affine_bias = nullptr;
    std::vector<float> affine_values;
    const ggml_tensor * snake_input = nullptr;
    const ggml_tensor * snake_alpha = nullptr;
    const ggml_tensor * snake_scale = nullptr;
    ggml_op snake_scale_op = GGML_OP_DIV;
    std::vector<float> snake_values;
    int32_t params[GGML_MAX_OP_PARAMS / sizeof(int32_t)];
    ggml_threadpool_t pool = nullptr;
    bool avx512 = false;
    bool amx = false;  // Q8_0 products with >= 32 columns on AMX-INT8 tiles (same results as the VNNI kernel)
    std::vector<float> packing;
    std::vector<float> weights;
    std::vector<float> inputs;
    std::vector<ggml_fp16_t> fp16_inputs;
    std::vector<ggml_fp16_t> fp16_weights;
    std::vector<float> * rounded_inputs = nullptr;
    std::vector<uint8_t> * quantized_inputs = nullptr;
    std::vector<uint8_t> * quantized_weights = nullptr;
    std::vector<float> * quantized_scales = nullptr;
    std::vector<ggml_bf16_t> bf16_weights;
    std::vector<ggml_bf16_t> * bf16_inputs = nullptr;
    std::vector<double> reductions;
    std::atomic<uint64_t> * executions = nullptr;
};

constexpr int prefill_rows(int64_t head_dim) {
    return head_dim == 64 ? 4 : 2;
}

inline bool uses_f32_panels(const ggml_tensor * node) {
    if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ACC) return false;
    const auto * w = node->src[0];
    return w->type == GGML_TYPE_F32 && w->ne[2] == 1 && w->ne[3] == 1 &&
           w->ne[1] % 16 == 0 && w->ne[0] % 16 == 0 && w->ne[0] <= 256 && node->src[1]->ne[1] >= 32;
}

bool is_packed_q8(const ggml_tensor * w);
void prepare_packed_q8(ggml_tensor * node, kernel & state, int threads, std::vector<uint8_t> & scratch);
ggml_backend_buffer_t alloc_weights(ggml_backend_t backend, ggml_context * ctx,
    ggml_tensor * const * weights, size_t count, bool vnni);
bool initialize_vector_math();
bool available();
bool has_avx512();
bool has_amx();
bool supports(const ggml_tensor * node, bool avx512);
void compute(ggml_tensor * dst, int ith, int nth, void * data);

} // namespace ggml_optimized_v1
