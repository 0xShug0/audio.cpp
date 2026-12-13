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

bool initialize_vector_math();
bool available();
bool has_avx512();
bool has_amx();
bool supports(const ggml_tensor * node, bool avx512);
void compute(ggml_tensor * dst, int ith, int nth, void * data);

} // namespace ggml_optimized_v1
