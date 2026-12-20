#include <ggml-cpp.h>
#include <ggml-vulkan.h>
#include "vulkan_q4_f32_tiles_test_util.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

namespace {

struct Pattern {
    int count;
    float value;
};

constexpr Pattern kPatterns[] = {
    {32, 2048.f},
    {1, 125404.875f},
    {1, 1.f + 1.f / 4096},
};

bool run_patterns(
        ggml_backend_t backend,
        int k,
        int n,
        int padding,
        ggml_mul_mat_lowering lowering,
        std::vector<std::vector<float>> & outputs) {
    constexpr int m = 128;
    ggml_context_ptr ctx(ggml_init({2 * 1024 * 1024, nullptr, true}));
    auto * w = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_0, k, m);
    auto * storage = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, k + padding, n);
    auto * x = padding ? ggml_view_2d(ctx.get(), storage, k, n, storage->nb[1], 0) : storage;
    auto * y = ggml_mul_mat(ctx.get(), w, x);
    ggml_mul_mat_set_prec(y, GGML_PREC_F32);
    if (lowering != GGML_MUL_MAT_LOWERING_DEFAULT) {
        ggml_mul_mat_set_lowering(y, lowering);
    }
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, y);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buffer) return false;

    // Unit weights make each output the exact sum of one input column.
    std::vector<float> ones(k * m, 1.f), input((k + padding) * n);
    std::vector<uint8_t> weights(ggml_nbytes(w));
    ggml_get_type_traits(w->type)->from_float_ref(ones.data(), weights.data(), k * m);
    ggml_backend_tensor_set(w, weights.data(), 0, weights.size());

    outputs.clear();
    for (auto p : kPatterns) {
        std::fill(input.begin(), input.end(), 0.f);
        for (int col = 0; col < n; ++col) {
            float * end = input.data() + col * (k + padding) + k;
            // A wrong row stride must not preserve the sum by sliding over zeros.
            std::fill_n(end - p.count, p.count, col % 2 ? -p.value : p.value);
            std::fill_n(end, padding, std::numeric_limits<float>::quiet_NaN());
        }
        ggml_backend_tensor_set(storage, input.data(), 0, ggml_nbytes(storage));
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) return false;
        std::vector<float> result(m * n);
        ggml_backend_tensor_get(y, result.data(), 0, ggml_nbytes(y));
        outputs.push_back(std::move(result));
    }
    return true;
}

bool check(ggml_backend_t backend, int k, int n, int padding) {
    constexpr int m = 128;
    std::vector<std::vector<float>> outputs;
    if (!run_patterns(backend, k, n, padding, GGML_MUL_MAT_LOWERING_VULKAN_Q4_0_F32_INPUTS, outputs)) {
        return false;
    }
    for (size_t pi = 0; pi < outputs.size(); ++pi) {
        const auto & p = kPatterns[pi];
        const auto & result = outputs[pi];
        for (int i = 0; i < m * n; ++i) {
            const float expected = (i / m % 2 ? -1.f : 1.f) * p.count * p.value;
            if (result[i] != expected) {
                std::fprintf(stderr, "k=%d n=%d padding=%d output[%d]: expected %.9g, got %.9g\n",
                             k, n, padding, i, expected, result[i]);
                return false;
            }
        }
    }
    return true;
}

bool check_padded_batch(ggml_backend_t backend, int k, int n) {
    constexpr int m = 128;
    constexpr int batches = 2;
    const int storage_n = n + 1;
    ggml_context_ptr ctx(ggml_init({2 * 1024 * 1024, nullptr, true}));
    auto * w = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_0, k, m);
    auto * storage = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, k, storage_n, batches);
    auto * x = ggml_view_3d(ctx.get(), storage, k, n, batches, storage->nb[1], storage->nb[2], 0);
    auto * y = ggml_mul_mat(ctx.get(), w, x);
    ggml_mul_mat_set_prec(y, GGML_PREC_F32);
    ggml_mul_mat_set_lowering(y, GGML_MUL_MAT_LOWERING_VULKAN_Q4_0_F32_INPUTS);
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, y);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buffer) return false;

    std::vector<float> ones(k * m, 1.f), input(k * storage_n * batches, 0.f), result(m * n * batches);
    std::vector<uint8_t> weights(ggml_nbytes(w));
    ggml_get_type_traits(w->type)->from_float_ref(ones.data(), weights.data(), k * m);
    ggml_backend_tensor_set(w, weights.data(), 0, weights.size());

    // Distinct FP32-only values per batch separated by a NaN padding row.
    const float batch_values[batches] = {125404.875f, 1.f + 1.f / 4096};
    for (int b = 0; b < batches; ++b) {
        for (int col = 0; col < n; ++col) {
            float * row = input.data() + (b * storage_n + col) * k;
            row[k - 1] = col % 2 ? -batch_values[b] : batch_values[b];
        }
        float * pad_row = input.data() + (b * storage_n + n) * k;
        std::fill_n(pad_row, k, std::numeric_limits<float>::quiet_NaN());
    }
    ggml_backend_tensor_set(storage, input.data(), 0, ggml_nbytes(storage));
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) return false;
    ggml_backend_tensor_get(y, result.data(), 0, ggml_nbytes(y));

    for (int b = 0; b < batches; ++b) {
        for (int col = 0; col < n; ++col) {
            const float expected = col % 2 ? -batch_values[b] : batch_values[b];
            for (int row = 0; row < m; ++row) {
                const int idx = (b * n + col) * m + row;
                if (result[idx] != expected) {
                    std::fprintf(stderr, "padded batch k=%d n=%d batch=%d col=%d row=%d: expected %.9g, got %.9g\n",
                                 k, n, b, col, row, expected, result[idx]);
                    return false;
                }
            }
        }
    }
    return true;
}

bool check_singleton_stride_batch(ggml_backend_t backend, int k, int n) {
    constexpr int m = 128;
    constexpr int batches = 2;
    ggml_context_ptr ctx(ggml_init({2 * 1024 * 1024, nullptr, true}));
    auto * w = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_0, k, m);
    ggml_tensor * storage = nullptr;
    ggml_tensor * x = nullptr;
    if (n == 1) {
        // Contiguous [k, 1, 2] view with a noncanonical singleton nb[1] stride.
        storage = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, k, 1, batches);
        x = ggml_view_3d(ctx.get(), storage, k, 1, batches, storage->nb[1] + 16, storage->nb[2], 0);
    } else {
        // Contiguous [k, n, 1, 2] view with a noncanonical singleton nb[2] stride.
        storage = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, k, n, 1, batches);
        x = ggml_view_4d(ctx.get(), storage, k, n, 1, batches, storage->nb[1], storage->nb[2] + 16, storage->nb[3], 0);
    }
    auto * y = ggml_mul_mat(ctx.get(), w, x);
    ggml_mul_mat_set_prec(y, GGML_PREC_F32);
    ggml_mul_mat_set_lowering(y, GGML_MUL_MAT_LOWERING_VULKAN_Q4_0_F32_INPUTS);
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, y);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buffer) return false;

    std::vector<float> ones(k * m, 1.f), input(k * n * batches, 0.f), result(m * n * batches);
    std::vector<uint8_t> weights(ggml_nbytes(w));
    ggml_get_type_traits(w->type)->from_float_ref(ones.data(), weights.data(), k * m);
    ggml_backend_tensor_set(w, weights.data(), 0, weights.size());

    const float batch_values[batches] = {125404.875f, 1.f + 1.f / 4096};
    for (int b = 0; b < batches; ++b) {
        for (int col = 0; col < n; ++col) {
            float * row = input.data() + (b * n + col) * k;
            row[k - 1] = col % 2 ? -batch_values[b] : batch_values[b];
        }
    }
    ggml_backend_tensor_set(storage, input.data(), 0, ggml_nbytes(storage));
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) return false;
    ggml_backend_tensor_get(y, result.data(), 0, ggml_nbytes(y));

    for (int b = 0; b < batches; ++b) {
        for (int col = 0; col < n; ++col) {
            const float expected = col % 2 ? -batch_values[b] : batch_values[b];
            for (int row = 0; row < m; ++row) {
                const int idx = (b * n + col) * m + row;
                if (result[idx] != expected) {
                    std::fprintf(stderr, "singleton-stride k=%d n=%d batch=%d col=%d row=%d: expected %.9g, got %.9g\n",
                                 k, n, b, col, row, expected, result[idx]);
                    return false;
                }
            }
        }
    }
    return true;
}

bool same_float(float a, float b) {
    return (std::isnan(a) && std::isnan(b)) || a == b;
}

bool check_f32_inputs_matches_default(ggml_backend_t backend, int k, int n, int padding) {
    std::vector<std::vector<float>> default_out, f32_inputs_out;
    if (!run_patterns(backend, k, n, padding, GGML_MUL_MAT_LOWERING_DEFAULT, default_out) ||
        !run_patterns(backend, k, n, padding, GGML_MUL_MAT_LOWERING_VULKAN_F32_INPUTS, f32_inputs_out)) {
        return false;
    }
    for (size_t pi = 0; pi < default_out.size(); ++pi) {
        for (size_t i = 0; i < default_out[pi].size(); ++i) {
            if (!same_float(default_out[pi][i], f32_inputs_out[pi][i])) {
                std::fprintf(
                    stderr,
                    "VULKAN_F32_INPUTS diverged from DEFAULT on Q4_0: k=%d n=%d padding=%d pattern=%zu output[%zu]: "
                    "default=%.9g f32_inputs=%.9g\n",
                    k, n, padding, pi, i, default_out[pi][i], f32_inputs_out[pi][i]);
                return false;
            }
        }
    }
    return true;
}

bool check_tile_configurations() {
    std::string error;
    if (!check_vulkan_q4_0_f32_tile_configurations(error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return false;
    }
    return true;
}

}  // namespace

int main() {
    if (!check_tile_configurations()) return 1;
    if (!ggml_backend_vk_get_device_count()) return 77;
    ggml_backend_ptr backend(ggml_backend_vk_init(0));
    if (!backend) return 1;
    bool ok = true;
    // Cross the vector/matrix boundary and exercise small, medium and large tiles.
    for (int n : {1, 8, 9, 64, 128}) {
        for (int padding : {0, 4}) {
            if (!check(backend.get(), 6144, n, padding)) ok = false;
        }
    }
    // Three Q4_0 blocks: not aligned to the large tile's K requirement.
    if (!check(backend.get(), 96, 128, 4)) ok = false;
    // Batch-strided 3D views must preserve FP32 activations without reading inter-batch padding.
    for (int n : {1, 64}) {
        if (!check_padded_batch(backend.get(), 6144, n)) ok = false;
        if (!check_singleton_stride_batch(backend.get(), 6144, n)) ok = false;
    }
    // Existing VULKAN_F32_INPUTS callers must remain off the new Q4_0 FP32-input path.
    // On batched matmul, use a strided view (padding=4) so both DEFAULT and legacy VULKAN_F32_INPUTS
    // take the F16 staging path on NVIDIA coopmat2 devices without hitting the pre-existing contiguous F32 assert.
    if (!check_f32_inputs_matches_default(backend.get(), 6144, 1, 0)) ok = false;
    if (!check_f32_inputs_matches_default(backend.get(), 6144, 1, 4)) ok = false;
    if (!check_f32_inputs_matches_default(backend.get(), 6144, 64, 4)) ok = false;
    return ok ? 0 : 1;
}
