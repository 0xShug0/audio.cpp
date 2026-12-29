#pragma once

#include "engine/framework/core/module.h"

#include <string_view>

namespace engine::codecs {

inline void apply_qwen3_decoder_lowering(
    ggml_cgraph * graph, const ggml_tensor * waveform_input,
    core::BackendType backend, std::string_view impl, bool prefer_hip_sgemm) {
    // gfx1151_v1 handles only unhinted matmuls. Do not override a selected implementation.
    if (!prefer_hip_sgemm || backend != core::BackendType::Hip || (!impl.empty() && impl != "default")) return;

    // Only the final waveform convolution stack. Changing the preceding
    // ConvNeXt upsamplers can amplify rounding differences on long chunks.
    constexpr int64_t min_work = 1LL << 29;
    bool in_waveform_decoder = false;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        auto * node = ggml_graph_node(graph, i);
        if (!in_waveform_decoder) {
            in_waveform_decoder = node == waveform_input;
            continue;
        }
        if (node->op != GGML_OP_MUL_MAT || !ggml_is_matrix(node) ||
            node->op_params[1] != GGML_MUL_MAT_LOWERING_DEFAULT ||
            node->src[0]->type != GGML_TYPE_F32 || node->src[1]->type != GGML_TYPE_F32) {
            continue;
        }
        // M * N * K >= min_work without overflowing the product.
        const int64_t k = node->src[0]->ne[0];
        if (k > 0 && ggml_nelements(node) > (min_work - 1) / k) {
            ggml_mul_mat_set_lowering(node, GGML_MUL_MAT_LOWERING_HIP_F32_SGEMM);
        }
    }
}

}  // namespace engine::codecs
