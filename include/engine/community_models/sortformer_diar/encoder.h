#pragma once
#include "engine/framework/modules/speech_encoders/conformer_encoder_runtime.h"

#include "engine/community_models/sortformer_diar/assets.h"
#include "engine/community_models/sortformer_diar/frontend.h"
#include "engine/community_models/sortformer_diar/weights.h"
#include "engine/framework/core/execution_context.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace engine::community_models::sortformer_diar {

struct SortformerV2InferenceGraph {
    int64_t feature_frames = 0;
    int64_t state_frames = 0;
    int64_t chunk_encoder_frames = 0;
    int64_t encoder_frames = 0;
    ggml_backend_t backend = nullptr;
    std::unique_ptr<engine::modules::ConformerEncoderRuntime> encoder;
    int compute_threads = 1;

    core::TensorValue input;
    core::TensorValue state_input;
    core::TensorValue mask1;
    core::TensorValue mask2;
    core::TensorValue encoder_keep_mask;
    core::TensorValue transformer_mask;
    core::TensorValue chunk_embeddings;
    core::TensorValue output_probabilities;
};

int64_t sortformer_v2_conv_valid_length(int64_t valid, int64_t kernel, int64_t stride, int64_t padding);

void ensure_sortformer_v2_inference_graph(
    std::unique_ptr<SortformerV2InferenceGraph> & graph,
    const core::ExecutionContext & execution_context,
    const SortformerV2Assets & assets,
    const SortformerV2Weights & weights,
    size_t graph_context_bytes,
    int64_t feature_frames,
    int64_t encoder_frames,
    int64_t state_frames = 0);

}  // namespace engine::community_models::sortformer_diar
