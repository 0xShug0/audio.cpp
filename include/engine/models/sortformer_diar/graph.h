#pragma once
#include "engine/framework/modules/speech_encoders/conformer_encoder_runtime.h"

#include "engine/framework/core/execution_context.h"
#include "engine/framework/core/module.h"
#include "engine/framework/modules/conv_modules.h"
#include "engine/framework/modules/conformer_modules.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/models/sortformer_diar/assets.h"
#include "engine/models/sortformer_diar/modules.h"

#include "ggml-backend.h"

#include <memory>
#include <vector>

namespace engine::models::sortformer_diar {

struct SortformerInferenceGraph {
    int64_t feature_frames = 0;
    int64_t encoder_frames = 0;
    ggml_backend_t backend = nullptr;
    std::unique_ptr<engine::modules::ConformerEncoderRuntime> encoder;
    int compute_threads = 1;

    core::TensorValue input;
    core::TensorValue mask1;
    core::TensorValue mask2;
    core::TensorValue encoder_keep_mask;
    core::TensorValue transformer_mask;
    core::TensorValue output_probabilities;
};

int64_t sortformer_conv_valid_length(int64_t valid, int64_t kernel, int64_t stride, int64_t padding);

void ensure_sortformer_inference_graph(
    std::unique_ptr<SortformerInferenceGraph> & graph,
    const core::ExecutionContext & execution_context,
    const SortformerAssets & assets,
    const SortformerDiarWeights & weights,
    size_t graph_context_bytes,
    int64_t feature_frames,
    int64_t encoder_frames);



}  // namespace engine::models::sortformer_diar
