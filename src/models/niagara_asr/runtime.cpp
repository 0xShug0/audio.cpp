#include "engine/models/niagara_asr/runtime.h"
#include "engine/framework/core/prepared_graph.h"

#include "engine/models/niagara_asr/encoder.h"
#include "engine/models/niagara_asr/weights.h"
#include "engine/framework/core/backend.h"


#include <chrono>
#include <stdexcept>
#include <utility>

namespace engine::models::niagara_asr {
namespace assets = engine::assets;
namespace core = engine::core;
namespace {

using Clock = std::chrono::steady_clock;

const NiagaraAsrAssets & require_runtime_assets(const std::shared_ptr<const NiagaraAsrAssets> & assets) {
    if (assets == nullptr || assets->source == nullptr) {
        throw std::runtime_error("Niagara runtime requires assets and tensor source");
    }
    return *assets;
}

}  // namespace

struct NiagaraRuntime::Impl {
    Impl(
        std::shared_ptr<const NiagaraAsrAssets> assets,
        core::ExecutionContext & execution,
        assets::TensorStorageType weight_storage_type,
        size_t graph_arena_bytes,
        size_t weight_context_bytes)
        : assets(std::move(assets)),
          execution(&execution),
          weights(load_niagara_weights(require_runtime_assets(this->assets), execution, weight_storage_type, weight_context_bytes)),
          graph_arena_bytes(graph_arena_bytes) {}

    void ensure_graph(int64_t requested_frames, int64_t requested_feature_dim) {
        if (graph && graph->allocated() && frames == requested_frames && feature_dim == requested_feature_dim) {
            return;
        }
        graph.reset();
        graph = std::make_unique<core::PreparedGraph>(*execution,
            core::PreparedGraphConfig{"niagara_asr.encoder", graph_arena_bytes, 65536});
        auto & ctx = graph->build_context();
        input = core::make_tensor(
            ctx,
            GGML_TYPE_F32,
            core::TensorShape::from_dims({1, requested_frames, requested_feature_dim}));
        ggml_set_input(input.tensor);
        logits = build_niagara_encoder_logits(ctx, input, *weights, assets->config);
        logits = core::ensure_backend_addressable_layout(ctx, logits);
        ggml_set_output(logits.tensor);

        ggml_build_forward_expand(graph->graph(), logits.tensor);
        graph->allocate();
        frames = requested_frames;
        feature_dim = requested_feature_dim;
    }

    std::shared_ptr<const NiagaraAsrAssets> assets;
    core::ExecutionContext * execution = nullptr;
    std::shared_ptr<const NiagaraWeights> weights;
    size_t graph_arena_bytes = 0;
    std::unique_ptr<core::PreparedGraph> graph;
    core::TensorValue input;
    core::TensorValue logits;
    int64_t frames = 0;
    int64_t feature_dim = 0;
};

NiagaraRuntime::NiagaraRuntime(
    std::shared_ptr<const NiagaraAsrAssets> assets,
    core::ExecutionContext & execution,
    assets::TensorStorageType weight_storage_type,
    size_t graph_arena_bytes,
    size_t weight_context_bytes)
    : impl_(new Impl(std::move(assets), execution, weight_storage_type, graph_arena_bytes, weight_context_bytes)) {}

NiagaraRuntime::~NiagaraRuntime() = default;

NiagaraInferenceResult NiagaraRuntime::infer(const NiagaraFeatures & features) {
    if (features.frames <= 0 || features.feature_dim != 80 ||
        static_cast<int64_t>(features.values.size()) != features.frames * features.feature_dim) {
        throw std::runtime_error("Niagara runtime received invalid frontend features");
    }

    const auto started = Clock::now();
    impl_->ensure_graph(features.frames, features.feature_dim);
    core::write_tensor_f32(impl_->input, features.values);
    impl_->graph->compute();

    NiagaraInferenceResult result;
    result.frames = impl_->logits.shape.dims[1];
    result.vocab_size = impl_->logits.shape.dims[2];
    result.logits = core::read_tensor_f32(impl_->logits.tensor);
    result.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - started).count();
    return result;
}

}  // namespace engine::models::niagara_asr
