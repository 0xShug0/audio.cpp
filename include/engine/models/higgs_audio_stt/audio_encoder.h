#pragma once

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/execution_context.h"
#include "engine/models/higgs_audio_stt/assets.h"
#include "engine/models/higgs_audio_stt/types.h"

#include <cstddef>
#include <memory>
#include <vector>

namespace engine::models::higgs_audio_stt {

std::vector<float> attention_mask_values(
    int64_t batch,
    int64_t tokens,
    const std::vector<int32_t> & feature_mask);

class HiggsAudioSTTWhisperEncoderGraph;
struct HiggsAudioSTTWhisperEncoderWeights;

class HiggsAudioSTTWhisperEncoderRuntime {
public:
    HiggsAudioSTTWhisperEncoderRuntime(
        std::shared_ptr<const HiggsAudioSTTAssets> assets,
        core::ExecutionContext & execution,
        size_t graph_arena_bytes,
        assets::TensorStorageType weight_storage_type);
    ~HiggsAudioSTTWhisperEncoderRuntime();

    HiggsAudioSTTAudioEmbeddings encode(const HiggsAudioSTTAudioFeatures & features);

private:
    std::shared_ptr<const HiggsAudioSTTAssets> assets_;
    std::shared_ptr<const HiggsAudioSTTWhisperEncoderWeights> weights_;
    core::ExecutionContext * execution_ = nullptr;
    size_t graph_arena_bytes_ = 0;
    std::unique_ptr<HiggsAudioSTTWhisperEncoderGraph> graph_;
};

}  // namespace engine::models::higgs_audio_stt
