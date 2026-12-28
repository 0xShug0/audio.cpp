#pragma once

#include "engine/framework/modules/speaker_encoders/ecapa_tdnn_runtime.h"

#include "engine/framework/core/execution_context.h"
#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/audio/dsp.h"
#include "engine/framework/runtime/session.h"
#include "engine/community_models/vieneu_v3_turbo/assets.h"
#include "engine/community_models/vieneu_v3_turbo/types.h"

#include <cstddef>
#include <memory>
#include <vector>

namespace engine::models::vieneu_v3_turbo {

struct VieNeuSpeakerFeatures {
    std::vector<float> values;
    int64_t mel_bins = 0;
    int64_t frames = 0;
};

audio::AudioTensor compute_vieneu_speaker_mel(const runtime::AudioBuffer & audio, int threads);

class VieNeuSpeakerEncoderRuntime {
public:
    VieNeuSpeakerEncoderRuntime(
        std::shared_ptr<const VieNeuTTSAssets> assets,
        core::ExecutionContext & execution_context,
        size_t graph_arena_bytes,
        engine::assets::TensorStorageType conv_weight_storage_type);
    ~VieNeuSpeakerEncoderRuntime();

    VieNeuSpeakerEmbedding encode(const runtime::AudioBuffer & audio) const;
    VieNeuSpeakerFeatures extract_features(const runtime::AudioBuffer & audio) const;
    VieNeuSpeakerEmbedding encode_features(const VieNeuSpeakerFeatures & features) const;

private:
    core::ExecutionContext & execution_;
    std::unique_ptr<modules::ecapa_tdnn::EcapaRuntime> encoder_;
    int64_t embedding_dim_ = 0;
};

}  // namespace engine::models::vieneu_v3_turbo
