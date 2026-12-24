#pragma once

#include "engine/framework/modules/speaker_encoders/ecapa_tdnn_runtime.h"

#include "engine/framework/core/execution_context.h"
#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/audio/dsp.h"
#include "engine/framework/runtime/session.h"
#include "engine/models/qwen3_tts/assets.h"
#include "engine/models/qwen3_tts/types.h"

#include <cstddef>
#include <memory>
#include <vector>

namespace engine::models::qwen3_tts {

struct Qwen3SpeakerFeatures {
    std::vector<float> values;
    int64_t mel_bins = 0;
    int64_t frames = 0;
};

audio::AudioTensor compute_qwen3_speaker_mel(const runtime::AudioBuffer & audio, int threads);

class Qwen3TTSEcapaTdnnEncoderRuntime {
public:
    Qwen3TTSEcapaTdnnEncoderRuntime(
        std::shared_ptr<const Qwen3TTSAssets> assets,
        core::ExecutionContext & execution_context,
        size_t graph_arena_bytes,
        engine::assets::TensorStorageType conv_weight_storage_type);
    ~Qwen3TTSEcapaTdnnEncoderRuntime();

    Qwen3SpeakerEmbedding encode(const runtime::AudioBuffer & audio) const;
    Qwen3SpeakerFeatures extract_features(const runtime::AudioBuffer & audio) const;
    Qwen3SpeakerEmbedding encode_features(const Qwen3SpeakerFeatures & features) const;

private:
    core::ExecutionContext & execution_;
    std::unique_ptr<modules::ecapa_tdnn::EcapaRuntime> encoder_;
    int64_t embedding_dim_ = 0;
};

}  // namespace engine::models::qwen3_tts
