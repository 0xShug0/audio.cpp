#pragma once

#include "engine/framework/codecs/mimi_codec_runtime.h"
#include "engine/framework/core/execution_context.h"

namespace engine::community_models::voxtream3 {

class CodecRuntime {
public:
    CodecRuntime(core::ExecutionContext & execution,
                 std::shared_ptr<const assets::TensorSource> source,
                 assets::TensorStorageType storage);
    std::vector<int32_t> encode_reference(const runtime::AudioBuffer & audio);
    std::vector<float> decode_frame(int32_t semantic_code, const std::vector<float> & acoustic_latent);
    void reset();

private:
    codecs::MimiCodecComponent codec_;
    std::shared_ptr<core::BackendWeightStore> projection_store_;
    std::unique_ptr<codecs::MimiEncoderRuntime> encoder_;
    std::unique_ptr<codecs::MimiLatentDecoderRuntime> decoder_;
    float acoustic_scale_ = 1;
};

}  // namespace engine::community_models::voxtream3
