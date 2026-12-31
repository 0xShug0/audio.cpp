#pragma once

#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/modules/vocoders/bigvgan_vocoder.h"
#include "engine/framework/runtime/streaming_audio.h"

namespace engine::models::groovamusic {

class MsVaeDecoder {
  public:
    MsVaeDecoder(core::ExecutionContext & execution, const assets::TensorSource & source, const std::string & prefix,
                 modules::BigVganVocoderConfig config);
    runtime::AudioBuffer decode(const runtime::StreamingAudioWindow<float> & window);

  private:
    core::BackendWeightStore store_;
    modules::BigVganVocoderWeights weights_;
    core::PreparedGraph graph_;
    ggml_tensor * input_ = nullptr;
    ggml_tensor * output_ = nullptr;

    void prepare(int64_t frames);
};

} // namespace engine::models::groovamusic
