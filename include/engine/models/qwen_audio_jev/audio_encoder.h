#pragma once

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/modules/transformers/decoder.h"

#include <memory>
#include <vector>

namespace engine::models::qwen_audio_jev {

struct AudioEncoderConfig {
    int64_t mel_bins = 128;
    int64_t conv_channels = 1280;
    int64_t layers = 5;
    int64_t block_size = 4;
    int64_t downsample = 4;
    int64_t adaptor_hidden_size = 2048;
    int64_t output_size = 1024;
    modules::DecoderLayerConfig transformer;
};

// One session owns the weights and its prepared encoder graph. Input features
// are frame-major; output vectors are the language backbone's audio tokens.
class AudioEncoder {
public:
    AudioEncoder(const assets::TensorSource & source, const AudioEncoderConfig & config,
        core::ExecutionContext & execution, assets::TensorStorageType storage);
    ~AudioEncoder();
    std::vector<float> encode(const std::vector<float> & features, int64_t frames);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine::models::qwen_audio_jev
