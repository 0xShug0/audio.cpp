#pragma once

#include "engine/models/qwen_audio_jev/audio_encoder.h"
#include "engine/framework/io/json.h"
#include "engine/framework/modules/transformers/qwen35_decoder_runtime.h"

#include <memory>
#include <vector>

namespace engine::models::qwen_audio_jev {

struct ModelConfig {
    AudioEncoderConfig audio;
    modules::Qwen35DecoderConfig text;
    int64_t window_frames = 6000;
    int64_t choice_count = 64;
    int64_t score_count = 10;
};

ModelConfig parse_config(const io::json::Value & config);

struct AudioSpan {
    int64_t begin = 0;
    std::vector<float> features;
};

struct DecisionLogits {
    std::vector<float> choice;
    float noul = 0.0F;
    std::vector<float> score;
};

class Pipeline {
public:
    Pipeline(std::shared_ptr<const assets::TensorSource> source, const ModelConfig & config,
        core::ExecutionContext & execution, assets::TensorStorageType storage);
    ~Pipeline();
    DecisionLogits decide(const std::vector<int32_t> & tokens, const std::vector<AudioSpan> & audio);
    void start_stream(const std::vector<int32_t> & prefix, int32_t decision_marker);
    DecisionLogits stream_chunk(const std::vector<float> & features);
    void reset_stream();

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine::models::qwen_audio_jev
