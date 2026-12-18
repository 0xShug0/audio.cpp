#pragma once

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/execution_context.h"
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace engine::community_models::chotu_tts {

struct DecoderInput {
    std::vector<float> hidden; // [phonemes,96], output of all four encoder iterations.
    std::vector<int64_t> durations; // 1..90 frames per phoneme, including halo.
    std::vector<float> voice; // 224 values; decoder consumes the last 128.
    std::vector<float> kv; // [4,2,4,122,40], rotated K/raw V, oldest slot first.
    int64_t position = 0; // Absolute frame position, not phoneme position.
    int64_t commit = 0; // Number of phonemes to commit.
};

struct DecoderResult {
    // Raw 88-channel predictor output includes halo. This is not vocoder PCM.
    std::map<std::string, std::vector<float>> tensors;
    int64_t frames = 0;
    int64_t committed_frames = 0;
    int64_t position = 0;
};

class Decoder {
public:
    Decoder(const assets::TensorSource & source, const core::ExecutionContext & execution, bool retain_traces = true);
    ~Decoder();
    Decoder(const Decoder &) = delete;
    Decoder & operator=(const Decoder &) = delete;
    DecoderResult run(const DecoderInput & input);
    void reset();
    size_t graph_builds() const;
private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace engine::community_models::chotu_tts
