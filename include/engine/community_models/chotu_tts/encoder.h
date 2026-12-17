#pragma once

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/execution_context.h"
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace engine::community_models::chotu_tts {

// Four shared-weight encoder iterations and duration head, pinned v0.3 FP32.
// This component does not implement a TTS session or register a model family.
// K/V are [4, 2, 4, 60, 24], rotated K and unnormalized V, oldest slot first.
struct EncoderInput {
    std::vector<int32_t> ids;
    std::vector<float> voice; // 224 values; encoder consumes the first 96.
    std::vector<float> kv;
    int64_t position = 0;
    int64_t commit = 0;
};

struct EncoderResult {
    // Trace tensors in the ONNX row-major layout; native F32 outputs.
    std::map<std::string, std::vector<float>> tensors;
    std::vector<int64_t> durations;
    int64_t committed_frames = 0;
    int64_t position = 0;
};

class Encoder {
public:
    Encoder(const assets::TensorSource & source, const core::ExecutionContext & execution, bool retain_traces = true);
    ~Encoder();
    Encoder(const Encoder &) = delete;
    Encoder & operator=(const Encoder &) = delete;
    EncoderResult run(const EncoderInput & input);
    void reset(); // Drop prepared activation graph; retain immutable weights.
    size_t graph_builds() const;
private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace engine::community_models::chotu_tts
