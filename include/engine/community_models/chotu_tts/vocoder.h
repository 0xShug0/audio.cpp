#pragma once

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/execution_context.h"
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace engine::community_models::chotu_tts {
struct VocoderState {
    std::vector<float> stem = std::vector<float>(88 * 3);
    std::vector<float> conv = std::vector<float>(120 * 90);
    std::vector<float> tail = std::vector<float>(212);
    float phase = 0;
    int64_t noise_position = 0;
};
struct VocoderInput {
    std::vector<float> features; // [frames,88], raw decoder output, including halo.
    std::vector<float> voice; // 224 values; last 128 condition the vocoder.
    int64_t commit = 0; // Frames, unlike EncoderInput/DecoderInput::commit.
    VocoderState state;
};
struct VocoderResult {
    std::vector<float> audio; // commit * 300 samples, 24 kHz. Tail remains in state.
    VocoderState state;
    std::map<std::string, std::vector<float>> tensors; // Component validation traces.
};
class Vocoder {
public:
    Vocoder(const assets::TensorSource &, const core::ExecutionContext &, bool retain_traces = true);
    ~Vocoder();
    Vocoder(const Vocoder &) = delete;
    Vocoder & operator=(const Vocoder &) = delete;
    VocoderResult run(const VocoderInput &);
    void reset(); // Invalidates the prepared graph. Streaming state is explicit.
    size_t graph_builds() const;
private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace engine::community_models::chotu_tts
