#pragma once

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/execution_context.h"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace engine::community_models::mesm_tts {

// mesm-tts decoder: the frame-level trunk (InstanceNorm + LeakyReLU convolution
// stack over the length-regulated features and LSTM hidden state, two-upsample
// with scalar F0-style heads, static-affine residual blocks and the widening
// ConvNeXt source-filter head), pinned to the v2f FP32 export.
// This component does not implement a TTS session or register a model family.
struct DecoderInput {
    std::vector<float> features; // [frames, 512] row-major, from TextSide.
    std::vector<float> hidden;   // [frames, 192] row-major BiLSTM output.
};

struct DecoderResult {
    std::vector<float> head; // [2*frames, 642] row-major ConvNeXt output.
    // 2x-rate F0 curve: 100x the scalar1 projection, the vocoder's q5 input.
    std::vector<float> f0;
    int64_t frames = 0;
    // Intermediate activations, for parity validation.
    std::map<std::string, std::vector<float>> traces;
};

class Decoder {
  public:
    Decoder(const assets::TensorSource & source, const core::ExecutionContext & execution,
            bool retain_traces = true);
    ~Decoder();
    Decoder(const Decoder &) = delete;
    Decoder & operator=(const Decoder &) = delete;

    DecoderResult run(const DecoderInput & input);
    void reset(); // Drop prepared graphs; retain immutable weights.
    size_t graph_builds() const;

  private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine::community_models::mesm_tts