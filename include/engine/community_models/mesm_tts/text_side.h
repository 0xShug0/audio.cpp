#pragma once

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/execution_context.h"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace engine::community_models::mesm_tts {

// mesm-tts text side: token embedding, three shared-weight transformer layers,
// the MLP/projection split, the four-block WaveNet duration stack and the
// length regulator. On v2f/v2f_lite the regulator gathers to frames and runs a
// bidirectional LSTM; on v2g there is no LSTM and the decoder gathers the
// token-level outputs itself. On the Phonon voices there is no MLP at all (the
// decoder consumes the token-level pre-projection norm output), the duration
// head is a scalar exp in HALF-frame units (the frame count is the number of
// global token-boundary pairs, (sum(d)+1)/2), and the frame-level LSTM output
// passes through an InstanceNorm + LeakyReLU. Widths are inferred from the
// weight shapes, so one build serves every variant. This component does not
// implement a TTS session or register a model family. This component does not implement a TTS
// session or register a model family.
struct TextSideInput {
    std::vector<int32_t> ids; // 0..177, zero at both ends; at most 512 entries.
    float speed = 1.0F;       // Finite, positive; scales the predicted durations.
};

struct TextSideResult {
    // Frame-level tensors in row-major [frames, channels] layout. On Phonon the
    // features are token-level ([tokens, 256]) and durations are half-frames.
    std::vector<float> features; // v2f/v2g: 512-dim MLP features per frame; Phonon: token-level.
    std::vector<float> hidden;   // Concatenated forward|reverse 96+96 LSTM output.
    // Phonon only: the same BiLSTM output BEFORE the frame-path InstanceNorm +
    // LeakyReLU; the decoder's front residual adds it. Empty on the Heart variants.
    std::vector<float> hidden_pre;
    std::vector<int64_t> durations; // Per-token frame counts (rounded, minimum one).
    // Phonon only: the regulator's per-frame token index and the [frames, 3]
    // timing channels ((f - prefix + 0.5)/width, width/10, 1/width) the
    // decoder's content path concatenates. Empty on the Heart variants.
    std::vector<int32_t> frame_index;
    std::vector<float> timing;
    int64_t frames = 0;
    // Intermediate activations as flat row-major tensors, for parity validation.
    std::map<std::string, std::vector<float>> traces;
};

class TextSide {
  public:
    TextSide(const assets::TensorSource & source, const core::ExecutionContext & execution,
             bool retain_traces = true);
    ~TextSide();
    TextSide(const TextSide &) = delete;
    TextSide & operator=(const TextSide &) = delete;

    TextSideResult run(const TextSideInput & input);
    void reset(); // Drop prepared graphs; retain immutable weights.
    size_t graph_builds() const;

  private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine::community_models::mesm_tts