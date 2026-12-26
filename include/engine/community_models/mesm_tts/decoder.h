#pragma once

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/execution_context.h"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace engine::community_models::mesm_tts {

// mesm-tts decoder: the frame-level stages between the text side and the
// vocoder (frame expansion, trunk, 2x upsample with the scalar heads, ConvNeXt
// head). One build serves v2f/v2f_lite, v2g and the Phonon voices: widths are
// inferred from the weight shapes and the variant is selected by marker
// weights. This component does not implement a TTS session or register a model
// family.
struct DecoderInput {
    // v2f: [frames, 512] / [frames, 192] row-major — the text side gathers to
    // frames and runs the length-regulator BiLSTM. v2g: token-level [tokens, 512]
    // / [tokens, 128] — the decoder performs the frame expansion itself.
    // Phonon: token-level [tokens, 256] pre-projection norm output / [frames, 192]
    // frame-level hidden.
    std::vector<float> features;
    std::vector<float> hidden;
    // Phonon only: the frame BiLSTM output before the text side's
    // InstanceNorm + LeakyReLU; the front residual adds it (see
    // TextSideResult::hidden_pre).
    std::vector<float> hidden_pre;
    // v2g only: per-token frame counts and their total, used to build the frame
    // expansion. Ignored by the v2f path.
    std::vector<int64_t> durations;
    // Phonon only: the regulator's per-frame token index and the [frames, 3]
    // timing channels the content path concatenates (see TextSideResult).
    std::vector<int32_t> frame_index;
    std::vector<float> timing;
    int64_t frames = 0;
};

struct DecoderResult {
    std::vector<float> head; // [2*frames, 642] row-major ConvNeXt output (Phonon: 962).
    // 2x-rate F0 curve: 100x the scalar1 projection, the vocoder's q5 input.
    std::vector<float> f0;
    // Phonon only: the head.scalar_proj output ([2*frames, 96], the content-noise
    // modulation source) and the post-gain energy scalar ([2*frames]) the carved
    // vocoder consumes.
    std::vector<float> head_scalar;
    std::vector<float> energy;
    // Phonon only: the trunk output ([128, 2*frames] row-major, channel-first,
    // the carved vocoder consumes it as a boundary tensor).
    std::vector<float> trunk;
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