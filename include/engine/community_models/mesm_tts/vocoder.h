#pragma once

#include "engine/framework/assets/tensor_source.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace engine::community_models::mesm_tts {

// mesm-tts vocoder: the band-limited harmonic source-filter stage pinned to the
// FP32 exports of both model variants (v2f/v2f_lite and v2g). It turns the
// ConvNeXt head's per-bin predictions, the 2x-rate F0 curve and a stream of
// uniform noise into the 24 kHz waveform by building a clean sine bank from F0,
// taking its 150-point STFT, applying the predicted gains/phases per 4x80-bin
// band, adding tabled noise and running one overlap-added inverse STFT. Each
// variant's dataflow is the export's own carved graph, executed by the small
// interpreter in vocoder.cpp (which picks the variant's program table set from
// the weights); this component does not implement a TTS session or register a
// model family.
struct VocoderInput {
    std::vector<float> head;   // [2*frames, 642] row-major DecoderResult.head.
    std::vector<float> f0;     // [2*frames] 100x scalar1 projection (v2f q5 / v2g s2).
    std::vector<float> noise;  // [2*75*(4*frames+1)] uniforms in [0, 1).
};

struct VocoderResult {
    std::vector<float> waveform;  // [600*frames] samples at 24 kHz.
    int64_t frames = 0;
};

class Vocoder {
  public:
    explicit Vocoder(const assets::TensorSource & source);
    ~Vocoder();
    Vocoder(const Vocoder &) = delete;
    Vocoder & operator=(const Vocoder &) = delete;

    // Runs the vocoder for frames = head.size() / 642 / 2.
    VocoderResult run(const VocoderInput & input) const;

  private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine::community_models::mesm_tts