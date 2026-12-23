#pragma once

#include "engine/framework/assets/tensor_source.h"

#include <cstdint>
#include <memory>
#include <string>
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
// One boundary input to the carved vocoder program: flat row-major data plus
// the stable program-input name it binds to ("head", "f0", "noise_content",
// ...). The interpreter derives each tensor's layout from the frame count and
// the variant's pinned widths, so callers supply flat data only. v2f/v2g take
// {head, f0, noise}; Phonon takes {head, head_scalar, energy, trunk} plus four
// Gaussian noise streams (see mesm_tts_vocoder_gen.py's leaf table).
struct VocoderTensor {
    std::string name;
    std::vector<float> data;
};

struct VocoderInput {
    std::vector<VocoderTensor> tensors;
    int64_t frames = 0;  // 0 derives it from the 2x-rate curve (f0 / energy).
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