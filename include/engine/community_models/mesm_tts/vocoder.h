#pragma once

#include "engine/framework/assets/tensor_source.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace engine::community_models::mesm_tts {

// mesm-tts vocoder: head-to-waveform synthesis executed by the small
// interpreter in vocoder.cpp, which selects the variant's carved program from
// the weights. v2f/v2f_lite/v2g run the F0-driven source-filter stage over the
// uniform noise table; Phonon runs a generator-style iSTFT vocoder over four
// Gaussian noise streams. This component does not implement a TTS session or
// register a model family.

// One boundary input to the carved program: flat row-major data plus the
// stable name it binds to. The interpreter derives each layout from the frame
// count and the variant's pinned widths; v2f/v2g take {head, f0, noise},
// Phonon {head, head_scalar, energy, trunk} plus the noise streams.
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

    // Runs the carved program; frames comes from the input or is derived from
    // the f0/energy curve.
    VocoderResult run(const VocoderInput & input) const;

  private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine::community_models::mesm_tts