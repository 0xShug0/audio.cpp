#pragma once

#include "engine/community_models/mesm_tts/assets.h"
#include "engine/framework/core/execution_context.h"

#include <cstdint>
#include <memory>
#include <random>
#include <vector>

namespace engine::community_models::mesm_tts {

struct DecoderResult;

struct VocoderInput {
  int64_t frames = 0;
  std::vector<float> head;
  // Heart
  std::vector<float> f0, noise;
  // Phonon
  std::vector<float> head_scalar, energy, trunk;
  std::vector<float> noise_content, noise_sample, noise_band76, noise_band75;
};

struct VocoderResult {
  std::vector<float> waveform; // [600*frames] samples at 24 kHz.
  int64_t frames = 0;
};

class Vocoder {
public:
  Vocoder(const ModelAssets & model,
          const core::ExecutionContext &execution);
  ~Vocoder();
  Vocoder(const Vocoder &) = delete;
  Vocoder &operator=(const Vocoder &) = delete;

  // Reuses the session graph for the same frame count.
  VocoderResult run(DecoderResult &&decoded, std::mt19937 &rng) const;
  VocoderResult run(const VocoderInput &input) const;

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace engine::community_models::mesm_tts