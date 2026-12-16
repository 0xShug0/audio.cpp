#include "engine/community_models/fish_drama3/postprocess.h"

#include "engine/framework/audio/time_stretch.h"
#include "engine/framework/runtime/errors.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace engine::models::fish_drama3 {
namespace {

constexpr double kSilenceThreshold = 0.0031622776601683794; // -50 dBFS
constexpr double kEdgeKeepSeconds = 0.1;
constexpr double kFadeSeconds = 0.01;

double block_rms(const std::vector<float> &samples, size_t begin, size_t end) {
  if (end <= begin) {
    return 0.0;
  }
  double sum = 0.0;
  for (size_t i = begin; i < end; ++i) {
    const double value = static_cast<double>(samples[i]);
    sum += value * value;
  }
  return std::sqrt(sum / static_cast<double>(end - begin));
}

int64_t detect_edge_silence(const std::vector<float> &samples,
                            int64_t sample_rate, bool from_end) {
  const int64_t n = static_cast<int64_t>(samples.size());
  const int64_t block = std::max<int64_t>(1, sample_rate / 100); // 10 ms
  int64_t silence = 0;
  for (int64_t offset = 0; offset + block <= n; offset += block) {
    const int64_t begin = from_end ? n - offset - block : offset;
    const int64_t end = begin + block;
    if (block_rms(samples, static_cast<size_t>(begin),
                  static_cast<size_t>(end)) >= kSilenceThreshold) {
      break;
    }
    silence += block;
  }
  return silence;
}

std::vector<float> trim_edge_silence(const std::vector<float> &samples,
                                     int sample_rate) {
  const int64_t n = static_cast<int64_t>(samples.size());
  if (n == 0 || sample_rate <= 0) {
    return samples;
  }
  const int64_t lead = detect_edge_silence(samples, sample_rate, false);
  const int64_t trail = detect_edge_silence(samples, sample_rate, true);
  if (lead >= n || trail >= n) {
    return samples;
  }
  const int64_t keep = static_cast<int64_t>(
      std::llround(kEdgeKeepSeconds * static_cast<double>(sample_rate)));
  const int64_t start = std::max<int64_t>(0, lead - keep);
  const int64_t end =
      std::max<int64_t>(start, n - std::max<int64_t>(0, trail - keep));
  if (end <= start || (start == 0 && end == n)) {
    return samples;
  }
  return std::vector<float>(samples.begin() + static_cast<ptrdiff_t>(start),
                            samples.begin() + static_cast<ptrdiff_t>(end));
}

void apply_edge_fade(std::vector<float> &samples, int sample_rate) {
  const int64_t n = static_cast<int64_t>(samples.size());
  const int64_t fade = std::min<int64_t>(
      static_cast<int64_t>(std::llround(
          kFadeSeconds * static_cast<double>(std::max(1, sample_rate)))),
      n / 2);
  if (fade <= 1) {
    return;
  }
  for (int64_t i = 0; i < fade; ++i) {
    const float gain = static_cast<float>(i) / static_cast<float>(fade);
    samples[static_cast<size_t>(i)] *= gain;
    samples[static_cast<size_t>(n - 1 - i)] *= gain;
  }
}

} // namespace

runtime::AudioBuffer
postprocess_drama3_audio(const runtime::AudioBuffer &audio,
                         const Drama3PostprocessOptions &options) {
  if (!options.postprocess_output && !options.duration_seconds.has_value()) {
    return audio;
  }
  if (audio.samples.empty() || audio.sample_rate <= 0) {
    return audio;
  }
  if (audio.channels != 1) {
    throw std::runtime_error("Drama 3 postprocessing expects mono audio");
  }
  runtime::AudioBuffer out;
  out.sample_rate = audio.sample_rate;
  out.channels = 1;
  out.samples = audio.samples;
  if (options.postprocess_output) {
    out.samples = trim_edge_silence(out.samples, out.sample_rate);
  }
  if (options.duration_seconds.has_value()) {
    const double seconds = static_cast<double>(*options.duration_seconds);
    if (!std::isfinite(seconds) || seconds <= 0.0) {
      throw runtime::InvalidRequestError(
          "Drama 3 duration_sec must be a positive finite number");
    }
    const int64_t target_samples = std::max<int64_t>(
        1, static_cast<int64_t>(
               std::llround(seconds * static_cast<double>(out.sample_rate))));
    try {
      out.samples = engine::audio::time_stretch_wsola_mono(
          out.samples, out.sample_rate, target_samples);
    } catch (const std::runtime_error &error) {
      throw runtime::InvalidRequestError(
          std::string("Drama 3 duration_sec cannot fit the generated audio: ") +
          error.what());
    }
  }
  if (options.postprocess_output) {
    apply_edge_fade(out.samples, out.sample_rate);
  }
  return out;
}

} // namespace engine::models::fish_drama3
