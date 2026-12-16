#include "engine/community_models/fish_drama3/postprocess.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace engine::models::fish_drama3 {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kSilenceThreshold = 0.0031622776601683794; // -50 dBFS
constexpr double kEdgeKeepSeconds = 0.1;
constexpr double kFadeSeconds = 0.01;
constexpr double kFrameSeconds = 0.03;
constexpr double kSearchSeconds = 0.01;
constexpr double kMaxAnalysisHopFraction = 0.85;

double block_rms(const std::vector<float> &samples, size_t begin, size_t end) {
  if (end <= begin)
    return 0.0;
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
                  static_cast<size_t>(end)) >= kSilenceThreshold)
      break;
    silence += block;
  }
  return silence;
}

std::vector<float> trim_edge_silence(const std::vector<float> &samples,
                                     int sample_rate) {
  const int64_t n = static_cast<int64_t>(samples.size());
  if (n == 0 || sample_rate <= 0)
    return samples;
  const int64_t lead = detect_edge_silence(samples, sample_rate, false);
  const int64_t trail = detect_edge_silence(samples, sample_rate, true);
  if (lead >= n || trail >= n)
    return samples;
  const int64_t keep = static_cast<int64_t>(
      std::llround(kEdgeKeepSeconds * static_cast<double>(sample_rate)));
  const int64_t start = std::max<int64_t>(0, lead - keep);
  const int64_t end =
      std::max<int64_t>(start, n - std::max<int64_t>(0, trail - keep));
  if (end <= start || (start == 0 && end == n))
    return samples;
  return std::vector<float>(samples.begin() + static_cast<ptrdiff_t>(start),
                            samples.begin() + static_cast<ptrdiff_t>(end));
}

void apply_edge_fade(std::vector<float> &samples, int sample_rate) {
  const int64_t n = static_cast<int64_t>(samples.size());
  const int64_t fade = std::min<int64_t>(
      static_cast<int64_t>(std::llround(
          kFadeSeconds * static_cast<double>(std::max(1, sample_rate)))),
      n / 2);
  if (fade <= 1)
    return;
  for (int64_t i = 0; i < fade; ++i) {
    const float gain = static_cast<float>(i) / static_cast<float>(fade);
    samples[static_cast<size_t>(i)] *= gain;
    samples[static_cast<size_t>(n - 1 - i)] *= gain;
  }
}

std::vector<float> linear_resample(const std::vector<float> &input,
                                   int64_t target) {
  std::vector<float> out(static_cast<size_t>(std::max<int64_t>(1, target)),
                         0.0F);
  const int64_t n = static_cast<int64_t>(input.size());
  if (n <= 0 || target <= 0)
    return out;
  const int64_t target_count = static_cast<int64_t>(out.size());
  if (target_count == 1) {
    out[0] = input.front();
    return out;
  }
  if (n == 1) {
    std::fill(out.begin(), out.end(), input.front());
    return out;
  }
  const double scale =
      static_cast<double>(n - 1) / static_cast<double>(target_count - 1);
  for (int64_t i = 0; i < target_count; ++i) {
    const double position = static_cast<double>(i) * scale;
    const int64_t left =
        std::min<int64_t>(static_cast<int64_t>(position), n - 1);
    const int64_t right = std::min<int64_t>(left + 1, n - 1);
    const double fraction = position - static_cast<double>(left);
    out[static_cast<size_t>(i)] = static_cast<float>(
        (1.0 - fraction) *
            static_cast<double>(input[static_cast<size_t>(left)]) +
        fraction * static_cast<double>(input[static_cast<size_t>(right)]));
  }
  return out;
}

double normalized_correlation(const std::vector<float> &input,
                              int64_t candidate, int64_t reference,
                              int64_t length, int64_t step) {
  double dot = 0.0;
  double energy = 0.0;
  for (int64_t i = 0; i < length; i += step) {
    const double value =
        static_cast<double>(input[static_cast<size_t>(candidate + i)]);
    dot +=
        value * static_cast<double>(input[static_cast<size_t>(reference + i)]);
    energy += value * value;
  }
  if (energy <= 1e-12)
    return -std::numeric_limits<double>::infinity();
  return dot / std::sqrt(energy);
}

} // namespace

std::vector<float> time_stretch_wsola(const std::vector<float> &input,
                                      int sample_rate, int64_t target_samples) {
  const int64_t n = static_cast<int64_t>(input.size());
  if (n <= 0 || target_samples <= 0)
    return {};
  if (target_samples == n)
    return input;
  if (target_samples > n) {
    std::vector<float> padded(input);
    padded.resize(static_cast<size_t>(target_samples), 0.0F);
    return padded;
  }
  if (sample_rate <= 0)
    return linear_resample(input, target_samples);
  // Beyond 4x compression WSOLA smears transients; a plain resample still
  // keeps every word contiguous, which matters more than pitch there.
  if (static_cast<double>(target_samples) * 4.0 < static_cast<double>(n)) {
    return linear_resample(input, target_samples);
  }
  int64_t frame = static_cast<int64_t>(
      std::llround(kFrameSeconds * static_cast<double>(sample_rate)));
  frame = std::min<int64_t>(frame, target_samples / 2);
  frame = std::min<int64_t>(frame, n / 2);
  if (frame < 8)
    return linear_resample(input, target_samples);
  const int64_t span_out = target_samples - frame;
  const int64_t span_in = n - frame;
  if (span_out <= 0 || span_in <= 0)
    return linear_resample(input, target_samples);
  // Each frame overlaps its predecessor by about half a frame. When heavy
  // compression would make the analysis hop skip input samples, add more
  // overlapping frames so the whole input is covered.
  int64_t hops = std::max<int64_t>(1, static_cast<int64_t>(std::llround(
                                          static_cast<double>(span_out) /
                                          (static_cast<double>(frame) * 0.5))));
  const int64_t max_in_hop = std::max<int64_t>(
      1, static_cast<int64_t>(std::llround(static_cast<double>(frame) *
                                           kMaxAnalysisHopFraction)));
  hops = std::max<int64_t>(hops, (span_in + max_in_hop - 1) / max_in_hop);
  hops = std::max<int64_t>(hops, (span_out + frame - 2) / (frame - 1));
  if (hops > span_out || hops > 100000)
    return linear_resample(input, target_samples);
  const int64_t search_radius = std::max<int64_t>(
      0, static_cast<int64_t>(
             std::llround(kSearchSeconds * static_cast<double>(sample_rate))));

  std::vector<double> window(static_cast<size_t>(frame));
  for (int64_t i = 0; i < frame; ++i) {
    window[static_cast<size_t>(i)] =
        0.5 - 0.5 * std::cos(2.0 * kPi * (static_cast<double>(i) + 0.5) /
                             static_cast<double>(frame));
  }
  std::vector<double> accum(static_cast<size_t>(target_samples), 0.0);
  std::vector<double> weight_sum(static_cast<size_t>(target_samples), 0.0);
  int64_t previous_in = 0;
  int64_t previous_out = 0;
  for (int64_t hop = 0; hop <= hops; ++hop) {
    const int64_t out_pos =
        hop == 0 ? 0
                 : (hop == hops ? span_out
                                : static_cast<int64_t>(std::llround(
                                      static_cast<double>(span_out) *
                                      static_cast<double>(hop) /
                                      static_cast<double>(hops))));
    int64_t in_pos = 0;
    if (hop > 0) {
      const int64_t nominal = static_cast<int64_t>(
          std::llround(static_cast<double>(span_in) * static_cast<double>(hop) /
                       static_cast<double>(hops)));
      in_pos = std::clamp<int64_t>(nominal, 0, span_in);
      const int64_t shift = out_pos - previous_out;
      const int64_t overlap = frame - shift;
      const int64_t template_start = previous_in + shift;
      if (overlap > 2 && template_start >= 0 && template_start + overlap <= n) {
        const int64_t begin = std::max<int64_t>(0, nominal - search_radius);
        const int64_t end = std::min<int64_t>(span_in, nominal + search_radius);
        const int64_t step = std::max<int64_t>(1, overlap / 160);
        double best_score = -std::numeric_limits<double>::infinity();
        int64_t best_position = in_pos;
        for (int64_t candidate = begin; candidate <= end; ++candidate) {
          const double score = normalized_correlation(
              input, candidate, template_start, overlap, step);
          if (score > best_score) {
            best_score = score;
            best_position = candidate;
          }
        }
        in_pos = std::clamp<int64_t>(best_position, 0, span_in);
      }
    }
    for (int64_t i = 0; i < frame; ++i) {
      const size_t index = static_cast<size_t>(out_pos + i);
      const double weight = window[static_cast<size_t>(i)];
      accum[index] +=
          weight * static_cast<double>(input[static_cast<size_t>(in_pos + i)]);
      weight_sum[index] += weight;
    }
    previous_in = in_pos;
    previous_out = out_pos;
  }
  std::vector<float> out(static_cast<size_t>(target_samples), 0.0F);
  for (int64_t i = 0; i < target_samples; ++i) {
    const double weight = weight_sum[static_cast<size_t>(i)];
    if (weight > 1e-9) {
      out[static_cast<size_t>(i)] =
          static_cast<float>(accum[static_cast<size_t>(i)] / weight);
    }
  }
  return out;
}

runtime::AudioBuffer
postprocess_drama3_audio(const runtime::AudioBuffer &audio,
                         const Drama3PostprocessOptions &options) {
  if (audio.samples.empty() || audio.sample_rate <= 0)
    return audio;
  if (audio.channels != 1)
    throw std::runtime_error("Drama 3 postprocessing expects mono audio");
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
      throw std::runtime_error("Drama 3 duration must be positive");
    }
    const int64_t target_samples = std::max<int64_t>(
        1, static_cast<int64_t>(
               std::llround(seconds * static_cast<double>(out.sample_rate))));
    out.samples =
        time_stretch_wsola(out.samples, out.sample_rate, target_samples);
  }
  if (options.postprocess_output) {
    apply_edge_fade(out.samples, out.sample_rate);
  }
  return out;
}

} // namespace engine::models::fish_drama3
