#include "engine/models/irodori_tts/codec.h"
#include "engine/framework/audio/conversion.h"
#include "engine/framework/audio/resampling.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace engine::models::irodori_tts {
namespace {
std::vector<float> lfilter_biquad(const std::vector<float> &input, double b0,
                                  double b1, double b2, double a1, double a2) {
  std::vector<float> output(input.size(), 0.0F);
  double x1 = 0.0;
  double x2 = 0.0;
  double y1 = 0.0;
  double y2 = 0.0;
  for (size_t i = 0; i < input.size(); ++i) {
    const double x0 = static_cast<double>(input[i]);
    const double y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
    output[i] = static_cast<float>(y0);
    x2 = x1;
    x1 = x0;
    y2 = y1;
    y1 = y0;
  }
  return output;
}

double bs1770_loudness_48k(const std::vector<float> &mono) {
  constexpr int kSampleRate = 48000;
  constexpr int kMinSamples = kSampleRate / 2;
  constexpr int kBlockSamples = static_cast<int>(0.4 * kSampleRate);
  constexpr int kStrideSamples = kBlockSamples / 4;
  constexpr double kAbsoluteGate = -70.0;
  constexpr double kMinLoudness = -70.0;
  std::vector<float> working = mono;
  if (static_cast<int>(working.size()) < kMinSamples) {
    working.resize(kMinSamples, 0.0F);
  }
  working = lfilter_biquad(working, 1.5351828863637502, -2.691804030199196,
                           1.198426263333146, -1.6906995865986896,
                           0.7325047060963897);
  working = lfilter_biquad(working, 0.9950442970178917, -1.9900885940357833,
                           0.9950442970178917, -1.990076284018423,
                           0.9901009040531438);
  const int64_t block_count =
      (static_cast<int64_t>(working.size()) - kBlockSamples) / kStrideSamples +
      1;
  std::vector<double> block_energy(static_cast<size_t>(block_count));
#ifdef _OPENMP
#pragma omp parallel for if(block_count >= 8)
#endif
  for (int64_t block = 0; block < block_count; ++block) {
    const int64_t start = block * kStrideSamples;
    double sum_sq = 0.0;
    for (int i = 0; i < kBlockSamples; ++i) {
      const double sample = working[static_cast<size_t>(start + i)];
      sum_sq += sample * sample;
    }
    block_energy[static_cast<size_t>(block)] =
        sum_sq / static_cast<double>(kBlockSamples);
  }
  if (block_energy.empty()) {
    return kMinLoudness;
  }
  auto loudness_from_energy = [](double energy) {
    return -0.691 + 10.0 * std::log10(std::max(
                               energy, std::numeric_limits<double>::min()));
  };
  double gated_sum = 0.0;
  int gated_count = 0;
  std::vector<double> block_loudness(block_energy.size(), kMinLoudness);
  for (size_t i = 0; i < block_energy.size(); ++i) {
    block_loudness[i] = loudness_from_energy(block_energy[i]);
    if (block_loudness[i] > kAbsoluteGate) {
      gated_sum += block_energy[i];
      ++gated_count;
    }
  }
  if (gated_count == 0) {
    return kMinLoudness;
  }
  const double relative_gate =
      loudness_from_energy(gated_sum / static_cast<double>(gated_count)) - 10.0;
  double relative_sum = 0.0;
  int relative_count = 0;
  for (size_t i = 0; i < block_energy.size(); ++i) {
    if (block_loudness[i] > kAbsoluteGate &&
        block_loudness[i] > relative_gate) {
      relative_sum += block_energy[i];
      ++relative_count;
    }
  }
  if (relative_count == 0) {
    return kMinLoudness;
  }
  return std::max(
      loudness_from_energy(relative_sum / static_cast<double>(relative_count)),
      kMinLoudness);
}

void normalize_reference_audio_in_place(std::vector<float> &mono,
                                        double target_db) {
  constexpr double kGainFactor = 0.11512925464970229;
  const double loudness = bs1770_loudness_48k(mono);
  const double gain = std::exp((target_db - loudness) * kGainFactor);
  const int64_t samples = static_cast<int64_t>(mono.size());
#ifdef _OPENMP
#pragma omp parallel for if(samples >= 4096)
#endif
  for (int64_t i = 0; i < samples; ++i) {
    float &sample = mono[static_cast<size_t>(i)];
    sample = static_cast<float>(static_cast<double>(sample) * gain);
  }
  float peak = 0.0F;
  for (int64_t i = 0; i < samples; ++i) {
    const float sample = mono[static_cast<size_t>(i)];
    peak = std::max(peak, std::abs(sample));
  }
  if (std::isfinite(peak) && peak > 1.0F) {
    const float peak_gain = 1.0F / peak;
#ifdef _OPENMP
#pragma omp parallel for if(samples >= 4096)
#endif
    for (int64_t i = 0; i < samples; ++i) {
      mono[static_cast<size_t>(i)] *= peak_gain;
    }
  }
}

} // namespace

IrodoriCodec::IrodoriCodec(std::shared_ptr<const IrodoriTTSAssets> assets,
    core::ExecutionContext &execution, size_t graph_arena_bytes, size_t weight_context_bytes,
    assets::TensorStorageType weight_storage_type)
    : sample_rate_(assets->codec.sample_rate),
      runtime_(assets->codec_weights, execution, assets->codec,
               {graph_arena_bytes, weight_context_bytes, weight_storage_type}) {}
IrodoriCodec::~IrodoriCodec() = default;

runtime::AudioBuffer IrodoriCodec::decode(const std::vector<float> &latent, int64_t frames,
    int64_t target_samples, const std::function<void(const runtime::AudioBuffer &)> &on_audio, int64_t stream_frames) {
    return runtime_.decode(latent, frames, target_samples, on_audio, stream_frames);
}
std::vector<float> IrodoriCodec::encode_reference(const runtime::AudioBuffer &audio, int64_t &frames) {
    auto mono = engine::audio::mixdown_interleaved_to_mono_average(audio.samples, audio.channels);
    if (audio.sample_rate != sample_rate_) {
        engine::audio::TorchaudioSincHannResampleOptions options;
        options.kernel_mode = engine::audio::TorchaudioSincHannKernelMode::Float32ComputationStoredAsFloat32;
        options.accumulation = engine::audio::TorchaudioSincHannAccumulation::Float32;
        mono = engine::audio::resample_mono_torchaudio_sinc_hann(mono, audio.sample_rate, sample_rate_, options);
    }
    normalize_reference_audio_in_place(mono, -16.0);
    return runtime_.encode(std::move(mono), frames);
}
void IrodoriCodec::set_decode_chunking(int64_t frames, int64_t overlap) { runtime_.set_decode_chunking(frames, overlap); }
void IrodoriCodec::set_encode_chunking(int64_t frames, int64_t overlap) { runtime_.set_encode_chunking(frames, overlap); }
void IrodoriCodec::release_graphs() { runtime_.release_runtime_graphs(); }

} // namespace engine::models::irodori_tts
