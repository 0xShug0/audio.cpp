#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace engine::models::overtone::spectral {

constexpr int kSampleRate = 48000;
constexpr int64_t kNfft = 2048;
constexpr int64_t kHopLength = 512;
// The 2048-point FFT's Nyquist bin is dropped so the conv strides stay powers of two.
constexpr int64_t kFreqBins = 1024;
constexpr float kSpecClamp = 12.0F;
constexpr float kCubicEps = 1.0e-7F;

// Normalizes a stereo interleaved waveform to the reference RMS (0.1); the
// returned gain divides the model output back to the input scale.
float rms_normalize(std::vector<float> & wav, float target_rms = 0.1F, float eps = 1.0e-4F);

// Frequency-decaying prior noise envelope, one value per kept bin.
std::vector<float> sigma_envelope();

// Encodes interleaved stereo 48 kHz float to [4][1024][frames]: M/S complex
// STFT, cubic-compressed (|Z_c| = |Z|^(1/3)), channels (M_r, M_i, S_r, S_i).
std::vector<float> encode(const std::vector<float> & wav_stereo, int64_t & frames);

// Inverts encode(): clamps, un-cubics, ISTFTs, un-mixes M/S back to
// interleaved stereo with exactly `length` samples per channel.
std::vector<float> decode(const std::vector<float> & spec, int64_t frames, int64_t length);

}  // namespace engine::models::overtone::spectral