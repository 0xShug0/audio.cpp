#pragma once

#include <vector>

namespace engine::audio {

// Integrated loudness in LUFS of mono audio, as audiotools measures it
// (AudioSignal.loudness on the CPU, a tensorized pyloudnorm): ITU-R BS.1770
// K-weighting through torchaudio's float32 lfilter, 0.4 s gating blocks with
// 75% overlap that cover every sample (the last one zero-padded), audio
// shorter than 0.5 s zero-padded to 0.5 s, absolute and relative gates, and a
// floor of -70 LUFS. Arithmetic stays in float32 where audiotools uses it, so
// the result matches it closely rather than a float64 meter such as pyloudnorm.
float audiotools_loudness(const std::vector<float> & mono, int sample_rate);

// audiotools AudioSignal.normalize(target_lufs) followed by
// ensure_max_of_audio(): scales the audio to target_lufs, then down to a peak
// of 1 if it goes above, in float32.
void audiotools_normalize_loudness(std::vector<float> & mono, int sample_rate, float target_lufs);

}  // namespace engine::audio
