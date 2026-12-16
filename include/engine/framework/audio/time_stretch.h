#pragma once

#include <cstdint>
#include <vector>

namespace engine::audio {

// WSOLA (waveform-similarity overlap-add) time-scaling parameters.
struct WsolaTimeStretchOptions {
    // Analysis window length in seconds.
    double frame_seconds = 0.03;
    // Maximum alignment search offset in seconds.
    double search_seconds = 0.01;
    // Largest analysis hop as a fraction of the window length. Smaller values
    // add overlap for smoother heavy compression.
    double max_analysis_hop_fraction = 0.85;
    // Maximum supported time-compression ratio (input length / target length).
    // Larger ratios are rejected instead of falling back to resampling, which
    // would change pitch.
    double max_compression_ratio = 4.0;
};

// Pitch-preserving duration fitting for mono samples.
//
// When target_samples is smaller than the input, frames are aligned and
// overlap-added with WSOLA so the output reuses the original samples without
// resampling and keeps the original pitch. When target_samples is larger,
// trailing silence is appended; expansion is not time-stretched. When the
// lengths match, the input is returned unchanged. Empty input or a
// non-positive target returns an empty vector.
//
// Throws std::runtime_error if sample_rate is not positive, the options are
// invalid, the requested compression exceeds max_compression_ratio, or the
// input or target is too short for a valid WSOLA frame schedule.
std::vector<float> time_stretch_wsola_mono(
    const std::vector<float> & input,
    int sample_rate,
    int64_t target_samples,
    const WsolaTimeStretchOptions & options = {});

}  // namespace engine::audio
