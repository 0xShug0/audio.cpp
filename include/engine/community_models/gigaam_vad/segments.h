#pragma once

#include <utility>
#include <vector>

namespace engine::community_models::gigaam_vad {

// GigaAM's segmentation (modeling_gigaam): speech_timestamps turns speech probabilities into speech spans with a
// hysteresis; longform_segments is transcribe_longform's split of a recording into segments for recognition.
struct SegmentOptions {
    float threshold = 0.5f;       // speech starts at a probability >= threshold
    float neg_threshold = 0.35f;  // and ends below neg_threshold
    double min_speech = 0.1;      // seconds; shorter speech is dropped
    double min_silence = 0.1;     // seconds below neg_threshold that end speech
    // longform_segments only:
    double merge_gap = 0.7;  // pauses up to this long are merged
    double pad = 0.2;        // padding on both sides of a merged segment
    double limit = 30.0;     // longest segment in seconds
};

using Span = std::pair<double, double>;  // seconds

std::vector<Span> speech_timestamps(const std::vector<float> & probs, double step_sec, double duration,
    const SegmentOptions & options);

// speech_timestamps, long speech cut at its least likely frames (_min_prob_cuts), pauses up to merge_gap merged,
// pad added, and segments longer than limit split at the widest pause that keeps them within it.
std::vector<Span> longform_segments(const std::vector<float> & probs, double step_sec, double duration,
    const SegmentOptions & options);

}  // namespace engine::community_models::gigaam_vad
