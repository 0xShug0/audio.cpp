#include "engine/models/crisperwhisper/model.h"

#include <algorithm>
#include <cmath>

namespace engine::models::crisperwhisper {
namespace {

// Window margins for the default 30 s window with 4 s overlap. Shorter chunk settings scale them down:
// the edge margin is at most the caller's overlap and a quarter of the window, the minimum advance at
// most a quarter of the window, so a window of under a second still commits its words.
// Where the values come from: "chosen" ones were set once and checked on five long recordings (5 to 98 min,
// English, Russian and a documentary), not tuned.
constexpr double kEdgeSec = 1.0;        // a word ending this close to a window edge may be cut (chosen)
constexpr double kMinAdvanceSec = 1.0;  // every seek moves at least this far (chosen: a guard against stalls)
constexpr double kTailSec = 2.0;        // final window: unheard tail that may hold speech (as the runtime's
                                        // recovery_tail_sec for the last window)
constexpr double kTailSpeechSec = 1.0;  // ... and needs this much speech energy to be decoded (chosen)

int64_t to_samples(double seconds) {
    return static_cast<int64_t>(std::llround(seconds * 16000));
}

// Seconds of speech frames in [from, to) of the window.
double active_seconds(const std::vector<uint8_t> & speech, double from, double to) {
    size_t active = 0;
    for (size_t f = static_cast<size_t>(std::max(0.0, from) / 0.01);
         f < speech.size() && f < static_cast<size_t>(to / 0.01); ++f) {
        active += speech[f] != 0;
    }
    return 0.01 * static_cast<double>(active);
}

}  // namespace

std::vector<uint8_t> speech_frames(const audio::WhisperLogMelFeatures & features) {
    const auto frames = static_cast<size_t>(std::max<int64_t>(features.frames, 0));
    const auto bins = static_cast<size_t>(std::max<int64_t>(features.mel_bins, 0));
    std::vector<uint8_t> speech(frames, 0);
    if (frames < 2 || bins == 0) {
        return speech;
    }
    std::vector<float> energy(frames, 0.0f);
    for (size_t f = 0; f < frames; ++f) {
        for (size_t m = 0; m < bins; ++m) {
            energy[f] += features.values[m * frames + f];
        }
        energy[f] /= static_cast<float>(bins);
    }
    auto sorted = energy;
    std::sort(sorted.begin(), sorted.end());
    const auto percentile = [&](double q) {
        const auto index = q * (frames - 1);
        const auto lo = static_cast<size_t>(index);
        return sorted[lo] + (sorted[std::min(lo + 1, frames - 1)] - sorted[lo]) * (index - lo);
    };
    const double floor = percentile(0.1), range = percentile(0.95) - floor;
    if (range < 1e-3) {
        return speech;
    }
    for (size_t f = 0; f < frames; ++f) {
        speech[f] = energy[f] > floor + 0.2 * range;
    }
    return speech;
}

CrisperWhisperSeekPlan plan_seek_window(const CrisperWhisperSeekWindow & window) {
    static const std::vector<CrisperWhisperWord> no_words;
    static const std::vector<uint8_t> no_speech;
    const auto & words = window.words ? *window.words : no_words;
    const auto & speech = window.speech ? *window.speech : no_speech;
    const double window_sec = static_cast<double>(window.samples) / 16000;
    const double full_sec = static_cast<double>(window.window_samples) / 16000;
    const double overlap_sec = static_cast<double>(window.overlap_samples) / 16000;
    const double edge_sec = std::min({kEdgeSec, overlap_sec, 0.25 * full_sec});
    const double min_advance_sec = std::min(kMinAdvanceSec, 0.25 * full_sec);
    const bool final_window = window.start + window.samples >= window.input_samples;
    CrisperWhisperSeekPlan plan;
    auto & keep = plan.keep;
    keep = words.size();
    double fixed_step = -1.0;  // >= 0: this window steps like the fixed plan
    if (!final_window) {
        // Words that end near the window edge may be cut by it, unplaced ones could not be aligned, and a
        // window that ran out of tokens may end mid-word: leave them to the next window.
        while (keep > 0 && (words[keep - 1].start < 0 || words[keep - 1].end > window_sec - edge_sec)) {
            --keep;
        }
        if (!window.reached_eos && keep == words.size() && keep > 0) {
            --keep;
        }
        // With short chunk settings every word of a window may reach into the margin. If the window ended
        // normally and the next one could not start at its first word (it begins within the minimum advance),
        // fall back to the fixed plan for it: commit the words that start before the margin, go on from there.
        if (keep == 0 && window.reached_eos) {
            const auto first = std::find_if(words.begin(), words.end(),
                [](const auto & word) { return word.start >= 0.0; });
            if (first != words.end() && first->start < min_advance_sec) {
                fixed_step = window_sec - edge_sec;
                for (size_t i = 0; i < words.size() && (words[i].start < 0.0 || words[i].start < fixed_step); ++i) {
                    if (words[i].start >= 0.0) {
                        keep = i + 1;
                    }
                }
            }
        }
    }
    double last_end = -1.0;
    for (size_t i = 0; i < keep; ++i) {
        last_end = std::max(last_end, words[i].end);
    }
    double advance;
    bool reach_back = false;
    if (fixed_step >= 0.0) {
        advance = fixed_step;
    } else if (last_end >= 0.0) {
        advance = last_end;
        reach_back = true;
    } else if (!final_window && keep < words.size() && words[keep].start >= 0.0) {
        advance = words[keep].start;
    } else {
        advance = window_sec;
    }
    if (final_window) {
        // The last window stopped early with speech left after its last word: decode the rest too.
        if (last_end < 0.0 || !window.reached_eos || window_sec - last_end < kTailSec ||
            active_seconds(speech, last_end, window_sec) < kTailSpeechSec) {
            return plan;
        }
    }
    // The next window's <ctx> prompt ends with the words committed here, and CrisperWhisper transcribes only what
    // follows its context. The reference's fixed windows re-hear the last `overlap_sec` of the previous one, so the
    // context's last words are in the audio; the next window reaches back that far into the committed audio too.
    // Starting right after the context makes the model look for it later in the audio: in intended mode it can
    // resume after a later repeat of the context's last words and skip the speech in between.
    if (reach_back) {
        advance -= overlap_sec;
    }
    advance = std::max(advance, min_advance_sec);
    const auto next = window.start + to_samples(advance);
    if (next < window.input_samples) {
        plan.next_start = next;
    }
    return plan;
}

}  // namespace engine::models::crisperwhisper
