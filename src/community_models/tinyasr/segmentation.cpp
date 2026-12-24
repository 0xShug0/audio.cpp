#include "segmentation.h"

#include "engine/framework/audio/chunking.h"
#include "engine/framework/runtime/errors.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>

namespace engine::community_models::tinyasr {
namespace {

constexpr float kMaxAmplitude = 1000.0F;
// Matched to the published recognizer's texts, except where noted.
constexpr int64_t kLeadIn = 16000;        // audio kept before the first speech
constexpr int64_t kTail = 3840;           // audio kept after the last speech of a segment, 0.24 s
constexpr int64_t kStartGrid = 640;       // segments start on a 40 ms grid
constexpr int64_t kMinPause = 15 * 512;   // 0.48 s in VAD frames
constexpr int64_t kLongPause = 94 * 512;  // 3 s in VAD frames; seen when using the published library, not verified
// Assumption: where a segment starts after an earlier one closed is not known. Several rules give equally close texts.
constexpr int64_t kNextLeadIn = 3200;
// The limit comes from using the published library through its API and from its texts, not from its documentation. Where
// it cuts then is not known, so the rule is ours: at the longest pause in the second half of the window, or at the
// quietest 100 ms of its last 5 s.
constexpr int64_t kMaxSegment = 20 * 16000;
constexpr int64_t kQuietSearch = 5 * 16000;
constexpr int64_t kQuietWindow = 1600;

int64_t segment_start(int64_t sample) {
    return std::max<int64_t>(0, sample + kStartGrid / 2) / kStartGrid * kStartGrid;
}

int64_t quiet_cut(const std::vector<float> & mono, int64_t start) {
    // One sample more than the limit makes the planner split.
    const auto end = std::min(static_cast<int64_t>(mono.size()), start + kMaxSegment + 1);
    const std::vector<float> window(mono.begin() + start, mono.begin() + end);
    return start + audio::plan_quiet_energy_audio_chunks(window, {kMaxSegment, kQuietSearch, kQuietWindow})
                       .front().end_sample;
}

}  // namespace

void check_samples(const std::vector<float> & samples) {
    // Written so that NaN fails the comparison.
    if (!std::all_of(samples.begin(), samples.end(), [](float sample) { return std::abs(sample) <= kMaxAmplitude; })) {
        throw runtime::InvalidRequestError("TinyASR audio samples must be finite and scaled to [-1, 1]");
    }
}

void segment_speech(const std::vector<float> & mono, const std::vector<runtime::TimeSpan> & speech,
                    const DecodeSpan & decode) {
    if (speech.empty()) {
        return;
    }
    const auto total = static_cast<int64_t>(mono.size());
    int64_t start = segment_start(speech.front().start_sample - kLeadIn);
    size_t first = 0;  // first speech region of the open span
    const auto pause_after = [&](size_t i) {
        return i + 1 == speech.size() ? std::numeric_limits<int64_t>::max()
                                      : speech[i + 1].start_sample - speech[i].end_sample;
    };
    const auto end_after = [&](size_t i) {
        const int64_t end = std::min({speech[i].end_sample + kTail, start + kMaxSegment, total});
        return i + 1 == speech.size() ? end : std::min(end, speech[i + 1].start_sample);
    };
    // Continue with region i; `end` is where the previous span ended.
    const auto open = [&](size_t i, int64_t end) {
        start = std::max(end, segment_start(speech[i].start_sample - kNextLeadIn));
        first = i;
    };
    for (size_t i = 0; i < speech.size();) {
        if (speech[i].end_sample - start > kMaxSegment) {
            std::optional<size_t> best;
            for (size_t k = first; k < i; ++k) {
                if (speech[k].end_sample - start >= kMaxSegment / 2 && (!best || pause_after(k) > pause_after(*best))) {
                    best = k;
                }
            }
            const int64_t end = best ? end_after(*best) : quiet_cut(mono, start);
            decode({start, end}, SpanEnd::Limit);
            if (best) {
                i = *best + 1;
                open(i, end);
            } else {
                start = end;
                first = i;
            }
            continue;
        }
        const int64_t pause = pause_after(i);
        if (pause >= kMinPause) {
            const int64_t end = end_after(i);
            const bool final = pause >= kLongPause;
            const bool accepted = decode({start, end}, final ? SpanEnd::Final : SpanEnd::Pause);
            if ((final || accepted) && i + 1 < speech.size()) {
                open(i + 1, end);
            }
        }
        ++i;
    }
}

}  // namespace engine::community_models::tinyasr
