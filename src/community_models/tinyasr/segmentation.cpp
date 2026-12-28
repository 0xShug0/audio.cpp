#include "engine/community_models/tinyasr/segmentation.h"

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
constexpr int64_t kLongPause = 94 * 512;  // 3 s in VAD frames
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

SpanPlanner::SpanPlanner(const std::vector<float> & mono, const std::vector<runtime::TimeSpan> & speech,
                         bool split_at_pauses)
    : mono_(&mono), speech_(&speech), split_at_pauses_(split_at_pauses),
      start_(speech.empty() ? 0 : segment_start(speech.front().start_sample - kLeadIn)) {}

int64_t SpanPlanner::pause_after(size_t i) const {
    const auto & speech = *speech_;
    return i + 1 == speech.size() ? std::numeric_limits<int64_t>::max()
                                  : speech[i + 1].start_sample - speech[i].end_sample;
}

int64_t SpanPlanner::end_after(size_t i) const {
    const auto & speech = *speech_;
    const int64_t end =
        std::min({speech[i].end_sample + kTail, start_ + kMaxSegment, static_cast<int64_t>(mono_->size())});
    return i + 1 == speech.size() ? end : std::min(end, speech[i + 1].start_sample);
}

void SpanPlanner::open(size_t i, int64_t end) {
    start_ = std::max(end, segment_start((*speech_)[i].start_sample - kNextLeadIn));
    first_ = i;
}

std::optional<Span> SpanPlanner::next() {
    for (; region_ < speech_->size(); ++region_) {
        const int64_t speech_end = (*speech_)[region_].end_sample;
        if (speech_end - start_ > kMaxSegment) {
            cut_.reset();
            for (size_t k = first_; k < region_; ++k) {
                if ((*speech_)[k].end_sample - start_ >= kMaxSegment / 2 &&
                    (!cut_ || pause_after(k) > pause_after(*cut_))) {
                    cut_ = k;
                }
            }
            span_ = {{start_, cut_ ? end_after(*cut_) : quiet_cut(*mono_, start_)}, SpanEnd::Limit};
            return span_;
        }
        const int64_t pause = pause_after(region_);
        if (pause >= (split_at_pauses_ ? kMinPause : kLongPause)) {
            span_ = {{start_, end_after(region_)}, pause >= kLongPause ? SpanEnd::Final : SpanEnd::Pause};
            return span_;
        }
    }
    return std::nullopt;
}

void SpanPlanner::report(bool accepted) {
    const int64_t end = span_.samples.end_sample;
    if (span_.end == SpanEnd::Limit) {
        if (cut_) {
            region_ = *cut_ + 1;
            open(region_, end);
        } else {
            start_ = end;
            first_ = region_;
        }
        return;
    }
    if ((span_.end == SpanEnd::Final || accepted) && region_ + 1 < speech_->size()) {
        open(region_ + 1, end);
    }
    ++region_;
}

std::optional<Span> SpanPlanner::peek(bool accepted) const {
    auto planner = *this;
    planner.report(accepted);
    return planner.next();
}

}  // namespace engine::community_models::tinyasr
