#pragma once

#include "engine/framework/runtime/session.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace engine::community_models::tinyasr {

// Throws InvalidRequestError for samples that are not finite or above 1000. Speech scaled to a peak of 1000 is still
// recognized; at the 16-bit integer scale the text is empty, and at about 1e20 the energies overflow to NaN scores.
void check_samples(const std::vector<float> & samples);

enum class SpanEnd {
    Pause,  // a pause: the end-of-utterance head decides whether the utterance ends here
    Final,  // the utterance ends here
    Limit,  // the length limit: the utterance goes on in the next span
};

struct Span {
    runtime::TimeSpan samples;  // 16 kHz
    SpanEnd end = SpanEnd::Final;
};

// Splits a recording at its pauses. `speech` holds the VAD regions in 16 kHz samples, in order. A pause of at least
// 0.48 s is offered to the end-of-utterance head; if the head declines, the span grows to the next pause and is
// decoded again from its start. A pause of 3 s always ends the utterance, and no span is longer than 20 s.
class SpanPlanner {
public:
    // Keeps references to both.
    // Only the end-of-utterance head can tell whether a short pause ends an utterance: without it pass false.
    SpanPlanner(const std::vector<float> & mono, const std::vector<runtime::TimeSpan> & speech,
                bool split_at_pauses = true);

    // The next span to decode; report() must follow. Empty at the end of the recording.
    std::optional<Span> next();
    // Whether the utterance ended with the span of next(); matters for SpanEnd::Pause only.
    void report(bool accepted);
    // What next() will return after report(accepted).
    std::optional<Span> peek(bool accepted) const;

private:
    int64_t pause_after(size_t region) const;
    int64_t end_after(size_t region) const;
    void open(size_t region, int64_t end);

    const std::vector<float> * mono_;
    const std::vector<runtime::TimeSpan> * speech_;
    bool split_at_pauses_ = true;
    int64_t start_ = 0;          // of the open span
    size_t first_ = 0;           // its first speech region
    size_t region_ = 0;          // its last one so far
    Span span_;                  // returned by next()
    std::optional<size_t> cut_;  // region before the pause where the length limit cuts it
};

}  // namespace engine::community_models::tinyasr
