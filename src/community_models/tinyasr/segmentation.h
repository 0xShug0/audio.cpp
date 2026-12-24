#pragma once

#include "engine/framework/runtime/session.h"

#include <functional>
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

// Decodes 16 kHz samples [start, end). The result matters for SpanEnd::Pause only: true if the utterance ended.
using DecodeSpan = std::function<bool(const runtime::TimeSpan & span, SpanEnd end)>;

// Splits a recording at its pauses. `speech` holds the VAD regions in 16 kHz samples, in order. A pause of at least
// 0.48 s is offered to the end-of-utterance head; if the head declines, the span grows to the next pause and is
// decoded again from its start. A pause of 3 s always ends the utterance, and no span is longer than 20 s.
void segment_speech(const std::vector<float> & mono, const std::vector<runtime::TimeSpan> & speech,
                    const DecodeSpan & decode);

}  // namespace engine::community_models::tinyasr
