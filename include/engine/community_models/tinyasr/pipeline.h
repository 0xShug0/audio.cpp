#pragma once

#include "engine/community_models/tinyasr/segmentation.h"
#include "engine/framework/core/backend.h"
#include "engine/framework/core/execution_context.h"

#include <future>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace engine::community_models::tinyasr {

// Resolves the session option auto|off: whether the session may decode a span next to the encoder pass of the following
// one. auto: on the CPU with at least 4 threads; with fewer the encoder misses the one of the decoder more than it gains.
inline bool select_pipeline_overlap(const std::string & policy, const core::ExecutionContext & execution) {
    if (policy != "auto" && policy != "off") {
        throw std::invalid_argument("tinyasr.pipeline_overlap=" + policy + " is not auto or off");
    }
    return policy == "auto" && execution.backend_type() == core::BackendType::Cpu && execution.config().threads >= 4;
}

// The decoder thread belongs to the run of the calling one, so cancelling the run stops it too. The library may use the
// thread again, so the end of the scope detaches it.
struct DecoderThreadRun {
    explicit DecoderThreadRun(std::shared_ptr<core::RunCancellationState> run) {
        core::set_thread_run_cancellation_state(std::move(run));
    }
    ~DecoderThreadRun() { core::set_thread_run_cancellation_state(nullptr); }
    DecoderThreadRun(const DecoderThreadRun &) = delete;
    DecoderThreadRun & operator=(const DecoderThreadRun &) = delete;
};

// Calls finish(span, decode(encode(samples, alone))) for the spans of a recording in their order; finish returns
// whether the utterance ended with the span.
//
// With `ahead`, a second thread decodes a span while the calling one encodes the span that follows if the utterance
// ends here. A wrong guess is encoded again, so the results do not depend on `ahead`. encode and finish always run on
// the calling thread; `alone` is false while the other one decodes, finish always runs alone.
template <typename Encode, typename Decode, typename Finish>
void process_spans(SpanPlanner planner, bool ahead, const Encode & encode, const Decode & decode,
                   const Finish & finish) {
    using Encoded = std::invoke_result_t<const Encode &, const runtime::TimeSpan &, bool>;
    std::optional<std::pair<runtime::TimeSpan, Encoded>> guessed;
    while (const auto span = planner.next()) {
        const auto & samples = span->samples;
        const bool hit = guessed && guessed->first.start_sample == samples.start_sample &&
                         guessed->first.end_sample == samples.end_sample;
        const Encoded encoded = hit ? std::move(guessed->second) : encode(samples, true);
        guessed.reset();
        const auto following = ahead ? planner.peek(true) : std::nullopt;
        if (!following) {
            planner.report(finish(*span, decode(encoded)));
            continue;
        }
        // If encode throws, the destructor of the future waits for the decoder.
        auto decoded = std::async(std::launch::async, [&, run = core::current_run_cancellation_state()] {
            const DecoderThreadRun scope(run);
            return decode(encoded);
        });
        guessed.emplace(following->samples, encode(following->samples, false));
        planner.report(finish(*span, decoded.get()));
    }
}

}  // namespace engine::community_models::tinyasr
