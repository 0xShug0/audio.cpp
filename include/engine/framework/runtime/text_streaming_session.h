#pragma once

#include "engine/framework/runtime/session.h"

namespace engine::runtime {

// Optional word/chunk-in, audio-out session. Existing streaming sessions retain
// their contracts; callers discover this interface explicitly with dynamic_cast.
// Chunks end on word boundaries. A null event means more input is needed, or the
// final input has drained. finish_text_stream requires final input and a drained
// generator. Model-specific live controls use its normalized request options.
class ITextStreamingVoiceTaskSession : public virtual IVoiceTaskSession {
public:
    virtual void start_text_stream(const TaskRequest & request) = 0;
    virtual void append_text(const Transcript & chunk,
        const std::unordered_map<std::string, std::string> & options, bool final) = 0;
    virtual std::optional<StreamEvent> next_text_stream_event() = 0;
    virtual TaskResult finish_text_stream() = 0;
    virtual void reset_text_stream() = 0;
};

}  // namespace engine::runtime
