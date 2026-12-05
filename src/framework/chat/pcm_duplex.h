#pragma once

#include "engine/framework/audio/streaming_resampler.h"
#include "engine/framework/chat/session.h"

namespace engine::chat {

class PcmDuplex {
public:
    explicit PcmDuplex(PcmDuplexSource source);

    runtime::StreamEvent begin();
    runtime::StreamEvent push(const runtime::AudioChunk & chunk);
    runtime::StreamEvent end_input();
    runtime::TaskResult finalize();
    runtime::TaskResult interrupt();
    void interrupt_output(int64_t played_frames, std::optional<size_t> published_text_bytes);
    void resume_output();
    runtime::TaskResult run(const runtime::AudioBuffer & input);

private:
    void require_open() const;
    void emit(runtime::StreamEvent frame, runtime::StreamEvent & output);
    runtime::StreamEvent consume(std::vector<float> samples);

    PcmDuplexSource source_;
    std::optional<audio::StreamingLinearResampler> resampler_;
    std::vector<float> pending_;
    runtime::AudioBuffer audio_;
    runtime::Transcript text_;
    int input_rate_ = 0;
    int input_channels_ = 0;
    bool used_ = false;
    bool open_ = false;
    bool finished_ = false;
    bool muted_ = false;
};

}  // namespace engine::chat
