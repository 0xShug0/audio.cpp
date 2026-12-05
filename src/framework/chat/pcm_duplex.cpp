#include "pcm_duplex.h"

#include "engine/framework/audio/conversion.h"
#include "engine/framework/runtime/errors.h"

#include <stdexcept>

namespace engine::chat {

PcmDuplex::PcmDuplex(PcmDuplexSource source) : source_(std::move(source)) {
    if (source_.sample_rate <= 0 || source_.frame_samples <= 0 || !source_.start || !source_.step) {
        throw std::invalid_argument("PCM duplex needs an audio format and frame callbacks");
    }
    audio_ = {source_.sample_rate, 1, {}};
}

void PcmDuplex::require_open() const {
    if (!open_) throw std::logic_error("PCM duplex input is closed");
}

void PcmDuplex::emit(runtime::StreamEvent frame, runtime::StreamEvent & output) {
    if (!frame.audio_output || frame.audio_output->sample_rate != source_.sample_rate ||
        frame.audio_output->channels != 1 ||
        frame.audio_output->samples.size() != static_cast<size_t>(source_.frame_samples)) {
        throw std::runtime_error("PCM duplex returned an invalid output frame");
    }
    if (!muted_) {
        runtime::append_audio_buffer(audio_, *frame.audio_output);
        if (!output.audio_output) output.audio_output = runtime::AudioBuffer{source_.sample_rate, 1, {}};
        runtime::append_audio_buffer(*output.audio_output, *frame.audio_output);
    }
    if (frame.partial_text) {
        text_.text += frame.partial_text->text;
        text_.language = frame.partial_text->language;
        if (!output.partial_text) output.partial_text = runtime::Transcript{"", text_.language};
        output.partial_text->text += frame.partial_text->text;
    }
    finished_ = output.is_final = frame.is_final;
}

runtime::StreamEvent PcmDuplex::begin() {
    if (used_) throw std::logic_error("PCM duplex has already been used");
    used_ = open_ = true;
    runtime::StreamEvent event;
    emit(source_.start(), event);
    return event;
}

runtime::StreamEvent PcmDuplex::push(const runtime::AudioChunk & chunk) {
    require_open();
    if (chunk.sample_rate <= 0 || chunk.channels <= 0 ||
        chunk.samples.size() % static_cast<size_t>(chunk.channels) != 0) {
        throw runtime::InvalidRequestError("PCM duplex input requires complete audio sample frames");
    }
    if (!resampler_) {
        input_rate_ = chunk.sample_rate;
        input_channels_ = chunk.channels;
        resampler_.emplace(input_rate_, source_.sample_rate);
    } else if (chunk.sample_rate != input_rate_ || chunk.channels != input_channels_) {
        throw runtime::InvalidRequestError("PCM duplex input format changed");
    }
    if (finished_) return {};
    return consume(resampler_->process(audio::mixdown_interleaved_to_mono_average(chunk.samples, chunk.channels)));
}

runtime::StreamEvent PcmDuplex::consume(std::vector<float> samples) {
    runtime::StreamEvent event;
    const auto hop = static_cast<size_t>(source_.frame_samples);
    pending_.insert(pending_.end(), samples.begin(), samples.end());
    size_t consumed = 0;
    while (!finished_ && pending_.size() - consumed >= hop) {
        const auto frame = pending_.begin() + consumed;
        emit(source_.step(std::vector<float>(frame, frame + hop)), event);
        consumed += hop;
    }
    pending_.erase(pending_.begin(), finished_ ? pending_.end() : pending_.begin() + consumed);
    return event;
}

runtime::StreamEvent PcmDuplex::end_input() {
    if (!open_) return {};
    auto event = resampler_ && !finished_ ? consume(resampler_->process({}, true)) : runtime::StreamEvent{};
    pending_.clear();
    open_ = false;
    return event;
}

runtime::TaskResult PcmDuplex::finalize() {
    if (!used_) throw std::logic_error("PCM duplex has not started");
    (void)end_input();
    runtime::TaskResult result;
    if (!audio_.samples.empty()) result.audio_output = std::move(audio_);
    result.text_output = std::move(text_);
    return result;
}

runtime::TaskResult PcmDuplex::interrupt() {
    open_ = false;
    return finalize();
}

void PcmDuplex::interrupt_output(int64_t played_frames, std::optional<size_t> published_text_bytes) {
    require_open();
    if (played_frames < 0 || static_cast<size_t>(played_frames) > audio_.samples.size()) {
        throw runtime::InvalidRequestError("played audio exceeds PCM duplex output");
    }
    audio_.samples.resize(static_cast<size_t>(played_frames));
    if (published_text_bytes && *published_text_bytes < text_.text.size()) text_.text.resize(*published_text_bytes);
    muted_ = true;
}

void PcmDuplex::resume_output() {
    require_open();
    muted_ = false;
}

runtime::TaskResult PcmDuplex::run(const runtime::AudioBuffer & input) {
    const auto mono = audio::convert_interleaved_audio_to_mono_linear_resampled(
        input.samples, input.sample_rate, input.channels, source_.sample_rate);
    (void)begin();
    const auto hop = static_cast<size_t>(source_.frame_samples);
    runtime::StreamEvent event;
    // The prompt leads by one frame. The user's last padded frame would
    // generate audio beyond the recording's output clock.
    for (size_t i = 0; !finished_ && mono.size() - i > hop; i += hop) {
        emit(source_.step(std::vector<float>(mono.begin() + i, mono.begin() + i + hop)), event);
        event = {};
    }
    return finalize();
}

}  // namespace engine::chat
