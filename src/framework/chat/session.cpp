#include "engine/framework/chat/session.h"

#include "engine/framework/debug/profiler.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/audio/conversion.h"
#include "engine/framework/audio/streaming_resampler.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <deque>
#include <stdexcept>
#include <utility>

namespace engine::chat {

namespace {
void require_audio_room(const std::string & model, int64_t frames, int rate, double limit,
                        const std::string & what, const std::string & remedy) {
    if (limit > 0 && frames > std::llround(limit * rate)) {
        const auto tenths = (frames * 10 + rate - 1) / rate;
        char maximum[32];
        char actual[32];
        std::snprintf(maximum, sizeof(maximum), "%.1f", limit);
        std::snprintf(actual, sizeof(actual), "%.1f", static_cast<double>(tenths) / 10);
        throw runtime::CapacityError(model + " encodes at most " + maximum + " s of audio in one pass, and " +
            what + " " + actual + " s; " + remedy);
    }
}

void append_delta(runtime::StreamEvent & dst, const runtime::StreamEvent & delta) {
    if (delta.audio_output) {
        if (dst.audio_output) runtime::append_audio_buffer(*dst.audio_output, *delta.audio_output);
        else dst.audio_output = delta.audio_output;
    }
    if (delta.partial_text) {
        if (dst.partial_text) dst.partial_text->text += delta.partial_text->text;
        else dst.partial_text = delta.partial_text;
    }
    dst.is_final |= delta.is_final;
}

struct CodecStream {
    DuplexSource source;
    enum class Encoding { Undecided, Complete, Incremental, Prefix } encoding = Encoding::Undecided;
    int input_rate = 0;
    int64_t source_frames = 0;
    int64_t consumed_frames = 0;
    int64_t code_base = 0;
    int64_t decoded_samples = 0;
    std::vector<int32_t> codes;
    runtime::AudioBuffer raw;
    int64_t target_samples() const {
        return static_cast<int64_t>(std::llround(static_cast<double>(source_frames) * source.sample_rate / input_rate));
    }

    int64_t frames(const std::vector<int32_t> & values) const {
        if (values.size() % static_cast<size_t>(source.codebooks) != 0) {
            throw std::runtime_error("Chat codec returned an incomplete code frame");
        }
        return static_cast<int64_t>(values.size() / static_cast<size_t>(source.codebooks));
    }

    std::vector<int32_t> predict(const int32_t * input, int64_t count) {
        std::vector<int32_t> output_codes;
        output_codes.reserve(static_cast<size_t>(count * source.codebooks));
        std::vector<int32_t> frame(static_cast<size_t>(source.codebooks));
        for (int64_t i = 0; i < count; ++i) {
            if (source.predict(input + i * source.codebooks, frame.data())) {
                output_codes.insert(output_codes.end(), frame.begin(), frame.end());
            }
        }
        return output_codes;
    }

    runtime::StreamEvent advance(bool flush) {
        runtime::StreamEvent event;
        if (source_frames == 0) return event;
        const auto target = target_samples();
        const auto wanted = flush ? (target + source.frame_samples - 1) / source.frame_samples : target / source.frame_samples;
        std::vector<int32_t> prefix;
        const auto * available_codes = &codes;
        int64_t base = code_base;
        if (encoding == Encoding::Prefix && wanted > consumed_frames) {
            auto mono = audio::convert_interleaved_audio_to_mono_linear_resampled(raw.samples, raw.sample_rate, raw.channels, source.sample_rate);
            mono.resize(static_cast<size_t>(wanted * source.frame_samples), 0.0f);
            prefix = source.encode({source.sample_rate, 1, std::move(mono)});
            if (frames(prefix) != wanted) throw std::runtime_error("Chat prefix encoder frame count mismatch");
            available_codes = &prefix;
            base = 0;
        }
        const int64_t available = std::min(wanted, base + frames(*available_codes));
        std::vector<int32_t> generated;
        if (available > consumed_frames) {
            generated = predict(available_codes->data() + (consumed_frames - base) * source.codebooks, available - consumed_frames);
            consumed_frames = available;
        }
        if (encoding == Encoding::Incremental && consumed_frames > code_base) {
            codes.erase(codes.begin(), codes.begin() + (consumed_frames - code_base) * source.codebooks);
            code_base = consumed_frames;
        }
        if (!generated.empty()) {
            auto decoded = source.decode_stream(generated, frames(generated));
            // Count decoded samples even when playback is muted. Only codec
            // padding is removed, never samples from an earlier played prefix.
            if (flush && decoded_samples + static_cast<int64_t>(decoded.samples.size()) > target)
                decoded.samples.resize(std::max<int64_t>(0, target - decoded_samples));
            decoded_samples += decoded.samples.size();
            if (!decoded.samples.empty()) event.audio_output = std::move(decoded);
        }
        if (source.take_text) {
            auto text = source.take_text();
            if (!text.empty()) event.partial_text = runtime::Transcript{std::move(text), ""};
        }
        return event;
    }

    void begin(const std::optional<runtime::AudioBuffer> & input) {
        source.reset_codec();
        if (input && !input->samples.empty()) {
            codes = source.encode(*input);
            frames(codes);
            encoding = Encoding::Complete;
        }
    }

    runtime::StreamEvent push(const runtime::AudioChunk & chunk) {
        if (encoding == Encoding::Undecided) {
            encoding = chunk.sample_rate == source.sample_rate && chunk.channels == 1 ?
                Encoding::Incremental : Encoding::Prefix;
        }
        input_rate = chunk.sample_rate;
        source_frames += chunk.samples.size() / chunk.channels;
        if (encoding == Encoding::Incremental) {
            const auto encoded = source.encode_stream({chunk.sample_rate, chunk.channels, chunk.samples}, false);
            frames(encoded);
            codes.insert(codes.end(), encoded.begin(), encoded.end());
        } else if (encoding == Encoding::Prefix) {
            runtime::append_audio_buffer(raw, {chunk.sample_rate, chunk.channels, chunk.samples});
        }
        return advance(false);
    }

    runtime::StreamEvent finish() {
        if (encoding == Encoding::Incremental) {
            const auto tail = source.encode_stream({source.sample_rate, 1, {}}, true);
            frames(tail);
            codes.insert(codes.end(), tail.begin(), tail.end());
        }
        return advance(true);
    }

    runtime::TaskResult run(const runtime::AudioBuffer & input) {
        const auto encoded = source.encode(input);
        const auto generated = predict(encoded.data(), frames(encoded));
        runtime::TaskResult result;
        if (!generated.empty()) {
            result.audio_output = source.decode(generated, frames(generated));
            const auto input_frames = input.samples.size() / static_cast<size_t>(input.channels);
            const auto target = static_cast<int64_t>(std::llround(static_cast<double>(input_frames) * source.sample_rate / input.sample_rate));
            if (target > 0) result.audio_output->samples.resize(static_cast<size_t>(target), 0.0f);
        }
        if (source.take_text) result.text_output = runtime::Transcript{source.take_text(), ""};
        return result;
    }
};
}  // namespace

struct Duplex::Impl {
    enum class Phase { Fresh, Listening, Closed, Finished } phase = Phase::Fresh;
    std::optional<CodecStream> codec;
    std::optional<DuplexPcmSource> pcm;
    std::optional<audio::StreamingLinearResampler> resampler;
    int input_rate = 0;
    int channels = 0;
    bool received = false;
    bool done = false;
    std::vector<float> pending;
    bool suspended = false;
    runtime::StreamEvent retained;

    runtime::StreamEvent advance(std::vector<float> samples) {
        const size_t hop = pcm->frame_samples;
        if (!hop) return pcm->advance(std::move(samples));
        runtime::StreamEvent event;
        size_t offset = 0;
        while (samples.size() - offset >= hop - pending.size()) {
            const auto first = samples.begin() + offset;
            const auto count = hop - pending.size();
            pending.insert(pending.end(), first, first + count);
            offset += count;
            auto frame = pcm->advance(std::move(pending));
            if (!event.audio_output && !event.partial_text) event = std::move(frame);
            else append_delta(event, frame);
            pending.clear();
            if (event.is_final) return event;
        }
        pending.insert(pending.end(), samples.begin() + offset, samples.end());
        return event;
    }

    runtime::StreamEvent publish(runtime::StreamEvent event) {
        done = event.is_final;
        if (suspended) return {};
        append_delta(retained, event);
        return event;
    }
};

Duplex::Duplex(DuplexSource source) : impl_(std::make_unique<Impl>()) {
    if (source.sample_rate <= 0 || source.frame_samples <= 0 || source.codebooks <= 0 || !source.encode || !source.encode_stream ||
        !source.reset_codec || !source.predict || !source.decode || !source.decode_stream) {
        throw std::invalid_argument("Duplex chat requires codec dimensions, encoder, predictor and decoder bindings");
    }
    impl_->codec.emplace().source = std::move(source);
}
Duplex::Duplex(DuplexPcmSource source) : impl_(std::make_unique<Impl>()) {
    if (source.input_rate <= 0 || !source.advance)
        throw std::invalid_argument("Duplex PCM requires an input rate and advance");
    impl_->retained.partial_text.emplace();
    impl_->pcm = std::move(source);
}
Duplex::~Duplex() = default;

runtime::StreamEvent Duplex::begin(const std::optional<runtime::AudioBuffer> & input) {
    auto & m = *impl_;
    if (m.phase != Impl::Phase::Fresh) throw std::logic_error("Duplex execution has already been used");
    if (m.codec) m.codec->begin(input);
    m.phase = Impl::Phase::Listening;
    if (m.pcm && m.pcm->start) return m.publish(m.pcm->start());
    return {};
}

runtime::StreamEvent Duplex::push(const runtime::AudioChunk & chunk) {
    auto & m = *impl_;
    if (m.phase != Impl::Phase::Listening) throw std::logic_error("Duplex chat input is not open");
    if (chunk.sample_rate <= 0 || chunk.channels <= 0 || chunk.samples.size() % chunk.channels)
        throw runtime::InvalidRequestError("Duplex chat audio requires a positive format and whole sample frames");
    if (!m.input_rate) {
        m.input_rate = chunk.sample_rate;
        m.channels = chunk.channels;
        if (m.pcm) m.resampler.emplace(chunk.sample_rate, m.pcm->input_rate);
    } else if (m.input_rate != chunk.sample_rate || m.channels != chunk.channels) {
        throw runtime::InvalidRequestError("Duplex chat input format changed during the conversation");
    }
    if (chunk.samples.empty() || m.done) return {};
    m.received = true;
    if (m.codec) return m.publish(m.codec->push(chunk));
    auto mono = audio::mixdown_interleaved_to_mono_average(chunk.samples, chunk.channels);
    return m.publish(m.advance(m.resampler->process(mono)));
}

void Duplex::end_input(const runtime::StreamEventCallback & emit) {
    auto & m = *impl_;
    if (m.phase == Impl::Phase::Closed) return;
    if (m.phase != Impl::Phase::Listening || (!m.received && !(m.pcm && m.pcm->start)))
        throw runtime::InvalidRequestError("Duplex chat requires audio before completion");
    m.phase = Impl::Phase::Closed;
    if (m.done) return;
    auto send = [&](runtime::StreamEvent delta) {
        auto event = m.publish(std::move(delta));
        if (emit && (event.audio_output || event.partial_text || event.is_final)) emit(event);
    };
    if (m.codec) {
        send(m.codec->finish());
    } else {
        if (m.resampler) {
            auto tail = m.resampler->process({}, true);
            if (!tail.empty()) send(m.advance(std::move(tail)));
        }
        while (!m.done && m.pcm->drain) {
            auto event = m.pcm->drain();
            if (!event) break;
            send(std::move(*event));
        }
    }
}

runtime::StreamEvent Duplex::end_input() {
    runtime::StreamEvent tail;
    end_input([&](const auto & event) { append_delta(tail, event); });
    return tail;
}

runtime::TaskResult Duplex::finalize() {
    end_input({});
    return interrupt();
}

runtime::TaskResult Duplex::interrupt() {
    auto & m = *impl_;
    if (m.phase != Impl::Phase::Listening && m.phase != Impl::Phase::Closed)
        throw std::logic_error("Duplex chat has not been started");
    m.phase = Impl::Phase::Finished;
    runtime::TaskResult result;
    result.audio_output = std::move(m.retained.audio_output);
    result.text_output = std::move(m.retained.partial_text);
    return result;
}

void Duplex::interrupt_output(int64_t played_frames) {
    auto & m = *impl_;
    if (m.phase != Impl::Phase::Listening) throw std::logic_error("Duplex chat input is not open");
    auto & audio = m.retained.audio_output;
    const int64_t available = audio ? audio->samples.size() / audio->channels : 0;
    if (played_frames < 0 || played_frames > available)
        throw runtime::InvalidRequestError("Played audio exceeds published duplex output");
    if (played_frames == 0) audio.reset();
    else audio->samples.resize(played_frames * audio->channels);
    m.suspended = true;
}

void Duplex::resume_output() {
    if (impl_->phase != Impl::Phase::Listening) throw std::logic_error("Duplex chat input is not open");
    impl_->suspended = false;
}

runtime::TaskResult Duplex::run(const runtime::AudioBuffer & input) {
    auto & m = *impl_;
    if (m.codec) {
        if (m.phase != Impl::Phase::Fresh) throw std::logic_error("Duplex execution has already been used");
        m.phase = Impl::Phase::Finished;
        return m.codec->run(input);
    }
    begin(std::nullopt);
    if (m.pcm->frame_samples) {
        auto mono = audio::convert_interleaved_audio_to_mono_linear_resampled(
            input.samples, input.sample_rate, input.channels, m.pcm->input_rate);
        // A prompt-generated frame leads the microphone by one hop. Only
        // advance where the next output frame starts inside the recording.
        const size_t hop = m.pcm->frame_samples;
        if (m.pcm->start && !mono.empty()) mono.resize(((mono.size() - 1) / hop) * hop);
        m.received = true;
        if (!m.done) m.publish(m.advance(std::move(mono)));
    } else {
        push({input.sample_rate, input.channels, 0, input.samples});
    }
    return finalize();
}

struct Session::Impl {
    std::string model_name;
    OpenTurn open;
    std::vector<Exchange> history;
    bool limited = false;
    struct Active {
        runtime::TaskRequest user;
        bool retain_history = false;
        UserTurn turn;
        runtime::AudioBuffer input;
        std::unique_ptr<Reply> reply;
        std::unique_ptr<Duplex> duplex;
        std::vector<ConversationTurn> history;
        size_t imported_turns = 0;
        std::unique_ptr<std::deque<runtime::StreamEvent>> ready;
        size_t published_samples = 0;
        size_t published_text_bytes = 0;

        void published(const runtime::StreamEvent & event) {
            if (event.partial_text) published_text_bytes += event.partial_text->text.size();
            if (event.audio_output) {
                output_channels = event.audio_output->channels;
                published_samples += event.audio_output->samples.size();
            }
        }

        int output_channels = 1;
        int64_t received_frames = 0;
    };
    std::unique_ptr<Active> active;

    Active & require_active() {
        if (!active) throw std::logic_error(model_name + " chat has not been started");
        return *active;
    }

    void commit_exchange(Exchange exchange) {
        auto & a = require_active();
        if (a.imported_turns == 0) {
            history.push_back(std::move(exchange));
            return;
        }
        // The decoded prefix precedes existing native history. Commit it only
        // with the new exchange, so cancellation/failure cannot import history.
        std::vector<Exchange> retained;
        retained.reserve(a.imported_turns + history.size() + 1);
        for (size_t index = 0; index < a.imported_turns; ++index) {
            // decode_conversation validated ordered question/reply pairs.
            const auto & artifact = exchange.user.input_artifacts[2 * index + 1];
            Exchange imported;
            imported.user.audio_input = a.history[index].question;
            imported.assistant.output_artifacts.push_back(artifact);
            imported.complete = artifact.meta.at("ended") == "true";
            imported.steps = a.history[index].reply;
            retained.push_back(std::move(imported));
        }
        for (auto & previous : history) retained.push_back(std::move(previous));
        retained.push_back(std::move(exchange));
        history = std::move(retained);
    }

    void start_reply(const runtime::AudioBuffer & input) {
        auto & a = require_active();
        if (a.reply) return;
        if (input.samples.empty()) throw runtime::InvalidRequestError(model_name + " s2s streaming received no audio");
        a.reply = a.turn.reply(input, a.history);
        if (!a.reply) throw std::logic_error(model_name + " returned an empty chat reply binding");
        if (a.retain_history) a.reply->retain_history();
        if (a.turn.return_codes) a.reply->enable_history(*a.turn.history_format, true);
    }
};

Session::Session(std::string model_name, OpenTurn open)
    : impl_(std::make_unique<Impl>()) {
    if (!open) throw std::invalid_argument("Chat session requires an inference binding");
    impl_->model_name = std::move(model_name);
    impl_->open = std::move(open);
}
Session::~Session() = default;

void Session::begin(const runtime::TaskRequest & request, HistoryMode history) { begin_user(request, true, history); }

void Session::begin_user(const runtime::TaskRequest & request, bool streaming, HistoryMode history) {
    if (impl_->active) throw std::logic_error("Finish or interrupt the current user turn before starting another");
    auto next = std::make_unique<Impl::Active>();
    next->retain_history = history == HistoryMode::Conversation;
    if (next->retain_history) {
        next->user = request;
        next->user.audio_input.reset();
    }
    next->turn = impl_->open(request, history);
    if (static_cast<bool>(next->turn.reply) == static_cast<bool>(next->turn.duplex) || next->turn.output_sample_rate <= 0) {
        throw std::invalid_argument("Chat turn must bind exactly one execution path and a positive output sample rate");
    }
    if (next->turn.return_codes && !next->turn.history_format) {
        throw std::invalid_argument("Chat artifact export requires a declared history wire format");
    }
    if (next->turn.history_format) {
        next->history = decode_conversation(*next->turn.history_format, request.input_artifacts, next->turn.max_reply_steps);
        next->imported_turns = next->history.size();
    }
    if (next->retain_history) {
        for (const auto & exchange : impl_->history) {
            if (exchange.user.audio_input) next->history.push_back({*exchange.user.audio_input, exchange.steps});
        }
    }
    if (next->retain_history && next->turn.history_format) {
        const auto & format = *next->turn.history_format;
        int64_t steps = 0;
        require_conversation_room(format, steps, true, next->turn.max_reply_steps);
        for (const auto & turn : next->history) {
            if (format.question_steps) {
                steps += format.question_steps(turn.question);
                require_conversation_room(format, steps, true, next->turn.max_reply_steps);
            }
            steps += static_cast<int64_t>(turn.reply.size());
            require_conversation_room(format, steps, true, next->turn.max_reply_steps);
        }
    }
    for (size_t index = 0; index < next->history.size(); ++index) {
        const auto & question = next->history[index].question;
        require_audio_room(impl_->model_name, static_cast<int64_t>(question.samples.size() / static_cast<size_t>(question.channels)),
            question.sample_rate, next->turn.max_audio_seconds, "the question of earlier turn " + std::to_string(index + 1) + " is",
            "leave that turn out, or raise the limit");
    }
    if (next->turn.history_prefix_steps && !next->history.empty()) {
        const auto prefix_steps = next->turn.history_prefix_steps(next->history);
        if (!next->turn.history_format) throw std::invalid_argument("Chat prompt preflight requires a context budget");
        require_conversation_room(*next->turn.history_format, prefix_steps, true, next->turn.max_reply_steps);
    }
    if (next->turn.duplex) {
        next->duplex = next->turn.duplex();
        // PCM conversations can finish silently and still have a defined output format.
        if (next->duplex->impl_->pcm)
            next->duplex->impl_->retained.audio_output = runtime::AudioBuffer{next->turn.output_sample_rate, 1, {}};
        next->ready = std::make_unique<std::deque<runtime::StreamEvent>>();
        if (streaming) {
            auto opening = next->duplex->begin(request.audio_input);
            if (opening.audio_output || opening.partial_text || opening.is_final)
                next->ready->push_back(std::move(opening));
        }
    }
    impl_->limited = false;
    impl_->active = std::move(next);
}

void Session::push_audio(const runtime::AudioChunk & chunk) {
    auto & a = impl_->require_active();
    if (a.reply) throw std::logic_error(impl_->model_name + " s2s takes no more audio once the reply has started");
    if (chunk.sample_rate <= 0 || chunk.channels <= 0 || chunk.samples.size() % static_cast<size_t>(chunk.channels) != 0) {
        throw runtime::InvalidRequestError("Chat audio chunks require a positive format and whole sample frames");
    }
    if (a.input.sample_rate == 0) {
        a.input.sample_rate = chunk.sample_rate;
        a.input.channels = chunk.channels;
    } else if (a.input.sample_rate != chunk.sample_rate || a.input.channels != chunk.channels) {
        throw runtime::InvalidRequestError("Chat audio chunk format changed during the turn");
    }
    const auto frames = static_cast<int64_t>(chunk.samples.size() / static_cast<size_t>(chunk.channels));
    require_audio_room(impl_->model_name, a.received_frames + frames, chunk.sample_rate,
        a.turn.max_audio_seconds, "the question so far is", "send a shorter one, or raise the limit");
    if (a.duplex) {
        auto event = a.duplex->push(chunk);
        if (a.retain_history) a.input.samples.insert(a.input.samples.end(), chunk.samples.begin(), chunk.samples.end());
        if (event.audio_output || event.partial_text || event.is_final) a.ready->push_back(std::move(event));
    } else {
        a.input.samples.insert(a.input.samples.end(), chunk.samples.begin(), chunk.samples.end());
    }
    a.received_frames += frames;
}

void Session::end_turn() {
    auto & active = impl_->require_active();
    if (!active.duplex) impl_->start_reply(active.input);
}
void Session::end_input() {
    auto & active = impl_->require_active();
    if (active.duplex) {
        active.duplex->end_input([&](const auto & event) { active.ready->push_back(event); });
    } else {
        end_turn();
    }
}

Duplex * Session::active_duplex() const {
    return impl_->active ? impl_->active->duplex.get() : nullptr;
}

std::optional<runtime::StreamEvent> Session::poll() {
    auto & active = impl_->require_active();
    if (active.duplex) {
        if (active.ready->empty()) return std::nullopt;
        auto event = std::move(active.ready->front());
        active.ready->pop_front();
        active.published(event);
        return event;
    }
    if (!active.reply) return std::nullopt;
    return active.reply->next();
}

runtime::TaskResult Session::finalize() {
    auto & a = impl_->require_active();
    runtime::TaskResult result;
    if (a.duplex) {
        result = a.duplex->finalize();
    } else if (a.reply) {
        impl_->limited = a.reply->done() && !a.reply->reached_eos();
        result = a.reply->finalize();
    } else {
        result.audio_output = runtime::AudioBuffer{a.turn.output_sample_rate, 1, {}};
        result.text_output = runtime::Transcript{"", a.turn.language};
        if (a.turn.return_codes && a.turn.history_format) {
            result.output_artifacts.push_back(encode_reply(*a.turn.history_format, {}, false));
        }
    }
    if (a.retain_history && !a.input.samples.empty()) {
        a.user.audio_input = std::move(a.input);
        impl_->commit_exchange({std::move(a.user), result, a.duplex || (a.reply && a.reply->reached_eos()), a.reply ? a.reply->steps() : std::vector<ReplyStep>{}});
    }
    impl_->active.reset();
    return result;
}

runtime::TaskResult Session::run(const runtime::TaskRequest & request, HistoryMode history) {
    if (!request.audio_input) throw runtime::InvalidRequestError(impl_->model_name + " s2s requires audio_input");
    const auto & audio = *request.audio_input;
    if (audio.sample_rate <= 0 || audio.channels <= 0 || audio.samples.empty() || audio.samples.size() % static_cast<size_t>(audio.channels) != 0) {
        throw runtime::InvalidRequestError(impl_->model_name + " chat requires nonempty audio with a valid format");
    }
    begin_user(request, false, history);
    try {
        const auto & input = *request.audio_input;
        if (impl_->active->duplex) {
            auto result = impl_->active->duplex->run(input);
            if (impl_->active->retain_history) impl_->commit_exchange({request, result, true, {}});
            impl_->active.reset();
            return result;
        }
        auto & active = *impl_->active;
        require_audio_room(impl_->model_name, static_cast<int64_t>(input.samples.size() / static_cast<size_t>(input.channels)),
            input.sample_rate, active.turn.max_audio_seconds, "the question is", "send a shorter one, or raise the limit");
        if (active.retain_history) active.input = input;
        impl_->start_reply(input);
        active.reply->run();
        return finalize();
    } catch (...) {
        impl_->active.reset();
        throw;
    }
}

void Session::interrupt() {
    if (impl_->active && impl_->active->retain_history && impl_->active->duplex && !impl_->active->input.samples.empty()) {
        auto & a = *impl_->active;
        auto prefix = a.duplex->interrupt();
        if (prefix.text_output) prefix.text_output->text.resize(a.published_text_bytes);
        if (prefix.audio_output) prefix.audio_output->samples.resize(a.published_samples);
        a.user.audio_input = std::move(a.input);
        impl_->commit_exchange({std::move(a.user), std::move(prefix), false, {}});
        impl_->active.reset();
    } else if (impl_->active && impl_->active->retain_history && impl_->active->reply) {
        (void)finalize();
    } else {
        impl_->active.reset();
    }
}
void Session::interrupt_output(int64_t played_frames) {
    auto & a = impl_->require_active();
    if (!a.duplex) throw runtime::InvalidRequestError("Output interruption requires duplex chat");
    if (played_frames < 0 || played_frames > static_cast<int64_t>(a.published_samples / static_cast<size_t>(a.output_channels))) {
        throw runtime::InvalidRequestError("Played audio exceeds published chat output");
    }
    a.duplex->interrupt_output(played_frames);
    // Only queued deltas are unpublished. Already delivered text has no
    // sample-accurate alignment with the caller's playback position.
    auto & text = a.duplex->impl_->retained.partial_text;
    if (text) text->text.resize(a.published_text_bytes);
    a.ready->clear();
    a.published_samples = static_cast<size_t>(played_frames) * static_cast<size_t>(a.output_channels);
}
void Session::resume_output() {
    auto & a = impl_->require_active();
    if (!a.duplex) throw runtime::InvalidRequestError("Output resumption requires duplex chat");
    a.duplex->resume_output();
}
void Session::cancel() { impl_->active.reset(); }

void Session::reset() {
    impl_->active.reset();
    impl_->history.clear();
    impl_->limited = false;
}
void Session::clear_history() {
    if (impl_->active) throw std::logic_error("Interrupt the current turn before clearing chat history");
    impl_->history.clear();
}
const std::vector<Exchange> & Session::history() const { return impl_->history; }

void TaskSession::bind_chat(std::string model_name, OpenTurn open, runtime::StreamingPolicy policy) {
    if (chat_) throw std::logic_error("Chat task binding is already installed");
    policy_ = policy;
    chat_ = std::make_unique<Session>(std::move(model_name), std::move(open));
}
Session & TaskSession::conversation() { return *chat_; }

runtime::TaskResult TaskSession::run(const runtime::TaskRequest & request) {
    const auto start = std::chrono::steady_clock::now();
    auto result = chat_->run(request, HistoryMode::Request);
    debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(start));
    return result;
}
runtime::StreamingPolicy TaskSession::streaming_policy() const { return policy_; }
bool TaskSession::reply_limited() const { return chat_->reply_limited(); }
bool Session::reply_limited() const {
    const auto & a = impl_->active;
    return a && a->reply ? a->reply->done() && !a->reply->reached_eos() : impl_->limited;
}
void TaskSession::start_stream(const runtime::TaskRequest & request) {
    if (run_mode() != runtime::RunMode::Streaming) throw runtime::InvalidRequestError("Chat streaming requires a streaming session");
    reset();
    stream_start_ = std::chrono::steady_clock::now();
    chat_->begin(request, HistoryMode::Request);
    if (sink_ && chat_->active_duplex()) {
        if (auto opening = chat_->poll()) sink_(*opening);
    }
}
std::optional<runtime::StreamEvent> TaskSession::next_stream_event() { chat_->end_turn(); return chat_->poll(); }
void TaskSession::set_stream_event_sink(runtime::StreamEventCallback sink) {
    // PullEvents callers forward the returned events themselves.
    if (policy_.output == runtime::StreamingOutputKind::FinalResult) sink_ = std::move(sink);
}
runtime::TaskResult TaskSession::finish_stream() {
    if (sink_) {
        if (auto * duplex = chat_->active_duplex()) duplex->end_input(sink_);
    }
    auto result = chat_->finalize();
    debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(stream_start_));
    return result;
}
void TaskSession::reset() { chat_->cancel(); }
runtime::StreamEvent TaskSession::process_audio_chunk(const runtime::AudioChunk & chunk) {
    chat_->push_audio(chunk);
    auto event = chat_->poll();
    if (!event) return {};
    if (!sink_ && chat_->active_duplex()) {
        // A caller without a sink may still have the opening event queued.
        while (auto next = chat_->poll()) append_delta(*event, *next);
    }
    return std::move(*event);
}
runtime::TaskResult TaskSession::finalize() { return policy_.output == runtime::StreamingOutputKind::FinalResult ? finish_stream() : runtime::TaskResult{}; }

}  // namespace engine::chat
