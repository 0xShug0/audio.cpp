#include "engine/framework/audio/conversion.h"
#include "engine/framework/audio/wav_reader.h"
#include "engine/framework/core/backend.h"
#include "engine/framework/debug/trace.h"
#include "engine/framework/runtime/registry.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Sequential integration test; no private model/runtime entry points.
// Usage: mrt3_lifecycle MODEL.gguf INPUT.wav cuda|cpu|vulkan --log FILE
// INPUT must contain at least four seconds of mono/stereo real audio. Fixture
// normalization uses framework audio conversion before timing. CUDA runs the full
// lifecycle sequence; CPU/Vulkan only check successful masked stream completion.
// Runtime timings are captured with the framework logger's callback and written
// to FILE.metrics.csv. First use remains distinct from the warmed repeat.
namespace {
namespace rt = engine::runtime;
namespace debug = engine::debug;
constexpr size_t kFrame = 1920;
constexpr size_t kStereoFrame = kFrame * 2;
constexpr size_t kLongFrames = 100;  // Four seconds: crosses the 50-frame context window.
constexpr size_t kMaskedFrames = 8;

void require(bool condition, const std::string & message) {
    if (!condition) throw std::runtime_error(message);
}

void check_audio(const rt::AudioBuffer & audio) {
    require(audio.sample_rate == 48000 && audio.channels == 2, "Invalid MRT3 output format");
    require(!audio.samples.empty(), "Missing MRT3 output audio");
    require(audio.samples.size() % kStereoFrame == 0, "Output is not a whole stereo codec frame");
    for (float value : audio.samples) require(std::isfinite(value), "Non-finite MRT3 output sample");
}

void exact(const std::vector<float> & actual, const std::vector<float> & expected, const std::string & label) {
    require(actual.size() == expected.size(), label + ": sample counts differ");
    require(actual == expected, label + ": waveform is not exactly repeatable");
}

template<class Fn>
void expect_lifecycle_error(Fn && operation, const std::string & label) {
    bool rejected = false;
    try { operation(); }
    catch (const std::runtime_error &) { rejected = true; }
    require(rejected, label + ": invalid lifecycle operation was accepted");
}

// Observe existing canonical timing keys; do not introduce model instrumentation
// or substitute end-of-run latency for time to first audio.
class CaseMetrics {
public:
    CaseMetrics(std::string id, std::ofstream & csv) : id_(std::move(id)), csv_(csv) {
        debug::log_message(debug::LogLevel::Info, "magenta_realtime_3.lifecycle", "begin " + id_);
        debug::set_log_callback([](debug::LogLevel, const char * text, void * data) {
            auto & self = *static_cast<CaseMetrics *>(data);
            const std::string line(text);
            const auto bracket = line.find("] ");
            if (bracket == std::string::npos) return;
            std::istringstream fields(line.substr(bracket + 2));
            std::string key;
            fields >> key;
            if (key != "session.wall_ms" && key != "session.ttfa_ms") return;
            double value = 0;
            if (!(fields >> value) || !std::isfinite(value) || value < 0) {
                self.invalid_ = true;
                return;
            }
            if (key == "session.wall_ms") { self.wall_ms_ = value; ++self.wall_count_; }
            else { self.ttfa_ms_ = value; ++self.ttfa_count_; }
        }, this);
    }
    ~CaseMetrics() { debug::set_log_callback(nullptr, nullptr); }
    CaseMetrics(const CaseMetrics &) = delete;
    CaseMetrics & operator=(const CaseMetrics &) = delete;

    void report(size_t samples, size_t events, size_t final_audio_samples = 0) {
        debug::set_log_callback(nullptr, nullptr);
        require(!invalid_ && wall_count_ == 1 && ttfa_count_ == 1,
                id_ + ": expected exactly one valid session.wall_ms and session.ttfa_ms");
        require(*wall_ms_ >= *ttfa_ms_, id_ + ": TTFA exceeds session wall time");
        csv_ << id_ << ',' << *wall_ms_ << ',' << *ttfa_ms_ << ','
             << static_cast<double>(samples) / 96000.0 << ',' << samples << ',' << events << ','
             << final_audio_samples << '\n';
        csv_.flush();
        require(static_cast<bool>(csv_), "Cannot save MRT3 lifecycle metrics");
        std::cout << id_ << " session.wall_ms=" << *wall_ms_ << " session.ttfa_ms=" << *ttfa_ms_
                  << " samples=" << samples << " events=" << events << '\n';
        debug::log_message(debug::LogLevel::Info, "magenta_realtime_3.lifecycle", "pass " + id_);
    }

private:
    std::string id_;
    std::ofstream & csv_;
    std::optional<double> wall_ms_, ttfa_ms_;
    size_t wall_count_ = 0, ttfa_count_ = 0;
    bool invalid_ = false;
};

rt::TaskRequest masked_request(const std::string & text, const std::string & seconds = "0.32") {
    rt::TaskRequest request;
    request.text_input = rt::Transcript{text, "auto"};
    request.options = {{"duration_sec", seconds}, {"seed", "42"}};
    return request;
}

rt::TaskRequest audio_request(const rt::AudioBuffer & audio, bool metadata_only) {
    rt::TaskRequest request;
    request.text_input = rt::Transcript{"disco funk", "auto"};
    request.options = {{"seed", "42"}};
    if (metadata_only) request.audio_input = rt::AudioBuffer{audio.sample_rate, audio.channels, {}};
    else request.audio_input = audio;
    return request;
}

std::vector<float> offline_case(rt::IOfflineVoiceTaskSession & session, const rt::TaskRequest & request,
                                size_t expected_frames, const std::string & id, std::ofstream & csv) {
    CaseMetrics metrics(id, csv);
    auto result = session.run(request);
    require(result.audio_output.has_value(), id + ": offline result has no audio");
    check_audio(*result.audio_output);
    require(result.audio_output->samples.size() == expected_frames * kStereoFrame,
            id + ": incorrect offline sample count");
    metrics.report(result.audio_output->samples.size(), 0);
    return std::move(result.audio_output->samples);
}

// Follow the framework dispatcher contract: process_audio_chunk/next_stream_event
// return ordinary events; only finalization dispatches the terminal event through
// the installed sink. A direct event sent to both paths would duplicate audio.
class StreamCapture {
public:
    explicit StreamCapture(rt::IStreamingVoiceTaskSession & session) : session_(session) {
        session_.set_stream_event_sink([this](const rt::StreamEvent & event) {
            require(finishing_, "Audio callback fired outside finalization; returned event would be delivered twice");
            require(event.is_final && finals_ == 0, "Missing or duplicate terminal callback");
            ++finals_;
            if (event.audio_output) final_audio_samples_ += event.audio_output->samples.size();
            append(event);
        });
    }
    ~StreamCapture() { session_.set_stream_event_sink(nullptr); }
    StreamCapture(const StreamCapture &) = delete;
    StreamCapture & operator=(const StreamCapture &) = delete;

    void clear() {
        samples.clear();
        events = 0;
        finals_ = 0;
        final_audio_samples_ = 0;
        finishing_ = false;
    }

    void returned(const rt::StreamEvent & event) {
        require(!event.is_final && finals_ == 0, "Premature terminal event or audio after terminal callback");
        append(event);
    }

    void finish() {
        finishing_ = true;
        const auto result = session_.finish_stream();
        finishing_ = false;
        require(finals_ == 1, "finish_stream must deliver exactly one final callback");
        require(result.audio_output.has_value() && result.named_audio_outputs.empty(),
                "Streaming final result must contain the complete waveform");
        check_audio(*result.audio_output);
        exact(result.audio_output->samples, samples, "Streaming final result differs from emitted audio");
        require(!session_.next_stream_event(), "Finished stream still has pending output events");
    }

    size_t final_audio_samples() const { return final_audio_samples_; }
    size_t final_events() const { return finals_; }
    std::vector<float> samples;
    size_t events = 0;

private:
    void append(const rt::StreamEvent & event) {
        require(event.named_audio_outputs.empty(), "Unexpected named audio output");
        if (!event.audio_output) return;
        check_audio(*event.audio_output);
        samples.insert(samples.end(), event.audio_output->samples.begin(), event.audio_output->samples.end());
        ++events;
    }
    rt::IStreamingVoiceTaskSession & session_;
    size_t finals_ = 0, final_audio_samples_ = 0;
    bool finishing_ = false;
};

void prepare_live(rt::IVoiceTaskSession & base, rt::IStreamingVoiceTaskSession & stream,
                  const rt::TaskRequest & metadata) {
    require(metadata.audio_input && metadata.audio_input->samples.empty(), "Live start must contain format metadata only");
    auto preparation = rt::build_preparation_request(metadata);
    require(preparation.audio && preparation.audio->sample_rate == metadata.audio_input->sample_rate &&
                preparation.audio->channels == metadata.audio_input->channels,
            "Live preparation lost input audio metadata");
    base.prepare(preparation);
    const auto policy = stream.streaming_policy();
    require(policy.input == rt::StreamingInputKind::AudioChunks && policy.output == rt::StreamingOutputKind::PullEvents,
            "MRT3 must advertise true AudioChunks/PullEvents streaming for live input");
}

// Pattern counts are per-channel samples, not interleaved scalar counts. The
// first three chunks complete exactly one priming frame; the next two produce
// the first output. Later packets cross frame boundaries and contain >1 frame.
void feed(rt::IStreamingVoiceTaskSession & stream, StreamCapture & output, const rt::AudioBuffer & input,
          size_t sample_frames, bool check_48k_prefixes) {
    constexpr std::array<size_t, 8> chunks = {1, 1918, 1, 1, 1919, 1993, 5, 3859};
    require(input.channels == 2 && sample_frames * 2 <= input.samples.size(), "Invalid lifecycle input slice");
    size_t consumed = 0, index = 0;
    while (consumed < sample_frames) {
        const size_t count = std::min(chunks[index % chunks.size()], sample_frames - consumed);
        rt::AudioChunk chunk;
        chunk.sample_rate = input.sample_rate;
        chunk.channels = input.channels;
        chunk.start_sample = static_cast<int64_t>(consumed * 2);  // Framework uses interleaved scalar positions.
        const auto begin = input.samples.begin() + static_cast<std::ptrdiff_t>(consumed * 2);
        chunk.samples.assign(begin, begin + static_cast<std::ptrdiff_t>(count * 2));
        output.returned(stream.process_audio_chunk(chunk));
        consumed += count;
        ++index;
        require(!stream.next_stream_event(), "Live audio must be returned without a hidden pull-event backlog");
        if (check_48k_prefixes) {
            const size_t full_frames = consumed / kFrame;
            const size_t generated = full_frames == 0 ? 0 : full_frames - 1;
            require(output.samples.size() == generated * kStereoFrame,
                    "Chunk carryover lost, duplicated, padded, or deferred an output frame");
        }
    }
}

void masked_stream_case(rt::IVoiceTaskSession & base, rt::IStreamingVoiceTaskSession & stream,
                        StreamCapture & output, const rt::TaskRequest & request, size_t frames,
                        const std::vector<float> * expected, const std::string & id, std::ofstream & csv) {
    base.prepare(rt::build_preparation_request(request));
    const auto policy = stream.streaming_policy();
    require(policy.input == rt::StreamingInputKind::None && policy.output == rt::StreamingOutputKind::PullEvents,
            "Masked MRT3 generation must advertise pull events without audio input");
    output.clear();
    CaseMetrics metrics(id, csv);
    stream.start_stream(request);
    for (size_t frame = 0; frame < frames; ++frame) {
        const auto event = stream.next_stream_event();
        require(event.has_value() && event->audio_output.has_value(), "Masked stream ended before its requested duration");
        require(event->audio_output->samples.size() == kStereoFrame, "Masked stream must emit one 40 ms frame per event");
        output.returned(*event);
    }
    require(!stream.next_stream_event(), "Masked stream exceeded its requested duration");
    output.finish();
    require(output.samples.size() == frames * kStereoFrame, "Masked stream sample count differs");
    if (expected) exact(output.samples, *expected, id);
    metrics.report(output.samples.size(), output.events, output.final_audio_samples());
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        require(argc == 6 && std::string(argv[4]) == "--log",
                "Usage: mrt3_lifecycle MODEL.gguf INPUT.wav cuda|cpu|vulkan --log FILE");
        const std::string backend = argv[3];
        rt::SessionOptions options;
        if (backend == "cuda") options.backend.type = engine::core::BackendType::Cuda;
        else if (backend == "cpu") options.backend.type = engine::core::BackendType::Cpu;
        else if (backend == "vulkan") options.backend.type = engine::core::BackendType::Vulkan;
        else throw std::runtime_error("Backend must be cuda, cpu or vulkan");
        options.backend.threads = 8;
        debug::configure_logging({true, argv[5]});
        std::ofstream csv(std::string(argv[5]) + ".metrics.csv");
        require(static_cast<bool>(csv), "Cannot create lifecycle metrics file next to the requested log");
        csv << std::setprecision(12)
            << "case,session.wall_ms,session.ttfa_ms,audio.duration_sec,samples,events,final_audio_samples\n";

        auto wav = engine::audio::read_wav_f32(std::filesystem::path(argv[2]));
        require(wav.sample_rate > 0 && (wav.channels == 1 || wav.channels == 2),
                "Input WAV must have a positive sample rate and one or two channels");
        const size_t channels = static_cast<size_t>(wav.channels);
        require(wav.samples.size() % channels == 0, "Input WAV has an incomplete interleaved sample group");
        const size_t source_frames = static_cast<size_t>(wav.sample_rate) * 4;
        require(wav.samples.size() / channels >= source_frames,
                "Input WAV must contain at least four seconds of real audio");
        wav.samples.resize(source_frames * channels);
        bool nonzero = false;
        for (float value : wav.samples) {
            require(std::isfinite(value), "Input WAV contains non-finite audio");
            nonzero = nonzero || value != 0.0F;
        }
        require(nonzero, "Input WAV is entirely silent; use a real accompaniment input");
        rt::AudioBuffer audio48{48000, 2, {}};
        if (wav.sample_rate == 48000) {
            audio48.samples = wav.channels == 2 ? std::move(wav.samples) :
                engine::audio::duplicate_mono_to_interleaved_channels(wav.samples, 2);
        } else {
            auto fixture_left = engine::audio::resample_mono_torchaudio_sinc_hann(
                engine::audio::extract_interleaved_channel(wav.samples, wav.channels, 0), wav.sample_rate, 48000);
            auto fixture_right = engine::audio::resample_mono_torchaudio_sinc_hann(
                engine::audio::extract_interleaved_channel(wav.samples, wav.channels, wav.channels - 1), wav.sample_rate, 48000);
            const size_t target_frames = kLongFrames * kFrame;
            require(fixture_left.size() >= target_frames && fixture_right.size() >= target_frames,
                    "Framework resampler did not produce four seconds of fixture audio");
            fixture_left.resize(target_frames);
            fixture_right.resize(target_frames);
            fixture_left.insert(fixture_left.end(), fixture_right.begin(), fixture_right.end());
            audio48.samples = engine::audio::interleave_planar_channels(fixture_left, 2, static_cast<int64_t>(target_frames));
        }

        auto registry = rt::make_default_registry();
        require(registry.supports_family("magenta_realtime_3"), "Default registry is missing MRT3 registration");
        rt::ModelLoadRequest load;
        load.model_path = argv[1];
        load.family_hint = "magenta_realtime_3";
        const auto model = registry.load(load);
        require(model->metadata().family == "magenta_realtime_3", "Registry selected the wrong model family");
        const auto a = masked_request("disco funk");
        const auto b = masked_request("piano jazz");  // Same text length AND generation duration as A.

        if (backend != "cuda") {
            // Explicitly scoped completion checks, without reset/cancel cases or
            // the extensive CUDA reuse/performance sequence.
            auto base = model->create_task_session({rt::VoiceTaskKind::AudioGeneration, rt::RunMode::Streaming}, options);
            auto & stream = dynamic_cast<rt::IStreamingVoiceTaskSession &>(*base);
            StreamCapture output(stream);
            masked_stream_case(*base, stream, output, masked_request("disco funk", "0.08"), 2,
                               nullptr, backend + "_completion_only", csv);
            std::cout << "PASS scope=completion_only backend=" << backend << '\n';
            return 0;
        }

        // Construct a second real input format using framework audio conversion,
        // without adding a resampler or an unavailable-library fallback here.
        // 99 codec periods at 44.1 kHz plus 37 samples leaves a partial frame;
        // after normalization this ends just beyond a 48 kHz frame boundary.
        constexpr size_t kRate441Frames = 99 * 1764 + 37;
        auto left = engine::audio::resample_mono_torchaudio_sinc_hann(
            engine::audio::extract_interleaved_channel(audio48.samples, 2, 0), 48000, 44100);
        auto right = engine::audio::resample_mono_torchaudio_sinc_hann(
            engine::audio::extract_interleaved_channel(audio48.samples, 2, 1), 48000, 44100);
        require(left.size() >= kRate441Frames && right.size() >= kRate441Frames,
                "Cannot construct the nonaligned 44.1 kHz input from the supplied WAV");
        left.resize(kRate441Frames);
        right.resize(kRate441Frames);
        left.insert(left.end(), right.begin(), right.end());
        const rt::AudioBuffer audio441{44100, 2, engine::audio::interleave_planar_channels(
            left, 2, static_cast<int64_t>(kRate441Frames))};

        // Device-wide used VRAM in MiB, including driver/context allocations and
        // other device users; these snapshots are distinct from graph buffer logs.

        {
            const auto memory = engine::core::query_backend_memory(options.backend);
            require(memory.available, "CUDA backend memory snapshot unavailable: before_offline_session");
            debug::timing_log_scalar("magenta_realtime_3.lifecycle.vram.before_offline_session.used_mb",
                static_cast<double>(memory.used_bytes) / (1024.0 * 1024.0));
        }

        std::vector<float> expected_a, expected48, expected441;
        {
            // Only one heavyweight session exists at a time. These calls are
            // sequential; the first A includes lazy graph creation and is not
            // averaged with the warmed repeat.
            auto base = model->create_task_session({rt::VoiceTaskKind::AudioGeneration, rt::RunMode::Offline}, options);
            require(base->family() == "magenta_realtime_3" && base->task_kind() == rt::VoiceTaskKind::AudioGeneration &&
                        base->run_mode() == rt::RunMode::Offline, "Invalid offline session identity");
            auto & session = dynamic_cast<rt::IOfflineVoiceTaskSession &>(*base);
            base->prepare(rt::build_preparation_request(a));
            {
                const auto memory = engine::core::query_backend_memory(options.backend);
                require(memory.available, "CUDA backend memory snapshot unavailable: offline_after_prepare");
                debug::timing_log_scalar("magenta_realtime_3.lifecycle.vram.offline_after_prepare.used_mb",
                    static_cast<double>(memory.used_bytes) / (1024.0 * 1024.0));
            }

            expected_a = offline_case(session, a, kMaskedFrames, "masked_A_first", csv);
            {
                const auto memory = engine::core::query_backend_memory(options.backend);
                require(memory.available, "CUDA backend memory snapshot unavailable: offline_after_first");
                debug::timing_log_scalar("magenta_realtime_3.lifecycle.vram.offline_after_first.used_mb",
                    static_cast<double>(memory.used_bytes) / (1024.0 * 1024.0));
            }

            exact(offline_case(session, a, kMaskedFrames, "masked_A_repeat", csv), expected_a, "Masked repeat");
            {
                const auto memory = engine::core::query_backend_memory(options.backend);
                require(memory.available, "CUDA backend memory snapshot unavailable: offline_after_warmed_repeat");
                debug::timing_log_scalar("magenta_realtime_3.lifecycle.vram.offline_after_warmed_repeat.used_mb",
                    static_cast<double>(memory.used_bytes) / (1024.0 * 1024.0));
            }

            const auto changed = offline_case(session, b, kMaskedFrames, "masked_B_same_length", csv);
            require(changed != expected_a, "Changed style B produced exactly A; style-switch coverage is ineffective");
            exact(offline_case(session, a, kMaskedFrames, "masked_A_after_B", csv), expected_a, "A after B");
            {
                const auto memory = engine::core::query_backend_memory(options.backend);
                require(memory.available, "CUDA backend memory snapshot unavailable: offline_after_A_B_A");
                debug::timing_log_scalar("magenta_realtime_3.lifecycle.vram.offline_after_A_B_A.used_mb",
                    static_cast<double>(memory.used_bytes) / (1024.0 * 1024.0));
            }


            const auto request48 = audio_request(audio48, false);
            base->prepare(rt::build_preparation_request(request48));
            expected48 = offline_case(session, request48, kLongFrames - 1, "offline_48k_four_seconds", csv);
            {
                const auto memory = engine::core::query_backend_memory(options.backend);
                require(memory.available, "CUDA backend memory snapshot unavailable: offline_after_48k");
                debug::timing_log_scalar("magenta_realtime_3.lifecycle.vram.offline_after_48k.used_mb",
                    static_cast<double>(memory.used_bytes) / (1024.0 * 1024.0));
            }

            const auto request441 = audio_request(audio441, false);
            base->prepare(rt::build_preparation_request(request441));
            expected441 = offline_case(session, request441, 98, "offline_44100_nonaligned", csv);
            {
                const auto memory = engine::core::query_backend_memory(options.backend);
                require(memory.available, "CUDA backend memory snapshot unavailable: offline_after_44100");
                debug::timing_log_scalar("magenta_realtime_3.lifecycle.vram.offline_after_44100.used_mb",
                    static_cast<double>(memory.used_bytes) / (1024.0 * 1024.0));
            }

        }


        {
            const auto memory = engine::core::query_backend_memory(options.backend);
            require(memory.available, "CUDA backend memory snapshot unavailable: after_offline_destruction");
            debug::timing_log_scalar("magenta_realtime_3.lifecycle.vram.after_offline_destruction.used_mb",
                static_cast<double>(memory.used_bytes) / (1024.0 * 1024.0));
        }

        {
            const auto memory = engine::core::query_backend_memory(options.backend);
            require(memory.available, "CUDA backend memory snapshot unavailable: before_streaming_session");
            debug::timing_log_scalar("magenta_realtime_3.lifecycle.vram.before_streaming_session.used_mb",
                static_cast<double>(memory.used_bytes) / (1024.0 * 1024.0));
        }

        auto base = model->create_task_session({rt::VoiceTaskKind::AudioGeneration, rt::RunMode::Streaming}, options);
        require(base->family() == "magenta_realtime_3" && base->task_kind() == rt::VoiceTaskKind::AudioGeneration &&
                    base->run_mode() == rt::RunMode::Streaming, "Invalid streaming session identity");
        auto & stream = dynamic_cast<rt::IStreamingVoiceTaskSession &>(*base);
        StreamCapture output(stream);
        masked_stream_case(*base, stream, output, a, kMaskedFrames, &expected_a, "stream_masked_A", csv);
        {
            const auto memory = engine::core::query_backend_memory(options.backend);
            require(memory.available, "CUDA backend memory snapshot unavailable: streaming_after_first");
            debug::timing_log_scalar("magenta_realtime_3.lifecycle.vram.streaming_after_first.used_mb",
                static_cast<double>(memory.used_bytes) / (1024.0 * 1024.0));
        }


        const auto metadata48 = audio_request(audio48, true);
        prepare_live(*base, stream, metadata48);
        output.clear();
        {
            CaseMetrics metrics("live_48k_four_seconds_chunked", csv);
            stream.start_stream(metadata48);
            require(!stream.next_stream_event(), "Metadata-only live start generated audio before input arrived");
            feed(stream, output, audio48, audio48.samples.size() / 2, true);
            // Every frame must arrive before finish, not be held in a hidden
            // all-audio buffer and returned as the final result.
            exact(output.samples, expected48, "48 kHz live output before finish versus offline");
            output.finish();
            require(output.final_audio_samples() == 0, "Aligned 48 kHz finalization padded or replayed audio");
            exact(output.samples, expected48, "48 kHz complete live versus offline");
            metrics.report(output.samples.size(), output.events, output.final_audio_samples());
        }

        {
            const auto memory = engine::core::query_backend_memory(options.backend);
            require(memory.available, "CUDA backend memory snapshot unavailable: streaming_after_48k");
            debug::timing_log_scalar("magenta_realtime_3.lifecycle.vram.streaming_after_48k.used_mb",
                static_cast<double>(memory.used_bytes) / (1024.0 * 1024.0));
        }
        expect_lifecycle_error([&] { (void)stream.finish_stream(); }, "Double finish");
        rt::AudioChunk late{48000, 2, 0, {audio48.samples[0], audio48.samples[1]}};
        expect_lifecycle_error([&] { (void)stream.process_audio_chunk(late); }, "Audio after finish");

        // Cancel with both recurrent state and a partial PCM frame pending.
        // This is one mechanism-derived reset, not an arbitrary stress loop.
        // Three input frames expose two output frames: the decoder's initial
        // silent frame alone cannot establish recurrent/sampler reset parity.
        constexpr size_t kPartialFrames = 3 * kFrame + 137;
        const std::vector<float> expected_prefix(expected48.begin(), expected48.begin() +
                                                  static_cast<std::ptrdiff_t>(2 * kStereoFrame));
        require(std::any_of(expected_prefix.begin(), expected_prefix.end(), [](float value) { return value != 0.0F; }),
                "Reset comparison prefix is entirely silent; it cannot establish waveform parity");
        debug::log_message(debug::LogLevel::Info, "magenta_realtime_3.lifecycle", "begin live_partial_reset");
        output.clear();
        stream.start_stream(metadata48);
        feed(stream, output, audio48, kPartialFrames, true);
        exact(output.samples, expected_prefix, "Prefix before partial reset");
        stream.reset();
        require(output.final_events() == 0, "Reset unexpectedly finalized an abandoned stream");
        require(!stream.next_stream_event(), "Reset left pending pull events");
        expect_lifecycle_error([&] { (void)stream.finish_stream(); }, "Finish after reset");
        expect_lifecycle_error([&] { (void)stream.process_audio_chunk(late); }, "Audio after reset");
        debug::log_message(debug::LogLevel::Info, "magenta_realtime_3.lifecycle", "pass live_partial_reset");

        output.clear();
        {
            CaseMetrics metrics("live_partial_after_reset_finalize", csv);
            stream.start_stream(metadata48);
            feed(stream, output, audio48, kPartialFrames, true);
            exact(output.samples, expected_prefix, "Reset retained pending PCM, KV, codec or sampler state");
            output.finish();
            require(output.final_audio_samples() == 0, "Nonaligned 48 kHz finish invented a padded frame");
            exact(output.samples, expected_prefix, "Partial finalization changed existing output");
            metrics.report(output.samples.size(), output.events, output.final_audio_samples());
        }

        // Start a different-rate stream after the nonaligned finish. Exact
        // offline parity catches stale PCM and stale codec/AR/resampler state.
        const auto metadata441 = audio_request(audio441, true);
        prepare_live(*base, stream, metadata441);
        output.clear();
        {
            CaseMetrics metrics("live_44100_nonaligned_after_finish", csv);
            stream.start_stream(metadata441);
            feed(stream, output, audio441, kRate441Frames, false);
            output.finish();  // The sink must include any generated resampler-tail audio exactly once.
            exact(output.samples, expected441, "44.1 kHz nonaligned live versus offline");
            metrics.report(output.samples.size(), output.events, output.final_audio_samples());
        }

        {
            const auto memory = engine::core::query_backend_memory(options.backend);
            require(memory.available, "CUDA backend memory snapshot unavailable: streaming_after_44100");
            debug::timing_log_scalar("magenta_realtime_3.lifecycle.vram.streaming_after_44100.used_mb",
                static_cast<double>(memory.used_bytes) / (1024.0 * 1024.0));
        }
        masked_stream_case(*base, stream, output, a, kMaskedFrames, &expected_a, "stream_A_after_resampled_finish", csv);
        {
            const auto memory = engine::core::query_backend_memory(options.backend);
            require(memory.available, "CUDA backend memory snapshot unavailable: streaming_end");
            debug::timing_log_scalar("magenta_realtime_3.lifecycle.vram.streaming_end.used_mb",
                static_cast<double>(memory.used_bytes) / (1024.0 * 1024.0));
        }

        std::cout << "PASS scope=extensive_lifecycle backend=cuda input_seconds=4 exact_repeat=true exact_live_offline=true\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
