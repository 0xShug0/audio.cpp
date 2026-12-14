#include "engine/framework/debug/trace.h"
#include "engine/framework/runtime/registry.h"
#include "engine/framework/runtime/session.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace runtime = engine::runtime;
using Samples = std::vector<float>;
constexpr char kIncrementalStreaming[] = "audio8_tts.incremental_streaming";
// Different graph widths can change reduction order. Require at least 40 dB SNR.
constexpr double kMaxRelativeRmsError = 0.01;
constexpr std::size_t kSamplesPerFrame = 2048;
constexpr std::size_t kEosLimit = 256;
constexpr std::size_t kWindowSamples = 128 * kSamplesPerFrame;

void require(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}

const Samples & pcm(const runtime::AudioBuffer & audio) {
    require(audio.sample_rate == 44100 && audio.channels == 1, "expected 44.1 kHz mono PCM");
    require(!audio.samples.empty(), "empty PCM");
    return audio.samples;
}

const Samples & event_pcm(const runtime::StreamEvent & event) {
    if (event.audio_output) {
        return pcm(*event.audio_output);
    }
    require(event.named_audio_outputs.size() == 1, "expected one audio buffer per pull event");
    return pcm(event.named_audio_outputs.front().audio);
}

const Samples & result_pcm(const runtime::TaskResult & result) {
    require(result.audio_output.has_value(), "synthesis returned no final audio");
    return pcm(*result.audio_output);
}

void check_segment_gap(const Samples & wav, std::size_t sample_count, std::size_t boundary) {
    constexpr std::size_t gap = 4410;
    require(wav.size() == sample_count + gap, "expected one inter-segment gap");
    require(boundary < sample_count, "missing second segment");
    const auto start = wav.begin() + boundary;
    require(std::all_of(start, start + gap, [](float x) { return x == 0.0F; }), "missing silence at segment boundary");
}

struct BufferedAudio {
    std::array<Samples, 2> segments;
    Samples wav;
};

BufferedAudio pull_buffered(runtime::IStreamingVoiceTaskSession & stream, const runtime::TaskRequest & request) {
    stream.start_stream(request);
    BufferedAudio audio;
    std::size_t sample_count = 0;
    for (std::size_t i = 0; i < audio.segments.size(); ++i) {
        const auto event = stream.next_stream_event();
        require(event.has_value(), "missing buffered segment event");
        require(!event->audio_output && event->named_audio_outputs.size() == 1, "expected one named PCM buffer");
        const auto & segment = event->named_audio_outputs.front();
        require(segment.id == "chunk_" + std::to_string(i), "unexpected buffered segment name");
        audio.segments[i] = pcm(segment.audio);
        sample_count += audio.segments[i].size();
    }
    require(!stream.next_stream_event(), "expected exactly two buffered segment events");
    audio.wav = result_pcm(stream.finish_stream());
    check_segment_gap(audio.wav, sample_count, audio.segments.front().size());
    return audio;
}

void require_same_buffered(const BufferedAudio & actual, const BufferedAudio & expected) {
    require(actual.segments == expected.segments, "buffered segment PCM changed");
    require(actual.wav == expected.wav, "buffered merged WAV changed");
}

BufferedAudio check_buffered_reuse(const runtime::ILoadedVoiceModel & model, const runtime::SessionOptions & options,
                                   const runtime::TaskRequest & request) {
    auto session = model.create_task_session({runtime::VoiceTaskKind::Tts, runtime::RunMode::Streaming}, options);
    session->prepare(runtime::build_preparation_request(request));
    auto * stream = dynamic_cast<runtime::IStreamingVoiceTaskSession *>(session.get());
    require(stream != nullptr, "missing streaming session");
    const auto first = pull_buffered(*stream, request);
    require_same_buffered(pull_buffered(*stream, request), first);
    return first;
}

void check_buffered_modes(const runtime::ILoadedVoiceModel & model, const runtime::SessionOptions & options,
                          runtime::TaskRequest request) {
    request.text_input = runtime::Transcript{"The signal is clear.\nThe next train leaves in five minutes.", "en"};
    request.options["max_tokens"] = "16";
    const auto baseline = check_buffered_reuse(model, options, request);
    auto disabled = options;
    disabled.options[kIncrementalStreaming] = "false";
    require_same_buffered(check_buffered_reuse(model, disabled, request), baseline);
}

// The "audio8_tts.ar.frame" trace records each sampled frame. Event counts alone
// cannot distinguish live decoding from slicing a completed waveform.
struct FrameTrace {
    std::size_t frames = 0;

    FrameTrace() {
        engine::debug::set_log_callback([](engine::debug::LogLevel, const char * line, void * context) {
            if (std::string_view(line).find("audio8_tts.ar.frame ") != std::string_view::npos) {
                ++static_cast<FrameTrace *>(context)->frames;
            }
        }, this);
    }

    ~FrameTrace() { engine::debug::set_log_callback(nullptr, nullptr); }
};

Samples pull_audio(runtime::IStreamingVoiceTaskSession & stream, const runtime::TaskRequest & request,
                   std::size_t first_segment_samples = 0) {
    FrameTrace trace;
    std::size_t first_frames = 0;
    stream.start_stream(request);
    Samples samples;
    std::size_t audio_events = 0;
    while (const auto event = stream.next_stream_event()) {
        const auto & chunk = event_pcm(*event);
        samples.insert(samples.end(), chunk.begin(), chunk.end());
        if (++audio_events == 1) {
            first_frames = trace.frames;
            require(first_frames * kSamplesPerFrame == chunk.size(), "generated ahead of the first PCM block");
        }
    }
    std::cout << "Pulled " << audio_events << " audio events, " << samples.size() << " samples\n";
    require(audio_events > 1, "expected multiple pull audio events");
    std::cout << "Generated frames at first audio: " << first_frames << " of " << trace.frames << '\n';
    require(first_frames > 0 && first_frames < trace.frames, "first PCM arrived after generation finished");
    require(!stream.next_stream_event(), "pull returned another event after end of stream");
    const auto result = stream.finish_stream();
    if (first_segment_samples > 0) {
        // Only the final WAV adds a 100 ms gap. Raw events match offline concatenation.
        check_segment_gap(result_pcm(result), samples.size(), first_segment_samples);
        require(trace.frames < kEosLimit, "short utterances did not reach EOS before the token limit");
    } else {
        require(result_pcm(result) == samples, "pulled PCM did not reconstruct finish_stream()");
    }
    return samples;
}

void cancel_after_first_event(runtime::IStreamingVoiceTaskSession & stream, const runtime::TaskRequest & request) {
    stream.start_stream(request);
    const auto first = stream.next_stream_event();
    require(first.has_value(), "expected audio before cancellation");
    (void)event_pcm(*first);
    stream.reset();

    try {
        (void)stream.next_stream_event();
    } catch (const std::runtime_error &) {
        return;
    }
    throw std::runtime_error("pull still accepted after reset");
}

void check_reuse(runtime::IStreamingVoiceTaskSession & stream, const runtime::TaskRequest & request) {
    auto samples = pull_audio(stream, request);
    require(std::any_of(samples.begin(), samples.end(), [](float x) { return std::abs(x) > 0.001F; }),
        "streamed PCM is silent");
    cancel_after_first_event(stream, request);
    require(pull_audio(stream, request) == samples, "repeated synthesis changed after reset");

    stream.start_stream(request);
    require(result_pcm(stream.finish_stream()) == samples, "finish_stream() without reads lost or changed PCM");
}

void check_pcm_error(const Samples & baseline, const Samples & streamed, std::size_t start) {
    double squared_error = 0.0;
    double signal_energy = 0.0;
    for (std::size_t i = start; i < baseline.size(); ++i) {
        const double reference = baseline[i];
        const double delta = streamed[i] - reference;
        squared_error += delta * delta;
        signal_energy += reference * reference;
    }
    const double relative_error = std::sqrt(squared_error / signal_energy);
    std::cout << "Relative RMS error from sample " << start << ": " << relative_error << '\n';
    require(relative_error < kMaxRelativeRmsError, "streamed PCM differs from offline PCM");
}

void check_offline(const runtime::ILoadedVoiceModel & model, const runtime::SessionOptions & options,
                   const runtime::TaskRequest & request, const Samples & streamed) {
    auto session = model.create_task_session({runtime::VoiceTaskKind::Tts, runtime::RunMode::Offline}, options);
    session->prepare(runtime::build_preparation_request(request));
    auto * offline = dynamic_cast<runtime::IOfflineVoiceTaskSession *>(session.get());
    require(offline != nullptr, "missing offline session");
    const auto result = offline->run(request);
    const auto & baseline = result_pcm(result);
    std::cout << "Offline: " << baseline.size() << " samples\n";
    require(streamed.size() == baseline.size(), "streaming and offline sample counts differ");

    check_pcm_error(baseline, streamed, 0);
    // A long matching prefix can hide corruption after the first key eviction.
    if (streamed.size() > kWindowSamples) {
        check_pcm_error(baseline, streamed, kWindowSamples);
    }
}

void check_streaming(const runtime::ILoadedVoiceModel & model, const runtime::SessionOptions & options,
                     const runtime::TaskRequest & request) {
    auto enabled = options;
    enabled.options[kIncrementalStreaming] = "true";
    auto session = model.create_task_session({runtime::VoiceTaskKind::Tts, runtime::RunMode::Streaming}, enabled);
    session->prepare(runtime::build_preparation_request(request));
    auto * stream = dynamic_cast<runtime::IStreamingVoiceTaskSession *>(session.get());
    require(stream != nullptr, "missing streaming session");

    // Keep restarts cheap, then exercise eviction in the same session.
    auto short_request = request;
    short_request.options["max_tokens"] = "30";
    check_reuse(*stream, short_request);
    const auto streamed = pull_audio(*stream, request);
    require(streamed.size() > kWindowSamples, "utterance did not fill the codec attention window");
    check_offline(model, options, request, streamed);

    // Locate the join independently of the silence in the final WAV.
    auto two = request;
    const std::string first = "The signal is clear.";
    two.text_input = runtime::Transcript{first, "en"};
    two.options["max_tokens"] = std::to_string(kEosLimit);
    stream->start_stream(two);
    const auto boundary = result_pcm(stream->finish_stream()).size();
    two.text_input = runtime::Transcript{first + "\nThe next train leaves in five minutes.", "en"};
    check_offline(model, enabled, two, pull_audio(*stream, two, boundary));
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::cerr << "Usage: audio8_tts_streaming_session_test CHECKPOINT\n";
        return 2;
    }
    const std::filesystem::path path(argv[1]);
    if (!std::filesystem::exists(path)) {
        std::cout << "SKIP: " << path << " not found\n";
        return 125;
    }
    try {
        auto registry = runtime::make_default_registry();
        runtime::ModelLoadRequest load;
        load.model_path = path;
        load.family_hint = "audio8_tts";
        auto model = registry.load(load);
        runtime::SessionOptions options;
        options.backend.type = engine::core::BackendType::Cpu;
        options.backend.threads = 8;

        // One segment, long enough to cross the 128-frame window with a partial final block.
        runtime::TaskRequest request;
        request.text_input = runtime::Transcript{
            "Before the last train left the station, the conductor checked every door, read the timetable "
            "once more and waved to the children who were watching from the bridge.", "en"};
        request.options = {{"seed", "42"}, {"max_tokens", "141"}, {"text_chunk_size", "200"},
                           {"text_chunk_mode", "endline"}};
        check_buffered_modes(*model, options, request);
        check_streaming(*model, options, request);
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
