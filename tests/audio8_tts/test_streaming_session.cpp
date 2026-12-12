#include "engine/framework/debug/trace.h"
#include "engine/framework/runtime/registry.h"
#include "engine/framework/runtime/session.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

namespace runtime = engine::runtime;
using Samples = std::vector<float>;
// Different graph widths can change reduction order. Require at least 40 dB SNR.
constexpr double kMaxRelativeRmsError = 0.01;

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

// Count the existing frame trace at the pull boundary. Event counts alone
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

Samples pull_audio(runtime::IStreamingVoiceTaskSession & stream, const runtime::TaskRequest & request) {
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
            require(first_frames * 2048 == chunk.size(), "generated ahead of the first PCM block");
        }
    }
    std::cout << "Pulled " << audio_events << " audio events, " << samples.size() << " samples\n";
    require(audio_events > 1, "expected multiple pull audio events for a single text segment");
    std::cout << "Generated frames at first audio: " << first_frames << " of " << trace.frames << '\n';
    require(first_frames > 0 && first_frames < trace.frames, "first PCM arrived after generation finished");
    require(!stream.next_stream_event(), "pull returned another event after end of stream");
    require(result_pcm(stream.finish_stream()) == samples, "pulled PCM did not reconstruct finish_stream()");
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

Samples check_streaming(const runtime::ILoadedVoiceModel & model, const runtime::SessionOptions & options,
                        const runtime::TaskRequest & request) {
    auto session = model.create_task_session({runtime::VoiceTaskKind::Tts, runtime::RunMode::Streaming}, options);
    session->prepare(runtime::build_preparation_request(request));
    auto * stream = dynamic_cast<runtime::IStreamingVoiceTaskSession *>(session.get());
    require(stream != nullptr, "missing streaming session");

    auto samples = pull_audio(*stream, request);
    require(std::any_of(samples.begin(), samples.end(), [](float x) { return std::abs(x) > 0.001F; }),
        "streamed PCM is silent");
    cancel_after_first_event(*stream, request);
    require(pull_audio(*stream, request) == samples, "repeated synthesis changed after reset");

    stream->start_stream(request);
    require(result_pcm(stream->finish_stream()) == samples, "finish_stream() without reads lost or changed PCM");
    return samples;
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

    double squared_error = 0.0;
    double signal_energy = 0.0;
    for (std::size_t i = 0; i < baseline.size(); ++i) {
        const double reference = baseline[i];
        const double delta = streamed[i] - reference;
        squared_error += delta * delta;
        signal_energy += reference * reference;
    }
    const double relative_error = std::sqrt(squared_error / signal_energy);
    std::cout << "Relative RMS error against offline: " << relative_error << '\n';
    require(relative_error < kMaxRelativeRmsError, "streamed PCM differs from offline PCM");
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

        // A single segment with a short token budget exercises a partial last block
        // without paying for a full utterance on every restart.
        runtime::TaskRequest request;
        request.text_input = runtime::Transcript{
            "The morning train crossed the river just as the first rays of sunlight reached the station.", "en"};
        request.options = {{"seed", "42"}, {"max_tokens", "30"}, {"text_chunk_size", "200"},
                           {"text_chunk_mode", "endline"}};
        const auto streamed = check_streaming(*model, options, request);
        check_offline(*model, options, request, streamed);
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
