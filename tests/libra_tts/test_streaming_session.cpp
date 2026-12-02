#include "engine/framework/runtime/registry.h"
#include "engine/framework/runtime/session.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

namespace runtime = engine::runtime;
using Clock = std::chrono::steady_clock;
constexpr size_t kFrameSamples = 1920;
constexpr size_t kGapSamples = 7200;

void require(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}

struct StreamResult {
    runtime::AudioBuffer audio;
    std::vector<size_t> event_sizes;
    double first_audio_ms = 0.0;
    double total_ms = 0.0;
};

StreamResult stream(runtime::IStreamingVoiceTaskSession & session, const runtime::TaskRequest & request) {
    StreamResult result;
    const auto start = Clock::now();
    session.set_stream_event_sink([&](const runtime::StreamEvent & event) {
        require(event.audio_output.has_value(), "expected one audio buffer per event");
        const auto & audio = *event.audio_output;
        require(audio.channels == 1 && audio.sample_rate == 24000 && !audio.samples.empty(),
            "invalid audio event format");
        if (result.event_sizes.empty()) {
            result.first_audio_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        }
        result.event_sizes.push_back(audio.samples.size());
        runtime::append_audio_buffer(result.audio, audio);
    });
    session.start_stream(request);
    auto final = session.finish_stream();
    result.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    session.set_stream_event_sink(nullptr);
    require(final.audio_output.has_value() && final.audio_output->samples == result.audio.samples,
        "stream events do not reconstruct the final waveform");
    require(result.event_sizes.size() > 1 && result.first_audio_ms < result.total_ms,
        "expected audio before generation finished");
    return result;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::cerr << "Usage: libra_tts_streaming_session_test CHECKPOINT\n";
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
        load.family_hint = "libra_tts";
        auto model = registry.load(load);
        runtime::SessionOptions options;
        options.backend.type = engine::core::BackendType::Cpu;
        options.backend.threads = 8;

        runtime::TaskRequest request;
        request.text_input = runtime::Transcript{
            "Some days, the smallest moments are the ones we remember.\n"
            "The morning train arrived beside the river.", "en"};
        request.options = {{"max_tokens", "9"}, {"seed", "0"}, {"text_chunk_mode", "endline"}};
        const auto prep = runtime::build_preparation_request(request);
        const auto offline_result = [&] {
            auto session = model->create_task_session({runtime::VoiceTaskKind::Tts, runtime::RunMode::Offline}, options);
            session->prepare(prep);
            auto * offline = dynamic_cast<runtime::IOfflineVoiceTaskSession *>(session.get());
            require(offline != nullptr, "missing offline session");
            return offline->run(request);
        }();
        require(offline_result.audio_output.has_value(), "offline synthesis produced no audio");
        const auto & baseline = offline_result.audio_output->samples;
        require(baseline.size() == 18 * kFrameSamples + kGapSamples, "unexpected offline sample count");

        auto session = model->create_task_session({runtime::VoiceTaskKind::Tts, runtime::RunMode::Streaming}, options);
        session->prepare(prep);
        auto * streaming = dynamic_cast<runtime::IStreamingVoiceTaskSession *>(session.get());
        require(streaming != nullptr, "missing streaming session");
        const auto growing = stream(*streaming, request);
        const std::vector<size_t> growing_sizes{
            kFrameSamples, 2 * kFrameSamples, 4 * kFrameSamples, 2 * kFrameSamples, kGapSamples,
            kFrameSamples, 2 * kFrameSamples, 4 * kFrameSamples, 2 * kFrameSamples};
        require(growing.event_sizes == growing_sizes, "growing stream lost a frame, a tail, or the utterance pause");
        require(growing.audio.samples.size() == baseline.size(), "streaming and offline sample counts differ");
        const auto pause = growing.audio.samples.begin() + 9 * kFrameSamples;
        require(std::all_of(pause, pause + kGapSamples, [](float x) { return x == 0.0F; }),
            "the streamed utterance pause is not silent");

        double squared_error = 0.0, signal_energy = 0.0;
        for (size_t i = 0; i < baseline.size(); ++i) {
            const double delta = baseline[i] - growing.audio.samples[i];
            squared_error += delta * delta;
            signal_energy += static_cast<double>(baseline[i]) * baseline[i];
        }
        const double relative_error = std::sqrt(squared_error / signal_energy);
        require(relative_error < 0.01, "growing stream waveform differs from offline audio");
        std::cout << "Grow: " << growing.event_sizes.size() << " events, first audio " << growing.first_audio_ms
                  << " ms, total " << growing.total_ms << " ms, relative RMS error " << relative_error << '\n';

        auto fixed_request = request;
        fixed_request.options["stream_chunk_policy"] = "fixed";
        fixed_request.options["stream_frames_per_event"] = "48";
        const auto fixed = stream(*streaming, fixed_request);
        require(fixed.event_sizes == std::vector<size_t>{9 * kFrameSamples, kGapSamples, 9 * kFrameSamples},
            "fixed stream did not flush each short utterance exactly once");
        require(fixed.audio.samples == baseline, "streaming with the offline block size changed the waveform");

        auto alternate_request = fixed_request;
        alternate_request.text_input = runtime::Transcript{"La biblioteca abre a las nueve.", "es"};
        alternate_request.options["voice_id"] = "sofia";
        alternate_request.options["style"] = "warm";
        alternate_request.options["pace"] = "slow";
        alternate_request.options["stream_frames_per_event"] = "4";
        const auto alternate = stream(*streaming, alternate_request);
        require(alternate.event_sizes == std::vector<size_t>{4 * kFrameSamples, 4 * kFrameSamples, kFrameSamples},
            "fixed stream did not emit two complete blocks and a partial tail");

        struct Cancelled {};
        streaming->set_stream_event_sink([](const runtime::StreamEvent &) { throw Cancelled{}; });
        bool cancelled = false;
        try {
            streaming->start_stream(request);
        } catch (const Cancelled &) {
            cancelled = true;
        }
        require(cancelled, "stream did not propagate sink cancellation");
        const auto repeated = stream(*streaming, request);
        require(repeated.event_sizes == growing.event_sizes && repeated.audio.samples == growing.audio.samples,
            "reusing the session after a different request and cancellation changed the waveform");
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
