// Session checks against real v5 checkpoints: streamed continuation and
// ordinary synthesis, and the reference-audio / no_ref contract.
//
// usage: irodori_tts_v5_session_test RF_MODEL MF_MODEL REFERENCE_WAV LOG --log
#include "engine/framework/audio/wav_reader.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/runtime/registry.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace engine;

namespace {

void require(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

runtime::SessionOptions cpu_options() {
    runtime::SessionOptions options;
    options.backend.type = core::BackendType::Cpu;
    options.backend.threads = 8;
    return options;
}

struct Model {
    std::shared_ptr<runtime::ILoadedVoiceModel> model;

    std::unique_ptr<runtime::IVoiceTaskSession> session(runtime::VoiceTaskKind task, runtime::RunMode mode) const {
        auto out = model->create_task_session({task, mode}, cpu_options());
        out->prepare({});
        return out;
    }
};

Model load(const runtime::ModelRegistry & registry, const std::string & path) {
    runtime::ModelLoadRequest load;
    load.model_path = path;
    load.family_hint = "irodori_tts_v5";
    return {registry.load(load)};
}

runtime::TaskRequest text_request(const std::string & text, const std::string & seed) {
    runtime::TaskRequest request;
    request.text_input = runtime::Transcript{text, "ja"};
    request.options = {{"language", "ja"}, {"seed", seed}};
    return request;
}

// Streams a request with 8 latent frames per event and checks that the events
// concatenate to the returned audio.
std::vector<float> stream(runtime::IVoiceTaskSession & owner, runtime::TaskRequest request, const std::string & label,
                          size_t & events) {
    auto * streaming = dynamic_cast<runtime::IStreamingVoiceTaskSession *>(&owner);
    require(streaming != nullptr, label + ": missing streaming interface");
    request.options["stream_frames_per_event"] = "8";
    std::vector<float> joined;
    events = 0;
    streaming->set_stream_event_sink([&](const runtime::StreamEvent & event) {
        if (event.audio_output && !event.audio_output->samples.empty()) {
            ++events;
            joined.insert(joined.end(), event.audio_output->samples.begin(), event.audio_output->samples.end());
        }
    });
    streaming->start_stream(request);
    const auto result = streaming->finalize();
    require(result.audio_output.has_value(), label + ": streamed request returned no audio");
    require(events > 1, label + ": expected several audio events, got " + std::to_string(events));
    require(joined == result.audio_output->samples, label + ": audio events differ from the returned audio");
    return joined;
}

std::vector<float> run(runtime::IVoiceTaskSession & owner, const runtime::TaskRequest & request) {
    auto * offline = dynamic_cast<runtime::IOfflineVoiceTaskSession *>(&owner);
    require(offline != nullptr, "missing offline interface");
    const auto result = offline->run(request);
    require(result.audio_output.has_value() && !result.audio_output->samples.empty(), "request returned no audio");
    return result.audio_output->samples;
}

void require_rejected(runtime::IVoiceTaskSession & owner, const runtime::TaskRequest & request,
                      const std::string & label) {
    try {
        run(owner, request);
    } catch (const runtime::InvalidRequestError & error) {
        require(std::string(error.what()).find("reference audio cannot be combined with no_ref=true") !=
                    std::string::npos,
                label + ": unexpected error: " + error.what());
        return;
    }
    throw std::runtime_error(label + ": request was accepted");
}

void check_reference_contract(const Model & model, const runtime::AudioBuffer & reference, const std::string & label) {
    auto owner = model.session(runtime::VoiceTaskKind::VoiceCloning, runtime::RunMode::Offline);
    auto request = text_request("今日はいい天気ですね。", "3");
    request.audio_input = reference;
    request.options["num_inference_steps"] = "1";
    request.options["duration_sec"] = "1";
    auto rejected = request;
    rejected.options["no_ref"] = "true";
    require_rejected(*owner, rejected, label + " no_ref=true with reference audio");
    const auto omitted = run(*owner, request);
    auto explicit_ref = request;
    explicit_ref.options["no_ref"] = "false";
    require(run(*owner, explicit_ref) == omitted, label + ": no_ref=false and an omitted no_ref differ");
}

}  // namespace

int main(int argc, char ** argv) {
    const auto started = std::chrono::steady_clock::now();
    try {
        if (argc != 6 || std::string(argv[5]) != "--log") {
            throw std::runtime_error("usage: irodori_tts_v5_session_test RF_MODEL MF_MODEL REFERENCE_WAV LOG --log");
        }
        debug::configure_logging({true, argv[4]});
        const auto wav = audio::read_wav_f32(std::filesystem::path(argv[3]));
        const runtime::AudioBuffer reference{wav.sample_rate, wav.channels, wav.samples};
        auto registry = runtime::make_default_registry();
        const auto rf = load(registry, argv[1]);
        const auto mf = load(registry, argv[2]);

        // Continuation: the history is decoded as codec context and dropped,
        // from the streamed events as well as from the returned audio.
        auto continuation = text_request("それで、次はどこへ行こうか。", "11");
        continuation.options["continuation_audio"] = argv[3];
        continuation.options["continuation_text"] = "今日はいい天気ですね。少し散歩に出かけましょうか。";
        auto offline = rf.session(runtime::VoiceTaskKind::Tts, runtime::RunMode::Offline);
        auto streaming = rf.session(runtime::VoiceTaskKind::Tts, runtime::RunMode::Streaming);
        const auto continued = run(*offline, continuation);
        size_t events = 0;
        const auto streamed = stream(*streaming, continuation, "continuation", events);
        require(streamed.size() == continued.size(), "continuation: streamed length " +
                                                         std::to_string(streamed.size()) + " differs from offline " +
                                                         std::to_string(continued.size()));
        float largest = 0.0F;
        for (size_t i = 0; i < streamed.size(); ++i) {
            largest = std::max(largest, std::abs(streamed[i] - continued[i]));
        }
        std::cout << "continuation: " << events << " audio events, " << streamed.size()
                  << " samples, max difference from offline " << largest << "\n";

        const auto plain = text_request("今日はいい天気ですね。少し散歩に出かけましょうか。", "1234");
        const auto ordinary = run(*offline, plain);
        const auto ordinary_streamed = stream(*streaming, plain, "ordinary synthesis", events);
        require(ordinary_streamed.size() == ordinary.size(), "ordinary synthesis: streamed length differs");
        float ordinary_largest = 0.0F;
        for (size_t i = 0; i < ordinary.size(); ++i) {
            ordinary_largest = std::max(ordinary_largest, std::abs(ordinary_streamed[i] - ordinary[i]));
        }
        std::cout << "ordinary synthesis: " << events << " audio events, " << ordinary_streamed.size()
                  << " samples, max difference from offline " << ordinary_largest << "\n";

        check_reference_contract(rf, reference, "RF");
        check_reference_contract(mf, reference, "MF");
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started));
        std::cout << "PASS: streamed continuation and synthesis, no_ref with reference audio\n";
        return 0;
    } catch (const std::exception & error) {
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started));
        std::cerr << error.what() << '\n';
        return 1;
    }
}
