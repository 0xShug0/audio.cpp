#include "engine/framework/runtime/registry.h"
#include "engine/framework/runtime/session.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace runtime = engine::runtime;

std::vector<float> run_offline(runtime::ILoadedVoiceModel & model, const runtime::TaskRequest & request) {
    runtime::SessionOptions options;
    options.backend.type = engine::core::BackendType::Cpu;
    options.backend.threads = 1;
    auto session = model.create_task_session({runtime::VoiceTaskKind::SpeechToSpeech, runtime::RunMode::Offline}, options);
    session->prepare(runtime::build_preparation_request(request));
    auto * offline = dynamic_cast<runtime::IOfflineVoiceTaskSession *>(session.get());
    if (offline == nullptr) throw std::runtime_error("GigaEdge Enhance has no offline session");
    auto result = offline->run(request);
    if (!result.audio_output.has_value()) throw std::runtime_error("GigaEdge Enhance returned no audio");
    const auto & audio = *result.audio_output;
    if (audio.sample_rate != request.audio_input->sample_rate || audio.channels != 1 ||
        audio.samples.size() != request.audio_input->samples.size()) {
        throw std::runtime_error("GigaEdge Enhance returned unexpected audio shape");
    }
    for (float sample : audio.samples) {
        if (!std::isfinite(sample)) throw std::runtime_error("GigaEdge Enhance returned non-finite samples");
    }
    return audio.samples;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc != 2 && argc != 4) {
        std::cerr << "usage: gigaedge_enhance_concurrent_sessions_test MODEL.gguf [SAMPLE_RATE SAMPLES]\n";
        return 2;
    }
    try {
        const int sample_rate = argc == 4 ? std::stoi(argv[2]) : 48000;
        const size_t sample_count = argc == 4 ? static_cast<size_t>(std::stoull(argv[3])) : 4800;
        if (sample_rate <= 0 || sample_count == 0) throw std::runtime_error("invalid sample rate or sample count");
        auto registry = runtime::make_default_registry();
        runtime::ModelLoadRequest load;
        load.model_path = std::filesystem::path(argv[1]);
        load.family_hint = "gigaedge_enhance";
        auto model = registry.load(load);

        runtime::TaskRequest request;
        request.audio_input = runtime::AudioBuffer{sample_rate, 1, std::vector<float>(sample_count)};
        for (size_t i = 0; i < request.audio_input->samples.size(); ++i) {
            const double time = static_cast<double>(i) / static_cast<double>(sample_rate);
            request.audio_input->samples[i] = static_cast<float>(
                0.2 * std::sin(2.0 * 3.14159265358979323846 * 440.0 * time) +
                0.05 * std::sin(2.0 * 3.14159265358979323846 * 3100.0 * time + 0.3));
        }

        for (int round = 0; round < 4; ++round) {
            std::vector<float> outputs[2];
            std::string errors[2];
            std::thread first([&] {
                try { outputs[0] = run_offline(*model, request); } catch (const std::exception & error) { errors[0] = error.what(); }
            });
            std::thread second([&] {
                try { outputs[1] = run_offline(*model, request); } catch (const std::exception & error) { errors[1] = error.what(); }
            });
            first.join();
            second.join();
            if (!errors[0].empty() || !errors[1].empty()) {
                throw std::runtime_error("concurrent session failed: " + errors[0] + " " + errors[1]);
            }
            if (outputs[0].empty() || outputs[0] != outputs[1]) {
                throw std::runtime_error("concurrent sessions produced different output");
            }
        }
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
