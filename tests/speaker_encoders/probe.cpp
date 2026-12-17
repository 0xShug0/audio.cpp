#include "engine/framework/audio/wav_reader.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/runtime/registry.h"
#include "engine/framework/runtime/session.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace runtime = engine::runtime;

int main(int argc, char ** argv) try {
    if (argc < 3) throw std::invalid_argument("usage: speaker_encoders_probe model.gguf clip.wav [clip.wav ...]");
    runtime::ModelLoadRequest load;
    load.model_path = argv[1];
    auto model = runtime::make_default_registry().load(load);
    runtime::SessionOptions options;
    options.backend.type = engine::core::BackendType::Cpu;
    options.backend.threads = 4;
    auto session = model->create_task_session(
        {runtime::VoiceTaskKind::SpeakerRecognition, runtime::RunMode::Offline}, options);
    auto & offline = dynamic_cast<runtime::IOfflineVoiceTaskSession &>(*session);
    for (int i = 2; i < argc; ++i) {
        auto wav = engine::audio::read_wav_f32(std::filesystem::path(argv[i]));
        runtime::TaskRequest req;
        req.audio_input = runtime::AudioBuffer{wav.sample_rate, wav.channels, std::move(wav.samples)};
        auto start = std::chrono::steady_clock::now();
        offline.prepare(runtime::build_preparation_request(req));
        auto result = offline.run(req);
        auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        auto & a = result.output_artifacts.at(0);
        const size_t dim = session->family() == "redimnet" ? 192 : 256;
        if (a.kind != runtime::ArtifactKind::SpeakerEmbedding || a.payload.size() != dim * sizeof(float) ||
            a.meta.at("source_family") != session->family() || a.meta.at("embedding_dim") != std::to_string(dim))
            throw std::runtime_error("invalid embedding artifact");
        std::vector<float> v(dim);
        std::memcpy(v.data(), a.payload.data(), a.payload.size());
        double norm = 0;
        for (float x : v)
            norm += double(x) * x;
        if (!(std::abs(norm - 1) < 1e-5)) throw std::runtime_error("invalid embedding norm");
        std::printf("%.4f", ms);
        for (float x : v)
            std::printf(" %.9g", x);
        std::puts("");
        std::fflush(stdout);
    }
    return 0;
} catch (const runtime::InvalidRequestError & e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 2;
} catch (const std::exception & e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
