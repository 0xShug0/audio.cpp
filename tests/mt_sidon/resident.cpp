#include "engine/community_models/mt_sidon/session.h"
#include "engine/framework/audio/wav_reader.h"
#include "engine/framework/audio/wav_writer.h"
#include "engine/framework/model_spec/package.h"
#include "../unittests/test_assert.h"

#include <chrono>
#include <cmath>
#include <iostream>

using namespace engine;

// Read one WAV path per line. A new line is only read after the previous
// output was consumed, so external ASR can reuse a single resident worker.
int main(int argc, char ** argv) {
    try {
        if (argc != 6) throw std::invalid_argument("mt_sidon_resident MODEL DIARIZER cpu|cuda WINDOW_SEC OUTPUT_DIR");
        runtime::ModelLoadRequest load;
        load.model_path = argv[1];
        load.family_hint = "mt_sidon";
        model_spec::ScopedSpecOverride scope(std::nullopt, load.model_path);
        using Clock = std::chrono::steady_clock;
        const auto started = Clock::now();
        auto model = community_models::mt_sidon::make_mt_sidon_loader()->load(load);
        runtime::SessionOptions options;
        const std::string backend = argv[3];
        test::require(backend == "cpu" || backend == "cuda", "invalid backend");
        options.backend.type = backend == "cuda" ? core::BackendType::Cuda : core::BackendType::Cpu;
        options.backend.threads = 4;
        options.options["mt_sidon.diarizer"] = argv[2];
        auto session = model->create_task_session({runtime::VoiceTaskKind::SourceSeparation, runtime::RunMode::Offline}, options);
        auto & offline = dynamic_cast<runtime::IOfflineVoiceTaskSession &>(*session);
        const std::filesystem::path dir(argv[5]);
        test::require(std::filesystem::is_directory(dir), "output directory missing");
        std::cout << "ready " << std::chrono::duration<double>(Clock::now() - started).count() << std::endl;
        std::string line;
        while (std::getline(std::cin, line)) {
            const auto before = Clock::now();
            auto wav = audio::read_wav_f32(std::filesystem::path(line));
            runtime::TaskRequest request;
            request.audio_input = runtime::AudioBuffer{wav.sample_rate, wav.channels, std::move(wav.samples)};
            request.options["audio_chunk_duration_sec"] = argv[4];
            session->prepare(runtime::build_preparation_request(request));
            auto result = offline.run(request);
            const auto elapsed = std::chrono::duration<double>(Clock::now() - before).count();
            const auto & tracks = result.named_audio_outputs;
            test::require(!tracks.empty() && tracks.size() <= 4, "auto speaker count");
            for (size_t i = 0; i < tracks.size(); ++i) {
                const auto & track = tracks[i].audio;
                test::require(track.channels == 1 && track.sample_rate == 24000, "track format");
                const auto duration = double(request.audio_input->samples.size()) / wav.channels / wav.sample_rate;
                test::require(std::abs(track.samples.size() - duration * 24000) <= 1., "track length");
                for (auto v : track.samples) if (!std::isfinite(v)) throw std::runtime_error("non-finite sample");
                audio::write_pcm16_wav(dir / (std::to_string(i) + ".wav"), 24000, 1, track.samples);
            }
            std::cout << "tracks " << tracks.size() << " " << elapsed << std::endl;
        }
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
