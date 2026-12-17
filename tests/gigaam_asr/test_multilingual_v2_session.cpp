#include "engine/framework/audio/wav_reader.h"
#include "engine/framework/runtime/registry.h"
#include "engine/models/gigaam_asr/model.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

namespace runtime = engine::runtime;

bool same_transcription(const runtime::TaskResult & a, const runtime::TaskResult & b) {
    return a.text_output->text == b.text_output->text &&
        std::equal(a.word_timestamps.begin(), a.word_timestamps.end(),
                   b.word_timestamps.begin(), b.word_timestamps.end(),
                   [](const runtime::WordTimestamp & x, const runtime::WordTimestamp & y) {
                       return x.word == y.word && x.span.start_sample == y.span.start_sample &&
                           x.span.end_sample == y.span.end_sample;
                   });
}

void check_language_aliases() {
    engine::models::gigaam_asr::GigaAMAssets assets;
    assets.languages = {"kk", "en"};
    assets.zapformer_encoder.language_dim = 1;
    assets.language_embeddings = {0.0f, 3.0f, 0.0f};
    if (assets.language_embedding("kk-kz-en") != std::vector<float>{2.0f} ||
        assets.language_embedding("kk- kk -en") != std::vector<float>{2.0f} ||
        assets.language_embedding("kk-kk-en") != std::vector<float>{1.5f}) {
        throw std::runtime_error("Language aliases must preserve separate votes, while repeated tags count once");
    }
}

}  // namespace

int main(int argc, char ** argv) {
    const std::filesystem::path root(ENGINE_REPO_ROOT);
    const auto model_path = argc > 1 ? std::filesystem::path(argv[1])
        : root / "models/GigaAM-ASR-GGUF/gigaam-multilingual-v2-rnnt-f16.gguf";
    try {
        check_language_aliases();
        if (!std::filesystem::exists(model_path)) {
            std::printf("SKIP: %s not found\n", model_path.string().c_str());
            return 125;
        }

        auto wav = engine::audio::read_wav_f32(root / "assets/resources/sample_16k.wav");
        runtime::TaskRequest request;
        request.audio_input = runtime::AudioBuffer{wav.sample_rate, wav.channels, std::move(wav.samples)};
        request.options["return_timestamps"] = "true";

        auto registry = runtime::make_default_registry();
        runtime::ModelLoadRequest load;
        load.model_path = model_path;
        load.family_hint = "gigaam_asr";
        const auto model = registry.load(load);
        const auto & languages = model->capabilities().languages;
        if (languages.size() != 21 || std::find(languages.begin(), languages.end(), "es") == languages.end() ||
            registry.inspect(load).capabilities.languages != languages) {
            throw std::runtime_error("Multilingual-v2 inspection and loaded model must expose the same 21 languages");
        }

        runtime::SessionOptions options;
        options.backend.type = engine::core::BackendType::Cpu;
        options.backend.threads = 2;
        const auto create_session = [&] {
            auto session = model->create_task_session({runtime::VoiceTaskKind::Asr, runtime::RunMode::Offline}, options);
            session->prepare(runtime::build_preparation_request(*request.audio_input));
            return session;
        };
        const auto run = [&](runtime::IVoiceTaskSession & session) {
            auto * offline = dynamic_cast<runtime::IOfflineVoiceTaskSession *>(&session);
            if (offline == nullptr) {
                throw std::runtime_error("GigaAM must provide an offline session");
            }
            auto result = offline->run(request);
            if (!result.text_output || result.text_output->text.empty() || result.word_timestamps.empty()) {
                throw std::runtime_error("Expected a non-empty transcript and word timestamps");
            }
            return result;
        };

        auto reused = create_session();
        const auto first_auto = run(*reused);
        request.options["language"] = "en";
        const auto reused_english = run(*reused);
        request.options.erase("language");
        const auto second_auto = run(*reused);
        auto * batched = dynamic_cast<runtime::IBatchedOfflineVoiceTaskSession *>(reused.get());
        if (!batched) throw std::runtime_error("Missing native Zapformer batch interface");
        auto shorter = request;
        shorter.options["language"] = "en";
        shorter.audio_input->samples.resize(shorter.audio_input->samples.size() / 2 + 160);
        const auto reference = dynamic_cast<runtime::IOfflineVoiceTaskSession &>(*reused).run(shorter);
        for (int repeat = 0; repeat < 2; ++repeat) {
            const auto results = batched->run_batch({shorter, request});
            if (results.size() != 2 || !same_transcription(results[0], reference) ||
                !same_transcription(results[1], first_auto)) {
                throw std::runtime_error("Packed inference changed text or word timestamps");
            }
        }
        if (!same_transcription(run(*reused), first_auto)) throw std::runtime_error("Batch leaked decoder state");
        auto split = shorter;
        split.options["audio_chunk_mode"] = "fixed";
        split.options["audio_chunk_duration_sec"] = "4";
        split.options["return_timestamps"] = "false";
        const auto split_ref = dynamic_cast<runtime::IOfflineVoiceTaskSession &>(*reused).run(split);
        const auto mixed = batched->run_batch({request, split, shorter});
        if (mixed.size() != 3 || !same_transcription(mixed[0], first_auto) ||
            !same_transcription(mixed[1], split_ref) || !same_transcription(mixed[2], reference) ||
            mixed[1].speech_segments.size() != split_ref.speech_segments.size()) {
            throw std::runtime_error("Packed chunk scheduling mixed requests");
        }
        reused.reset();
        if (!same_transcription(first_auto, second_auto)) {
            throw std::runtime_error("The explicit language leaked into the next automatic request");
        }
        if (same_transcription(first_auto, reused_english)) {
            throw std::runtime_error("The English hint did not affect this fixture");
        }
        request.options["language"] = "en";
        const auto fresh = create_session();
        if (!same_transcription(reused_english, run(*fresh))) {
            throw std::runtime_error("English results differ between a fresh and reused session");
        }
        std::puts("GigaAM Multilingual-v2 language session test passed");
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
