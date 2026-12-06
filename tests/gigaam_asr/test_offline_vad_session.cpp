// GigaAM offline audio_chunk_mode=auto with a VAD: an input without speech gives no text, and speech with short quiet
// edges is transcribed exactly as without the VAD.
//
// GigaAM-v4 decodes a short word ("Okay.", "Да.") from 3 s of pink noise at -40 dBFS when it is transcribed whole
// (audio_chunk_mode=quiet_energy); with the VAD the noise is not transcribed at all. sample_16k.wav starts with 0.26 s
// of silence before the first VAD chunk: auto keeps it in the chunk, so text and word timestamps equal quiet_energy.
//
// Requires models/GigaAM-ASR-GGUF/gigaam-v4-rnnt-f16.gguf (see docs/models/gigaam_asr.md) and the bundled Silero VAD;
// without them the test SKIPs via SKIP_RETURN_CODE. Pass --model to use another file and --spec for a model spec
// directory.

#include "engine/framework/audio/wav_reader.h"
#include "engine/framework/runtime/model.h"
#include "engine/framework/runtime/registry.h"
#include "engine/framework/runtime/session.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef ENGINE_REPO_ROOT
#define ENGINE_REPO_ROOT "."
#endif

namespace {

namespace runtime = engine::runtime;
constexpr int kExitSkip = 125;

std::string arg_value(int argc, char ** argv, const std::string & name, const std::string & fallback) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (argv[i] == name) return argv[i + 1];
    }
    return fallback;
}

// Pink noise (Paul Kellet's economy filter over a fixed LCG) at the given RMS level.
std::vector<float> pink_noise(size_t samples, double dbfs, uint32_t seed) {
    std::vector<double> x(samples);
    double b0 = 0.0, b1 = 0.0, b2 = 0.0, energy = 0.0;
    for (auto & value : x) {
        seed = seed * 1664525u + 1013904223u;
        const double white = static_cast<double>(seed >> 8) / 16777216.0 * 2.0 - 1.0;
        b0 = 0.99765 * b0 + white * 0.0990460;
        b1 = 0.96300 * b1 + white * 0.2965164;
        b2 = 0.57000 * b2 + white * 1.0526913;
        value = b0 + b1 + b2 + white * 0.1848;
        energy += value * value;
    }
    const double gain = std::pow(10.0, dbfs / 20.0) / std::sqrt(energy / static_cast<double>(samples));
    std::vector<float> out(samples);
    std::transform(x.begin(), x.end(), out.begin(), [&](double v) { return static_cast<float>(v * gain); });
    return out;
}

runtime::TaskResult transcribe(runtime::IOfflineVoiceTaskSession & session, const std::vector<float> & samples,
                               const std::string & chunk_mode) {
    runtime::TaskRequest request;
    request.audio_input = runtime::AudioBuffer{16000, 1, samples};
    request.options["return_timestamps"] = "true";
    if (!chunk_mode.empty()) request.options["audio_chunk_mode"] = chunk_mode;
    session.prepare(runtime::build_preparation_request(request));
    return session.run(request);
}

bool same_words(const runtime::TaskResult & a, const runtime::TaskResult & b) {
    return std::equal(a.word_timestamps.begin(), a.word_timestamps.end(), b.word_timestamps.begin(),
                      b.word_timestamps.end(), [](const runtime::WordTimestamp & x, const runtime::WordTimestamp & y) {
                          return x.word == y.word && x.span.start_sample == y.span.start_sample &&
                                 x.span.end_sample == y.span.end_sample;
                      });
}

}  // namespace

int main(int argc, char ** argv) {
    const std::filesystem::path root(ENGINE_REPO_ROOT);
    const std::filesystem::path model_path =
        arg_value(argc, argv, "--model", (root / "models/GigaAM-ASR-GGUF/gigaam-v4-rnnt-f16.gguf").string());
    const std::string spec = arg_value(argc, argv, "--spec", "");
    const auto vad = root / "assets/framework/models/silero_vad";
    for (const auto & path : {model_path, vad}) {
        if (!std::filesystem::exists(path)) {
            std::printf("SKIP: %s not found\n", path.string().c_str());
            return kExitSkip;
        }
    }
    try {
        auto registry = runtime::make_default_registry();
        runtime::ModelLoadRequest load;
        load.model_path = model_path;
        load.family_hint = "gigaam_asr";
        if (!spec.empty()) load.model_spec_override = std::filesystem::path(spec);
        auto model = registry.load(load);
        runtime::SessionOptions options;
        options.backend.type = engine::core::BackendType::Cpu;
        options.backend.threads = 4;
        options.options["gigaam_asr.vad_model_path"] = vad.string();
        auto session = model->create_task_session({runtime::VoiceTaskKind::Asr, runtime::RunMode::Offline}, options);
        auto * offline = dynamic_cast<runtime::IOfflineVoiceTaskSession *>(session.get());
        if (offline == nullptr) throw std::runtime_error("gigaam_asr has no offline session");

        int failures = 0;
        const auto check = [&](bool ok, const std::string & what) {
            if (!ok) {
                std::fprintf(stderr, "FAIL: %s\n", what.c_str());
                ++failures;
            }
        };
        const auto wav = engine::audio::read_wav_f32(root / "assets/resources/sample_16k.wav");
        if (wav.sample_rate != 16000 || wav.channels != 1) throw std::runtime_error("sample_16k.wav must be 16 kHz mono");
        const auto speech_auto = transcribe(*offline, wav.samples, "");
        const auto speech_quiet = transcribe(*offline, wav.samples, "quiet_energy");
        check(speech_auto.text_output->text == speech_quiet.text_output->text,
              "speech: auto \"" + speech_auto.text_output->text + "\", quiet_energy \"" +
                  speech_quiet.text_output->text + "\"");
        check(same_words(speech_auto, speech_quiet), "speech: word timestamps differ from quiet_energy");
        check(speech_auto.speech_segments.size() == 1 && speech_auto.speech_segments[0].span.start_sample == 0,
              "speech: auto should give one VAD chunk from the start of the input");

        const auto noise = pink_noise(3 * 16000, -40.0, 1);
        const auto noise_auto = transcribe(*offline, noise, "");
        const auto noise_quiet = transcribe(*offline, noise, "quiet_energy");
        check(noise_auto.text_output->text.empty() && noise_auto.speech_segments.empty() &&
                  noise_auto.word_timestamps.empty(),
              "noise: auto gave \"" + noise_auto.text_output->text + "\"");
        if (noise_quiet.text_output->text.empty()) {
            std::printf("note: without the VAD the noise gives no text here either, so the noise check proves "
                        "nothing on this build\n");
        }
        std::printf("speech: \"%s\" with the VAD; noise: \"%s\" without the VAD, \"%s\" with it\n",
                    speech_auto.text_output->text.c_str(), noise_quiet.text_output->text.c_str(),
                    noise_auto.text_output->text.c_str());
        if (failures == 0) std::printf("gigaam_asr offline VAD session test passed\n");
        return failures == 0 ? 0 : 1;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
