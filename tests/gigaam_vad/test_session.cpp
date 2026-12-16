// GigaAM VAD as a VAD family: runtime::load_vad_model (the loader every ASR family's vad_model_path goes through) picks
// gigaam_vad for its GGUF; pink noise gives no speech; sample_16k.wav gives ordered speech spans inside the input, the
// same for an interleaved stereo copy, and longform segments of at most max_segment_duration_sec that cover every span;
// a streaming session is refused. With a GigaAM-v4 GGUF as well, gigaam_asr audio_chunk_mode=vad with this VAD
// transcribes noise as nothing and speech in the VAD's longform segments, and at audio_chunk_duration_sec=0.78 cuts
// them into chunks no shorter than one analysis window.
//
// Requires models/GigaAM-VAD-GGUF/gigaam-vad-f32.gguf (see docs/models/gigaam_vad.md); without it the test SKIPs via
// SKIP_RETURN_CODE. The gigaam_asr part runs only if models/GigaAM-ASR-GGUF/gigaam-v4-rnnt-f16.gguf exists. Pass
// --model and --asr to use other files.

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
#include <unordered_map>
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

runtime::TaskResult run(runtime::IOfflineVoiceTaskSession & session, runtime::AudioBuffer audio,
                        const std::unordered_map<std::string, std::string> & options = {}) {
    runtime::TaskRequest request;
    request.audio_input = std::move(audio);
    request.options = options;
    session.prepare(runtime::build_preparation_request(request));
    return session.run(request);
}

}  // namespace

int main(int argc, char ** argv) {
    const std::filesystem::path root(ENGINE_REPO_ROOT);
    const std::filesystem::path vad_path =
        arg_value(argc, argv, "--model", (root / "models/GigaAM-VAD-GGUF/gigaam-vad-f32.gguf").string());
    const std::filesystem::path asr_path =
        arg_value(argc, argv, "--asr", (root / "models/GigaAM-ASR-GGUF/gigaam-v4-rnnt-f16.gguf").string());
    if (!std::filesystem::exists(vad_path)) {
        std::printf("SKIP: %s not found\n", vad_path.string().c_str());
        return kExitSkip;
    }
    try {
        int failures = 0;
        const auto check = [&](bool ok, const std::string & what) {
            if (!ok) {
                std::fprintf(stderr, "FAIL: %s\n", what.c_str());
                ++failures;
            }
        };
        runtime::ModelLoadRequest load;
        load.model_path = vad_path;
        auto model = runtime::load_vad_model(load);
        runtime::SessionOptions options;
        options.backend.type = engine::core::BackendType::Cpu;
        options.backend.threads = 4;
        auto session = model->create_task_session({runtime::VoiceTaskKind::Vad, runtime::RunMode::Offline}, options);
        auto * vad = dynamic_cast<runtime::IOfflineVoiceTaskSession *>(session.get());
        if (vad == nullptr) throw std::runtime_error("gigaam_vad has no offline session");
        check(vad->family() == "gigaam_vad", "load_vad_model picked " + vad->family() + ", not gigaam_vad");

        const auto noise = pink_noise(3 * 16000, -40.0, 1);
        check(run(*vad, {16000, 1, noise}).speech_segments.empty(), "noise: the VAD found speech");

        const auto wav = engine::audio::read_wav_f32(root / "assets/resources/sample_16k.wav");
        if (wav.sample_rate != 16000 || wav.channels != 1) throw std::runtime_error("sample_16k.wav must be 16 kHz mono");
        const auto total = static_cast<int64_t>(wav.samples.size());
        const auto speech = run(*vad, {16000, 1, wav.samples}).speech_segments;
        check(!speech.empty(), "speech: no speech segments");
        int64_t previous = 0;
        for (const auto & segment : speech) {
            check(segment.span.start_sample >= previous && segment.span.end_sample > segment.span.start_sample &&
                      segment.span.end_sample <= total,
                  "speech: segments out of order or outside the input");
            check(segment.confidence >= 0.35f && segment.confidence <= 1.0f, "speech: confidence out of range");
            previous = segment.span.end_sample;
        }

        std::vector<float> stereo;
        for (const float x : wav.samples) stereo.insert(stereo.end(), {x, x});
        const auto speech_stereo = run(*vad, {16000, 2, stereo}).speech_segments;
        check(speech_stereo.size() == speech.size() &&
                  std::equal(speech.begin(), speech.end(), speech_stereo.begin(),
                      [](const runtime::SpeechSegment & a, const runtime::SpeechSegment & b) {
                          return a.span.start_sample == b.span.start_sample && a.span.end_sample == b.span.end_sample;
                      }),
              "stereo: spans differ from mono");

        const auto longform =
            run(*vad, {16000, 1, wav.samples}, {{"segmentation", "longform"}, {"max_segment_duration_sec", "5"}})
                .speech_segments;
        check(!longform.empty(), "longform: no segments");
        for (const auto & segment : longform) {
            check(segment.span.end_sample - segment.span.start_sample <= 5 * 16000, "longform: segment over 5 s");
        }
        for (const auto & span : speech) {
            check(std::any_of(longform.begin(), longform.end(),
                      [&](const runtime::SpeechSegment & s) {
                          return s.span.start_sample <= span.span.start_sample + 1 &&
                                 s.span.end_sample + 1 >= span.span.end_sample;
                      }) ||
                      span.span.end_sample - span.span.start_sample > 4 * 16000,
                  "longform: a speech span is not inside one segment");
        }

        bool refused = false;
        try {
            (void) model->create_task_session({runtime::VoiceTaskKind::Vad, runtime::RunMode::Streaming}, options);
        } catch (const std::exception &) {
            refused = true;
        }
        check(refused, "a streaming session was created");

        std::string asr_note = "gigaam_asr part skipped: " + asr_path.string() + " not found";
        if (std::filesystem::exists(asr_path)) {
            runtime::ModelLoadRequest asr_load;
            asr_load.model_path = asr_path;
            asr_load.family_hint = "gigaam_asr";
            auto asr_model = runtime::make_default_registry().load(asr_load);
            runtime::SessionOptions asr_options = options;
            asr_options.options["gigaam_asr.vad_model_path"] = vad_path.string();
            auto asr_session =
                asr_model->create_task_session({runtime::VoiceTaskKind::Asr, runtime::RunMode::Offline}, asr_options);
            auto * asr = dynamic_cast<runtime::IOfflineVoiceTaskSession *>(asr_session.get());
            if (asr == nullptr) throw std::runtime_error("gigaam_asr has no offline session");
            const auto noise_text = run(*asr, {16000, 1, noise}, {{"audio_chunk_mode", "vad"}});
            check(noise_text.text_output->text.empty() && noise_text.speech_segments.empty(),
                  "gigaam_asr: noise gave \"" + noise_text.text_output->text + "\"");
            const auto speech_text = run(*asr, {16000, 1, wav.samples}, {{"audio_chunk_mode", "vad"}});
            const auto expected =
                run(*vad, {16000, 1, wav.samples}, {{"segmentation", "longform"}, {"max_segment_duration_sec", "25"}})
                    .speech_segments;
            check(!speech_text.text_output->text.empty(), "gigaam_asr: no text for speech");
            check(speech_text.speech_segments.size() == expected.size(),
                  "gigaam_asr: chunks are not the VAD's longform segments");
            // audio_chunk_duration_sec below 1 s: the VAD's 1 s segments are cut into pieces of that length, and a
            // tail shorter than one analysis window (320 samples) is attached to the piece before it. At 0.78 s
            // (12 480 samples) the first segment of this file, 12 672 samples, used to leave a 192-sample piece.
            const int64_t piece = 12480;
            const auto pieces = run(*asr, {16000, 1, wav.samples},
                {{"audio_chunk_mode", "vad"}, {"audio_chunk_duration_sec", "0.78"}}).speech_segments;
            const auto one_second =
                run(*vad, {16000, 1, wav.samples}, {{"segmentation", "longform"}, {"max_segment_duration_sec", "1"}})
                    .speech_segments;
            check(pieces.size() >= one_second.size(), "gigaam_asr 0.78 s: fewer chunks than VAD segments");
            for (const auto & segment : pieces) {
                const int64_t length = segment.span.end_sample - segment.span.start_sample;
                check(length >= 320 && length < piece + 320,
                      "gigaam_asr 0.78 s: a chunk of " + std::to_string(length) + " samples");
            }
            asr_note = "gigaam_asr with this VAD: \"" + speech_text.text_output->text + "\"; " +
                       std::to_string(pieces.size()) + " chunks at 0.78 s, first VAD segment at 1 s " +
                       std::to_string(one_second.empty() ? 0 : one_second.front().span.end_sample -
                                                                  one_second.front().span.start_sample) +
                       " samples";
        }
        std::printf("%zu speech spans, %zu longform segments (5 s); %s\n", speech.size(), longform.size(),
                    asr_note.c_str());
        if (failures == 0) std::printf("gigaam_vad session test passed\n");
        return failures == 0 ? 0 : 1;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
