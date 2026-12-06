// Golden-transcription regression test for the Parakeet-TDT 0.6B v3 offline
// full-context and bounded-window long-form ASR paths.
//
// This is a cheap, deterministic stand-in for the numerical parity work done
// while debugging the encoder/frontend correctness bugs fixed in 4a10c48 and
// 3bf2d12: it runs the full model end to end against a fixed test clip and
// asserts the transcribed text matches the independent Transformers reference
// output exactly (see README.md for its pinned generation configuration).
// It catches output-changing regressions cheaply, but it did not catch every
// numerical bug found during development: greedy decoding
// produced the same text for one folded-bias error despite measurable
// encoder drift.
//
// This is *not* a substitute for the numerical layer-by-layer parity
// comparison against NeMo used to diagnose those bugs (see
// the numerical parity harness in tests/parakeet_tdt/parity/ for that). It only
// catches regressions that are large enough to flip the final decoded text
// for this one clip; a subtle per-layer numerical drift that doesn't change
// the greedy-decoded token sequence would slip through. It is deliberately
// cheap enough to run on every change to this model, unlike the NeMo-based
// comparison, which needs a NeMo install and real model weights on top of
// what this test needs.
//
// Requires the real model weights and the shared fixture audio
// (assets/asr_validation/librispeech/librispeech_test_clean_6930-75918-0000.wav, see the shared directory's
// README.md for provenance). --model accepts either the installed
// safetensors directory or a standalone GGUF. If the default model directory
// isn't present (e.g. a fresh checkout without models downloaded), this test
// SKIPs rather than failing, via SKIP_RETURN_CODE configured in CMakeLists.txt.

#include "engine/framework/audio/conversion.h"
#include "engine/framework/audio/wav_reader.h"
#include "engine/framework/core/backend.h"
#include "engine/framework/debug/trace.h"
#include "engine/framework/io/filesystem.h"
#include "engine/framework/runtime/model.h"
#include "engine/framework/runtime/registry.h"
#include "engine/framework/runtime/session.h"

#include <cstdio>
#include <algorithm>
#include <cctype>
#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

#ifndef ENGINE_REPO_ROOT
#define ENGINE_REPO_ROOT "."
#endif

namespace {

constexpr int kExitPass = 0;
constexpr int kExitFail = 1;
constexpr int kExitSkip = 125;

const char * kExpectedText =
    "Concord returned to its place amidst the tents,";

std::filesystem::path repo_path(const std::string & relative) {
    return std::filesystem::path(ENGINE_REPO_ROOT) / relative;
}

std::string arg_value(int argc, char ** argv, const std::string & name, const std::string & fallback) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (argv[i] == name) {
            return argv[i + 1];
        }
    }
    return fallback;
}

size_t word_errors(const std::string & reference, const std::string & actual) {
    std::vector<std::string> expected;
    std::vector<std::string> observed;
    for (auto pair : {std::make_pair(&reference, &expected), std::make_pair(&actual, &observed)}) {
        std::istringstream input(*pair.first);
        for (std::string word; input >> word;) {
            std::string normalized;
            for (unsigned char c : word) {
                if (!std::ispunct(c)) normalized.push_back(static_cast<char>(std::tolower(c)));
            }
            if (!normalized.empty()) pair.second->push_back(std::move(normalized));
        }
    }
    std::vector<size_t> distance(observed.size() + 1);
    for (size_t j = 0; j < distance.size(); ++j) distance[j] = j;
    for (size_t i = 0; i < expected.size(); ++i) {
        size_t diagonal = distance[0];
        distance[0] = i + 1;
        for (size_t j = 0; j < observed.size(); ++j) {
            const size_t previous = distance[j + 1];
            distance[j + 1] = std::min({distance[j] + 1, previous + 1,
                diagonal + (expected[i] == observed[j] ? size_t{0} : size_t{1})});
            diagonal = previous;
        }
    }
    return distance.back();
}

}  // namespace

int main(int argc, char ** argv) {
    engine::debug::configure_logging({argc > 1 && std::string(argv[1]) == "--log", std::nullopt});
    const std::filesystem::path model_path = arg_value(
        argc, argv, "--model", repo_path("models/parakeet-tdt-0.6b-v3").string());
    const std::filesystem::path audio_path = arg_value(
        argc, argv, "--audio", repo_path("assets/asr_validation/librispeech/librispeech_test_clean_6930-75918-0000.wav").string());
    const std::string weight_type = arg_value(argc, argv, "--weight-type", "");

    const bool model_available =
        engine::io::is_existing_file(model_path) ||
        engine::io::is_existing_file(model_path / "config.json");
    if (!model_available ||
        !engine::io::is_existing_file(audio_path)) {
        std::fprintf(
            stderr,
            "SKIP: parakeet_golden_transcription_test requires model weights at '%s' "
            "and test audio at '%s'; a model directory or standalone GGUF is accepted.\n",
            model_path.string().c_str(),
            audio_path.string().c_str());
        return kExitSkip;
    }

    try {
        auto registry = engine::runtime::make_default_registry();
        engine::runtime::ModelLoadRequest load_request;
        load_request.model_path = model_path;
        load_request.family_hint = "parakeet_tdt";
        auto model = registry.load(load_request);

        const engine::runtime::TaskSpec task{
            engine::runtime::VoiceTaskKind::Asr,
            engine::runtime::RunMode::Offline,
        };
        engine::runtime::SessionOptions session_options;
        session_options.backend.type = engine::core::BackendType::Cpu;
        if (!weight_type.empty()) {
            session_options.options["parakeet_tdt.matmul_weight_type"] = weight_type;
        }

        auto session_base = model->create_task_session(task, session_options);
        auto * session = dynamic_cast<engine::runtime::IOfflineVoiceTaskSession *>(session_base.get());
        if (session == nullptr) {
            std::fprintf(stderr, "FAIL: Parakeet TDT did not produce an offline ASR session\n");
            return kExitFail;
        }

        const auto wav = engine::audio::read_wav_f32(audio_path);
        if (wav.channels != 1) {
            std::fprintf(stderr, "FAIL: fixture audio must be mono\n");
            return kExitFail;
        }

        engine::runtime::TaskRequest request;
        request.audio_input = engine::runtime::AudioBuffer{wav.sample_rate, wav.channels, wav.samples};

        session->prepare(engine::runtime::build_preparation_request(request));
        const auto result = session->run(request);

        const std::string actual = result.text_output.has_value() ? result.text_output->text : "";
        if (actual != kExpectedText) {
            std::fprintf(
                stderr,
                "FAIL: transcription mismatch\n  expected: \"%s\"\n  actual:   \"%s\"\n",
                kExpectedText,
                actual.c_str());
            return kExitFail;
        }

        if (result.word_timestamps.empty()) {
            std::fprintf(stderr, "FAIL: expected word timestamps\n");
            return kExitFail;
        }

        std::string reconstructed;
        int64_t previous_end = 0;
        const int64_t audio_samples = static_cast<int64_t>(wav.samples.size());
        for (const auto & timestamp : result.word_timestamps) {
            if (timestamp.word.empty() ||
                timestamp.word.find("\xE2\x96\x81") != std::string::npos) {
                std::fprintf(stderr, "FAIL: timestamp contains a token piece instead of a word\n");
                return kExitFail;
            }
            if (timestamp.span.start_sample < previous_end ||
                timestamp.span.end_sample < timestamp.span.start_sample ||
                timestamp.span.end_sample > audio_samples) {
                std::fprintf(stderr, "FAIL: word timestamp spans are not monotonic and bounded\n");
                return kExitFail;
            }
            if (!reconstructed.empty()) {
                reconstructed += ' ';
            }
            reconstructed += timestamp.word;
            previous_end = timestamp.span.end_sample;
        }
        if (reconstructed != actual) {
            std::fprintf(
                stderr,
                "FAIL: word timestamps do not reconstruct the transcript\n"
                "  expected: \"%s\"\n  actual:   \"%s\"\n",
                actual.c_str(),
                reconstructed.c_str());
            return kExitFail;
        }

        session_base.reset();
        session_options.options["parakeet_tdt.matmul_weight_type"] =
            weight_type.empty() ? "q8_0" : weight_type;
        session_options.options["parakeet_tdt.offline_mode"] = "long_form";
        session_options.options["parakeet_tdt.left_context_sec"] = "2";
        session_options.options["parakeet_tdt.right_context_sec"] = "1";
        auto long_form_base = model->create_task_session(task, session_options);
        auto* long_form =
            dynamic_cast<engine::runtime::IOfflineVoiceTaskSession*>(long_form_base.get());
        if (long_form == nullptr) {
            std::fprintf(stderr, "FAIL: Parakeet TDT did not produce a long-form session\n");
            return kExitFail;
        }
        long_form->prepare(engine::runtime::build_preparation_request(request));
        const auto long_form_result = long_form->run(request);
        const std::string long_form_text =
            long_form_result.text_output.has_value()
                ? long_form_result.text_output->text
                : "";
        if (long_form_text != kExpectedText) {
            std::fprintf(stderr, "FAIL: long-form transcription mismatch\n");
            return kExitFail;
        }

        for (const int sample_rate : {16000, 48000}) {
            const auto mono = engine::audio::resample_mono_linear(
                wav.samples, wav.sample_rate, sample_rate);
            auto stereo_request = request;
            stereo_request.audio_input = engine::runtime::AudioBuffer{
                sample_rate,
                2,
                engine::audio::duplicate_mono_to_interleaved_channels(mono, 2),
            };
            long_form->prepare(engine::runtime::build_preparation_request(stereo_request));
            const auto stereo_result = long_form->run(stereo_request);
            if (!stereo_result.text_output.has_value() ||
                stereo_result.text_output->text != long_form_text ||
                stereo_result.word_timestamps.size() != long_form_result.word_timestamps.size()) {
                throw std::runtime_error("resampled stereo long-form transcription mismatch");
            }
            for (size_t i = 0; i < stereo_result.word_timestamps.size(); ++i) {
                const auto & expected = long_form_result.word_timestamps[i];
                const auto & actual = stereo_result.word_timestamps[i];
                if (actual.word != expected.word ||
                    actual.span.start_sample != expected.span.start_sample * sample_rate / wav.sample_rate ||
                    actual.span.end_sample != expected.span.end_sample * sample_rate / wav.sample_rate) {
                    throw std::runtime_error("resampled stereo long-form timestamp mismatch");
                }
            }
        }

        long_form_base.reset();
        session_options.options["parakeet_tdt.right_context_sec"] = "2";
        session_options.options["parakeet_tdt.long_form_strategy"] = "stateless";
        auto silence_base = model->create_task_session(task, session_options);
        auto * silence = dynamic_cast<engine::runtime::IOfflineVoiceTaskSession *>(silence_base.get());
        auto repeated = request;
        repeated.audio_input->samples.clear();
        std::string repeated_reference;
        for (int i = 0; i < 6; ++i) {
            if (i > 0) {
                repeated.audio_input->samples.insert(
                    repeated.audio_input->samples.end(), 20 * wav.sample_rate, 0.f);
                repeated_reference += ' ';
            }
            repeated.audio_input->samples.insert(
                repeated.audio_input->samples.end(), wav.samples.begin(), wav.samples.end());
            repeated_reference += kExpectedText;
        }
        // NeMo's offline chunking reference adds this trailing conjunction.
        repeated_reference += " and";
        silence->prepare(engine::runtime::build_preparation_request(repeated));
        const auto recovered = silence->run(repeated);
        // Compare the entire independent NeMo transcript (README.md), allowing
        // at most two additional word errors for the quantized implementation.
        if (!recovered.text_output || word_errors(repeated_reference, recovered.text_output->text) > 2) {
            throw std::runtime_error("long-form speech after silence differs from the complete reference: " +
                (recovered.text_output ? recovered.text_output->text : "<missing>"));
        }
        auto limited = request;
        limited.audio_input->samples.insert(limited.audio_input->samples.begin(), 20 * wav.sample_rate, 0.f);
        limited.options["max_tokens"] = "1";
        silence->prepare(engine::runtime::build_preparation_request(limited));
        const auto capped = silence->run(limited);
        if (!capped.text_output || capped.text_output->text.empty() ||
            std::string("Concord").find(capped.text_output->text) != 0 || capped.word_timestamps.size() != 1 ||
            capped.word_timestamps.front().span.start_sample < 20 * wav.sample_rate) {
            throw std::runtime_error("long-form output token budget was consumed by context warm-up");
        }
        silence_base.reset();
        session_options.options.erase("parakeet_tdt.long_form_strategy");
        session_options.options["parakeet_tdt.offline_mode"] = "full_context";
        auto fixed_base = model->create_task_session(task, session_options);
        auto * fixed = dynamic_cast<engine::runtime::IOfflineVoiceTaskSession *>(fixed_base.get());
        if (fixed == nullptr) {
            throw std::runtime_error("Parakeet TDT did not produce a fixed-window session");
        }
        request.audio_input = engine::runtime::AudioBuffer{
            48000,
            2,
            engine::audio::duplicate_mono_to_interleaved_channels(
                engine::audio::resample_mono_linear(wav.samples, wav.sample_rate, 48000), 2),
        };
        request.options["audio_chunk_mode"] = "fixed";
        fixed->prepare(engine::runtime::build_preparation_request(request));
        const auto fixed_result = fixed->run(request);
        if (!fixed_result.text_output.has_value() || fixed_result.text_output->text != kExpectedText) {
            throw std::runtime_error("stereo fixed-window transcription mismatch in full-context mode");
        }

        fixed_base.reset();
        session_options.options["parakeet_tdt.offline_mode"] = "auto";
        session_options.options["parakeet_tdt.audio_chunk_threshold_sec"] = "5";
        auto automatic_base = model->create_task_session(task, session_options);
        auto * automatic = dynamic_cast<engine::runtime::IOfflineVoiceTaskSession *>(automatic_base.get());
        request.options.clear();
        int graph_builds = 0;
        engine::debug::set_log_callback([](engine::debug::LogLevel, const char * text, void * data) {
            if (std::string_view(text).find("parakeet_tdt.encoder.graph_input_frames ") != std::string_view::npos) {
                ++*static_cast<int *>(data);
            }
        }, &graph_builds);
        engine::runtime::TaskResult automatic_result;
        try {
            automatic->prepare(engine::runtime::build_preparation_request(request));
            automatic_result = automatic->run(request);
        } catch (...) {
            engine::debug::set_log_callback(nullptr, nullptr);
            throw;
        }
        engine::debug::set_log_callback(nullptr, nullptr);
        if (graph_builds != 1 || !automatic_result.text_output.has_value() ||
            automatic_result.text_output->text != kExpectedText) {
            throw std::runtime_error("auto prepare/run must share one full-context graph for short 48 kHz stereo input");
        }

        std::printf(
            "PASS: full-context and long-form transcription plus word timestamps "
            "match expected reference output; stereo input and fixed windows also pass\n");
        return kExitPass;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL: exception: %s\n", e.what());
        return kExitFail;
    }
}
