#include "app/cli/args.h"
#include "engine/framework/audio/conversion.h"
#include "engine/framework/audio/wav_reader.h"
#include "engine/framework/debug/trace.h"
#include "engine/framework/runtime/registry.h"

#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <vector>

// Checkpoint-dependent contract test: recognition and timestamp seconds must
// survive changing only the input WAV's sample rate. Not a performance test.
int main(int argc, char ** argv) {
    using namespace engine;
    try {
        const auto family = minitts::cli::find_arg(argc, argv, "--family").value();
        const auto model_path = minitts::cli::find_arg(argc, argv, "--model").value();
        const auto audio_path = minitts::cli::find_arg(argc, argv, "--audio").value();
        const int native_rate = std::stoi(minitts::cli::find_arg(argc, argv, "--native-rate").value_or("16000"));
        const int input_rate = std::stoi(minitts::cli::find_arg(argc, argv, "--input-rate").value_or("48000"));
        debug::configure_logging({true, minitts::cli::find_arg(argc, argv, "--log").value()});
        const auto wav = audio::read_wav_f32(std::filesystem::path(audio_path));
        const auto mono = audio::convert_interleaved_audio_to_mono_linear_resampled(
            wav.samples, wav.sample_rate, wav.channels, native_rate);
        runtime::ModelLoadRequest load;
        load.model_path = model_path;
        load.family_hint = family;
        const auto model = runtime::make_default_registry().load(load);
        runtime::SessionOptions options;
        options.backend = {minitts::cli::parse_backend(
            minitts::cli::find_arg(argc, argv, "--backend").value_or("cuda")), 0, 8};
        runtime::TaskRequest request;
        for (int i = 1; i + 1 < argc; ++i) {
            const std::string flag = argv[i];
            if (flag == "--session-option" || flag == "--request-option") {
                const std::string value = argv[++i];
                const auto split = value.find('=');
                if (split == std::string::npos) throw std::runtime_error("Expected key=value");
                auto & target = flag == "--session-option" ? options.options : request.options;
                target[value.substr(0, split)] = value.substr(split + 1);
            }
        }
        auto session = model->create_task_session(
            {runtime::VoiceTaskKind::Asr, runtime::RunMode::Offline}, options);
        std::vector<runtime::TaskResult> results;
        for (const int rate : {native_rate, input_rate}) {
            request.audio_input = runtime::AudioBuffer{
                rate, 1, audio::resample_mono_linear(mono, native_rate, rate)};
            session->prepare(runtime::build_preparation_request(request));
            auto result = dynamic_cast<runtime::IOfflineVoiceTaskSession &>(*session).run(request);
            std::cout << "input_rate=" << rate << " text="
                      << (result.text_output ? result.text_output->text : "") << '\n';
            for (const auto & word : result.word_timestamps)
                std::cout << "word=" << word.word << " start=" << word.span.start_sample << " end=" << word.span.end_sample << '\n';
            for (const auto & segment : result.speech_segments)
                std::cout << "segment=" << segment.text << " start=" << segment.span.start_sample << " end=" << segment.span.end_sample << '\n';
            for (const auto & turn : result.speaker_turns)
                std::cout << "speaker=" << turn.speaker_id << " start=" << turn.span.start_sample << " end=" << turn.span.end_sample << '\n';
            std::cout.flush();
            results.push_back(std::move(result));
        }
        const auto & reference = results[0];
        const auto & actual = results[1];
        if (!reference.text_output || !actual.text_output || reference.text_output->text != actual.text_output->text)
            throw std::runtime_error("Transcript changed between sample rates");
        size_t checked = 0;
        const auto compare = [&](const auto & expected, const auto & observed) {
            if (expected.size() != observed.size()) throw std::runtime_error("Timestamp count changed between sample rates");
            for (size_t i = 0; i < expected.size(); ++i) {
                const auto & a = expected[i].span;
                const auto & b = observed[i].span;
                // Allow frontend/frame quantization, not a wrong sample clock.
                if (std::abs(double(a.start_sample) / native_rate - double(b.start_sample) / input_rate) > 0.16 ||
                    std::abs(double(a.end_sample) / native_rate - double(b.end_sample) / input_rate) > 0.16)
                    throw std::runtime_error("Timestamp seconds differ between sample rates at item " + std::to_string(i));
                ++checked;
            }
        };
        compare(reference.word_timestamps, actual.word_timestamps);
        for (size_t i = 0; i < reference.word_timestamps.size(); ++i)
            if (reference.word_timestamps[i].word != actual.word_timestamps[i].word)
                throw std::runtime_error("Timestamped word changed between sample rates");
        compare(reference.speech_segments, actual.speech_segments);
        compare(reference.speaker_turns, actual.speaker_turns);
        if (checked == 0) throw std::runtime_error("No timestamps checked");
        std::cout << "PASS: " << family << " timestamp spans=" << checked << '\n';
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
