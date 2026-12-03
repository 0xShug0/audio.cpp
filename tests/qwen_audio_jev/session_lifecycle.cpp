#include "app/cli/args.h"
#include "engine/framework/audio/wav_reader.h"
#include "engine/framework/debug/trace.h"
#include "engine/framework/runtime/registry.h"

#include <iostream>
#include <stdexcept>

int main(int argc, char ** argv) {
    try {
        using namespace engine;
        const auto path = minitts::cli::find_arg(argc, argv, "--model").value();
        const auto audio_path = minitts::cli::find_arg(argc, argv, "--audio").value();
        const auto backend = minitts::cli::find_arg(argc, argv, "--backend").value_or("cuda");
        debug::configure_logging({true, minitts::cli::find_arg(argc, argv, "--log").value()});
        const auto wav = audio::read_wav_f32(std::filesystem::path(audio_path));
        if (wav.sample_rate != 16000 || wav.channels != 1 || wav.samples.size() <= 2560 || wav.samples.size() % 2560 == 0) {
            throw std::runtime_error("Use mono 16 kHz speech longer than one window, with a partial final window");
        }
        runtime::ModelLoadRequest load;
        load.model_path = path;
        load.family_hint = "qwen_audio_jev";
        const auto model = runtime::make_default_registry().load(load);
        runtime::SessionOptions options;
        options.backend = {minitts::cli::parse_backend(backend), 0, 8};
        auto session = model->create_task_session({runtime::VoiceTaskKind::AudioClassification, runtime::RunMode::Streaming}, options);
        auto * stream = dynamic_cast<runtime::IStreamingVoiceTaskSession *>(session.get());
        if (!stream) throw std::runtime_error("Missing streaming interface");
        runtime::TaskRequest request;
        request.text_input = runtime::Transcript{"Is anyone speaking in this audio?", ""};
        request.audio_input = runtime::AudioBuffer{wav.sample_rate, wav.channels, wav.samples};
        session->prepare(runtime::build_preparation_request(request));
        stream->start_stream(request);
        runtime::AudioChunk chunk;
        chunk.sample_rate = 16000;
        chunk.samples.assign(wav.samples.begin(), wav.samples.begin() + 2560);
        const auto first = stream->process_audio_chunk(chunk);
        if (first.output_artifacts.size() != 1) throw std::runtime_error("First window must produce one decision");
        const auto first_payload = first.output_artifacts.front().payload;
        chunk.start_sample = 2560;
        chunk.samples.assign(wav.samples.begin() + 2560, wav.samples.end());
        const auto remaining = stream->process_audio_chunk(chunk);
        const size_t expected_windows = wav.samples.size() / 2560;
        if (remaining.output_artifacts.size() + 1 != expected_windows) {
            throw std::runtime_error("Multi-window packet lost decisions");
        }
        bool rejected_partial = false;
        try {
            stream->finish_stream();
        } catch (const std::runtime_error & error) {
            if (std::string(error.what()).find("partial 160 ms") == std::string::npos) throw;
            rejected_partial = true;
        }
        if (!rejected_partial) throw std::runtime_error("Partial final window was silently accepted");

        // Reprepare/restart after a real partial-window failure. Old pending
        // samples, emitted decisions, recurrent state and KV must not survive.
        request.audio_input->samples.resize(2560);
        session->prepare(runtime::build_preparation_request(request));
        stream->start_stream(request);
        chunk.start_sample = 0;
        chunk.samples = request.audio_input->samples;
        const auto replay = stream->process_audio_chunk(chunk);
        if (replay.output_artifacts.size() != 1 || replay.output_artifacts.front().payload != first_payload) {
            throw std::runtime_error("Stream reuse changed the first decision");
        }
        const auto final = stream->finish_stream();
        const auto & data = final.custom_schema_output.value().data;
        if (data.require("steps").as_array().size() != 1 || data.require("samples").as_i64() != 2560) {
            throw std::runtime_error("Reused stream retained old output or pending samples");
        }
        const std::string payload(reinterpret_cast<const char *>(first_payload.data()), first_payload.size());
        std::cout << "windows=" << expected_windows << " partial_rejected=true replay_byte_identical=true\n"
                  << "first_decision=" << payload << '\n';
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
