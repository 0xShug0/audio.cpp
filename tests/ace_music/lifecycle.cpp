#include "app/cli/args.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/audio/wav_writer.h"
#include "engine/framework/runtime/registry.h"

#include <cmath>
#include <iostream>
#include <unordered_map>

namespace rt = engine::runtime;
namespace debug = engine::debug;
namespace json = engine::io::json;

int main(int argc, char ** argv) {
    try {
        const auto path = minitts::cli::find_arg(argc, argv, "--model").value();
        const auto cases_path = minitts::cli::find_arg(argc, argv, "--cases").value();
        const auto log = minitts::cli::find_arg(argc, argv, "--log-file").value();
        const auto output_directory = minitts::cli::find_arg(argc, argv, "--out-dir");
        const auto backend = minitts::cli::find_arg(argc, argv, "--backend").value_or("cuda");
        const auto width = std::stoul(minitts::cli::find_arg(argc, argv, "--batch-size").value_or("1"));
        const auto decoder = minitts::cli::find_arg(argc, argv, "--decoder-impl");
        const bool direct_output_conv = minitts::cli::has_arg(argc, argv, "--decoder-direct-output-conv");
        const bool mem_saver = minitts::cli::has_arg(argc, argv, "--mem-saver");
        const auto tile_frames = minitts::cli::find_arg(argc, argv, "--decoder-tile-frames");
        const auto encoder_backend = minitts::cli::find_arg(argc, argv, "--text-encoder-backend");
        if (!minitts::cli::has_arg(argc, argv, "--log"))
            throw std::invalid_argument("--log required");
        rt::SessionOptions options;
        options.options = minitts::cli::collect_key_value_args(argc, argv, "--session-option");
        minitts::cli::require_known_args(argc, argv);
        debug::configure_logging({true, log});
        options.backend = {minitts::cli::parse_backend(backend), 0, 8};
        if (direct_output_conv)
            options.options["ace_music.vae_direct_output_conv"] = "true";
        if (mem_saver)
            options.options["ace_music.mem_saver"] = "true";
        if (tile_frames)
            options.options["ace_music.vae_tile_frames"] = *tile_frames;
        json::Value::Object plan;
        if (encoder_backend)
            plan["text_encoder"] = json::Value::make_object({
                {"backend", json::Value::make_string(*encoder_backend)}});
        if (decoder)
            plan["vae"] = json::Value::make_object({{"impl", json::Value::make_string(*decoder)}});
        if (decoder || encoder_backend)
            options.options["ace_music.exec_plan"] = json::stringify(json::Value::make_object(std::move(plan)));
        auto registry = rt::make_default_registry();
        rt::ModelLoadRequest load;
        load.model_path = path;
        load.family_hint = "ace_music";
        auto model = registry.load(load);
        std::unique_ptr<rt::IVoiceTaskSession> base;
        rt::RunMode active_mode = rt::RunMode::Offline;
        std::unordered_map<std::string, std::vector<float>> outputs;
        const auto cases = json::parse_file(cases_path);
        const auto make_request = [](const json::Value & item) {
            rt::TaskRequest request;
            request.text_input = rt::Transcript{item.require("text").as_string(), "auto"};
            for (const auto & [key, value] : item.require("options").as_object())
                request.options[key] = value.is_string() ? value.as_string() : json::stringify(value);
            return request;
        };
        std::vector<rt::TaskResult> results;
        size_t lane = 0;
        const auto & items = cases.as_array();
        for (size_t index = 0; index < items.size(); ++index) {
            const auto & item = items[index];
            const auto id = item.require("id").as_string();
            const auto mode = item.find("streaming") && item.require("streaming").as_bool()
                                  ? rt::RunMode::Streaming : rt::RunMode::Offline;
            auto request = make_request(item);
            if (!base || mode != active_mode || (item.find("new_session") && item.require("new_session").as_bool())) {
                base.reset();
                base = model->create_task_session({rt::VoiceTaskKind::AudioGeneration, mode}, options);
                base->prepare(rt::build_preparation_request(request));
                active_mode = mode;
            }
            debug::log_message(debug::LogLevel::Info, "ace_music.lifecycle", "begin " + id);
            const auto started = std::chrono::steady_clock::now();
            rt::TaskResult result;
            std::vector<float> streamed;
            size_t events = 0, final_events = 0, boundary = 0;
            const auto * boundaries = item.find("packet_boundaries");
            double first_ms = 0;
            try {
                if (width > 1) {
                    if (lane == results.size()) {
                        std::vector<rt::TaskRequest> requests;
                        for (size_t i = index; i < items.size() && requests.size() < width; ++i) {
                            if (items[i].find("streaming") || (i != index && items[i].find("new_session")))
                                throw std::invalid_argument("batch requires offline cases in one session");
                            requests.push_back(make_request(items[i]));
                        }
                        results = dynamic_cast<rt::IBatchedOfflineVoiceTaskSession &>(*base).run_batch(requests);
                        std::cout << "batch_size=" << requests.size() << " wall_ms=" << debug::elapsed_ms(started) << '\n';
                        if (results.size() != requests.size()) throw std::runtime_error("incorrect batch size");
                        lane = 0;
                    }
                    result = std::move(results[lane++]);
                } else if (mode == rt::RunMode::Offline) {
                    result = dynamic_cast<rt::IOfflineVoiceTaskSession &>(*base).run(request);
                } else {
                    auto & stream = dynamic_cast<rt::IStreamingVoiceTaskSession &>(*base);
                    stream.set_stream_event_sink([&](const rt::StreamEvent & event) {
                        if (!event.audio_output || event.audio_output->samples.empty())
                            throw std::runtime_error(id + ": empty audio event");
                        if (final_events)
                            throw std::runtime_error(id + ": audio after final event");
                        if (events++ == 0) {
                            first_ms = debug::elapsed_ms(started);
                            if (const auto * frames = item.find("first_packet_frames"))
                                if (event.audio_output->samples.size() != static_cast<size_t>(frames->as_i64()) * 3840)
                                    throw std::runtime_error(id + ": unexpected first packet length");
                        }
                        // Decoder tiles may split a render into several packets.
                        if (boundaries && boundary < boundaries->as_array().size()) {
                            const auto expected = static_cast<size_t>(boundaries->as_array()[boundary].as_i64()) * 3840;
                            const auto end = streamed.size() + event.audio_output->samples.size();
                            if (end > expected)
                                throw std::runtime_error(id + ": skipped packet boundary at frame " + std::to_string(expected / 3840));
                            if (end == expected) ++boundary;
                        }
                        final_events += event.is_final;
                        streamed.insert(streamed.end(), event.audio_output->samples.begin(), event.audio_output->samples.end());
                    });
                    stream.start_stream(request);
                    result = stream.finish_stream();
                    stream.set_stream_event_sink({});
                }
            } catch (const std::exception & error) {
                if (!item.find("error_contains") || std::string(error.what()).find(item.require("error_contains").as_string()) == std::string::npos)
                    throw;
                debug::log_message(debug::LogLevel::Info, "ace_music.lifecycle", "expected rejection " + id);
                continue;
            }
            if (item.find("error_contains"))
                throw std::runtime_error(id + ": invalid request was accepted");
            if (!result.audio_output || result.audio_output->sample_rate != 48000 || result.audio_output->channels != 2)
                throw std::runtime_error(id + ": invalid output format");
            const auto & samples = result.audio_output->samples;
            if (samples.empty() || samples.size() % 3840)
                throw std::runtime_error(id + ": missing or non-frame-aligned audio");
            double energy = 0;
            for (const auto value : samples) {
                if (!std::isfinite(value))
                    throw std::runtime_error(id + ": nonfinite audio");
                energy += double(value) * value;
            }
            if (energy / samples.size() < 1e-10)
                throw std::runtime_error(id + ": silent output");
            if (item.find("frames") && samples.size() != static_cast<size_t>(item.require("frames").as_i64()) * 3840)
                throw std::runtime_error(id + ": incorrect duration");
            if (item.find("max_frames") && samples.size() > static_cast<size_t>(item.require("max_frames").as_i64()) * 3840)
                throw std::runtime_error(id + ": output exceeds the requested duration");
            const auto wall = debug::elapsed_ms(started);
            if (boundaries && boundary != boundaries->as_array().size())
                throw std::runtime_error(id + ": missing packet boundary");
            const bool grow = request.options.count("stream_chunk_policy") && request.options.at("stream_chunk_policy") == "grow";
            const auto * window = item.require("options").find("stream_frames_per_event");
            const auto first_render = grow ? 32 : (window ? window->as_i64() : 768);
            if (mode == rt::RunMode::Streaming && (samples != streamed || final_events != 1 ||
                (samples.size() > static_cast<size_t>(first_render) * 3840 && events < 2) ||
                (samples.size() > 768 * 3840 && first_ms >= .95 * wall)))
                throw std::runtime_error(id + ": streaming lost/duplicated audio or deferred all output");
            if (const auto * expected = item.find("expect"))
                if (samples != outputs.at(expected->as_string()))
                    throw std::runtime_error(id + ": waveform depends on request history or streaming mode");
            if (output_directory) {
                std::filesystem::create_directories(*output_directory);
                engine::audio::write_wav(std::filesystem::path(*output_directory) / (id + ".wav"),
                    48000, 2, samples, {engine::audio::WavSampleFormat::Float32});
            }
            outputs[id] = samples;
            const auto memory = engine::core::query_backend_memory(options.backend);
            if (memory.available)
                debug::timing_log_scalar("ace_music.lifecycle.retained_device_mb", double(memory.used_bytes) / (1024 * 1024));
            std::cout << id << " seconds=" << double(samples.size()) / 96000;
            if (width == 1)
                std::cout << " wall_ms=" << wall << " events=" << events << " first_audio_ms=" << first_ms;
            std::cout << '\n';
            debug::log_message(debug::LogLevel::Info, "ace_music.lifecycle", "pass " + id);
        }
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
