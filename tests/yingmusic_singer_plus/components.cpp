#include "app/cli/args.h"
#include "engine/models/yingmusic_singer_plus/melody.h"
#include "engine/models/yingmusic_singer_plus/conditioning.h"
#include "engine/models/yingmusic_singer_plus/denoiser.h"
#include "engine/models/yingmusic_singer_plus/codec.h"
#include "engine/models/yingmusic_singer_plus/frontend.h"
#include "engine/models/yingmusic_singer_plus/pipeline.h"
#include "engine/models/yingmusic_singer_plus/mandarin_encoder.h"
#include "engine/framework/audio/wav_reader.h"
#include "engine/framework/audio/wav_writer.h"
#include "engine/framework/io/json.h"
#include "engine/framework/debug/profiler.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>

int main(int argc, char ** argv) {
    try {
        const auto started = std::chrono::steady_clock::now();
        const auto model = minitts::cli::find_arg(argc, argv, "--model").value();
        const auto reference = minitts::cli::find_arg(argc, argv, "--reference").value();
        const auto mode = minitts::cli::find_arg(argc, argv, "--mode").value();
        const auto backend = minitts::cli::find_arg(argc, argv, "--backend").value_or("cuda");
        const auto log = minitts::cli::find_arg(argc, argv, "--log-file").value();
        const auto vocabulary = minitts::cli::find_arg(argc, argv, "--vocabulary");
        const auto reference_text = minitts::cli::find_arg(argc, argv, "--reference-text");
        const auto text = minitts::cli::find_arg(argc, argv, "--text");
        const auto reference_audio = minitts::cli::find_arg(argc, argv, "--reference-audio");
        const auto melody_audio = minitts::cli::find_arg(argc, argv, "--melody-audio");
        const auto output = minitts::cli::find_arg(argc, argv, "--output");
        const auto requests = std::stoi(minitts::cli::find_arg(argc, argv, "--requests").value_or("1"));
        const auto espeak_library = minitts::cli::find_arg(argc, argv, "--espeak-library-path");
        const auto cases = minitts::cli::find_arg(argc, argv, "--cases");
        if (!minitts::cli::has_arg(argc, argv, "--log")) throw std::invalid_argument("--log required");
        minitts::cli::require_known_args(argc, argv);
        engine::debug::configure_logging({true, log});
        auto weights = engine::assets::open_tensor_source(model);
        auto fixture = engine::assets::open_tensor_source(reference);
        const auto read = [&](const std::string & name) { return fixture->require_f32(name); };
        const auto read_i32 = [&](const std::string & name) {
            const auto tensor = fixture->require_tensor_data(name);
            if (tensor.metadata.dtype != "I32" || tensor.bytes.size() % sizeof(int32_t))
                throw std::runtime_error(name + " must contain I32 values");
            std::vector<int32_t> values(tensor.bytes.size() / sizeof(int32_t));
            std::memcpy(values.data(), tensor.bytes.data(), tensor.bytes.size());
            return values;
        };
        const auto compare = [&](const std::string & name, const auto & actual, const auto & expected) {
            if (actual.size() != expected.size()) throw std::runtime_error(name + " output size mismatch");
            double aa = 0, bb = 0, ab = 0, error = 0;
            for (size_t i = 0; i < actual.size(); ++i) {
                aa += double(actual[i]) * actual[i]; bb += double(expected[i]) * expected[i];
                ab += double(actual[i]) * expected[i]; error = std::max(error, std::abs(double(actual[i]) - expected[i]));
            }
            const double cosine = ab / std::sqrt(aa * bb);
            engine::debug::trace_log_scalar("yingmusic_singer_plus.reference." + name + ".cosine", cosine);
            engine::debug::trace_log_scalar("yingmusic_singer_plus.reference." + name + ".max_abs", error);
            if (!std::isfinite(cosine) || cosine < 0.99999) throw std::runtime_error(name + " parity failed");
        };
        engine::core::ExecutionContext execution({minitts::cli::parse_backend(backend), 0, 8});
        using namespace engine::models::yingmusic_singer_plus;
        const auto frames = fixture->require_metadata("reference").shape[1];
        const auto ref_frames = static_cast<int64_t>(read_i32("reference_frames").at(0));
        if (mode == "text_cases") {
            TextFrontend frontend(*weights, vocabulary.value(), execution, espeak_library.value_or(""));
            const auto root = engine::io::json::parse_file(cases.value());
            for (const auto & item : root.as_array()) {
                std::vector<int32_t> actual;
                if (const auto * lines = item.find("lines")) {
                    const auto & starts = item.require("start_frames").as_array();
                    if (starts.size() != lines->as_array().size()) throw std::runtime_error("Timed lyric fixture length mismatch");
                    std::vector<std::pair<int64_t, std::string>> timed;
                    for (size_t i = 0; i < starts.size(); ++i)
                        timed.emplace_back(starts[i].as_i64(), lines->as_array()[i].as_string());
                    actual = frontend.align(timed, item.require("frames").as_i64());
                } else {
                    const auto & text = item.require("text").as_string();
                    engine::debug::trace_log_scalar("yingmusic_singer_plus.reference.text", text);
                    actual = frontend.tokenize(text);
                }
                std::vector<int32_t> expected;
                for (const auto & value : item.require("tokens").as_array()) expected.push_back(static_cast<int32_t>(value.as_i64()));
                engine::debug::trace_log_i32("yingmusic_singer_plus.reference.tokens.actual", {static_cast<int64_t>(actual.size())}, actual);
                engine::debug::trace_log_i32("yingmusic_singer_plus.reference.tokens.expected", {static_cast<int64_t>(expected.size())}, expected);
                if (actual != expected) throw std::runtime_error("Text token IDs differ from upstream");
            }
        } else if (mode == "mandarin") {
            MandarinEncoder encoder(execution, *weights);
            const auto tokens = read_i32("bert_tokens");
            const auto first = encoder.encode(tokens);
            compare("bert_logits", first, read("bert_logits"));
            compare("bert_reuse", encoder.encode(tokens), first);
            auto shorter = tokens; shorter.resize(tokens.size() - 1);
            encoder.encode(shorter);
            compare("bert_return_to_shape", encoder.encode(tokens), first);
        } else if (mode == "pipeline") {
            SingerPipeline pipeline(weights, vocabulary.value(), execution, engine::assets::TensorStorageType::F32);
            const auto ref = engine::audio::read_wav_f32(std::filesystem::path(reference_audio.value()));
            const auto mel = engine::audio::read_wav_f32(std::filesystem::path(melody_audio.value()));
            for (int request = 0; request < requests; ++request) {
                const auto start = std::chrono::steady_clock::now();
                const auto generated = pipeline.generate({ref.sample_rate, ref.channels, ref.samples},
                    {mel.sample_rate, mel.channels, mel.samples}, reference_text.value(), text.value(), {});
                const double elapsed = engine::debug::elapsed_ms(start);
                const double duration = double(generated.samples.size()) / generated.channels / generated.sample_rate;
                engine::debug::timing_log_scalar("yingmusic_singer_plus.request", request);
                engine::debug::timing_log_scalar("audio.duration_sec", duration);
                engine::debug::timing_log_scalar("rtf", elapsed / 1000 / duration);
                auto path = std::filesystem::path(output.value());
                path = path.parent_path() / (path.stem().string() + "-" + std::to_string(request) + path.extension().string());
                engine::audio::write_wav(path, generated.sample_rate, generated.channels, generated.samples,
                    {engine::audio::WavSampleFormat::Float32});
            }
        } else if (mode == "text") {
            TextFrontend frontend(*weights, vocabulary.value(), execution, espeak_library.value_or(""));
            const auto actual = frontend.align(reference_text.value(), text.value(), ref_frames, frames, "sentence_level");
            const auto expected = read_i32("tokens");
            engine::debug::trace_log_i32("yingmusic_singer_plus.reference.tokens.actual", {frames}, actual);
            engine::debug::trace_log_i32("yingmusic_singer_plus.reference.tokens.expected", {frames}, expected);
            if (actual != expected) throw std::runtime_error("Text token IDs differ from upstream");
        } else if (mode == "melody" || mode == "frontend") {
            MelodyEncoder encoder(execution, *weights, engine::assets::TensorStorageType::F32);
            if (mode == "frontend") compare("pitch_from_audio", encoder.encode_audio(read("reference_mono"), read("melody_mono"), 8), read("pitch"));
            else {
                const auto mel_frames = fixture->require_metadata("mel_features").shape[1];
                compare("pitch", encoder.encode(read("mel_features"), mel_frames), read("pitch"));
            }
        } else if (mode == "conditioning") {
            ConditioningEncoder encoder(execution, *weights, engine::assets::TensorStorageType::F32);
            const auto tokens = read_i32("tokens");
            const auto first = encoder.encode(tokens, read("reference"), read("pitch"), frames, ref_frames, true);
            compare("conditions", first, read("conditions"));
            compare("conditions_reuse", encoder.encode(tokens, read("reference"), read("pitch"), frames, ref_frames, true), first);
        } else if (mode == "codec_posterior") {
            AudioCodec codec(weights, execution, engine::assets::TensorStorageType::F32);
            const auto input = read("codec_encoder_input");
            const size_t count = input.size() / 2;
            engine::runtime::AudioBuffer audio{44100, 2, std::vector<float>(input.size())};
            for (size_t i = 0; i < count; ++i) for (size_t channel = 0; channel < 2; ++channel)
                audio.samples[2 * i + channel] = input[channel * count + i];
            const auto seed = static_cast<uint32_t>(fixture->require_i64_scalar("seed"));
            uint64_t offset = 0;
            compare("posterior", codec.encode(audio, 0, seed, offset).latents, read("posterior"));
        } else if (mode == "codec_encode") {
            engine::codecs::OobleckAudioVaeConfig config;
            config.sample_rate = 44100; config.channels = 128;
            config.c_mults = {1, 2, 4, 8, 16}; config.strides = {2, 4, 4, 8, 8};
            config.encoder_prefix = "vae.model.encoder"; config.decoder_prefix = "vae.model.decoder";
            engine::codecs::OobleckAudioVaeRuntime codec(weights, execution, config,
                {32 * 1024 * 1024, 8 * 1024 * 1024, engine::assets::TensorStorageType::F32, true});
            const auto audio = read("codec_encoder_input");
            compare("codec_encoder_statistics", codec.encode_planar(audio, static_cast<int64_t>(audio.size() / 2)), read("codec_encoder_statistics"));
        } else if (mode == "codec") {
            AudioCodec codec(weights, execution, engine::assets::TensorStorageType::F32);
            const auto latent = read("codec_latents");
            compare("codec_audio", codec.decode(latent, static_cast<int64_t>(latent.size() / 64)).samples, read("codec_audio"));
        } else if (mode == "denoise" || mode == "step") {
            Denoiser denoiser(execution, *weights, engine::assets::TensorStorageType::F32);
            const auto steps = static_cast<int>(read_i32("steps").at(0));
            std::vector<float> schedule(static_cast<size_t>(steps + 1));
            for (int i = 0; i <= steps; ++i) { const float t = float(i) / float(steps); schedule[size_t(i)] = 0.5f * t / (1 - 0.5f * t); }
            if (mode == "step") schedule.resize(2);
            const std::string output = mode == "step" ? "first_step" : "generated";
            compare(output, denoiser.sample(read("conditions"), frames, read("noise"), schedule, read("guidance")[0]), read(output));
        } else throw std::invalid_argument("Unknown component test mode");
        engine::debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(started));
        return 0;
    } catch (const std::exception & error) { std::cerr << error.what() << '\n'; return 1; }
}
