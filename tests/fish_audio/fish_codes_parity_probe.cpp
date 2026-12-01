// Standalone Fish Audio S2 code-identity probe.
//
// The probe drives FishAudioDualARRuntime, the Fish DAC codec and
// FishAudioGenerator directly, with the session's default arena sizes and
// text chunking, so two builds can be checked for identical generated codes on
// the same seed without a dump hook in the production code. It compares no
// Python reference: each run writes what one build generates, and
// tests/fish_audio/fish_codes_compare.py compares two output directories.
//
// Output directory contract:
//   codes.i32       generated codes, little-endian int32: one block per
//                   generate call, in call order, each [codebooks, frames]
//                   (codebook-major, as FishDacCodes stores them)
//   metadata.json   request settings and, per call, its text chunk, frames
//                   and codebooks
//   output.wav      the decoded audio of every call, 32-bit float
//
// Example:
//   fish_codes_parity_probe --model models/Fish-Audio-S2-Pro-GGUF/fish-audio-s2-pro-q8_0.gguf
//     --voice-ref assets/resources/b.wav
//     --reference-text "Some call me nature. Others call me Mother Nature."
//     --text "The final render is ready for review." --seed 7
//     --backend cuda --threads 8 --out /tmp/fish-codes/main

#include "engine/framework/audio/wav_reader.h"
#include "engine/framework/audio/wav_writer.h"
#include "engine/framework/codecs/fish_dac_codec_runtime.h"
#include "engine/framework/core/backend.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/io/filesystem.h"
#include "engine/framework/io/json.h"
#include "engine/framework/runtime/session.h"
#include "engine/framework/text/chunking.h"
#include "engine/models/fish_audio/ar.h"
#include "engine/models/fish_audio/assets.h"
#include "engine/models/fish_audio/generator.h"
#include "engine/models/fish_audio/types.h"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace fish = engine::models::fish_audio;
namespace json = engine::io::json;

// FishAudioSession defaults: the probe exercises the same arenas.
constexpr size_t kMib = 1024ull * 1024ull;
constexpr size_t kArGraphArenaBytes = 512ull * kMib;
constexpr size_t kArWeightContextBytes = 32ull * kMib;
constexpr size_t kCodecGraphArenaBytes = 512ull * kMib;
constexpr size_t kCodecWeightContextBytes = 32ull * kMib;

std::string arg_value(int argc, char ** argv, const std::string & name, const std::string & fallback = {}) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (argv[i] == name) {
            return argv[i + 1];
        }
    }
    return fallback;
}

int64_t int_arg(int argc, char ** argv, const std::string & name, int64_t fallback) {
    return std::stoll(arg_value(argc, argv, name, std::to_string(fallback)));
}

engine::core::BackendType parse_backend(const std::string & value) {
    if (value == "cpu") return engine::core::BackendType::Cpu;
    if (value == "cuda") return engine::core::BackendType::Cuda;
    if (value == "vulkan") return engine::core::BackendType::Vulkan;
    if (value == "hip") return engine::core::BackendType::Hip;
    throw std::runtime_error("unsupported backend: " + value);
}

std::unique_ptr<engine::codecs::FishDacCodecRuntime> make_codec(
    const fish::FishAudioAssets & assets, const engine::core::BackendConfig & backend, int threads) {
    engine::codecs::FishDacCodecRuntimeOptions options;
    options.graph_arena_bytes = kCodecGraphArenaBytes;
    options.weight_context_bytes = kCodecWeightContextBytes;
    engine::core::ExecutionContext execution(backend);
    auto component = engine::codecs::FishDacCodecComponent::load_from_tensor_source(
        assets.codec_weights, assets.config.codec, engine::codecs::FishDacCodecWeightBinding{},
        execution.backend(), execution.backend_type(), options);
    return std::make_unique<engine::codecs::FishDacCodecRuntime>(
        std::move(component), backend, threads, options.graph_arena_bytes);
}

void write_i32_le(const std::filesystem::path & path, const std::vector<int32_t> & values) {
    std::vector<unsigned char> bytes(values.size() * 4);
    for (size_t i = 0; i < values.size(); ++i) {
        const auto value = static_cast<uint32_t>(values[i]);
        for (size_t b = 0; b < 4; ++b) {
            bytes[i * 4 + b] = static_cast<unsigned char>((value >> (8 * b)) & 0xFFu);
        }
    }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!out) {
        throw std::runtime_error("failed to write " + path.string());
    }
}

void write_text(const std::filesystem::path & path, const std::string & text) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << text << "\n";
    if (!out) {
        throw std::runtime_error("failed to write " + path.string());
    }
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        const auto model = std::filesystem::path(arg_value(argc, argv, "--model"));
        const auto voice_ref = std::filesystem::path(arg_value(argc, argv, "--voice-ref"));
        const auto reference_text = arg_value(argc, argv, "--reference-text");
        const auto text_file = arg_value(argc, argv, "--text-file");
        const auto out_dir = std::filesystem::path(arg_value(argc, argv, "--out"));
        const auto text = text_file.empty() ? arg_value(argc, argv, "--text") : engine::io::read_text_file(text_file);
        if (model.empty() || voice_ref.empty() || reference_text.empty() || text.empty() || out_dir.empty()) {
            std::cerr << "usage: fish_codes_parity_probe --model <gguf|dir> --voice-ref <wav>"
                         " --reference-text <text> (--text <text> | --text-file <file>) --out <dir>"
                         " [--seed N] [--backend cpu|cuda|vulkan|hip] [--threads N]"
                         " [--max-new-tokens N] [--text-chunk-size N]\n";
            return 2;
        }
        const int threads = static_cast<int>(int_arg(argc, argv, "--threads", 8));
        const auto backend_name = arg_value(argc, argv, "--backend", "cpu");
        fish::FishAudioGenerationOptions generation;
        generation.seed = static_cast<uint32_t>(int_arg(argc, argv, "--seed", generation.seed));
        generation.max_new_tokens = int_arg(argc, argv, "--max-new-tokens", generation.max_new_tokens);
        generation.text_chunk_size = int_arg(argc, argv, "--text-chunk-size", generation.text_chunk_size);
        if (generation.max_new_tokens <= 0 || generation.text_chunk_size <= 0) {
            throw std::runtime_error("--max-new-tokens and --text-chunk-size must be positive");
        }

        engine::core::BackendConfig backend;
        backend.type = parse_backend(backend_name);
        backend.threads = threads;

        const auto assets = fish::load_fish_audio_assets(model);
        auto ar = std::make_unique<fish::FishAudioDualARRuntime>(
            assets, backend, threads, kArGraphArenaBytes, kArWeightContextBytes,
            engine::assets::TensorStorageType::Native);
        fish::FishAudioGenerator generator(assets, std::move(ar), make_codec(*assets, backend, threads));
        assets->model_weights->release_storage();
        assets->codec_weights->release_storage();

        auto wav = engine::audio::read_wav_f32(voice_ref);
        const fish::FishAudioReference reference{
            engine::runtime::AudioBuffer{wav.sample_rate, wav.channels, std::move(wav.samples)}, reference_text, {}};
        const std::vector<engine::codecs::FishDacCodes> reference_codes{generator.encode_reference(*reference.audio)};

        engine::runtime::TaskRequest task;
        task.text_input = engine::runtime::Transcript{text, {}};
        const auto chunks = engine::runtime::chunk_text_request(
            task, generation.text_chunk_size, engine::text::TextChunkMode::Default);

        std::vector<int32_t> codes;
        json::Value::Array calls;
        engine::runtime::AudioBuffer audio;
        std::optional<fish::FishAudioConversationTurn> previous_turn;
        for (size_t i = 0; i < chunks.size(); ++i) {
            fish::FishAudioRequest request;
            request.text = chunks[i].text_input->text;
            request.references = {reference};
            request.generation = generation;
            const auto start = std::chrono::steady_clock::now();
            auto generated = generator.generate(request, reference_codes, previous_turn, false);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            const auto & result = generated.codes;
            if (result.codes.size() != static_cast<size_t>(result.frames * result.codebooks)) {
                throw std::runtime_error("generated codes do not match frames x codebooks");
            }
            std::cout << "call=" << i << " frames=" << result.frames << " codebooks=" << result.codebooks
                      << " ms=" << ms << "\n";
            codes.insert(codes.end(), result.codes.begin(), result.codes.end());
            calls.push_back(json::Value::make_object({
                {"text", json::Value::make_string(request.text)},
                {"frames", json::Value::make_number(static_cast<double>(result.frames))},
                {"codebooks", json::Value::make_number(static_cast<double>(result.codebooks))},
            }));
            engine::runtime::append_audio_buffer(audio, generated.audio);
            if (chunks.size() > 1) {
                previous_turn = fish::FishAudioConversationTurn{request.text, std::move(generated.codes)};
            }
        }

        std::filesystem::create_directories(out_dir);
        write_i32_le(out_dir / "codes.i32", codes);
        engine::audio::WavWriteOptions wav_options;
        wav_options.format = engine::audio::WavSampleFormat::Float32;
        engine::audio::write_wav(out_dir / "output.wav", audio.sample_rate, audio.channels, audio.samples, wav_options);
        const auto metadata = json::Value::make_object({
            {"model", json::Value::make_string(model.string())},
            {"voice_ref", json::Value::make_string(voice_ref.string())},
            {"reference_text", json::Value::make_string(reference_text)},
            {"text", json::Value::make_string(text)},
            {"seed", json::Value::make_number(static_cast<double>(generation.seed))},
            {"backend", json::Value::make_string(backend_name)},
            {"threads", json::Value::make_number(threads)},
            {"max_new_tokens", json::Value::make_number(static_cast<double>(generation.max_new_tokens))},
            {"text_chunk_size", json::Value::make_number(static_cast<double>(generation.text_chunk_size))},
            {"reference_frames", json::Value::make_number(static_cast<double>(reference_codes[0].frames))},
            {"sample_rate", json::Value::make_number(audio.sample_rate)},
            {"calls", json::Value::make_array(std::move(calls))},
        });
        write_text(out_dir / "metadata.json", json::stringify(metadata));
        std::cout << "calls=" << chunks.size() << " codes=" << codes.size() << " samples=" << audio.samples.size()
                  << " out=" << out_dir.string() << "\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "fish_codes_parity_probe failed: " << error.what() << "\n";
        return 1;
    }
}
