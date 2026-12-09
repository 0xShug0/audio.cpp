#include "engine/framework/codecs/spectrostream_codec_runtime.h"

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/model_spec/package.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/debug/trace.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

int main(int argc, char ** argv) {
    try {
        if ((argc != 6 && argc != 8) || std::string(argv[4]) != "--log" ||
            (argc == 8 && std::string(argv[6]) != "--family")) throw std::runtime_error(
            "Usage: magenta_codec_parity MODEL.gguf REFERENCE.safetensors cpu|cuda|vulkan --log FILE "
            "[--family magenta_realtime_2|magenta_realtime_3]");
        const std::string family = argc == 8 ? argv[7] : "magenta_realtime_2";
        if (family != "magenta_realtime_2" && family != "magenta_realtime_3")
            throw std::runtime_error("Unknown codec model family: " + family);
        engine::debug::configure_logging({true, argv[5]});
        engine::debug::trace_log_scalar("spectrostream.family", std::string_view(family));
        const auto start = std::chrono::steady_clock::now();
        engine::core::BackendConfig config;
        const std::string backend = argv[3];
        if (backend == "cuda") config.type = engine::core::BackendType::Cuda;
        else if (backend == "vulkan") config.type = engine::core::BackendType::Vulkan;
        else if (backend != "cpu") throw std::runtime_error("Unknown backend");
        config.threads = 8;
        engine::core::ExecutionContext execution(config);
        const auto resources = engine::model_spec::load_resource_bundle_for_family(argv[1], family);
        const auto weights = resources.open_tensor_source("weights");
        engine::codecs::SpectroStreamCodecRuntime codec(execution, weights);
        const auto reference = engine::assets::open_tensor_source(argv[2]);
        const auto raw = reference->require_tensor_data("codes");
        if (raw.metadata.dtype != "I32" || raw.metadata.shape.size() != 2 || raw.metadata.shape[1] != 12)
            throw std::runtime_error("Invalid codec tokens fixture");
        std::vector<std::array<int32_t, 12>> codes(static_cast<size_t>(raw.metadata.shape[0]));
        std::memcpy(codes.data(), raw.bytes.data(), raw.bytes.size());
        const auto expected = reference->require_f32("waveform");
        for (size_t mode : {size_t{1}, size_t{4}, size_t{0}, size_t{0}}) {
            const size_t block_size = mode == 0 ? 4 : mode;
            codec.reset();
            std::vector<float> output;
            for (size_t offset = 0; offset < codes.size(); offset += block_size) {
                const auto end = std::min(codes.size(), offset + block_size);
                std::vector<std::array<int32_t, 12>> block{codes.begin() + static_cast<std::ptrdiff_t>(offset), codes.begin() + static_cast<std::ptrdiff_t>(end)};
                if (mode == 0) block.resize(4);
                auto decoded = codec.decode(block);
                decoded.resize((end - offset) * 1920 * 2);
                output.insert(output.end(), decoded.begin(), decoded.end());
            }
            if (output.size() != expected.size()) throw std::runtime_error("Codec waveform length mismatch");
            double dot = 0, aa = 0, bb = 0, error = 0;
            for (size_t i = 0; i < output.size(); ++i) {
                if (!std::isfinite(output[i])) throw std::runtime_error("Non-finite codec waveform");
                dot += static_cast<double>(output[i])*expected[i];
                aa += static_cast<double>(output[i])*output[i];
                bb += static_cast<double>(expected[i])*expected[i];
                error = std::max(error, static_cast<double>(std::abs(output[i]-expected[i])));
            }
            const auto cosine = dot / std::sqrt(aa*bb);
            std::cout << std::setprecision(12) << "block=" << block_size << " pad_final=" << (mode == 0)
                      << " cosine=" << cosine << " max_abs_error=" << error << '\n';
            engine::debug::trace_log_f32("spectrostream.waveform", {static_cast<int64_t>(output.size()/2), 2}, output);
            if (cosine <= .99999) throw std::runtime_error("Codec final-waveform parity failed");
        }
        const bool has_input_waveform = reference->has_tensor("input_waveform");
        const bool has_input_codes = reference->has_tensor("input_codes");
        if (has_input_waveform != has_input_codes)
            throw std::runtime_error("Encoder fixture requires both input_waveform and input_codes");
        if (has_input_waveform) {
            const auto waveform_metadata = reference->require_metadata("input_waveform");
            const auto & waveform_shape = waveform_metadata.shape;
            if (!((waveform_shape.size() == 2 && waveform_shape[0] > 0 && waveform_shape[1] == 2) ||
                  (waveform_shape.size() == 3 && waveform_shape[0] == 1 && waveform_shape[1] > 0 && waveform_shape[2] == 2)))
                throw std::runtime_error("Encoder input_waveform must be [samples,2] or [1,samples,2]");
            const auto input = reference->require_f32("input_waveform");
            for (const auto sample : input)
                if (!std::isfinite(sample)) throw std::runtime_error("Non-finite encoder input waveform");
            const auto input_raw = reference->require_tensor_data("input_codes");
            const auto & shape = input_raw.metadata.shape;
            if (input_raw.metadata.dtype != "I32" ||
                !((shape.size() == 2 && shape[0] > 0 && shape[1] >= 8 && shape[1] <= 64) ||
                  (shape.size() == 3 && shape[0] == 1 && shape[1] > 0 && shape[2] >= 8 && shape[2] <= 64)))
                throw std::runtime_error("Encoder input_codes must be I32 [frames,Q] or [1,frames,Q], Q>=8");
            const size_t levels = static_cast<size_t>(shape.back());
            const size_t frames = static_cast<size_t>(shape[shape.size() - 2]);
            if (input_raw.bytes.size() != frames * levels * sizeof(int32_t))
                throw std::runtime_error("Encoder reference token byte count mismatch");
            std::vector<int32_t> all_codes(frames * levels);
            std::memcpy(all_codes.data(), input_raw.bytes.data(), input_raw.bytes.size());
            std::vector<int32_t> expected_codes;
            expected_codes.reserve(frames * 8);
            for (size_t frame = 0; frame < frames; ++frame) {
                for (size_t level = 0; level < 8; ++level) {
                    const auto code = all_codes[frame * levels + level];
                    if (code < 0 || code >= 1024)
                        throw std::runtime_error("Encoder reference must contain raw local RVQ tokens in [0,1024)");
                    expected_codes.push_back(code);
                }
            }
            constexpr size_t stereo_channels = 2;
            constexpr size_t samples_per_frame = engine::codecs::SpectroStreamCodecRuntime::samples_per_frame;
            if (input.size() / (samples_per_frame * stereo_channels) != frames)
                throw std::runtime_error("Encoder reference frame count mismatch (raw step-mode priming frame required)");
            engine::debug::trace_log_f32("spectrostream.encoder.input_waveform",
                {static_cast<int64_t>(input.size() / stereo_channels), 2}, input);
            engine::debug::trace_log_i32("spectrostream.encoder.expected_codes",
                {static_cast<int64_t>(frames), 8}, expected_codes);
            // Fixed 640-sample chunks cross codec-frame boundaries every three
            // calls; alternating 640/1920 chunks also exercise partial carry
            // into a full-frame call. Repeat 640 after reset to check reuse.
            for (size_t mode : {size_t{640}, size_t{1920}, size_t{0}, size_t{640}}) {
                codec.reset();
                engine::debug::trace_log_scalar("spectrostream.encoder.chunk_frames", mode);
                std::vector<int32_t> actual_codes;
                actual_codes.reserve(expected_codes.size());
                size_t offset = 0, chunk_index = 0;
                while (offset < input.size()) {
                    const size_t chunk_frames = mode == 0 ? (chunk_index % 2 == 0 ? size_t{640} : size_t{1920}) : mode;
                    const auto end = std::min(input.size(), offset + chunk_frames * stereo_channels);
                    const std::vector<float> chunk(input.begin() + static_cast<std::ptrdiff_t>(offset),
                                                   input.begin() + static_cast<std::ptrdiff_t>(end));
                    const auto encoded = codec.encode(chunk);
                    const auto expected_emitted = end / (samples_per_frame * stereo_channels) -
                                                  offset / (samples_per_frame * stereo_channels);
                    engine::debug::trace_log_scalar("spectrostream.encoder.chunk.index", chunk_index);
                    engine::debug::trace_log_scalar("spectrostream.encoder.chunk.input_end_samples", end / stereo_channels);
                    engine::debug::trace_log_scalar("spectrostream.encoder.chunk.emitted_frames", encoded.size());
                    if (encoded.size() != expected_emitted)
                        throw std::runtime_error("Encoder chunk carryover emitted an incorrect frame count");
                    for (const auto & frame : encoded)
                        actual_codes.insert(actual_codes.end(), frame.begin(), frame.end());
                    offset = end;
                    ++chunk_index;
                }
                if (!codec.encode({}).empty()) throw std::runtime_error("Empty encoder input must not flush carryover");
                engine::debug::trace_log_i32("spectrostream.encoder.actual_codes",
                    {static_cast<int64_t>(actual_codes.size() / 8), 8}, actual_codes);
                if (actual_codes.size() != expected_codes.size())
                    throw std::runtime_error("Encoder output token count mismatch");
                size_t mismatches = 0;
                size_t mismatched_frames = 0;
                size_t previous_mismatch_frame = frames;
                std::array<size_t, 8> mismatches_by_codebook{};
                std::array<size_t, 8> first_divergences_by_codebook{};
                for (size_t i = 0; i < actual_codes.size(); ++i) {
                    if (actual_codes[i] != expected_codes[i]) {
                        const size_t frame = i / 8, codebook = i % 8;
                        ++mismatches_by_codebook[codebook];
                        if (frame != previous_mismatch_frame) {
                            previous_mismatch_frame = frame;
                            ++mismatched_frames;
                            ++first_divergences_by_codebook[codebook];
                            const auto begin = static_cast<std::ptrdiff_t>(frame * 8);
                            const std::vector<int32_t> actual_frame(actual_codes.begin() + begin,
                                                                    actual_codes.begin() + begin + 8);
                            const std::vector<int32_t> expected_frame(expected_codes.begin() + begin,
                                                                      expected_codes.begin() + begin + 8);
                            engine::debug::trace_log_scalar("spectrostream.encoder.mismatch_frame.index", frame);
                            engine::debug::trace_log_i32("spectrostream.encoder.mismatch_frame.actual", {8}, actual_frame);
                            engine::debug::trace_log_i32("spectrostream.encoder.mismatch_frame.expected", {8}, expected_frame);
                        }
                        engine::debug::trace_log_scalar("spectrostream.encoder.mismatch.frame", frame);
                        engine::debug::trace_log_scalar("spectrostream.encoder.mismatch.codebook", codebook);
                        engine::debug::trace_log_scalar("spectrostream.encoder.mismatch.actual", actual_codes[i]);
                        engine::debug::trace_log_scalar("spectrostream.encoder.mismatch.expected", expected_codes[i]);
                        if (mismatches == 0) {
                            engine::debug::trace_log_scalar("spectrostream.encoder.first_mismatch.frame", i / 8);
                            engine::debug::trace_log_scalar("spectrostream.encoder.first_mismatch.codebook", i % 8);
                            engine::debug::trace_log_scalar("spectrostream.encoder.first_mismatch.actual", actual_codes[i]);
                            engine::debug::trace_log_scalar("spectrostream.encoder.first_mismatch.expected", expected_codes[i]);
                        }
                        ++mismatches;
                    }
                }
                for (size_t codebook = 0; codebook < 8; ++codebook) {
                    const auto suffix = std::to_string(codebook);
                    engine::debug::timing_log_scalar("spectrostream.encoder.token_mismatches.codebook_" + suffix,
                                                     mismatches_by_codebook[codebook]);
                    engine::debug::timing_log_scalar("spectrostream.encoder.first_divergences.codebook_" + suffix,
                                                     first_divergences_by_codebook[codebook]);
                }
                engine::debug::timing_log_scalar("spectrostream.encoder.mismatched_frames", mismatched_frames);
                engine::debug::timing_log_scalar("spectrostream.encoder.token_mismatches", mismatches);
                std::cout << "encoder_chunk_frames=" << mode << " alternating=" << (mode == 0)
                          << " frames=" << frames << " token_mismatches=" << mismatches << '\n';
                if (mismatches != 0) throw std::runtime_error("Codec encoder raw first-eight RVQ token parity failed");
            }
        }
        engine::debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(start));
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
