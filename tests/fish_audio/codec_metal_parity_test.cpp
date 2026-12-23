#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/codecs/fish_dac_codec_runtime.h"
#include "engine/framework/core/backend.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/io/json.h"
#include "engine/framework/model_spec/package.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace runtime = engine::runtime;
using engine::codecs::FishDacCodecComponent;
using engine::codecs::FishDacCodecConfig;
using engine::codecs::FishDacCodecRuntime;
using engine::codecs::FishDacCodecRuntimeOptions;
using engine::codecs::FishDacCodes;
using engine::core::BackendConfig;
using engine::core::BackendType;

constexpr size_t kGraphArenaBytes = 512ull * 1024ull * 1024ull;
constexpr size_t kWeightContextBytes = 32ull * 1024ull * 1024ull;
constexpr float kMinSnrDb = 35.0f;

void require(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

std::unique_ptr<FishDacCodecRuntime> make_codec(
    const std::shared_ptr<const engine::assets::TensorSource> & source,
    const FishDacCodecConfig & config,
    const BackendConfig & backend,
    int threads) {
    FishDacCodecRuntimeOptions options;
    options.graph_arena_bytes = kGraphArenaBytes;
    options.weight_context_bytes = kWeightContextBytes;
    options.matmul_weight_storage_type = engine::assets::TensorStorageType::F32;
    options.conv_weight_storage_type = engine::assets::TensorStorageType::F32;
    engine::core::ExecutionContext execution(backend);
    auto component = FishDacCodecComponent::load_from_tensor_source(
        source, config, {}, execution.backend(), execution.backend_type(), options);
    return std::make_unique<FishDacCodecRuntime>(
        std::move(component), backend, threads, options.graph_arena_bytes);
}

FishDacCodes make_codes(int64_t frames, int64_t codebooks) {
    FishDacCodes codes;
    codes.codebooks = codebooks;
    codes.frames = frames;
    codes.codes.resize(static_cast<size_t>(frames * codebooks));
    for (int64_t frame = 0; frame < frames; ++frame) {
        for (int64_t book = 0; book < codebooks; ++book) {
            codes.codes[static_cast<size_t>(book * frames + frame)] =
                static_cast<int32_t>((frame * 131 + book * 37 + 17) % 1024);
        }
    }
    return codes;
}

FishDacCodes slice_codes(const FishDacCodes & codes, int64_t start, int64_t frames) {
    FishDacCodes out;
    out.codebooks = codes.codebooks;
    out.frames = frames;
    out.codes.resize(static_cast<size_t>(codes.codebooks * frames));
    for (int64_t book = 0; book < codes.codebooks; ++book) {
        for (int64_t frame = 0; frame < frames; ++frame) {
            out.codes[static_cast<size_t>(book * frames + frame)] =
                codes.codes[static_cast<size_t>(book * codes.frames + start + frame)];
        }
    }
    return out;
}

struct Parity {
    float max_abs_diff = 0.0f;
    float snr_db = 0.0f;
};

Parity compare_audio(const runtime::AudioBuffer & reference, const runtime::AudioBuffer & actual, const char * label) {
    require(reference.sample_rate == actual.sample_rate && reference.channels == actual.channels,
        std::string(label) + ": audio format mismatch");
    require(reference.samples.size() == actual.samples.size(),
        std::string(label) + ": sample count mismatch");
    double signal = 0.0;
    double error = 0.0;
    Parity out;
    for (size_t i = 0; i < reference.samples.size(); ++i) {
        const float expected = reference.samples[i];
        const float value = actual.samples[i];
        require(std::isfinite(value), std::string(label) + ": non-finite output");
        out.max_abs_diff = std::max(out.max_abs_diff, std::fabs(value - expected));
        signal += static_cast<double>(expected) * expected;
        const double diff = static_cast<double>(value) - expected;
        error += diff * diff;
    }
    out.snr_db = error == 0.0 ? 999.0f : static_cast<float>(10.0 * std::log10(signal / error));
    require(out.snr_db >= kMinSnrDb,
        std::string(label) + ": SNR below threshold, snr_db=" + std::to_string(out.snr_db));
    return out;
}

runtime::AudioBuffer decode_stream_plan(
    FishDacCodecRuntime & codec,
    const FishDacCodes & codes,
    const std::vector<int64_t> & plan) {
    codec.reset_decode_stream();
    runtime::AudioBuffer audio;
    for (int64_t start = 0, step = 0; start < codes.frames; ++step) {
        const int64_t frames = std::min(plan[static_cast<size_t>(step) % plan.size()], codes.frames - start);
        engine::runtime::append_audio_buffer(audio, codec.decode_stream(slice_codes(codes, start, frames)));
        start += frames;
    }
    return audio;
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        std::filesystem::path model_path;
        for (int i = 1; i + 1 < argc; ++i) {
            if (std::string(argv[i]) == "--model") model_path = argv[i + 1];
        }
        if (model_path.empty()) {
            std::cerr << "Usage: fish_dac_metal_parity_test --model <fish_audio.gguf>\n";
            return 2;
        }
        if (!std::filesystem::exists(model_path)) {
            std::cout << "SKIP: " << model_path << " not found\n";
            return 125;
        }
        try {
            BackendConfig metal_backend{BackendType::Metal, 0, 1};
            engine::core::ExecutionContext metal_execution(metal_backend);
            (void) metal_execution;
        } catch (...) {
            std::cout << "SKIP: Metal backend unavailable\n";
            return 125;
        }

        const auto resources = engine::model_spec::load_resource_bundle_for_family(model_path, "fish_audio");
        const auto source = resources.open_tensor_source("codec_weights");
        FishDacCodecConfig config;
        config.total_codebooks = engine::io::json::require_i64(
            resources.parse_json("config").require("audio_decoder_config"), "num_codebooks");

        const BackendConfig cpu_backend{BackendType::Cpu, 0, 4};
        const BackendConfig metal_backend{BackendType::Metal, 0, 1};
        auto cpu = make_codec(source, config, cpu_backend, 4);
        auto metal = make_codec(source, config, metal_backend, 1);

        // Exercise a single-frame graph (left padding exceeds the input length) before the
        // 24-frame graph so the cached decode graph is sized for one frame.
        const auto one_frame_codes = make_codes(1, config.total_codebooks);
        const auto cpu_one = cpu->decode_codes(one_frame_codes);
        const auto metal_one = metal->decode_codes(one_frame_codes);
        const auto one_frame = compare_audio(cpu_one, metal_one, "single-frame decode");
        std::cout << "single-frame decode: snr_db=" << one_frame.snr_db
                  << " max_abs_diff=" << one_frame.max_abs_diff << '\n';

        const auto codes = make_codes(24, config.total_codebooks);
        const auto started = std::chrono::steady_clock::now();
        const auto cpu_audio = cpu->decode_codes(codes);
        const auto cpu_end = std::chrono::steady_clock::now();
        const auto metal_audio = metal->decode_codes(codes);
        const auto metal_end = std::chrono::steady_clock::now();
        const auto offline = compare_audio(cpu_audio, metal_audio, "offline decode");
        std::cout << "offline decode: snr_db=" << offline.snr_db
                  << " max_abs_diff=" << offline.max_abs_diff
                  << " cpu_ms=" << std::chrono::duration<double, std::milli>(cpu_end - started).count()
                  << " metal_ms=" << std::chrono::duration<double, std::milli>(metal_end - cpu_end).count()
                  << '\n';

        const std::vector<int64_t> plan{7, 1, 3, 8, 5};
        const auto cpu_stream = decode_stream_plan(*cpu, codes, plan);
        const auto metal_stream = decode_stream_plan(*metal, codes, plan);
        const auto streamed = compare_audio(cpu_stream, metal_stream, "streaming decode");
        const auto metal_stream_again = decode_stream_plan(*metal, codes, plan);
        require(metal_stream_again.samples == metal_stream.samples, "streaming decode reset is not repeatable");
        std::cout << "streaming decode: snr_db=" << streamed.snr_db
                  << " max_abs_diff=" << streamed.max_abs_diff
                  << " samples=" << metal_stream.samples.size() << '\n';
        std::cout << "fish_dac_metal_parity_test passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "fish_dac_metal_parity_test failed: " << error.what() << "\n";
        return 1;
    }
}
