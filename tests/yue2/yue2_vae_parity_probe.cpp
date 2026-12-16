#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/codecs/oobleck_audio_vae_runtime.h"
#include "engine/framework/core/backend.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/io/json.h"
#include "engine/models/yue2/assets.h"
#include "engine/models/yue2/pipeline.h"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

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
    throw std::runtime_error("unsupported backend: " + value);
}

std::vector<float> read_f32_file(const std::filesystem::path & path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("failed to open " + path.string());
    }
    in.seekg(0, std::ios::end);
    const auto bytes = in.tellg();
    if (bytes < 0 || bytes % static_cast<std::streamoff>(sizeof(float)) != 0) {
        throw std::runtime_error("invalid f32 byte size: " + path.string());
    }
    in.seekg(0, std::ios::beg);
    std::vector<float> values(static_cast<size_t>(bytes / static_cast<std::streamoff>(sizeof(float))));
    in.read(reinterpret_cast<char *>(values.data()), bytes);
    return values;
}

void write_f32_file(const std::filesystem::path & path, const std::vector<float> & values) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("failed to write " + path.string());
    }
    out.write(reinterpret_cast<const char *>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(float)));
}

struct CompareMetrics {
    double max_abs = 0.0;
    double rmse = 0.0;
    double cosine = 0.0;
};

CompareMetrics compare(const std::vector<float> & got, const std::vector<float> & ref) {
    if (got.size() != ref.size()) {
        throw std::runtime_error("output/reference size mismatch");
    }
    double sum_sq = 0.0;
    double dot = 0.0;
    double got_sq = 0.0;
    double ref_sq = 0.0;
    double max_abs = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double g = got[i];
        const double r = ref[i];
        if (!std::isfinite(g) || !std::isfinite(r)) {
            throw std::runtime_error("nonfinite VAE output/reference");
        }
        const double d = g - r;
        max_abs = std::max(max_abs, std::abs(d));
        sum_sq += d * d;
        dot += g * r;
        got_sq += g * g;
        ref_sq += r * r;
    }
    return {
        max_abs,
        std::sqrt(sum_sq / static_cast<double>(got.size())),
        dot / std::sqrt(std::max(got_sq * ref_sq, std::numeric_limits<double>::min())),
    };
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        engine::debug::configure_logging({true, arg_value(argc, argv, "--log-file")});
        const auto started = std::chrono::steady_clock::now();
        const auto mode = arg_value(argc, argv, "--mode", "decode");
        const auto model = std::filesystem::path(arg_value(argc, argv, "--model", "/home/leo/Desktop/YuE2/YuE2-Vae"));
        const auto input_path = std::filesystem::path(arg_value(argc, argv, "--input"));
        const auto output_path = std::filesystem::path(arg_value(argc, argv, "--output"));
        const auto reference_path = std::filesystem::path(arg_value(argc, argv, "--reference"));
        const int threads = static_cast<int>(int_arg(argc, argv, "--threads", 8));
        const int64_t frames = int_arg(argc, argv, "--frames", 32);
        const int64_t batch = int_arg(argc, argv, "--batch", 1);

        engine::core::BackendConfig backend_config;
        backend_config.type = parse_backend(arg_value(argc, argv, "--backend", "cpu"));
        backend_config.threads = threads;
        engine::core::ExecutionContext execution(backend_config);

        const auto tensor_source_path = std::filesystem::is_directory(model) ? model / "model.safetensors" : model;
        auto source = engine::assets::open_tensor_source(tensor_source_path);
        const auto prefix = arg_value(argc, argv, "--tensor-prefix");
        if (!prefix.empty()) source = engine::assets::make_prefixed_tensor_source(source, prefix);
        engine::codecs::OobleckAudioVaeConfig config;
        config.decoder_pre_units = int_arg(argc, argv, "--decoder-pre-units", 0);
        config.decoder_extra_units = int_arg(argc, argv, "--decoder-extra-units", 0);
        const auto config_path = arg_value(argc, argv, "--config");
        if (!config_path.empty()) {
            const auto root = engine::io::json::parse_file(config_path);
            config.decoder_pre_units = engine::io::json::optional_i64(root, "decoder_pre_units", 0);
            config.decoder_extra_units = engine::io::json::optional_i64(root, "decoder_extra_units", 0);
            if (engine::io::json::optional_string(root, "decoder_upscaler", "") == "u1") {
                config.decoder_latent_dim = 128;
                config.decoder_input_kernel = 13;
                config.decoder_input_stride = 2;
                config.decoder_input_padding = 6;
            }
            if (root.find("decoder_output_padding"))
                config.decoder_output_padding = engine::io::json::require_i64_array(root, "decoder_output_padding");
        }
        engine::codecs::OobleckAudioVaeRuntime runtime(source, execution, config);
        const auto cases_path = arg_value(argc, argv, "--cases");
        if (!cases_path.empty()) {
            namespace json = engine::io::json;
            std::unique_ptr<engine::models::yue2::Yue2PipelineRuntime> pipeline;
            const auto package = arg_value(argc, argv, "--package-root");
            if (!package.empty()) {
                auto assets = std::make_shared<engine::models::yue2::Yue2Assets>(
                    *engine::models::yue2::load_yue2_assets(package));
                assets->vae_weights = source;
                if (!config_path.empty()) assets->config.vae = engine::models::yue2::load_yue2_vae_config(config_path);
                pipeline = std::make_unique<engine::models::yue2::Yue2PipelineRuntime>(execution, assets,
                    engine::assets::TensorStorageType::Native, engine::assets::TensorStorageType::Native,
                    1400ull << 20, 1400ull << 20, 512ull << 20, 512ull << 20, 512ull << 20, 512ull << 20);
            }
            const auto cases = json::parse_file(cases_path);
            for (const auto & item : cases.as_array()) {
                const auto name = json::require_string(item, "name");
                const auto operation = json::optional_string(item, "mode", "decode");
                const auto count = json::require_i64(item, "frames");
                const auto values = read_f32_file(json::require_string(item, "input"));
                if (json::optional_bool(item, "release", false)) {
                    runtime.release_runtime_graphs();
                    if (pipeline) pipeline->release_runtime_graphs();
                }
                std::vector<float> actual;
                const auto run_start = std::chrono::steady_clock::now();
                if (operation == "pipeline") {
                    if (!pipeline) throw std::runtime_error("pipeline case requires --package-root");
                    const auto audio = pipeline->decode_audio(values, count);
                    actual.resize(audio.samples.size());
                    const auto samples = audio.samples.size() / audio.channels;
                    for (size_t t = 0; t < samples; ++t)
                        for (int c = 0; c < audio.channels; ++c)
                            actual[static_cast<size_t>(c) * samples + t] = audio.samples[t * audio.channels + c];
                } else if (operation == "encode") {
                    actual = runtime.encode_planar(values, count);
                } else {
                    actual = runtime.decode_planar(values, json::optional_i64(item, "batch", 1), count);
                }
                engine::debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(run_start));
                const auto expected = read_f32_file(json::require_string(item, "reference"));
                const auto metrics = compare(actual, expected);
                const auto output = json::optional_string(item, "output", "");
                if (!output.empty()) write_f32_file(output, actual);
                std::cout << name << " max_abs=" << metrics.max_abs << " cosine=" << metrics.cosine << "\n";
                if (metrics.max_abs > 1.0e-4 || metrics.cosine < 0.999999)
                    throw std::runtime_error("VAE lifecycle/reference comparison failed: " + name);
            }
            return 0;
        }
        const auto input = read_f32_file(input_path);
        std::vector<float> output;
        if (mode == "decode") {
            output = runtime.decode_planar(input, batch, frames);
        } else if (mode == "encode") {
            output = runtime.encode_planar(input, frames);
        } else if (mode == "pipeline") {
            auto assets = std::make_shared<engine::models::yue2::Yue2Assets>(
                *engine::models::yue2::load_yue2_assets(arg_value(argc, argv, "--package-root")));
            assets->vae_weights = source;
            if (!config_path.empty()) assets->config.vae = engine::models::yue2::load_yue2_vae_config(config_path);
            engine::models::yue2::Yue2PipelineRuntime pipeline(execution, assets,
                engine::assets::TensorStorageType::Native, engine::assets::TensorStorageType::Native,
                1400ull << 20, 1400ull << 20, 512ull << 20, 512ull << 20, 512ull << 20, 512ull << 20);
            const auto audio = pipeline.decode_audio(input, frames);
            output.resize(audio.samples.size());
            const auto samples = audio.samples.size() / audio.channels;
            for (size_t t = 0; t < samples; ++t)
                for (int c = 0; c < audio.channels; ++c)
                    output[static_cast<size_t>(c) * samples + t] = audio.samples[t * audio.channels + c];
        } else {
            throw std::runtime_error("unsupported mode: " + mode);
        }
        if (!output_path.empty()) {
            write_f32_file(output_path, output);
        }
        std::cout << "mode=" << mode << " output_values=" << output.size() << "\n";
        if (!reference_path.empty()) {
            const auto ref = read_f32_file(reference_path);
            const auto m = compare(output, ref);
            std::cout << "max_abs=" << m.max_abs << "\n";
            std::cout << "rmse=" << m.rmse << "\n";
            std::cout << "cosine=" << m.cosine << "\n";
            const double max_abs_limit = mode == "decode" ? 8.0e-4 : 1.5e-3;
            const double cosine_limit = 0.999999;
            if (m.max_abs > max_abs_limit || m.cosine < cosine_limit) {
                throw std::runtime_error("YuE2 VAE parity check failed");
            }
        }
        engine::debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(started));
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "yue2_vae_parity_probe failed: " << error.what() << "\n";
        return 1;
    }
}
