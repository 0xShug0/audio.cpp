#include "engine/framework/codecs/semantic_dac_vae_runtime.h"
#include "engine/framework/core/backend.h"
#include "engine/framework/debug/trace.h"

#include <ggml-backend.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using engine::assets::RawTensorData;
using engine::assets::TensorMetadata;
using engine::assets::TensorSource;
using engine::codecs::SemanticDacVaeConfig;
using engine::codecs::SemanticDacVaeRuntime;
using engine::codecs::SemanticDacVaeRuntimeOptions;

void require(bool condition, const std::string & message) {
    if (!condition) throw std::runtime_error(message);
}

void assert_close(const std::vector<float> & expected, const std::vector<float> & actual,
                  float tolerance, const std::string & label) {
    require(expected.size() == actual.size(), label + ": size mismatch");
    for (size_t i = 0; i < expected.size(); ++i) {
        const float limit = tolerance * std::max(1.0F, std::fabs(expected[i]));
        if (!(std::fabs(expected[i] - actual[i]) <= limit)) {
            throw std::runtime_error(label + ": mismatch at index " + std::to_string(i) +
                ", expected=" + std::to_string(expected[i]) + ", actual=" + std::to_string(actual[i]));
        }
    }
}

size_t element_count(const std::vector<int64_t> & shape) {
    size_t count = 1;
    for (const int64_t dim : shape) {
        require(dim > 0, "synthetic tensor has a non-positive dimension");
        count *= static_cast<size_t>(dim);
    }
    return count;
}

// Integration fixture: generates the complete DACVAE inventory without a
// checkpoint. Deterministic nonzero weights with small gains keep it finite.
class SyntheticTensorSource final : public TensorSource {
public:
    explicit SyntheticTensorSource(const SemanticDacVaeConfig & config) {
        add_conv("encoder.block.0", config.encoder_dim, 1, 7);
        int64_t channels = config.encoder_dim;
        const int64_t encoder_rates[] = {2, 8, 10, 12};
        for (size_t block = 0; block < 4; ++block) {
            const int64_t output = channels * 2;
            const std::string prefix = "encoder.block." + std::to_string(block + 1);
            add_residual(prefix + ".block.0", channels);
            add_residual(prefix + ".block.1", channels);
            add_residual(prefix + ".block.2", channels);
            add_snake(prefix + ".block.3", channels);
            add_conv(prefix + ".block.4", output, channels, 2 * encoder_rates[block]);
            channels = output;
        }
        add_snake("encoder.block.5", channels);
        add_conv("encoder.block.6", config.latent_dim, channels, 3);
        add_conv("quantizer.in_proj", 2 * config.codebook_dim, config.latent_dim, 1);
        add_conv("quantizer.out_proj", config.latent_dim, config.codebook_dim, 1);
        add_conv("decoder.model.0", config.decoder_dim, config.latent_dim, 7);

        channels = config.decoder_dim;
        const int64_t decoder_rates[] = {12, 10, 8, 2};
        for (size_t block = 0; block < 4; ++block) {
            const int64_t output = channels / 2;
            require(output > 0, "decoder channels collapsed");
            const std::string prefix = "decoder.model." + std::to_string(block + 1);
            add_snake(prefix + ".block.0", channels);
            add_transpose_conv(prefix + ".block.1", channels, output, 2 * decoder_rates[block]);
            add_residual(prefix + ".block.4", output);
            add_residual(prefix + ".block.5", output);
            add_residual(prefix + ".block.8", output);
            channels = output;
        }
        add_snake("decoder.wm_model.encoder_block.pre.0", channels);
        add_conv("decoder.wm_model.encoder_block.pre.1", 1, channels, 7);
    }

    const std::filesystem::path & source_path() const noexcept override { return path_; }

    bool has_tensor(std::string_view name) const noexcept override {
        return shapes_.find(std::string(name)) != shapes_.end();
    }

    TensorMetadata require_metadata(std::string_view name) const override {
        const auto it = shapes_.find(std::string(name));
        if (it == shapes_.end()) throw std::runtime_error("missing synthetic tensor: " + std::string(name));
        return {std::string(name), "F32", it->second};
    }

    std::vector<TensorMetadata> tensors() const override {
        std::vector<TensorMetadata> result;
        result.reserve(shapes_.size());
        for (const auto & [name, shape] : shapes_) result.push_back({name, "F32", shape});
        return result;
    }

    RawTensorData require_tensor_data(std::string_view name) const override {
        const auto metadata = require_metadata(name);
        const auto values = values_for(metadata.name, element_count(metadata.shape));
        std::vector<std::byte> bytes(values.size() * sizeof(float));
        std::memcpy(bytes.data(), values.data(), bytes.size());
        return {metadata, std::move(bytes)};
    }

    std::vector<float> require_f32(
        std::string_view name,
        const std::optional<std::vector<int64_t>> & expected_shape = std::nullopt) const override {
        const auto metadata = require_metadata(name);
        if (expected_shape && *expected_shape != metadata.shape) {
            throw std::runtime_error("synthetic shape mismatch for " + metadata.name);
        }
        return values_for(metadata.name, element_count(metadata.shape));
    }

    std::optional<std::vector<float>> optional_f32(
        std::string_view name,
        const std::optional<std::vector<int64_t>> & expected_shape = std::nullopt) const override {
        if (!has_tensor(name)) return std::nullopt;
        return require_f32(name, expected_shape);
    }

    int64_t require_i64_scalar(std::string_view name) const override {
        throw std::runtime_error("unexpected scalar request: " + std::string(name));
    }

private:
    static std::vector<float> values_for(const std::string & name, size_t count) {
        const bool bias = name.size() >= 5 && name.compare(name.size() - 5, 5, ".bias") == 0;
        const bool gain = name.size() >= 9 && name.compare(name.size() - 9, 9, ".weight_g") == 0;
        if (gain) return std::vector<float>(count, 0.01F);
        std::vector<float> values(count, 0.0F);
        if (!bias) {
            for (size_t i = 0; i < count; ++i) values[i] = 0.5F + 0.001F * static_cast<float>(i % 17);
        }
        return values;
    }

    void add_snake(const std::string & prefix, int64_t channels) {
        shapes_[prefix + ".alpha"] = {1, channels, 1};
    }

    void add_conv(const std::string & prefix, int64_t output, int64_t input, int64_t kernel) {
        shapes_[prefix + ".weight_v"] = {output, input, kernel};
        shapes_[prefix + ".weight_g"] = {output, 1, 1};
        shapes_[prefix + ".bias"] = {output};
    }

    void add_transpose_conv(const std::string & prefix, int64_t input, int64_t output, int64_t kernel) {
        shapes_[prefix + ".weight_v"] = {input, output, kernel};
        shapes_[prefix + ".weight_g"] = {input, 1, 1};
        shapes_[prefix + ".bias"] = {output};
    }

    void add_residual(const std::string & prefix, int64_t channels) {
        add_snake(prefix + ".block.0", channels);
        add_conv(prefix + ".block.1", channels, channels, 7);
        add_snake(prefix + ".block.2", channels);
        add_conv(prefix + ".block.3", channels, channels, 1);
    }

    std::map<std::string, std::vector<int64_t>> shapes_;
    std::filesystem::path path_ = "synthetic-semantic-dac-vae.safetensors";
};

SemanticDacVaeConfig small_config() {
    SemanticDacVaeConfig config;
    config.encoder_dim = 64;
    config.latent_dim = 32;
    config.decoder_dim = 64;
    config.n_codebooks = 4;
    config.codebook_size = 16;
    config.codebook_dim = 32;
    return config;
}

bool metal_available() {
    engine::core::ensure_backends_loaded();
    auto * reg = ggml_backend_reg_by_name("MTL");
    return reg != nullptr && ggml_backend_reg_dev_count(reg) > 0;
}

struct LogCapture {
    std::vector<std::string> lines;
};

void capture_log(engine::debug::LogLevel, const char * text, void * user_data) {
    auto * capture = static_cast<LogCapture *>(user_data);
    capture->lines.emplace_back(text != nullptr ? text : "");
}

double find_double(const LogCapture & capture, const std::string & key) {
    for (auto it = capture.lines.rbegin(); it != capture.lines.rend(); ++it) {
        const auto pos = it->find(key + " ");
        if (pos != std::string::npos) {
            const auto value = it->find_last_of(' ');
            require(value != std::string::npos && value + 1 < it->size(), "malformed log: " + *it);
            return std::stod(it->substr(value + 1));
        }
    }
    throw std::runtime_error("missing log scalar: " + key);
}

size_t find_size(const LogCapture & capture, const std::string & key) {
    for (auto it = capture.lines.rbegin(); it != capture.lines.rend(); ++it) {
        if (it->find(key + " ") != std::string::npos) {
            const auto value = it->find_last_of(' ');
            require(value != std::string::npos && value + 1 < it->size(), "malformed log: " + *it);
            return static_cast<size_t>(std::stoull(it->substr(value + 1)));
        }
    }
    throw std::runtime_error("missing log scalar: " + key);
}

struct RuntimeLogs {
    double encode_mb = 0.0;
    double decode_mb = 0.0;
    size_t encode_snakes = 0;
    size_t decode_snakes = 0;
};

RuntimeLogs read_logs(const LogCapture & capture) {
    return {
        find_double(capture, "semantic_dacvae.encode.buffer_mb"),
        find_double(capture, "semantic_dacvae.decode.buffer_mb"),
        find_size(capture, "semantic_dacvae.encode.snake_nodes"),
        find_size(capture, "semantic_dacvae.decode.snake_nodes"),
    };
}

struct SmallResult {
    std::vector<float> encoded;
    std::vector<float> decoded;
    RuntimeLogs logs;
};

SmallResult run_small(const std::shared_ptr<SyntheticTensorSource> & source,
                      engine::core::BackendType backend, bool enabled) {
    engine::core::ExecutionContext execution({backend, 0, 2});
    SemanticDacVaeRuntimeOptions options;
    options.enable_metal_snake_fusion = enabled;
    SemanticDacVaeRuntime runtime(source, execution, small_config(), options);
    LogCapture capture;
    engine::debug::set_log_callback(&capture_log, &capture);

    std::vector<float> mono(64 * small_config().hop_length);
    for (size_t i = 0; i < mono.size(); ++i) mono[i] = 0.01F * std::sin(static_cast<float>(i) * 0.01F);
    int64_t frames = 0;
    auto encoded = runtime.encode(mono, frames);
    require(frames == 64, "small encode frame count mismatch");
    auto audio = runtime.decode(encoded, frames);
    require(!audio.samples.empty(), "small decode returned no samples");
    auto logs = read_logs(capture);
    engine::debug::reset_logging();
    return {std::move(encoded), std::move(audio.samples), logs};
}

void test_runtime_toggle(engine::core::BackendType backend) {
    const auto config = small_config();
    auto source = std::make_shared<SyntheticTensorSource>(config);
    const auto off = run_small(source, backend, false);
    const auto on = run_small(source, backend, true);
    assert_close(off.encoded, on.encoded, 0.001F, "runtime encode toggle parity");
    assert_close(off.decoded, on.decoded, 0.001F, "runtime decode toggle parity");
    require(off.logs.encode_mb > 0.0 && off.logs.decode_mb > 0.0 &&
            on.logs.encode_mb > 0.0 && on.logs.decode_mb > 0.0,
        "runtime graph allocation logs are missing");
    require(off.logs.encode_mb <= on.logs.encode_mb + 0.01 &&
            off.logs.decode_mb <= on.logs.decode_mb + 0.01,
        "disabling Metal Snake fusion increased graph workspace");
    if (backend == engine::core::BackendType::Metal) {
        require(off.logs.encode_snakes == 0 && off.logs.decode_snakes == 0,
            "disabled Metal fusion left Snake nodes in a graph");
        require(on.logs.encode_snakes == 29 && on.logs.decode_snakes == 29,
            "enabled Metal fusion did not reach every graph");
    } else {
        require(off.logs.encode_snakes == 0 && off.logs.decode_snakes == 0 &&
                on.logs.encode_snakes == 0 && on.logs.decode_snakes == 0,
            "CPU graph unexpectedly contains Metal Snake nodes");
    }
    std::cout << "semantic_dac_vae_runtime_test: toggle parity ok; encode MiB off="
              << off.logs.encode_mb << " on=" << on.logs.encode_mb
              << ", decode MiB off=" << off.logs.decode_mb << " on=" << on.logs.decode_mb << "\n";
}

} // namespace

int main(int argc, char ** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--cpu") {
            test_runtime_toggle(engine::core::BackendType::Cpu);
            std::cout << "semantic_dac_vae_runtime_test: ok\n";
            return 0;
        }
        require(argc == 1, "usage: semantic_dac_vae_runtime_test [--cpu]");
        test_runtime_toggle(metal_available() ? engine::core::BackendType::Metal : engine::core::BackendType::Cpu);
        std::cout << "semantic_dac_vae_runtime_test: ok\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "semantic_dac_vae_runtime_test: failed: " << error.what() << "\n";
        engine::debug::reset_logging();
        return 1;
    }
}
