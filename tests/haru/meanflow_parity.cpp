#include "engine/community_models/haru/meanflow.h"
#include "engine/community_models/haru/audio_projection.h"
#include "engine/community_models/haru/assets.h"
#include "engine/framework/assets/gguf_metadata.h"
#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/execution_context.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace {

std::vector<float> read_vector(std::istream & input, int64_t size) {
    std::vector<float> result(static_cast<size_t>(size));
    for (auto & value : result) {
        if (!(input >> value) || !std::isfinite(value)) {
            throw std::runtime_error("invalid Haru MeanFlow reference vector");
        }
    }
    return result;
}

bool compare(const std::vector<float> & actual, const std::vector<float> & expected,
    double max_abs_tolerance, double relative_l2_tolerance) {
    if (actual.size() != expected.size()) throw std::runtime_error("native vector has the wrong size");
    double max_error = 0.0;
    double reference_peak = 0.0;
    double squared_error = 0.0;
    double reference_energy = 0.0;
    for (size_t i = 0; i < expected.size(); ++i) {
        const double error = static_cast<double>(actual[i]) - expected[i];
        if (!std::isfinite(error)) throw std::runtime_error("nonfinite native result");
        max_error = std::max(max_error, std::abs(error));
        reference_peak = std::max(reference_peak, std::abs(static_cast<double>(expected[i])));
        squared_error += error * error;
        reference_energy += static_cast<double>(expected[i]) * expected[i];
    }
    const double relative_l2 = std::sqrt(squared_error / std::max(reference_energy, 1.0e-20));
    std::cout << " max_abs " << max_error << " relative_l2 " << relative_l2 << '\n';
    const double peak_tolerance = max_abs_tolerance + relative_l2_tolerance * reference_peak;
    return max_error <= peak_tolerance && relative_l2 <= relative_l2_tolerance;
}

void require_end(std::istream & fixture) {
    if (fixture >> std::ws && !fixture.eof()) {
        throw std::runtime_error("unexpected trailing reference data");
    }
}

bool check_projections(std::istream & fixture, const engine::assets::TensorSource & weights,
    const engine::core::ExecutionContext & execution, engine::assets::TensorStorageType storage,
    const std::optional<engine::community_models::haru::PackageAssets> & package) {
    using namespace engine::community_models::haru;
    AudioProjectionConfig config{};
    int cases = 0;
    if (!(fixture >> config.latent_dim >> config.hidden_size >> config.latent_scale
        >> config.latent_bias >> config.norm_epsilon >> cases) || cases < 2 || cases > 100) {
        throw std::runtime_error("invalid Haru audio projection reference header");
    }
    using engine::assets::TensorStorageType;
    const bool gguf = weights.source_path().extension() == ".gguf";
    if (gguf) {
        const auto parsed = package ? package->projections :
            projection_config_from_gguf(engine::assets::GgufMetadata(weights.source_path()));
        if (parsed.hidden_size != config.hidden_size || parsed.latent_dim != config.latent_dim ||
            parsed.latent_scale != config.latent_scale || parsed.latent_bias != config.latent_bias ||
            parsed.norm_epsilon != config.norm_epsilon) {
            throw std::runtime_error("GGUF projection configuration differs from the reference");
        }
        config = parsed;
    }
    const bool full_precision = storage == TensorStorageType::F32 || !gguf;
    const double max_abs_tolerance = full_precision ? 1.0e-4 : 0.02;
    const double relative_l2_tolerance = full_precision ? 1.0e-5 : 0.005;
    AudioProjection model(weights, AudioStream::Model, config, execution, storage);
    AudioProjection user(weights, AudioStream::User, config, execution, storage);
    bool passed = true;
    for (int i = 0; i < cases; ++i) {
        const auto raw = read_vector(fixture, config.latent_dim);
        const auto expected_model = read_vector(fixture, config.hidden_size);
        const auto expected_user = read_vector(fixture, config.hidden_size);
        std::cout << "case " << i << " model";
        const bool model_matches = compare(model.project(raw), expected_model, max_abs_tolerance, relative_l2_tolerance);
        std::cout << "case " << i << " user";
        const bool user_matches = compare(user.project(raw), expected_user, max_abs_tolerance, relative_l2_tolerance);
        passed = passed && model_matches && user_matches;
    }
    require_end(fixture);
    return passed;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 3 || argc > 5) {
        std::cerr << "Usage: haru_meanflow_parity WEIGHTS REFERENCE_VECTORS [--f32] [--projections]\n";
        return 2;
    }
    try {
        bool projections = false;
        using engine::assets::TensorStorageType;
        auto storage = TensorStorageType::Native;
        for (int i = 3; i < argc; ++i) {
            const std::string_view option(argv[i]);
            if (option == "--f32" && storage == TensorStorageType::Native) {
                storage = TensorStorageType::F32;
            } else if (option == "--projections" && !projections) {
                projections = true;
            } else {
                throw std::invalid_argument("unknown or repeated Haru probe option");
            }
        }
        std::ifstream fixture{std::filesystem::u8path(argv[2])};
        const auto path = std::filesystem::u8path(argv[1]);
        std::optional<engine::community_models::haru::PackageAssets> package;
        if (path.extension() == ".gguf" &&
            engine::assets::GgufMetadata(path).require_string("general.architecture") == "audiocpp") {
            package = engine::community_models::haru::load_package(path);
            std::cout << "Native Haru package " << package->profile << " (" << package->backbone_layout << ")\n";
        }
        auto weights = package ? package->weights : engine::assets::open_tensor_source(path);
        engine::core::ExecutionContext execution({engine::core::BackendType::Cpu, 0, 4});
        if (projections) {
            return check_projections(fixture, *weights, execution, storage, package) ? 0 : 1;
        }
        engine::community_models::haru::MeanFlowConfig config{};
        int cases = 0;
        if (!(fixture >> config.hidden_size >> config.latent_dim >> config.ffn_size >> config.layers
            >> config.norm_epsilon >> config.interval_embedding >> config.min_guidance >> config.max_guidance >> cases)
            || cases < 2 || cases > 100) {
            throw std::runtime_error("invalid Haru MeanFlow reference header");
        }
        if (path.extension() == ".gguf") {
            const auto parsed = package ? package->head :
                engine::community_models::haru::meanflow_config_from_gguf(engine::assets::GgufMetadata(path));
            if (parsed.hidden_size != config.hidden_size || parsed.latent_dim != config.latent_dim ||
                parsed.ffn_size != config.ffn_size || parsed.layers != config.layers ||
                parsed.norm_epsilon != config.norm_epsilon || parsed.interval_embedding != config.interval_embedding ||
                parsed.min_guidance != config.min_guidance || parsed.max_guidance != config.max_guidance) {
                throw std::runtime_error("GGUF MeanFlow configuration differs from the reference");
            }
            config = parsed;
        }
        const char * projection = weights->has_tensor("head.cond_proj.weight") ? "head.cond_proj.weight" : "head.cond_proj";
        const auto projection_dtype = engine::assets::ggml_type_for_tensor_dtype(
            weights->require_metadata(projection).dtype);
        const bool full_precision = storage == TensorStorageType::F32 || projection_dtype == GGML_TYPE_F32;
        // Native half-precision GGML dot products round their activation
        // operands, whereas the PyTorch reference computes in float32.
        const double max_abs_tolerance = full_precision ? 1.0e-4 : 0.02;
        const double relative_l2_tolerance = full_precision ? 1.0e-5 : 0.005;
        engine::community_models::haru::MeanFlowHead head(*weights, config, execution, storage);
        bool passed = true;
        for (int i = 0; i < cases; ++i) {
            float guidance = 0.0F;
            if (!(fixture >> guidance)) throw std::runtime_error("missing guidance");
            const auto hidden = read_vector(fixture, config.hidden_size);
            const auto noise = read_vector(fixture, config.latent_dim);
            const auto expected = read_vector(fixture, config.latent_dim);
            const auto actual = head.sample(hidden, noise, guidance);
            std::cout << "case " << i << " guidance " << guidance;
            const bool matches = compare(actual, expected, max_abs_tolerance, relative_l2_tolerance);
            passed = passed && matches;
        }
        require_end(fixture);
        if (!passed) {
            std::cerr << "Haru MeanFlow latent differs from the reference\n";
            return 1;
        }
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
