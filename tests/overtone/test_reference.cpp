// Overtone against the Python reference. Takes the checkpoint directory and
// the fixtures tests/overtone/make_fixtures.py wrote; see README.md here.
//
// The prior noise is injected from the fixtures (set_injected_noise), so the
// comparison does not depend on RNG stream compatibility across frameworks.
#include "app/cli/args.h"
#include "engine/community_models/overtone/network.h"
#include "engine/community_models/overtone/runtime.h"
#include "engine/community_models/overtone/spectral.h"
#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/model_spec/package.h"
#include "engine/framework/io/filesystem.h"

#include "test_assert.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using engine::test::require;
namespace overtone = engine::models::overtone;

constexpr float kMaxDiff = 2.0e-3F;
constexpr double kMeanDiff = 2.0e-4;

engine::core::BackendConfig g_backend;

engine::core::ExecutionContext & test_execution() {
    static engine::core::ExecutionContext execution(g_backend);
    return execution;
}

void require_close(const std::vector<float> & actual, const std::vector<float> & expected,
    const std::string & label, float max_tolerance = kMaxDiff, double mean_tolerance = kMeanDiff) {
    require(actual.size() == expected.size(),
        label + " size " + std::to_string(actual.size()) + " != " + std::to_string(expected.size()));
    float max_diff = 0.0F;
    size_t max_index = 0;
    double mean_diff = 0.0;
    for (size_t i = 0; i < actual.size(); ++i) {
        const float diff = std::fabs(actual[i] - expected[i]);
        mean_diff += diff;
        if (diff > max_diff) {
            max_diff = diff;
            max_index = i;
        }
    }
    mean_diff /= static_cast<double>(std::max<size_t>(1, actual.size()));
    std::cout << label << ": max_diff=" << max_diff << " mean_diff=" << mean_diff << "\n";
    if (max_diff > max_tolerance || mean_diff > mean_tolerance) {
        std::ostringstream oss;
        oss << label << " mismatch: max_diff=" << max_diff << " mean_diff=" << mean_diff << " index=" << max_index
            << " expected=" << expected[max_index] << " actual=" << actual[max_index];
        throw std::runtime_error(oss.str());
    }
}

void reference_case(const std::filesystem::path & model_dir, const std::filesystem::path & fixture_dir,
    const std::string & variant, const std::string & name, overtone::SampleRequest request,
    const std::string & gguf = {}) {
    std::shared_ptr<const engine::assets::TensorSource> source;
    std::string config_text;
    std::optional<engine::assets::ResourceBundle> bundle;
    if (gguf.empty()) {
        source = engine::assets::open_tensor_source(model_dir / ("overtone-" + variant + ".safetensors"));
        config_text = engine::io::read_text_file(model_dir / ("overtone-" + variant + ".json"));
    } else {
        // The GGUF path goes through the resource bundle like the session does.
        bundle = engine::model_spec::load_resource_bundle(
            std::filesystem::path(gguf), engine::model_spec::default_spec_path("overtone"));
        config_text = bundle->read_text("config");
        source = bundle->open_tensor_source("weights");
    }
    overtone::Options options;
    options.weight_storage =
        gguf.empty() ? engine::assets::TensorStorageType::F32 : engine::assets::TensorStorageType::Native;
    auto model = overtone::Model::load(config_text, *source, test_execution(), options);

    const auto fixture = engine::assets::open_tensor_source(fixture_dir / (name + ".safetensors"));
    const auto input = fixture->require_f32_tensor("input").values;
    const auto expected = fixture->require_f32_tensor("output").values;
    const auto noise = fixture->require_f32_tensor("noise").values;
    model.set_injected_noise(&noise);
    if (gguf.empty()) {
        require_close(model.enhance(input, request), expected, name);
    } else {
        // FP16 weights round the reference; allow the wider FP16 tolerance.
        require_close(model.enhance(input, request), expected, name, 8.0e-3F, 8.0e-4);
    }
    model.set_injected_noise(nullptr);
}

// Stage probe: the encoded spectrum and the first network prediction, so a
// mismatch can be localized before the full output comparison.
void stage_probe(const std::filesystem::path & model_dir, const std::filesystem::path & fixture_dir,
    const std::string & variant) {
    namespace overtone = engine::models::overtone;
    const auto config_text = engine::io::read_text_file(model_dir / ("overtone-" + variant + ".json"));
    const auto config = overtone::parse_config(config_text);
    const auto source = engine::assets::open_tensor_source(model_dir / ("overtone-" + variant + ".safetensors"));
    overtone::Network network(config, *source, test_execution(), engine::assets::TensorStorageType::F32);

    const auto fixture = engine::assets::open_tensor_source(fixture_dir / "single.safetensors");
    auto wav = fixture->require_f32_tensor("input").values;
    overtone::spectral::rms_normalize(wav);
    int64_t frames = 0;
    const auto y = overtone::spectral::encode(wav, frames);
    require_close(y, fixture->require_f32_tensor("spec_y").values, "stage spec_y");

    const auto noise = fixture->require_f32_tensor("noise").values;
    std::vector<float> x(y.size());
    for (int64_t channel = 0; channel < 4; ++channel) {
        for (int64_t bin = 0; bin < overtone::spectral::kFreqBins; ++bin) {
            const double frac = static_cast<double>(bin) / (overtone::spectral::kFreqBins - 1);
            const float sigma = static_cast<float>(0.08 + 0.20 * std::pow(1.0 - frac, 1.5));
            for (int64_t t = 0; t < frames; ++t) {
                const size_t i = (channel * overtone::spectral::kFreqBins + bin) * frames + t;
                x[i] = y[i] + sigma * noise[i];
            }
        }
    }
    std::vector<float> x1(x.size());
    network.run(frames, x.data(), y.data(), 0.0F, x1.data());
    {
        // A repeated run must reproduce the first bit for bit.
        std::vector<float> x1_again(x.size());
        network.run(frames, x.data(), y.data(), 0.0F, x1_again.data());
        require(x1_again == x1, "a repeated run is deterministic");
    }
    require_close(x1, fixture->require_f32_tensor("x1_t0").values, "stage x1_t0");
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        namespace cli = minitts::cli;
        const auto model = cli::find_arg(argc, argv, "--model");
        const auto fixtures = cli::find_arg(argc, argv, "--fixtures");
        const auto variant = cli::find_arg(argc, argv, "--variant").value_or(std::string("base"));
        const auto gguf = cli::find_arg(argc, argv, "--gguf");
        if (!model || !fixtures) {
            throw std::runtime_error(
                "usage: --model <checkpoint dir> --fixtures <fixture dir> [--variant base|small] "
                "[--backend cpu|vulkan|...] [--gguf <overtone-<variant>-*.gguf>]");
        }
        g_backend.type = cli::parse_backend(cli::find_arg(argc, argv, "--backend").value_or("cpu"));
        g_backend.threads = cli::parse_int_arg(argc, argv, "--threads", 8);
        cli::require_known_args(argc, argv);

        stage_probe(*model, *fixtures, variant);

        overtone::SampleRequest single;  // 2 Euler steps, seed 42, default windows
        reference_case(*model, *fixtures, variant, "single", single, gguf.value_or(std::string()));

        overtone::SampleRequest multi = single;
        reference_case(*model, *fixtures, variant, "multi", multi, gguf.value_or(std::string()));

        overtone::SampleRequest midpoint = single;
        midpoint.solver = "midpoint";
        reference_case(*model, *fixtures, variant, "midpoint", midpoint, gguf.value_or(std::string()));

        std::cout << "overtone reference test passed\n";
    } catch (const std::exception & ex) {
        std::cerr << "overtone reference test failed: " << ex.what() << "\n";
        return 1;
    }
    return 0;
}