// The HiFT vocoder with conv1d_direct against its ggml_conv_1d graphs: a CosyVoice3-shaped vocoder (causal
// convolutions, nearest upsampling, causal SineGen2 source, weight-norm checkpoint layout) with narrow channels and
// generated weights, synthesized with Policy::Off and with every kernel this CPU supports. The waveforms must agree
// within float rounding; a kernel the CPU lacks must be rejected at load.
#include "test_cpu_threads.h"
#include "test_assert.h"

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/backend.h"
#include "engine/framework/modules/optimizations/conv1d_direct.h"
#include "engine/framework/modules/vocoders/hift_vocoder.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cd = engine::modules::conv1d_direct;
using engine::modules::HiftVocoderComponent;
using engine::modules::HiftVocoderConfig;

namespace {

bool ends_with(std::string_view s, std::string_view tail) {
    return s.size() >= tail.size() && s.substr(s.size() - tail.size()) == tail;
}

// Every tensor the loader asks for, generated from its name and the shape it expects: weight-norm magnitudes 0.5,
// snake alphas near 1, small biases, other weights uniform with variance 1 / fan-in.
class GeneratedSource final : public engine::assets::TensorSource {
public:
    const std::filesystem::path & source_path() const noexcept override { return path_; }
    bool has_tensor(std::string_view) const noexcept override { return true; }
    engine::assets::TensorMetadata require_metadata(std::string_view name) const override {
        throw std::runtime_error("unexpected metadata request: " + std::string(name));
    }
    std::vector<engine::assets::TensorMetadata> tensors() const override { return {}; }
    engine::assets::RawTensorData require_tensor_data(std::string_view name) const override {
        throw std::runtime_error("unexpected raw request: " + std::string(name));
    }
    std::vector<float> require_f32(std::string_view name,
                                   const std::optional<std::vector<int64_t>> & shape) const override {
        if (!shape) {
            throw std::runtime_error("no expected shape for " + std::string(name));
        }
        int64_t count = 1;
        for (const auto d : *shape) {
            count *= d;
        }
        const int64_t fan_in = shape->size() > 1 ? count / (*shape)[0] : 1;
        std::mt19937 rng(static_cast<uint32_t>(std::hash<std::string_view>{}(name)));
        std::uniform_real_distribution<float> u(-1.0F, 1.0F);
        std::vector<float> values(static_cast<size_t>(count));
        for (auto & v : values) {
            if (ends_with(name, ".original0")) {
                v = 0.5F;
            } else if (ends_with(name, ".alpha")) {
                v = 1.0F + 0.2F * u(rng);
            } else if (ends_with(name, ".bias")) {
                v = 0.05F * u(rng);
            } else {
                v = u(rng) * std::sqrt(3.0F / static_cast<float>(fan_in));
            }
        }
        return values;
    }
    std::optional<std::vector<float>> optional_f32(std::string_view name,
                                                   const std::optional<std::vector<int64_t>> & shape) const override {
        return require_f32(name, shape);
    }
    int64_t require_i64_scalar(std::string_view name) const override {
        throw std::runtime_error("unexpected scalar request: " + std::string(name));
    }

private:
    std::filesystem::path path_ = "generated";
};

// CosyVoice3's HiFT (src/models/cosyvoice3/hift.cpp) with 64 instead of 512 base channels.
HiftVocoderConfig config(cd::Policy policy) {
    HiftVocoderConfig c;
    c.in_channels = 80;
    c.base_channels = 64;
    c.nb_harmonics = 8;
    c.sampling_rate = 24000;
    c.upsample_rates = {8, 5, 3};
    c.upsample_kernel_sizes = {16, 11, 7};
    c.istft_n_fft = 16;
    c.istft_hop = 4;
    c.resblock_kernel_sizes = {3, 7, 11};
    c.resblock_dilation_sizes = {{1, 3, 5}, {1, 3, 5}, {1, 3, 5}};
    c.source_resblock_kernel_sizes = {7, 7, 11};
    c.source_resblock_dilation_sizes = {{1, 3, 5}, {1, 3, 5}, {1, 3, 5}};
    c.conv_pre_kernel_size = 5;
    c.causal_convolutions = true;
    c.f0_num_class = 1;
    c.f0_in_channels = 80;
    c.f0_cond_channels = 64;
    c.f0_condnet_kernel_sizes = {4, 3, 3, 3, 3};
    c.weight_storage_type = engine::assets::TensorStorageType::F32;
    c.weight_layout = engine::modules::HiftVocoderWeightLayout::TorchParametrizedWeightNorm;
    c.upsample_mode = engine::modules::HiftVocoderUpsampleMode::CausalConv1dNearest;
    c.source_mode = engine::modules::HiftVocoderSourceMode::CausalSineGen2;
    c.conv1d_direct = policy;
    return c;
}

std::vector<float> synthesize(cd::Policy policy, const std::vector<float> & mel, int64_t frames) {
    engine::core::BackendConfig backend;
    backend.threads = engine::test::cpu_threads(4);
    const auto vocoder = HiftVocoderComponent::load_from_tensor_source(std::make_shared<GeneratedSource>(), backend,
                                                                       config(policy));
    return vocoder.synthesize(mel, frames, 1234).waveform;
}

}  // namespace

int main() {
    try {
        constexpr int64_t frames = 60;
        std::vector<float> mel(static_cast<size_t>(80 * frames));
        std::mt19937 rng(7);
        std::normal_distribution<float> n(-4.0F, 1.5F);
        for (auto & v : mel) {
            v = n(rng);
        }
        const auto reference = synthesize(cd::Policy::Off, mel, frames);
        double energy = 0.0;
        for (const float v : reference) {
            energy += static_cast<double>(v) * v;
        }
        const double rms = std::sqrt(energy / static_cast<double>(reference.size()));
        engine::test::require(rms > 1e-4, "the reference waveform is silent");

        const std::pair<cd::Policy, cd::Isa> kernels[] = {{cd::Policy::Scalar, cd::Isa::Scalar},
                                                          {cd::Policy::Avx2, cd::Isa::Avx2},
                                                          {cd::Policy::Avx512, cd::Isa::Avx512}};
        for (const auto & [policy, isa] : kernels) {
            if (!cd::cpu_supports(isa)) {
                bool rejected = false;
                try {
                    synthesize(policy, mel, frames);
                } catch (const std::runtime_error &) {
                    rejected = true;
                }
                engine::test::require(rejected, std::string("not rejected: ") + cd::isa_name(isa));
                std::printf("%-6s not on this CPU: rejected\n", cd::isa_name(isa));
                continue;
            }
            const auto out = synthesize(policy, mel, frames);
            engine::test::require(out.size() == reference.size(), "waveform length");
            double diff = 0.0;
            double max_abs = 0.0;
            for (size_t i = 0; i < out.size(); ++i) {
                const double d = static_cast<double>(out[i]) - reference[i];
                diff += d * d;
                max_abs = std::max(max_abs, std::fabs(d));
            }
            const double rel = std::sqrt(diff / energy);
            std::printf("%-6s samples %zu rms %.4g max|d| %.3g relative L2 %.3g\n", cd::isa_name(isa), out.size(), rms,
                        max_abs, rel);
            engine::test::require(rel < 1e-4, std::string("HiFT with conv1d_direct differs from ggml_conv_1d: ") +
                                                  cd::isa_name(isa));
        }
        std::printf("all ok\n");
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAILED: %s\n", e.what());
        return 1;
    }
}
