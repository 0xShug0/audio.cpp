#include "engine/community_models/haru/meanflow.h"

#include "engine/framework/assets/gguf_metadata.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"

#include <array>
#include <cmath>
#include <stdexcept>
#include <string>

namespace engine::community_models::haru {
namespace {

constexpr int64_t frequency_dim = 256;
constexpr float frequency_base = 10000.0F;

using ScalarFeatures = std::array<float, frequency_dim>;

ScalarFeatures scalar_features(float value) {
    ScalarFeatures features{};
    constexpr int64_t half = frequency_dim / 2;
    const float log_base = std::log(frequency_base);
    for (int64_t i = 0; i < half; ++i) {
        const float angle = value * std::exp(-log_base * static_cast<float>(i) / half);
        features[static_cast<size_t>(i)] = std::cos(angle);
        features[static_cast<size_t>(half + i)] = std::sin(angle);
    }
    return features;
}

MeanFlowConfig validate(MeanFlowConfig config) {
    if (config.hidden_size <= 0 || config.hidden_size > 32768 ||
        config.latent_dim <= 0 || config.latent_dim > 1024 ||
        config.ffn_size <= 0 || config.ffn_size > 131072 ||
        config.layers <= 0 || config.layers > 64 ||
        !std::isfinite(config.norm_epsilon) || config.norm_epsilon <= 0 ||
        !std::isfinite(config.interval_embedding) ||
        !std::isfinite(config.min_guidance) || config.min_guidance <= 0 ||
        !std::isfinite(config.max_guidance) || config.max_guidance < config.min_guidance) {
        throw std::invalid_argument("invalid Haru MeanFlow head configuration");
    }
    return config;
}

ggml_tensor * input(ggml_context * ctx, int64_t size) {
    auto * tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, size);
    ggml_set_input(tensor);
    return tensor;
}

ggml_tensor * part(ggml_context * ctx, ggml_tensor * tensor, int64_t width, int index) {
    return ggml_view_1d(ctx, tensor, width, static_cast<size_t>(index * width) * tensor->nb[0]);
}

ggml_tensor * modulate(ggml_context * ctx, ggml_tensor * normalized, ggml_tensor * ada, int64_t width) {
    auto * scale = ggml_scale_bias(ctx, part(ctx, ada, width, 1), 1.0F, 1.0F);
    return ggml_add(ctx, ggml_mul(ctx, normalized, scale), part(ctx, ada, width, 0));
}

}  // namespace

MeanFlowConfig meanflow_config_from_gguf(const assets::GgufMetadata & metadata) {
    if (metadata.require_string("general.architecture") != "haru") {
        throw std::invalid_argument("expected a Haru GGUF");
    }
    (void)metadata.require_int("speech.layout", 1, 2);
    if (metadata.require_int("haru.head.frequency_dim") != frequency_dim ||
        metadata.require_f32("haru.head.frequency_base") != frequency_base) {
        throw std::invalid_argument("unsupported Haru MeanFlow scalar embedding");
    }
    return validate({metadata.require_int("haru.text.hidden_size"), metadata.require_int("haru.latent_dim"),
        metadata.require_int("haru.head.ffn_size"), metadata.require_int("haru.head.num_layers"),
        metadata.require_f32("haru.head.norm_eps"), metadata.require_f32("haru.head.interval_embed"),
        metadata.require_f32("haru.head.guidance_min"), metadata.require_f32("haru.head.guidance_max")});
}

class MeanFlowHead::Impl {
public:
    Impl(const assets::TensorSource & source, MeanFlowConfig config, const core::ExecutionContext & execution,
        assets::TensorStorageType storage)
        : config_(validate(config)),
          weights_(execution.backend(), execution.backend_type(), "haru.meanflow.weights", 512 * 1024),
          graph_(execution, {"haru.meanflow", 2 * 1024 * 1024, 4096}) {
        auto * ctx = graph_.build_context().ggml;
        const int64_t h = config_.hidden_size;
        const int64_t d = config_.latent_dim;
        const int64_t ffn = config_.ffn_size;
        const bool gguf_names = !source.has_tensor("head.cond_proj.weight");
        const auto linear = [&](const std::string & name, const std::string & gguf_name,
                                int64_t out, int64_t in, ggml_tensor * x) {
            const std::string tensor_name = gguf_names ? "head." + gguf_name : "head." + name + ".weight";
            auto weight = weights_.load_tensor(source, tensor_name, storage, {out, in});
            return ggml_mul_mat(ctx, weight.tensor, x);
        };

        hidden_ = input(ctx, h);
        noise_ = input(ctx, d);
        auto * condition = linear("cond_proj", "cond_proj", h, h, hidden_);
        const std::array<const char *, 4> names{"t_embed", "dt_embed", "h_embed", "omega_embed"};
        for (size_t i = 0; i < names.size(); ++i) {
            scalars_[i] = input(ctx, frequency_dim);
            const std::string name = names[i];
            auto * features = linear(name + ".fc1", name + ".fc1", h, frequency_dim, scalars_[i]);
            condition = ggml_add(ctx, condition,
                linear(name + ".fc2", name + ".fc2", h, h, ggml_silu(ctx, features)));
        }
        condition = ggml_silu(ctx, condition);

        auto * x = linear("latent_proj", "latent_proj", h, d, noise_);
        for (int64_t layer = 0; layer < config_.layers; ++layer) {
            const std::string name = "layers." + std::to_string(layer);
            const std::string block = "blk." + std::to_string(layer);
            auto norm = weights_.load_f32_tensor(source,
                gguf_names ? "head." + block + ".norm" : "head." + name + ".norm.weight", {h});
            auto * normalized = ggml_mul(ctx, ggml_rms_norm(ctx, x, config_.norm_epsilon), norm.tensor);
            auto * ada = linear(name + ".ada", block + ".ada", 3 * h, h, condition);
            auto * modulated = modulate(ctx, normalized, ada, h);
            auto * gate = ggml_silu(ctx, linear(name + ".ffn.gate_proj", block + ".ffn_gate", ffn, h, modulated));
            auto * up = linear(name + ".ffn.up_proj", block + ".ffn_up", ffn, h, modulated);
            auto * delta = linear(name + ".ffn.down_proj", block + ".ffn_down", h, ffn, ggml_mul(ctx, gate, up));
            x = ggml_add(ctx, x, ggml_mul(ctx, delta, part(ctx, ada, h, 2)));
        }
        auto * final_ada = linear("final.ada", "final.ada", 2 * h, h, condition);
        auto * final_input = modulate(ctx, ggml_rms_norm(ctx, x, config_.norm_epsilon), final_ada, h);
        // The supported Haru checkpoints use a single Euler step over [0, 1].
        output_ = ggml_add(ctx, noise_, linear("final.proj", "final.proj", d, h, final_input));
        ggml_set_output(output_);
        ggml_build_forward_expand(graph_.graph(), output_);
        weights_.upload();
        graph_.allocate();

        const std::array<float, 3> fixed_values{0.0F, config_.interval_embedding, 1.0F};
        for (size_t i = 0; i < fixed_values.size(); ++i) {
            fixed_features_[i] = scalar_features(fixed_values[i]);
        }
    }

    std::vector<float> sample(const std::vector<float> & hidden,
        const std::vector<float> & noise, float guidance) {
        if (hidden.size() != static_cast<size_t>(config_.hidden_size) ||
            noise.size() != static_cast<size_t>(config_.latent_dim)) {
            throw std::invalid_argument("Haru MeanFlow hidden state or noise has the wrong size");
        }
        if (!std::isfinite(guidance) || guidance < config_.min_guidance || guidance > config_.max_guidance) {
            throw std::invalid_argument("Haru MeanFlow guidance is outside the checkpoint range");
        }
        const auto omega = scalar_features(1.0F - 1.0F / guidance);
        for (size_t i = 0; i < fixed_features_.size(); ++i) {
            ggml_backend_tensor_set(scalars_[i], fixed_features_[i].data(), 0, ggml_nbytes(scalars_[i]));
        }
        ggml_backend_tensor_set(scalars_.back(), omega.data(), 0, ggml_nbytes(scalars_.back()));
        ggml_backend_tensor_set(hidden_, hidden.data(), 0, ggml_nbytes(hidden_));
        ggml_backend_tensor_set(noise_, noise.data(), 0, ggml_nbytes(noise_));
        graph_.compute();
        std::vector<float> latent(noise.size());
        ggml_backend_tensor_get(output_, latent.data(), 0, ggml_nbytes(output_));
        return latent;
    }

private:
    MeanFlowConfig config_;
    core::BackendWeightStore weights_;
    core::PreparedGraph graph_;
    ggml_tensor * hidden_ = nullptr;
    ggml_tensor * noise_ = nullptr;
    std::array<ggml_tensor *, 4> scalars_{};
    std::array<ScalarFeatures, 3> fixed_features_{};
    ggml_tensor * output_ = nullptr;
};

MeanFlowHead::MeanFlowHead(const assets::TensorSource & weights, MeanFlowConfig config,
    const core::ExecutionContext & execution, assets::TensorStorageType storage)
    : impl_(std::make_unique<Impl>(weights, config, execution, storage)) {}

MeanFlowHead::~MeanFlowHead() = default;

std::vector<float> MeanFlowHead::sample(const std::vector<float> & hidden,
    const std::vector<float> & noise, float guidance) {
    return impl_->sample(hidden, noise, guidance);
}

}  // namespace engine::community_models::haru
