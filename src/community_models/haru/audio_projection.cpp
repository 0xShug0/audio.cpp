#include "engine/community_models/haru/audio_projection.h"

#include "engine/framework/assets/gguf_metadata.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace engine::community_models::haru {
namespace {

AudioProjectionConfig validate(AudioProjectionConfig config) {
    if (config.latent_dim <= 0 || config.latent_dim > 1024 ||
        config.hidden_size <= 0 || config.hidden_size > 32768 ||
        !std::isfinite(config.latent_scale) || config.latent_scale <= 0 ||
        !std::isfinite(config.latent_bias) ||
        !std::isfinite(config.norm_epsilon) || config.norm_epsilon <= 0) {
        throw std::invalid_argument("invalid Haru audio projection configuration");
    }
    return config;
}

}  // namespace

AudioProjectionConfig projection_config_from_gguf(const assets::GgufMetadata & metadata) {
    if (metadata.require_string("general.architecture") != "haru") {
        throw std::invalid_argument("expected a Haru GGUF");
    }
    (void)metadata.require_int("speech.layout", 1, 2);
    return validate({metadata.require_int("haru.latent_dim"), metadata.require_int("haru.text.hidden_size"),
        metadata.require_f32("haru.latent_scale"), metadata.require_f32("haru.latent_bias"),
        metadata.require_f32("haru.audio_in.norm_eps")});
}

class AudioProjection::Impl {
public:
    Impl(const assets::TensorSource & source, AudioStream stream, AudioProjectionConfig config,
        const core::ExecutionContext & execution, assets::TensorStorageType storage)
        : config_(validate(config)),
          weights_(execution.backend(), execution.backend_type(), "haru.audio_projection.weights", 32 * 1024),
          graph_(execution, {"haru.audio_projection", 64 * 1024, 128}) {
        const std::string stream_name = stream == AudioStream::Model ? "model" : "user";
        std::string prefix = stream_name + "_audio_proj.";
        bool gguf_names = false;
        if (!source.has_tensor(prefix + "fc1.weight")) {
            prefix = "audio_in." + stream_name + ".";
            gguf_names = true;
        }
        auto * ctx = graph_.build_context().ggml;
        const auto h = config_.hidden_size;
        const auto d = config_.latent_dim;
        const auto affine = [&](const std::string & name, int64_t in, ggml_tensor * value) {
            auto matrix = weights_.load_tensor(source, prefix + name + ".weight", storage, {h, in});
            auto bias = weights_.load_f32_tensor(source, prefix + name + ".bias", {h});
            return ggml_add(ctx, ggml_mul_mat(ctx, matrix.tensor, value), bias.tensor);
        };

        input_ = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d);
        ggml_set_input(input_);
        auto * normed_latent = ggml_scale(ctx, ggml_scale_bias(ctx, input_, 1.0F, config_.latent_bias),
            config_.latent_scale);
        auto * h1 = affine("fc1", d, normed_latent);
        auto norm = weights_.load_f32_tensor(source, prefix + (gguf_names ? "norm" : "norm.weight"), {h});
        auto * normalized = ggml_mul(ctx, ggml_rms_norm(ctx, h1, config_.norm_epsilon), norm.tensor);
        output_ = affine("fc2", h, normalized);
        ggml_set_output(output_);
        ggml_build_forward_expand(graph_.graph(), output_);
        weights_.upload();
        graph_.allocate();
    }

    std::vector<float> project(const std::vector<float> & raw_latent) {
        if (raw_latent.size() != static_cast<size_t>(config_.latent_dim)) {
            throw std::invalid_argument("Haru audio projection latent has the wrong size");
        }
        ggml_backend_tensor_set(input_, raw_latent.data(), 0, ggml_nbytes(input_));
        graph_.compute();
        std::vector<float> output(static_cast<size_t>(config_.hidden_size));
        ggml_backend_tensor_get(output_, output.data(), 0, ggml_nbytes(output_));
        return output;
    }

private:
    AudioProjectionConfig config_;
    core::BackendWeightStore weights_;
    core::PreparedGraph graph_;
    ggml_tensor * input_ = nullptr;
    ggml_tensor * output_ = nullptr;
};

AudioProjection::AudioProjection(const assets::TensorSource & weights, AudioStream stream, AudioProjectionConfig config,
    const core::ExecutionContext & execution, assets::TensorStorageType storage)
    : impl_(std::make_unique<Impl>(weights, stream, config, execution, storage)) {}

AudioProjection::~AudioProjection() = default;

std::vector<float> AudioProjection::project(const std::vector<float> & raw_latent) {
    return impl_->project(raw_latent);
}

}  // namespace engine::community_models::haru
