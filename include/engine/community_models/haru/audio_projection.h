#pragma once

#include <cstdint>
#include <memory>
#include <vector>

namespace engine::assets {
class GgufMetadata;
class TensorSource;
enum class TensorStorageType;
}

namespace engine::core {
class ExecutionContext;
}

namespace engine::community_models::haru {

enum class AudioStream { Model, User };

struct AudioProjectionConfig {
    int64_t latent_dim;
    int64_t hidden_size;
    float latent_scale;
    float latent_bias;
    float norm_epsilon;
};

AudioProjectionConfig projection_config_from_gguf(const assets::GgufMetadata & metadata);

// Projects a raw codec latent into one language-model input row. Add the
// projected value only on positions where this stream has audio.
class AudioProjection {
public:
    AudioProjection(const assets::TensorSource & weights, AudioStream stream, AudioProjectionConfig config,
        const core::ExecutionContext & execution, assets::TensorStorageType storage);
    ~AudioProjection();

    AudioProjection(const AudioProjection &) = delete;
    AudioProjection & operator=(const AudioProjection &) = delete;

    std::vector<float> project(const std::vector<float> & raw_latent);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine::community_models::haru
