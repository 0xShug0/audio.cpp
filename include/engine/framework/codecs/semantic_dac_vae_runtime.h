#pragma once

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/runtime/session.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace engine::codecs {

struct SemanticDacVaeConfig {
    int64_t encoder_dim = 64;
    int64_t latent_dim = 1024;
    int64_t decoder_dim = 1536;
    int64_t n_codebooks = 16;
    int64_t codebook_size = 1024;
    int64_t codebook_dim = 32;
    int sample_rate = 48000;
    int64_t hop_length = 1920;
};

struct SemanticDacVaeRuntimeOptions {
    size_t graph_arena_bytes = 32ull * 1024ull * 1024ull;
    size_t weight_context_bytes = 32ull * 1024ull * 1024ull;
    assets::TensorStorageType weight_storage_type = assets::TensorStorageType::Native;
    // Enable GGML_OP_SNAKE_1D for all Snake layers when Metal is the backend.
    bool enable_metal_snake_fusion = true;
};

// Semantic DACVAE's continuous posterior mean, with frame-major codebook_dim
// channels. Owns weights and one exact-shape graph per phase; calls are serial.
// ExecutionContext must outlive this runtime. Resampling, channel mixdown and
// reference loudness normalization belong to the caller.
class SemanticDacVaeRuntime {
public:
    SemanticDacVaeRuntime(std::shared_ptr<const assets::TensorSource> source,
        core::ExecutionContext &execution, SemanticDacVaeConfig config = {},
        SemanticDacVaeRuntimeOptions options = {});
    ~SemanticDacVaeRuntime();
    SemanticDacVaeRuntime(const SemanticDacVaeRuntime &) = delete;
    SemanticDacVaeRuntime &operator=(const SemanticDacVaeRuntime &) = delete;

    // Mono audio at config.sample_rate. Reflect-pads the final incomplete hop.
    std::vector<float> encode(std::vector<float> mono, int64_t &frames);
    runtime::AudioBuffer decode(const std::vector<float> &latent, int64_t frames,
        int64_t target_samples = 0,
        const std::function<void(const runtime::AudioBuffer &)> &on_audio = {},
        int64_t stream_frames = 0);
    // Zero disables chunking. Overlap is context on each side of a window.
    void set_encode_chunking(int64_t frames, int64_t overlap);
    void set_decode_chunking(int64_t frames, int64_t overlap);
    void release_runtime_graphs();

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace engine::codecs
