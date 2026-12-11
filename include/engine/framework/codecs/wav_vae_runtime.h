#pragma once

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/execution_context.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace engine::codecs {

// Mono waveform VAE with SnakeBeta residual blocks, averaging encoder
// shortcuts and duplicating decoder shortcuts. Encoder output contains the
// mean and log-variance channels; decoding accepts channel-major latents.
struct WavVaeConfig {
    int64_t channels = 128;
    int64_t latent_dim = 64;
    std::vector<int64_t> c_mults{1, 2, 4, 8, 16};
    std::vector<int64_t> strides{2, 4, 4, 8, 8};
    float scale = 0.71F;
    std::string weight_prefix = "vae";
};

struct WavVaeRuntimeOptions {
    size_t graph_arena_bytes = 32ull * 1024ull * 1024ull;
    size_t weight_context_bytes = 8ull * 1024ull * 1024ull;
    // Release the opposite phase's buffers, retaining its graph for reuse.
    bool release_inactive_buffers = false;
};

// Owns weights and one cached graph per phase. ExecutionContext must outlive
// the runtime. Calls on the runtime must be serialized.
class WavVaeRuntime {
public:
    WavVaeRuntime(std::shared_ptr<const assets::TensorSource> source,
                  core::ExecutionContext & execution, WavVaeConfig config = {},
                  WavVaeRuntimeOptions options = {});
    ~WavVaeRuntime();
    WavVaeRuntime(const WavVaeRuntime &) = delete;
    WavVaeRuntime & operator=(const WavVaeRuntime &) = delete;

    std::vector<float> encode_moments(const std::vector<float> & mono);
    std::vector<float> decode(const std::vector<float> & planar_latents, int64_t frames);
    void release_runtime_graphs();

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace engine::codecs
