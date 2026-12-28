#pragma once

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/runtime/session.h"
#include "engine/framework/core/module.h"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace engine::codecs {

// SymmetricCrop uses 2 * stride taps and loses one sample at each odd stride.
enum class DacPadding { Centered, Causal, SymmetricCrop };
enum class DacDecoderKeys { Sequential, NamedStages };
enum class DacConvImpl { Default, ImplicitGemm };
enum class DacLatentLayout { FrameMajor, ChannelMajor };

// Explicit checkpoint prefixes for decoders outside the standard sequential and named layouts.
struct DacDecoderStageKeys {
    struct Unit {
        std::string activation1, conv1, activation2, conv2;
    };
    std::string activation, upsample;
    std::array<Unit, 3> residuals;
};

struct DacDecoderBinding {
    std::string input, output_activation, output;
    std::vector<DacDecoderStageKeys> stages;
    // Folded GGUFs can store [C,1] vectors and omit the leading singleton of the mono filter.
    bool compact_vectors = false;
};

struct DacAutoencoderConfig {
    int64_t latent_dim = 0;
    int64_t decoder_dim = 0;
    std::vector<int64_t> decoder_rates;
    int output_sample_rate = 0;
    // An empty encoder plan binds only the waveform decoder.
    int64_t encoder_dim = 0;
    std::vector<int64_t> encoder_rates;
    int sample_rate = 0;
    DacPadding padding = DacPadding::Centered;
    bool depthwise = false;
    // Some causal encoders round the left padding up for odd strides.
    bool round_encoder_padding_up = false;
    std::vector<int64_t> sample_rate_bin_boundaries;
    std::string encoder_prefix = "encoder";
    std::string decoder_prefix = "decoder.model";
    std::string conditioning_prefix;
    DacDecoderKeys decoder_keys = DacDecoderKeys::Sequential;
    // Precomputed inverse alpha uses multiplication instead of stabilized division.
    bool reciprocal_snake = false;
    int64_t decoder_batch = 1;
    std::optional<DacDecoderBinding> decoder_binding;
    // Standard DAC ends the encoder with Snake + projection instead of a VAE mean head.
    bool encoder_final_snake = false;
    // Compute 1 / (alpha + 1e-9) once when the checkpoint supplies only alpha.
    bool precompute_inverse_alpha = false;
};

struct DacAutoencoderOptions {
    std::string trace_name = "framework.dac";
    assets::TensorStorageType weight_storage_type = assets::TensorStorageType::Native;
    size_t weight_context_bytes = 8ull << 20;
    size_t graph_context_bytes = 32ull << 20;
    size_t encoder_graph_context_bytes = 32ull << 20;
    int64_t encoder_sample_capacity = 240000;
    int64_t frame_alignment = 1;
    int64_t latent_frame_capacity = 0;
    // Core latent frames per tile. Context is derived from the convolutions.
    int64_t tile_frames = 0;
    std::optional<int64_t> tile_overlap_frames;
    int64_t encode_tile_frames = 0;
    std::optional<int64_t> encode_tile_overlap_frames;
    int64_t tile_threshold_frames = 0;
    DacConvImpl decoder_conv = DacConvImpl::Default;
    std::optional<assets::TensorStorageType> temporal_weight_storage;
    bool pointwise_as_linear = false;
    bool prepack_col2im = false;
};

// Session-owned. Serialize calls and keep execution alive until destruction.
class DacAutoencoderRuntime {
public:
    DacAutoencoderRuntime(const assets::TensorSource & source, core::ExecutionContext & execution,
                          DacAutoencoderConfig config, DacAutoencoderOptions options = {});
    ~DacAutoencoderRuntime();

    // Mono at the encoder sample rate. Pad to frame_alignment and return frame-major latents.
    std::vector<float> encode(const std::vector<float> & mono, bool pad_left);
    runtime::AudioBuffer decode(const std::vector<float> & latents, int64_t frames,
                                DacLatentLayout layout = DacLatentLayout::FrameMajor);
    // Append a [batch, channels, frames] decoder to a caller-owned graph.
    // The runtime owns its weights and must outlive the graph.
    core::TensorValue build_decoder(core::ModuleBuildContext & ctx, core::TensorValue latents) const;
    // Fixed-size causal patches. Clear history before each new utterance.
    void reset_stream();
    runtime::AudioBuffer decode_step(const std::vector<float> & latents);
    size_t cached_graph_count() const;
    void release_encoder_graph();
    void release_runtime_graphs();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace engine::codecs
