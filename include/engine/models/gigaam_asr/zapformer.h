#pragma once

#include "engine/framework/modules/conv_modules.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/streaming_conv_modules.h"

#include <vector>

namespace engine::models::gigaam_asr {

// Shared by the GigaAM-v4 and Multilingual-v2 checkpoints.
struct ZapformerStackConfig {
    int64_t dim = 0;
    int64_t layers = 0;
    int64_t heads = 0;
    int64_t query_head_dim = 32;
    int64_t value_head_dim = 32;
    int64_t feedforward_multiple = 4;
    int64_t conv_kernel = 0;  // 0: the layers have neither a convolution module nor a second feed-forward
    int64_t downsampling = 1;
};

struct ZapformerConfig {
    int64_t features = 64;
    int64_t frontend_channels[3] = {16, 32, 64};
    int64_t embed_dim = 768;
    std::vector<ZapformerStackConfig> stacks;
    float rope_theta = 10000.0f;
    bool shifted_swish = false;
    int64_t language_dim = 0;
    int64_t film_every = 0;
    int64_t fusion_hidden = 0;
    int64_t max_downsampling() const;
    int64_t frontend_bins() const;  // mel bins after two stride-2 convolutions
};

struct ZapformerLayerWeights {
    modules::LinearWeights ff1_in, ff1_out, ff2_in, ff2_out;
    modules::NormWeights attention_norm, output_norm;
    modules::LinearWeights qk, vg, attention_out;
    modules::LinearWeights conv_in, conv_out;
    modules::DepthwiseConv1dWeights depthwise;
    std::optional<modules::LinearWeights> film;
    core::TensorValue mean_weights;
    bool has_conv = false;
};

struct ZapformerStackWeights {
    modules::LinearWeights proj, proj_t;  // proj_t is proj.weight transposed by the converter
    float proj_scale = 1.0f;              // OrthogonalLinear: in_features^-0.5 / 0.3
    float input_scale = 1.0f;
    std::vector<float> residual_scales;   // layers + 1
    std::vector<ZapformerLayerWeights> layers;
};

struct ZapformerWeights {
    modules::Conv2dWeights conv1, conv2, conv3;
    modules::Conv2dWeights convnext_depthwise, convnext_pointwise1, convnext_pointwise2;
    modules::LinearWeights out;
    modules::LinearWeights language_fusion_in, language_fusion_out;
    std::vector<ZapformerStackWeights> stacks;
    float out_scale = 1.0f;
    float out_eps = 0.1f;
};

struct ZapformerInputs {
    core::TensorValue features;   // [1, mel_bins, mel_frames]
    core::TensorValue positions;  // I32 [padded encoder frames]
    core::TensorValue valid;      // F32 [1, padded encoder frames, 1]: 1 for real frames, 0 for the even padding
    core::TensorValue language;   // F32 [language_dim], when the checkpoint has language conditioning
};

// Number of encoder frames before / after the even padding.
int64_t zapformer_encoder_frames(int64_t mel_frames);
int64_t zapformer_padded_frames(const ZapformerConfig & config, int64_t mel_frames);

// Returns [1, padded_frames, embed_dim]; only the first zapformer_encoder_frames() frames are meaningful.
core::TensorValue build_zapformer_encoder(
    core::ModuleBuildContext & ctx,
    const ZapformerInputs & inputs,
    int64_t mel_frames,
    const ZapformerConfig & config,
    const ZapformerWeights & weights);

// Streaming (chunked) Zapformer: modeling_gigaam ZapformerEncoder._stream_forward for one chunk of `chunk` encoder
// frames (future_context_ms / 40 ms). Attention sees its own chunk plus `window_left` frames of history (on each
// stack's own resolution); the depthwise convolutions see two past frames and future frames inside the chunk only.
// Every cache lives in a persistent graph tensor that the graph itself rewrites, so consecutive computes continue the
// stream; zero them (reset_zapformer_stream) before a new stream.
struct ZapformerStreamConfig {
    int64_t chunk = 0;         // encoder frames per chunk
    int64_t left_context = 0;  // encoder frames of attention history kept per layer
    int64_t window_left = -1;  // attention window [query - left, query + right] besides the own chunk; -1: none
    int64_t window_right = -1;
};

struct ZapformerStreamStackInputs {
    core::TensorValue query_positions;  // I32 [n]: RoPE positions of the chunk frames
    core::TensorValue key_positions;    // I32 [cache + n]: RoPE positions of the history frames
    core::TensorValue mask;             // F32 [1, n, cache + n]: 0 where attention is allowed, -inf elsewhere
    core::TensorValue mean;             // F32 [1, n, cache + n]: the same keys, weighted 1 / count (conv weighted mean)
    core::TensorValue valid;            // F32 [1, n, 1]
    core::TensorValue future[2];        // F32 [1, n, 1]: depthwise taps t + 1, t + 2 lie inside the chunk
};

struct ZapformerStreamGraph {
    core::TensorValue features;           // F32 [1, 1, 4 * chunk, mels], time-major, zero past the valid frames
    core::TensorValue frontend_valid[3];  // F32 [1, 1, T, 1] for T = 4 * chunk, 2 * chunk, chunk
    core::TensorValue valid;              // F32 [1, chunk, 1]
    core::TensorValue language;
    std::vector<ZapformerStreamStackInputs> stacks;
    std::vector<core::TensorValue> caches;  // persistent state, zeroed by reset
    std::vector<ggml_tensor *> updates;     // cache rewrites; the caller adds them to the graph after the output
    core::TensorValue encoded;              // [1, chunk, embed_dim]
};

ZapformerStreamGraph build_zapformer_stream_encoder(
    core::ModuleBuildContext & ctx,
    const ZapformerConfig & config,
    const ZapformerStreamConfig & stream,
    const ZapformerWeights & weights);

// Writes the per-chunk inputs: `position` encoder frames were already streamed, `mel_frames` of this chunk are real.
void write_zapformer_stream_inputs(const ZapformerStreamGraph & graph, const ZapformerConfig & config,
    const ZapformerStreamConfig & stream, int64_t position, int64_t mel_frames);
void reset_zapformer_stream(const ZapformerStreamGraph & graph);

}  // namespace engine::models::gigaam_asr
