#pragma once

#include "engine/community_models/mesm_tts/assets.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/modules/streaming_conv_modules.h"
#include "engine/framework/modules/vocoders/vocos_vocoder.h"
#include "engine/framework/modules/recurrent_modules.h"

#include <array>

namespace engine::community_models::mesm_tts {

constexpr int64_t kMaxTokens = 512;
constexpr int vocab = 178, token_dim = 128, heads = 4;
constexpr int dur_bins = 50;
constexpr int layers = 3, wnet_blocks = 4;
constexpr int64_t kFeatures = 512;
constexpr int trunk_channels = 194, trunk_input_channels = 514, trunk_width = 128, narrow_width = 64;
constexpr float kDamp = 0.70710677F, kScalarGain = 100.0F, kEps = 1.0e-5F;

struct TextWeights {
    TextWeights(const ModelAssets & model, const core::ExecutionContext & execution);
    int64_t model_dim = 0, loop_ffn = 0, mlp_dim = 0, features_dim = 0, proj_dim = 0, wnet_ffn = 0,
            lstm_hidden = 0, head_dim = 0;
    ggml_tensor * trunk_norm_scale = nullptr, * trunk_norm_bias = nullptr;
    float dur_bias = 0;
    core::TensorValue trunk_eps;
    const Architecture architecture;
    core::BackendWeightStore weights;
    modules::LinearWeights in_proj, loop_qkv, loop_attn_out, loop_ffn_up, loop_ffn_down, mlp_up, mlp_down,
        proj, duration;
    modules::NormWeights emb_norm, loop_post_norm, loop_pre_norm, out_norm;
    std::array<modules::NormWeights, wnet_blocks> norm{};
    std::array<modules::LinearWeights, wnet_blocks> ffn_up{}, ffn_down{};
    std::array<modules::DepthwiseConv1dWeights, wnet_blocks> dw{};
    modules::BidirectionalLSTMWeights lstm;
    core::TensorValue zero_hidden, zero_cell;
    ggml_tensor * embedding = nullptr, * position_weight = nullptr;
};

struct ResidualWeights {
    modules::LinearWeights skip;
    modules::Conv1dWeights conv1, conv2;
    modules::NormWeights norm1, norm2;
    modules::ChannelAffineWeights affine1, affine2;
};

struct PreNormConv {
    modules::NormWeights norm;
    modules::Conv1dWeights conv;
};

struct DecoderWeights {
    DecoderWeights(const ModelAssets & model, const core::ExecutionContext & execution);
    int64_t hidden_channels = 0;
    int64_t up_channels = 0, up_out = 0;
    int64_t trunk_input = 0, trunk_channels_out = 0, concat_channels = 0, head_input_channels = 0;
    const Architecture architecture;
    core::BackendWeightStore weights;

    modules::LinearWeights src, up_skip, scalar0_proj, scalar1_proj;
    modules::Conv1dWeights front_conv1, front_conv2, up_conv_in;
    modules::NormWeights front_norm1, front_norm2, up_pre_norm;
    std::array<PreNormConv, 3> up_res;
    ResidualWeights initial, wide;
    std::array<ResidualWeights, 3> blocks;
    core::TensorValue up_deconv, trunk_deconv, gain, zero_up, zero_wide, eps;
    ggml_tensor * scalar0_down = nullptr, * scalar0_down_bias = nullptr;
    ggml_tensor * scalar1_down = nullptr, * scalar1_down_bias = nullptr;
    ggml_tensor * up_deconv_bias = nullptr, * trunk_deconv_bias = nullptr;

    // Heart v2g
    int gup_ffn = 0;
    modules::LinearWeights gfront;
    std::array<modules::LinearWeights, 4> gup_up, gup_down{};
    std::array<PreNormConv, 2> gup_mid;
    std::array<modules::NormWeights, 4> gup_norm{};
    std::array<modules::DepthwiseConv1dWeights, 4> gup_dw{};

    // Phonon
    int64_t content_proj_in = 0, content_out = 0, content_hidden = 0, content_concat = 0;
    int64_t src_out = 0, summary_ch = 0;
    int phonon_wnet_ffn = 0;
    modules::LinearWeights phonon_content_proj, phonon_content_conv, phonon_wnet_up[4], phonon_wnet_down[4];
    modules::NormWeights phonon_wnet_out_norm;
    std::array<modules::NormWeights, 4> phonon_wnet_norm{};
    std::array<modules::DepthwiseConv1dWeights, 4> phonon_wnet_dw{};
    core::TensorValue phonon_zero_hidden;
    core::TensorValue clip10, div180, div8, phase300, phase960, phase1920;
    modules::BidirectionalLSTMWeights phonon_content_lstm;
    modules::LinearWeights phonon_src0, phonon_src1, phonon_summary;
    core::TensorValue phonon_smooth0, phonon_smooth1;
    ggml_tensor * phonon_smooth0_bias = nullptr, * phonon_smooth1_bias = nullptr;
    modules::VocosBackboneWeights head;
    modules::LinearWeights head_scalar;
};

}  // namespace engine::community_models::mesm_tts
