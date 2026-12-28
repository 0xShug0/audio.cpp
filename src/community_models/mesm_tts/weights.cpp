#include "weights.h"
#include "engine/framework/modules/weight_binding.h"

#include <algorithm>

namespace engine::community_models::mesm_tts {
namespace {

// Both exported BiLSTMs pack the two directions and order gates as IOFG.
modules::BidirectionalLSTMWeights bind_lstm(core::BackendWeightStore & store, const assets::TensorSource & source,
                                             const std::string & prefix, int64_t input, int64_t hidden) {
    const auto w = source.require_f32(prefix + ".w", {2, 4 * hidden, input});
    const auto r = source.require_f32(prefix + ".r", {2, 4 * hidden, hidden});
    const auto b = source.require_f32(prefix + ".b", {2, 8 * hidden});
    const auto bind = [&](const float * data, int64_t cols, core::TensorShape shape) {
        const auto size = hidden * cols;
        std::vector<float> values(4 * size);
        auto out = values.begin();
        for (int gate : {0, 2, 3, 1})
            out = std::copy_n(data + gate * size, size, out);
        return store.make_f32(shape, std::move(values));
    };
    const auto cell = [&](int direction) {
        const auto offset = direction * 4 * hidden;
        const auto bias = core::TensorShape::from_dims({4 * hidden});
        modules::LSTMCellWeights result;
        result.weight_ih = bind(w.data() + offset * input, input, core::TensorShape::from_dims({4 * hidden, input}));
        result.weight_hh = bind(r.data() + offset * hidden, hidden, core::TensorShape::from_dims({4 * hidden, hidden}));
        result.bias_ih = bind(b.data() + 2 * offset, 1, bias);
        result.bias_hh = bind(b.data() + 2 * offset + 4 * hidden, 1, bias);
        return result;
    };
    return {cell(0), cell(1)};
}

}  // namespace

TextWeights::TextWeights(const ModelAssets & model, const core::ExecutionContext & execution)
    : architecture(model.architecture),
      weights(execution.backend(), execution.backend_type(), "mesm_tts.text_side.weights", 32 * 1024 * 1024) {
    const auto & source = *model.weights;
    // Infer the variant widths from a few unambiguous weight shapes; the
    // loads below then validate every tensor against them.
    auto dim = [&](const std::string & name) {
        const auto shape = source.require_metadata(name).shape;
        if (shape.size() != 1)
            throw std::invalid_argument("mesm-tts text side: cannot infer width from " + name);
        return shape[0];
    };
    model_dim = dim("ts.in_proj.bias");
    loop_ffn = dim("ts.loop.ffn_up.bias");
    if (architecture != Architecture::Phonon) {
        mlp_dim = dim("ts.mlp.up.bias");
        features_dim = dim("ts.mlp.down.bias");
    }
    proj_dim = dim("ts.proj.bias");
    wnet_ffn = dim("ts.wnet.0.ffn_up.bias");
    if (architecture != Architecture::HeartV2G) {
        const auto recurrent = source.require_metadata("dec.lstm.r").shape;
        if (recurrent.size() != 3 || recurrent[1] != 4 * recurrent[2])
            throw std::invalid_argument("mesm-tts text side: unexpected dec.lstm.r shape");
        lstm_hidden = recurrent[2];
    }
    head_dim = model_dim / heads;
    auto load = [&](const std::string & name, std::initializer_list<int64_t> shape) {
        return weights.load_f32_tensor(source, name, shape).tensor;
    };
    embedding = load("ts.emb.weight", {vocab, token_dim});
    position_weight = load("ts.pos_emb.weight", {kMaxTokens, token_dim});
    emb_norm = modules::binding::norm_from_source(weights, source, "ts.emb_norm", token_dim);
    in_proj = modules::binding::hf_conv1d_linear_from_source(
        weights, source, "ts.in_proj", assets::TensorStorageType::F32, token_dim, model_dim, true);
    loop_qkv = modules::binding::hf_conv1d_linear_from_source(
        weights, source, "ts.loop.qkv", assets::TensorStorageType::F32, model_dim, 3 * model_dim, true);
    loop_attn_out = modules::binding::hf_conv1d_linear_from_source(
        weights, source, "ts.loop.attn_out", assets::TensorStorageType::F32, model_dim, model_dim, true);
    loop_ffn_up = modules::binding::hf_conv1d_linear_from_source(
        weights, source, "ts.loop.ffn_up", assets::TensorStorageType::F32, model_dim, loop_ffn, true);
    loop_ffn_down = modules::binding::hf_conv1d_linear_from_source(
        weights, source, "ts.loop.ffn_down", assets::TensorStorageType::F32, loop_ffn, model_dim, true);
    // The export shares two LN parameter sets across the stack: attn_norm serves the
    // post-attention norm, ffn_norm the pre-attention norm (and the pre-MLP norm).
    loop_post_norm = modules::binding::norm_from_source(weights, source, "ts.loop.attn_norm", model_dim);
    loop_pre_norm = modules::binding::norm_from_source(weights, source, "ts.loop.ffn_norm", model_dim);
    if (architecture != Architecture::Phonon) {
        mlp_up = modules::binding::hf_conv1d_linear_from_source(
            weights, source, "ts.mlp.up", assets::TensorStorageType::F32, model_dim, mlp_dim, true);
        // v2f's MLP down-projects back to mlp_dim (== features_dim); v2g widens to
        // the 512-dim frame features, so the output width comes from its own bias.
        mlp_down = modules::binding::hf_conv1d_linear_from_source(
            weights, source, "ts.mlp.down", assets::TensorStorageType::F32, mlp_dim, features_dim, true);
    }
    proj = modules::binding::hf_conv1d_linear_from_source(
        weights, source, "ts.proj", assets::TensorStorageType::F32, model_dim, proj_dim, true);
    const bool old_phonon = model.legacy_names && architecture == Architecture::Phonon;
    const auto output_norm = old_phonon ? "ts.wnet.3.norm" :
        model.legacy_names && architecture == Architecture::HeartV2G ? "ts.wnet.3.norm2" : "ts.wnet.out_norm";
    for (int block = 0; block < wnet_blocks; ++block) {
        const auto prefix = "ts.wnet." + std::to_string(block);
        dw[block] = modules::binding::depthwise_conv1d_from_source(
            weights, source, prefix + ".dw", assets::TensorStorageType::F32, proj_dim, 5, true);
        const auto norm_name = old_phonon && block == wnet_blocks - 1 ? "ts.wnet.3.pre_norm" : prefix + ".norm";
        norm[block] = modules::binding::norm_from_source(weights, source, norm_name, proj_dim);
        ffn_up[block] = modules::binding::hf_conv1d_linear_from_source(
            weights, source, prefix + ".ffn_up", assets::TensorStorageType::F32, proj_dim, wnet_ffn, true);
        ffn_down[block] = modules::binding::hf_conv1d_linear_from_source(
            weights, source, prefix + ".ffn_down", assets::TensorStorageType::F32, wnet_ffn, proj_dim, true);
    }
    out_norm = modules::binding::norm_from_source(weights, source, output_norm, proj_dim);
    if (architecture == Architecture::Phonon) {
        trunk_norm_scale =
            weights.load_f32_tensor(source, "dec.trunk.norm.weight", {proj_dim}).tensor;
        trunk_norm_bias = weights.load_f32_tensor(source, "dec.trunk.norm.bias", {proj_dim}).tensor;
        // InstanceNorm eps, as a graph constant.
        trunk_eps = weights.make_f32(core::TensorShape::from_dims({1}), std::vector<float>{1.0e-5F});
    }
    duration = modules::binding::hf_conv1d_linear_from_source(
        weights, source, "ts.dur", assets::TensorStorageType::F32, proj_dim, architecture == Architecture::Phonon ? 1 : dur_bins,
        architecture != Architecture::Phonon);
    if (architecture == Architecture::Phonon) dur_bias = source.require_f32("ts.dur.bias", {1}).front();
    if (architecture != Architecture::HeartV2G) {
        lstm = bind_lstm(weights, source, "dec.lstm", proj_dim, lstm_hidden);
        const std::vector<float> zeros(lstm_hidden, 0.0F);
        zero_hidden = weights.make_f32(core::TensorShape::from_dims({1, lstm_hidden}), zeros);
        zero_cell = zero_hidden;
    }
    weights.upload();
}

DecoderWeights::DecoderWeights(const ModelAssets & model, const core::ExecutionContext & execution)
    : architecture(model.architecture),
      weights(execution.backend(), execution.backend_type(), "mesm_tts.decoder.weights", 32 * 1024 * 1024) {
    const auto & source = *model.weights;
    if (architecture == Architecture::HeartV2G) {
        // v2g replaces the InstanceNorm front with a gfront 1x1 over the
        // 259-channel frame-expansion concat [hidden | 3 scalars | mean];
        // the in-dimension is the middle axis whichever way the shape is
        // stored, and the remaining widths come from 1-D bias tensors.
        const auto front_shape = source.require_metadata("dec.gfront.weight").shape;
        if (front_shape.size() != 3 || (front_shape[1] - 3) % 2 != 0)
            throw std::invalid_argument("mesm-tts decoder: unexpected dec.gfront shape");
        hidden_channels = (front_shape[1] - 3) / 2;
        up_channels = source.require_metadata("dec.gfront.bias").shape[0];
        up_out = source.require_metadata("dec.gup.res0.bias").shape[0];
        gup_ffn = static_cast<int>(source.require_metadata("dec.gup.up0.bias").shape[0]);
    } else {
        const auto conv1 = source.require_metadata("dec.trunk.conv1.weight").shape;
        if (conv1.size() != 3)
            throw std::invalid_argument("mesm-tts decoder: unexpected dec.trunk.conv1 shape");
        hidden_channels = conv1[1];
        up_channels = architecture == Architecture::Phonon ? hidden_channels :
            source.require_metadata("dec.trunk.conv1.bias").shape[0];
        up_out = architecture == Architecture::Phonon ? source.require_metadata("dec.up.skip.weight").shape[0] :
            source.require_metadata("dec.up.res0.conv1.bias").shape[0];
    }
    auto f32 = [&](const std::string & name, std::initializer_list<int64_t> shape) {
        return weights.load_f32_tensor(source, name, std::vector<int64_t>(shape)).tensor;
    };
    auto norm = [&](const std::string & prefix, int64_t channels) {
        return modules::binding::norm_from_source(weights, source, prefix, channels);
    };
    // Pointwise kernels already have contiguous [out, in] rows.
    const auto pw = [&](const std::string & name, int64_t in, int64_t out, bool bias = false) {
        modules::LinearWeights result;
        const auto flat = source.require_f32(name + ".weight", {out, in, 1});
        result.weight = weights.make_f32(core::TensorShape::from_dims({out, in}), flat);
        if (bias) result.bias = weights.load_f32_tensor(source, name + ".bias", {out});
        return result;
    };
    const auto linear = [&](const std::string & name, int64_t in, int64_t out) {
        return modules::binding::hf_conv1d_linear_from_source(
            weights, source, name, assets::TensorStorageType::F32, in, out, true);
    };
    const auto temporal = [&](const std::string & name, int64_t in, int64_t out, int64_t taps = 3) {
        return modules::binding::conv1d_from_source(
            weights, source, name, assets::TensorStorageType::F32, out, in, taps, true);
    };
    // The stride-two transposed convolution needs contiguous channel vectors for each phase.
    const auto deconv = [&](const std::string & name, int64_t channels) {
        const auto kernel = source.require_f32(name + ".weight", {channels, 1, 3});
        std::vector<float> phases(kernel.size());
        for (int64_t c = 0; c < channels; ++c)
            for (int k = 0; k < 3; ++k) phases[k * channels + c] = kernel[c * 3 + k];
        return weights.make_f32(core::TensorShape::from_dims({3, channels}), std::move(phases));
    };
    // Static AdaIN-style (1, C) scale/bias become (C, 1) channel broadcasts.
    const auto affine = [&](const std::string & prefix, int64_t channels) {
        auto one_d = [&](const std::string & suffix) {
            // The export keeps AdaIN operands as (1, C, 1) broadcast constants.
            const auto values = source.require_f32(prefix + "." + suffix, {1, channels, 1});
            // make_f32 reverses the logical shape, so {1, C} stores raw (C, 1).
            return weights.make_f32(core::TensorShape::from_dims({1, channels}), values);
        };
        return modules::ChannelAffineWeights{one_d("scale"), one_d("bias")};
    };

    const auto bind_head = [&](int64_t input, int64_t width, int64_t hidden, int64_t output,
                               const std::string & block_norm) {
        head.embed = temporal("head.in_conv", input, width, 7);
        head.input_norm = norm("head.blocks.0.norm1", width);
        head.blocks.resize(model.head_blocks);
        for (size_t i = 0; i < head.blocks.size(); ++i) {
            auto & block = head.blocks[i];
            const auto prefix = "head.blocks." + std::to_string(i);
            block.depthwise = modules::binding::depthwise_conv1d_from_source(
                weights, source, prefix + ".dw", assets::TensorStorageType::F32, width, 7, true);
            block.norm = norm(prefix + (i == 0 ? ".norm2" : block_norm), width);
            block.expansion = linear(prefix + ".pw1", width, hidden);
            block.projection = linear(prefix + ".pw2", hidden, width);
            block.gamma = weights.load_f32_tensor(source, prefix + ".gamma", {width});
        }
        head.final_norm = norm("head.norm", width);
        head.head = linear("head.out", width, output);
    };

    const bool phonon = architecture == Architecture::Phonon;
    const bool normalized = architecture != Architecture::HeartV2G;
    if (normalized) {
        front_conv1 = temporal("dec.trunk.conv1", up_channels, up_channels);
        front_conv2 = temporal("dec.trunk.conv2", up_channels, up_channels);
        front_norm2 = norm("dec.trunk.norm2", up_channels);
        if (!phonon) front_norm1 = norm("dec.trunk.norm", up_channels);
        up_skip = pw("dec.up.skip", up_channels, up_out);
        up_pre_norm = norm("dec.up.pre_norm", up_channels);
        up_conv_in = temporal("dec.up.conv_in", up_channels, up_out);
        up_deconv = deconv("dec.up.deconv", up_channels);
        up_deconv_bias = f32("dec.up.deconv.bias", {up_channels});
        for (size_t i = 0; i < up_res.size(); ++i) {
            const auto n = std::to_string(i + 1);
            up_res[i].norm = norm("dec.up.res0.norm" + n, up_out);
            up_res[i].conv = temporal("dec.up.res0.conv" + n, up_out, up_out);
        }
    }
    scalar0_proj = pw("dec.scalar0.proj", up_out, 1, true);
    scalar1_proj = pw("dec.scalar1.proj", up_out, 1, true);
    eps = weights.make_f32(core::TensorShape::from_dims({1}), {kEps});
    gain = weights.make_f32(core::TensorShape::from_dims({1}), {kScalarGain});
    // make_f32 stores the row-major logical shape, so the raw layout is (C, 1).
    zero_up = weights.make_f32(core::TensorShape::from_dims({1, up_channels}),
                                 std::vector<float>(up_channels, 0.0F));

    const auto bind_block = [&](const std::string & prefix, int64_t in, int64_t out) {
        ResidualWeights block;
        block.skip = pw(prefix + ".pw", in, out);
        block.conv1 = temporal(prefix + ".conv1", in, out);
        block.conv2 = temporal(prefix + ".conv2", out, out);
        block.affine1 = affine(prefix + ".affine", in);
        if (normalized) {
            block.norm1 = norm(prefix + ".norm", in);
            block.norm2 = norm(prefix + ".norm2", out);
            block.affine2 = affine(prefix + ".affine2", out);
        }
        return block;
    };
    if (phonon) {
        const auto content_proj = source.require_metadata("dec.content.proj.weight").shape;
        if (content_proj.size() != 2)
            throw std::invalid_argument("mesm-tts decoder: unexpected dec.content.proj shape");
        content_proj_in = content_proj[0];
        content_out = content_proj[1];
        content_hidden = source.require_metadata("dec.content_lstm.r").shape[2];
        content_concat = source.require_metadata("dec.content.conv.weight").shape[1];
        phonon_wnet_ffn = source.require_metadata("dec.wnet.0.ffn_up.weight").shape[1];
        phonon_content_proj = linear("dec.content.proj", content_proj_in, content_out);
        phonon_content_conv = pw("dec.content.conv", content_concat, hidden_channels, true);
        phonon_content_lstm = bind_lstm(weights, source, "dec.content_lstm", hidden_channels, content_hidden);
        const std::vector<float> zeros(static_cast<size_t>(content_hidden), 0.0F);
        phonon_zero_hidden =
            weights.make_f32(core::TensorShape::from_dims({1, content_hidden}), zeros);
        for (int block = 0; block < 4; ++block) {
            const auto prefix = "dec.wnet." + std::to_string(block);
            phonon_wnet_dw[static_cast<size_t>(block)] = modules::binding::depthwise_conv1d_from_source(
                weights, source, prefix + ".dw", assets::TensorStorageType::F32, hidden_channels, 5, true);
            phonon_wnet_norm[static_cast<size_t>(block)] = norm(prefix + ".norm", hidden_channels);
            phonon_wnet_up[static_cast<size_t>(block)] = linear(prefix + ".ffn_up", hidden_channels, phonon_wnet_ffn);
            phonon_wnet_down[static_cast<size_t>(block)] =
                linear(prefix + ".ffn_down", phonon_wnet_ffn, hidden_channels);
        }
        phonon_wnet_out_norm = norm("dec.wnet.out_norm", hidden_channels);
        // Trunk: two 1x1 projections of the wnet output, the summary, the
        // stride-2 scalar smoothings, the 66/322-channel residual blocks and
        // the deconv up-block; widths all come from the weight shapes.
        const auto pw_shape = [&](const char * name) { return source.require_metadata(name).shape; };
        src_out = pw_shape("dec.src_proj.0.weight")[0];
        summary_ch = pw_shape("dec.src_summary.weight")[0];
        trunk_input = pw_shape("dec.in.pw.weight")[1];
        trunk_channels_out = pw_shape("dec.in.pw.weight")[0];
        concat_channels = pw_shape("dec.blocks.0.pw.weight")[1];
        head_input_channels = pw_shape("dec.blocks.3.pw.weight")[0];
        phonon_src0 = pw("dec.src_proj.0", hidden_channels, src_out, true);
        phonon_src1 = pw("dec.src_proj.1", hidden_channels, src_out, true);
        phonon_summary = pw("dec.src_summary", 2 * src_out, summary_ch, true);
        phonon_smooth0 = weights.load_f32_tensor(source, "dec.scalar0.smooth.weight", {1, 1, 3});
        phonon_smooth0_bias = f32("dec.scalar0.smooth.bias", {1});
        phonon_smooth1 = weights.load_f32_tensor(source, "dec.scalar1.smooth.weight", {1, 1, 3});
        phonon_smooth1_bias = f32("dec.scalar1.smooth.bias", {1});
        initial = bind_block("dec.in", trunk_input, trunk_channels_out);
        const auto width = pw_shape("head.in_conv.weight")[0];
        bind_head(head_input_channels, width, pw_shape("head.blocks.0.pw1.weight")[1], 962, ".norm");
        head_scalar = linear("head.scalar_proj", width, 96);
        // Scalar-head constants: the log gate's clip floor, its divisor, the
        // mean divisor and the linear-phase encoding's constants.
        clip10 = weights.make_f32(core::TensorShape::from_dims({1}), {10.0F});
        div180 = weights.make_f32(core::TensorShape::from_dims({1}), {180.0F});
        div8 = weights.make_f32(core::TensorShape::from_dims({1}), {8.0F});
        phase300 = weights.make_f32(core::TensorShape::from_dims({1}), {300.0F});
        phase960 = weights.make_f32(core::TensorShape::from_dims({1}), {960.0F});
        phase1920 = weights.make_f32(core::TensorShape::from_dims({1}), {1920.0F});
    } else {
        src = pw("dec.src_conv", kFeatures, narrow_width, true);
        scalar0_down = weights.load_f32_tensor(source, "dec.scalar0.down.weight", {1, 1, 3}).tensor;
        scalar0_down_bias = f32("dec.scalar0.down.bias", {1});
        scalar1_down = weights.load_f32_tensor(source, "dec.scalar1.down.weight", {1, 1, 3}).tensor;
        scalar1_down_bias = f32("dec.scalar1.down.bias", {1});
        concat_channels = trunk_channels;
        trunk_channels_out = trunk_width;
        trunk_input = trunk_input_channels;
        head_input_channels = narrow_width;
        initial.affine1 = affine("dec.in_affine", trunk_input);
        initial.skip = pw("dec.init.pw", trunk_input, trunk_channels_out);
        initial.conv1 = temporal("dec.init.conv1", trunk_input, trunk_channels_out);
        initial.conv2 = temporal("dec.init.conv2", trunk_channels_out, trunk_channels_out);
        if (normalized) {
            initial.norm1 = norm("dec.in_norm", trunk_input);
            initial.norm2 = norm("dec.init.norm", trunk_channels_out);
            initial.affine2 = affine("dec.init_affine", trunk_channels_out);
        }
        bind_head(head_input_channels, 160, 480, 642, ".norm1");
    }
    for (size_t i = 0; i < blocks.size(); ++i)
        blocks[i] = bind_block("dec.blocks." + std::to_string(i), concat_channels, trunk_channels_out);
    wide = bind_block("dec.blocks.3", concat_channels, head_input_channels);
    trunk_deconv = deconv("dec.blocks.3.deconv", concat_channels);
    trunk_deconv_bias = f32("dec.blocks.3.deconv.bias", {concat_channels});
    zero_wide = weights.make_f32(core::TensorShape::from_dims({1, concat_channels}), std::vector<float>(concat_channels));
    if (architecture == Architecture::HeartV2G) {
        // v2g replaces the InstanceNorm front and the two-path v2f up stage
        // with a gfront 1x1 plus the gup bottleneck/mid/upsample stack.
        gfront = pw("dec.gfront", 2 * hidden_channels + 3, up_channels, true);
        for (int block = 0; block < 4; ++block) {
            const auto n = std::to_string(block);
            gup_dw[static_cast<size_t>(block)] = modules::binding::depthwise_conv1d_from_source(
                weights, source, "dec.gup.dw" + n, assets::TensorStorageType::F32, up_channels, 3, true);
            gup_norm[static_cast<size_t>(block)] = norm("dec.gup.norm" + n, up_channels);
            gup_up[static_cast<size_t>(block)] = linear("dec.gup.up" + n, up_channels, gup_ffn);
            gup_down[static_cast<size_t>(block)] = linear("dec.gup.down" + n, gup_ffn, up_channels);
        }
        for (size_t i = 0; i < gup_mid.size(); ++i) {
            const auto prefix = "dec.gup.mid" + std::to_string(i);
            gup_mid[i].norm = norm(prefix + ".norm", up_channels);
            gup_mid[i].conv = temporal(prefix + ".conv", up_channels, up_channels);
        }
        up_pre_norm = norm("dec.gup.pre_norm", up_channels);
        up_skip = pw("dec.gup.pre", up_channels, up_out);
        up_deconv = deconv("dec.gup.deconv", up_channels);
        up_deconv_bias = f32("dec.gup.deconv.bias", {up_channels});
        up_conv_in = temporal("dec.gup.conv1", up_channels, up_out);
        for (size_t i = 0; i < up_res.size(); ++i) {
            const auto prefix = "dec.gup.res" + std::to_string(i);
            up_res[i].norm = norm(i == 0 ? "dec.gup.cnorm" :
                "dec.gup.res" + std::to_string(i - 1) + ".norm", up_out);
            up_res[i].conv = temporal(prefix, up_out, up_out);
        }
    }
    weights.upload();
}

}  // namespace engine::community_models::mesm_tts
