#include "engine/community_models/mesm_tts/decoder.h"

#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/conv_modules.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/recurrent_modules.h"
#include "engine/framework/modules/weight_binding.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace engine::community_models::mesm_tts {
namespace {

// Architecture constants shared by every Heart variant. The trunk/front widths
// (kHidden, up_channels, up_out) differ between v2f and v2f_lite and are
// inferred from the weight shapes in the Impl constructor.
constexpr int64_t kFeatures = 512;
constexpr int trunk_channels = 194, trunk_input_channels = 514, trunk_width = 128, narrow_width = 64;
constexpr int head_dim = 160, head_hidden = 480, head_blocks = 4;
// Export scalars: 1/sqrt(2) residual damping, the scalar1 head gain, norm epsilons.
constexpr float kDamp = 0.70710677F, kScalarGain = 100.0F, kEps = 1.0e-5F;

void finite(const std::vector<float> & values) {
    if (!std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); }))
        throw std::invalid_argument("mesm-tts decoder produced nonfinite values");
}

// Packs an ONNX [out, in, 7] kernel as [out, tap*in + channel] for im2col matmul.
std::vector<float> pack_conv7(const engine::assets::TensorSource & source, const std::string & name,
                              int64_t in, int64_t out) {
    const auto onnx = source.require_f32(name, {out, in, 7});
    std::vector<float> packed(static_cast<size_t>(out) * 7 * in);
    for (int64_t o = 0; o < out; ++o)
        for (int64_t k = 0; k < 7; ++k)
            for (int64_t c = 0; c < in; ++c)
                packed[static_cast<size_t>(o) * 7 * in + k * in + c] = onnx[static_cast<size_t>(o) * in * 7 + c * 7 + k];
    return packed;
}

}  // namespace

class Decoder::Impl {
  public:
    Impl(const assets::TensorSource & source, const core::ExecutionContext & execution, bool retain_traces)
        : weights_(execution.backend(), execution.backend_type(), "mesm_tts.decoder.weights", 32 * 1024 * 1024),
          graph_(execution, {"mesm_tts.decoder", 32 * 1024 * 1024, 65536}) {
        retain_traces_ = retain_traces;
        v2g_ = source.has_tensor("dec.gfront.weight");
        phonon_ = source.has_tensor("dec.content.conv.weight");
        // Infer the variant widths from unambiguous weight shapes; the loads
        // below then validate every tensor against them.
        if (v2g_) {
            // v2g replaces the InstanceNorm front with a gfront 1x1 over the
            // 259-channel frame-expansion concat [hidden | 3 scalars | mean];
            // the in-dimension is the middle axis whichever way the shape is
            // stored, and the remaining widths come from 1-D bias tensors.
            const auto gfront = source.require_metadata("dec.gfront.weight").shape;
            if (gfront.size() != 3 || (gfront[1] - 3) % 2 != 0)
                throw std::invalid_argument("mesm-tts decoder: unexpected dec.gfront shape");
            kHidden = (gfront[1] - 3) / 2;
            up_channels = source.require_metadata("dec.gfront.bias").shape[0];
            up_out = source.require_metadata("dec.gup.res0.bias").shape[0];
            gup_ffn = static_cast<int>(source.require_metadata("dec.gup.up0.bias").shape[0]);
        } else {
            const auto conv1 = source.require_metadata("dec.trunk.conv1.weight").shape;
            if (conv1.size() != 3)
                throw std::invalid_argument("mesm-tts decoder: unexpected dec.trunk.conv1 shape");
            kHidden = conv1[1];
            up_channels = source.require_metadata("dec.trunk.conv1.bias").shape[0];
            up_out = source.require_metadata("dec.up.res0.conv1.bias").shape[0];
        }
        auto f32 = [&](const std::string & name, std::initializer_list<int64_t> shape) {
            return weights_.load_f32_tensor(source, name, std::vector<int64_t>(shape)).tensor;
        };
        auto norm = [&](const std::string & prefix, int64_t channels) {
            return modules::binding::norm_from_source(weights_, source, prefix, channels);
        };
        // 1x1 convolutions: [out, in, 1] is already [out, in] row-major. Only
        // src_conv carries a bias; the trunk pointwise convolutions do not.
        const auto pw = [&](const std::string & name, int64_t in, int64_t out, bool bias = false) {
            modules::LinearWeights weights;
            const auto flat = source.require_f32(name + ".weight", {out, in, 1});
            weights.weight = weights_.make_f32(core::TensorShape::from_dims({out, in}), flat);
            if (bias) weights.bias = weights_.load_f32_tensor(source, name + ".bias", {out});
            return weights;
        };
        // MatMul-derived weights arrive in ONNX [in, out] order; transpose to [out, in].
        const auto linear = [&](const std::string & name, int64_t in, int64_t out) {
            modules::LinearWeights weights;
            const auto onnx = source.require_f32(name + ".weight", {in, out});
            std::vector<float> weight(static_cast<size_t>(in) * out);
            for (int64_t i = 0; i < in; ++i)
                for (int64_t o = 0; o < out; ++o)
                    weight[static_cast<size_t>(o) * in + i] = onnx[static_cast<size_t>(i) * out + o];
            weights.weight = weights_.make_f32(core::TensorShape::from_dims({out, in}), std::move(weight));
            weights.bias = weights_.load_f32_tensor(source, name + ".bias", {out});
            return weights;
        };
        // 3x3 convolutions packed as [out, tap*in + channel] for one im2col matmul.
        const auto conv3 = [&](const std::string & name, int64_t in, int64_t out) {
            const auto onnx = source.require_f32(name + ".weight", {out, in, 3});
            std::vector<float> packed(static_cast<size_t>(out) * 3 * in);
            for (int64_t o = 0; o < out; ++o)
                for (int64_t k = 0; k < 3; ++k)
                    for (int64_t c = 0; c < in; ++c)
                        packed[static_cast<size_t>(o) * 3 * in + k * in + c] =
                            onnx[static_cast<size_t>(o) * in * 3 + c * 3 + k];
            modules::LinearWeights weights;
            weights.weight = weights_.make_f32(core::TensorShape::from_dims({out, 3 * in}), std::move(packed));
            weights.bias = weights_.load_f32_tensor(source, name + ".bias", {out});
            return weights;
        };
        // Depthwise kernels transposed to [kernel, channels] so one tap is contiguous.
        const auto dw = [&](const std::string & name, int64_t kernel, int64_t channels) {
            const auto onnx = source.require_f32(name + ".weight", {channels, 1, kernel});
            std::vector<float> cols(static_cast<size_t>(kernel) * channels);
            for (int64_t c = 0; c < channels; ++c)
                for (int64_t k = 0; k < kernel; ++k)
                    cols[static_cast<size_t>(k) * channels + c] = onnx[static_cast<size_t>(c) * kernel + k];
            return weights_.make_f32(core::TensorShape::from_dims({kernel, channels}), std::move(cols));
        };
        // The 7-wide input projection packed as [out, tap*in + channel] for im2col matmul.
        const auto conv7 = [&](const std::string & name, int64_t in, int64_t out) {
            const auto onnx = source.require_f32(name + ".weight", {out, in, 7});
            std::vector<float> packed(static_cast<size_t>(out) * 7 * in);
            for (int64_t o = 0; o < out; ++o)
                for (int64_t k = 0; k < 7; ++k)
                    for (int64_t c = 0; c < in; ++c)
                        packed[static_cast<size_t>(o) * 7 * in + k * in + c] =
                            onnx[static_cast<size_t>(o) * in * 7 + c * 7 + k];
            return weights_.make_f32(core::TensorShape::from_dims({out, 7 * in}), std::move(packed));
        };
        // Static AdaIN-style (1, C) scale/bias become (C, 1) channel broadcasts.
        const auto affine = [&](const std::string & prefix, int64_t channels) {
            auto one_d = [&](const std::string & suffix) {
                // The export keeps AdaIN operands as (1, C, 1) broadcast constants.
                const auto values = source.require_f32(prefix + "." + suffix, {1, channels, 1});
                // make_f32 reverses the logical shape, so {1, C} stores raw (C, 1).
                return weights_.make_f32(core::TensorShape::from_dims({1, channels}), values);
            };
            return std::pair<core::TensorValue, core::TensorValue>{one_d("scale"), one_d("bias")};
        };

        // The Phonon voices share the front/up primitive family (and the
        // semantic names) with v2f but not its trunk or head; their weights are
        // loaded below and the Heart-shared loads are skipped entirely.
        phonon_ = source.has_tensor("dec.content.conv.weight");
        if (phonon_) {
            const auto conv1 = source.require_metadata("dec.trunk.conv1.weight").shape;
            if (conv1.size() != 3)
                throw std::invalid_argument("mesm-tts decoder: unexpected dec.trunk.conv1 shape");
            kHidden = conv1[1];
            up_out = source.require_metadata("dec.up.skip.weight").shape[0];
            const auto content_proj = source.require_metadata("dec.content.proj.weight").shape;
            if (content_proj.size() != 2)
                throw std::invalid_argument("mesm-tts decoder: unexpected dec.content.proj shape");
            content_proj_in = content_proj[0];
            content_out = content_proj[1];
            content_hidden = source.require_metadata("dec.content_lstm.r").shape[2];
            content_concat = source.require_metadata("dec.content.conv.weight").shape[1];
            phonon_wnet_ffn = source.require_metadata("dec.wnet.0.ffn_up.weight").shape[1];
            phonon_front_conv1_ = conv3("dec.trunk.conv1", kHidden, kHidden);
            phonon_front_conv2_ = conv3("dec.trunk.conv2", kHidden, kHidden);
            phonon_front_norm_ = norm("dec.trunk.norm2", kHidden);
            phonon_up_skip_ = pw("dec.up.skip", kHidden, up_out);
            phonon_up_pre_norm_ = norm("dec.up.pre_norm", kHidden);
            phonon_up_deconv_ = dw("dec.up.deconv", 3, kHidden);
            phonon_up_deconv_bias_ = f32("dec.up.deconv.bias", {kHidden});
            phonon_up_conv_in_ = conv3("dec.up.conv_in", kHidden, up_out);
            for (int i = 0; i < 3; ++i) {
                phonon_up_res_norms_[static_cast<size_t>(i)] =
                    norm("dec.up.res0.norm" + std::to_string(i + 1), up_out);
                phonon_up_res_convs_[static_cast<size_t>(i)] =
                    conv3("dec.up.res0.conv" + std::to_string(i + 1), up_out, up_out);
            }
            phonon_scalar0_proj_ = pw("dec.scalar0.proj", up_out, 1, true);
            phonon_scalar1_proj_ = pw("dec.scalar1.proj", up_out, 1, true);
            phonon_content_proj_ = linear("dec.content.proj", content_proj_in, content_out);
            phonon_content_conv_ = pw("dec.content.conv", content_concat, kHidden, true);
            // dec.content_lstm mirrors the text-side length regulator: [2, 4h, in]
            // gates, [2, 4h, h] recurrent, [2, 8h] biases (ih then hh), with the
            // export's i,o,f,g gate order remapped to the cells' i,f,g,o.
            {
                const auto lw = source.require_f32("dec.content_lstm.w", {2, 4 * content_hidden, kHidden});
                const auto lr = source.require_f32("dec.content_lstm.r", {2, 4 * content_hidden, content_hidden});
                const auto lb = source.require_f32("dec.content_lstm.b", {2, 8 * content_hidden});
                const std::array<int, 4> gate_order{0, 2, 3, 1};
                auto cell = [&](int direction) {
                    modules::LSTMCellWeights cell_weights;
                    const auto wbase = static_cast<size_t>(direction) * 4 * content_hidden * kHidden;
                    const auto rbase = static_cast<size_t>(direction) * 4 * content_hidden * content_hidden;
                    const auto bbase = static_cast<size_t>(direction) * 8 * content_hidden;
                    const auto reorder = [&](const float * src, int64_t rows, int64_t cols) {
                        std::vector<float> dst(static_cast<size_t>(4) * rows * cols);
                        for (int gate = 0; gate < 4; ++gate)
                            for (int64_t row = 0; row < rows; ++row)
                                for (int64_t col = 0; col < cols; ++col)
                                    dst[static_cast<size_t>(gate * rows + row) * cols + col] =
                                        src[(static_cast<size_t>(gate_order[static_cast<size_t>(gate)]) * rows +
                                             row) *
                                                cols +
                                            col];
                        return dst;
                    };
                    cell_weights.weight_ih = weights_.make_f32(
                        core::TensorShape::from_dims({4 * content_hidden, kHidden}),
                        reorder(lw.data() + wbase, content_hidden, kHidden));
                    cell_weights.weight_hh = weights_.make_f32(
                        core::TensorShape::from_dims({4 * content_hidden, content_hidden}),
                        reorder(lr.data() + rbase, content_hidden, content_hidden));
                    const auto reorder_bias = [&](const float * src) {
                        std::vector<float> dst(4 * content_hidden);
                        for (int gate = 0; gate < 4; ++gate)
                            for (int64_t row = 0; row < content_hidden; ++row)
                                dst[static_cast<size_t>(gate * content_hidden + row)] =
                                    src[static_cast<size_t>(gate_order[static_cast<size_t>(gate)]) * content_hidden +
                                        row];
                        return dst;
                    };
                    cell_weights.bias_ih = weights_.make_f32(core::TensorShape::from_dims({4 * content_hidden}),
                        reorder_bias(lb.data() + bbase));
                    cell_weights.bias_hh = weights_.make_f32(core::TensorShape::from_dims({4 * content_hidden}),
                        reorder_bias(lb.data() + bbase + 4 * content_hidden));
                    return cell_weights;
                };
                phonon_content_lstm_.forward = cell(0);
                phonon_content_lstm_.reverse = cell(1);
            }
            const std::vector<float> zeros(static_cast<size_t>(content_hidden), 0.0F);
            phonon_zero_hidden_ =
                weights_.make_f32(core::TensorShape::from_dims({1, content_hidden}), zeros);
            for (int block = 0; block < 4; ++block) {
                const auto prefix = "dec.wnet." + std::to_string(block);
                phonon_wnet_dw_[static_cast<size_t>(block)] = dw(prefix + ".dw", 5, kHidden);
                phonon_wnet_dw_bias_[static_cast<size_t>(block)] = f32(prefix + ".dw.bias", {kHidden});
                phonon_wnet_norm_[static_cast<size_t>(block)] = norm(prefix + ".norm", kHidden);
                phonon_wnet_up_[static_cast<size_t>(block)] = linear(prefix + ".ffn_up", kHidden, phonon_wnet_ffn);
                phonon_wnet_down_[static_cast<size_t>(block)] =
                    linear(prefix + ".ffn_down", phonon_wnet_ffn, kHidden);
            }
            phonon_wnet_out_norm_ = norm("dec.wnet.out_norm", kHidden);
            // Trunk: two 1x1 projections of the wnet output, the summary, the
            // stride-2 scalar smoothings, the 66/322-channel residual blocks and
            // the deconv up-block; widths all come from the weight shapes.
            const auto pw_shape = [&](const char * name) { return source.require_metadata(name).shape; };
            src_out = pw_shape("dec.src_proj.0.weight")[0];
            summary_ch = pw_shape("dec.src_summary.weight")[0];
            in_w = pw_shape("dec.in.pw.weight")[1];
            trunk_w = pw_shape("dec.in.pw.weight")[0];
            concat_w = pw_shape("dec.blocks.0.pw.weight")[1];
            up_ch = pw_shape("dec.blocks.3.pw.weight")[0];
            phonon_src0_ = pw("dec.src_proj.0", kHidden, src_out, true);
            phonon_src1_ = pw("dec.src_proj.1", kHidden, src_out, true);
            phonon_summary_ = pw("dec.src_summary", 2 * src_out, summary_ch, true);
            phonon_smooth0_ = weights_.load_f32_tensor(source, "dec.scalar0.smooth.weight", {1, 1, 3});
            phonon_smooth0_bias_ = f32("dec.scalar0.smooth.bias", {1});
            phonon_smooth1_ = weights_.load_f32_tensor(source, "dec.scalar1.smooth.weight", {1, 1, 3});
            phonon_smooth1_bias_ = f32("dec.scalar1.smooth.bias", {1});
            phonon_in_pw_ = pw("dec.in.pw", in_w, trunk_w);
            phonon_in_norm_ = norm("dec.in.norm", in_w);
            phonon_in_affine_ = affine("dec.in.affine", in_w);
            phonon_in_conv1_ = conv3("dec.in.conv1", in_w, trunk_w);
            phonon_in_norm2_ = norm("dec.in.norm2", trunk_w);
            phonon_in_affine2_ = affine("dec.in.affine2", trunk_w);
            phonon_in_conv2_ = conv3("dec.in.conv2", trunk_w, trunk_w);
            for (int block = 0; block < 3; ++block) {
                const auto prefix = "dec.blocks." + std::to_string(block);
                phonon_block_pw_[static_cast<size_t>(block)] = pw(prefix + ".pw", concat_w, trunk_w);
                phonon_block_norm_[static_cast<size_t>(block)] = norm(prefix + ".norm", concat_w);
                phonon_block_affine_[static_cast<size_t>(block)] = affine(prefix + ".affine", concat_w);
                phonon_block_conv1_[static_cast<size_t>(block)] = conv3(prefix + ".conv1", concat_w, trunk_w);
                phonon_block_norm2_[static_cast<size_t>(block)] = norm(prefix + ".norm2", trunk_w);
                phonon_block_affine2_[static_cast<size_t>(block)] = affine(prefix + ".affine2", trunk_w);
                phonon_block_conv2_[static_cast<size_t>(block)] = conv3(prefix + ".conv2", trunk_w, trunk_w);
            }
            phonon_up_pw_ = pw("dec.blocks.3.pw", concat_w, up_ch);
            phonon_up_norm_ = norm("dec.blocks.3.norm", concat_w);
            phonon_up_affine_ = affine("dec.blocks.3.affine", concat_w);
            phonon_trunk_deconv_ = dw("dec.blocks.3.deconv", 3, concat_w);
            phonon_trunk_deconv_bias_ = f32("dec.blocks.3.deconv.bias", {concat_w});
            phonon_up_conv1_ = conv3("dec.blocks.3.conv1", concat_w, up_ch);
            phonon_up_norm2_ = norm("dec.blocks.3.norm2", up_ch);
            phonon_up_affine2_ = affine("dec.blocks.3.affine2", up_ch);
            phonon_up_conv2_ = conv3("dec.blocks.3.conv2", up_ch, up_ch);
            phonon_zero_wide_ = weights_.make_f32(core::TensorShape::from_dims({1, concat_w}),
                                                  std::vector<float>(static_cast<size_t>(concat_w), 0.0F));
            // Head: ConvNeXt blocks (four at 160 channels, six at 256 for edwin),
            // a final norm and the two projections -- head.out feeds the carved
            // vocoder, scalar_proj modulates its content noise.
            while (phonon_head_blocks < 8 && source.has_tensor("head.blocks." + std::to_string(phonon_head_blocks) +
                                                              ".dw.weight"))
                ++phonon_head_blocks;
            phonon_head_dim = pw_shape("head.in_conv.weight")[0];
            phonon_head_ffn = pw_shape("head.blocks.0.pw1.weight")[1];
            head_out_dim = pw_shape("head.out.weight")[1];
            head_scalar_dim = pw_shape("head.scalar_proj.weight")[1];
            phonon_head_in_ = weights_.make_f32(core::TensorShape::from_dims({phonon_head_dim, 7 * up_ch}),
                                                pack_conv7(source, "head.in_conv.weight", up_ch, phonon_head_dim));
            phonon_head_in_bias_ = f32("head.in_conv.bias", {phonon_head_dim});
            phonon_head_pre_norm_ = norm("head.blocks.0.norm1", phonon_head_dim);
            for (int block = 0; block < phonon_head_blocks; ++block) {
                const auto prefix = "head.blocks." + std::to_string(block);
                phonon_head_dw_[static_cast<size_t>(block)] = dw(prefix + ".dw", 7, phonon_head_dim);
                phonon_head_dw_bias_[static_cast<size_t>(block)] = f32(prefix + ".dw.bias", {phonon_head_dim});
                // Block 0 keeps a post-convolution norm2; later blocks a single norm.
                phonon_head_norms_[static_cast<size_t>(block)] =
                    norm(prefix + (block == 0 ? ".norm2" : ".norm"), phonon_head_dim);
                phonon_head_pw1_[static_cast<size_t>(block)] = linear(prefix + ".pw1", phonon_head_dim,
                                                                      phonon_head_ffn);
                phonon_head_pw2_[static_cast<size_t>(block)] = linear(prefix + ".pw2", phonon_head_ffn,
                                                                      phonon_head_dim);
                phonon_head_gamma_[static_cast<size_t>(block)] = weights_.make_f32(
                    core::TensorShape::from_dims({1, phonon_head_dim}),
                    source.require_f32(prefix + ".gamma", {phonon_head_dim}));
            }
            phonon_head_norm_ = norm("head.norm", phonon_head_dim);
            phonon_head_out_ = linear("head.out", phonon_head_dim, head_out_dim);
            phonon_head_scalar_ = linear("head.scalar_proj", phonon_head_dim, head_scalar_dim);
            // Scalar-head constants: the log gate's clip floor, its divisor, the
            // mean divisor and the linear-phase encoding's constants.
            clip10_ = weights_.make_f32(core::TensorShape::from_dims({1}), {10.0F});
            div180_ = weights_.make_f32(core::TensorShape::from_dims({1}), {180.0F});
            div8_ = weights_.make_f32(core::TensorShape::from_dims({1}), {8.0F});
            phase300_ = weights_.make_f32(core::TensorShape::from_dims({1}), {300.0F});
            phase960_ = weights_.make_f32(core::TensorShape::from_dims({1}), {960.0F});
            phase1920_ = weights_.make_f32(core::TensorShape::from_dims({1}), {1920.0F});
            damp_ = weights_.make_f32(core::TensorShape::from_dims({1}), {kDamp});
            gain_ = weights_.make_f32(core::TensorShape::from_dims({1}), {kScalarGain});
            eps_ = weights_.make_f32(core::TensorShape::from_dims({1}), {kEps});
            phonon_zero_up_ = weights_.make_f32(core::TensorShape::from_dims({1, kHidden}),
                                                std::vector<float>(static_cast<size_t>(kHidden), 0.0F));
            weights_.upload();
            return;
        }
        // Weights shared by every Heart variant: the source summary conv, the
        // two scalar F0 heads, the norm-free trunk pointwise/conv/affine stack,
        // the ConvNeXt head and the graph constants. The variant-specific front
        // and normalization weights are loaded in the branch below.
        src_ = pw("dec.src_conv", kFeatures, narrow_width, true);
        scalar0_proj_ = pw("dec.scalar0.proj", up_out, 1, true);
        scalar1_proj_ = pw("dec.scalar1.proj", up_out, 1, true);
        scalar0_down_ = weights_.load_f32_tensor(source, "dec.scalar0.down.weight", {1, 1, 3}).tensor;
        scalar0_down_bias_ = f32("dec.scalar0.down.bias", {1});
        scalar1_down_ = weights_.load_f32_tensor(source, "dec.scalar1.down.weight", {1, 1, 3}).tensor;
        scalar1_down_bias_ = f32("dec.scalar1.down.bias", {1});
        in_affine_ = affine("dec.in_affine", trunk_input_channels);
        init_pw_ = pw("dec.init.pw", trunk_input_channels, trunk_width);
        init_conv1_ = conv3("dec.init.conv1", trunk_input_channels, trunk_width);
        init_conv2_ = conv3("dec.init.conv2", trunk_width, trunk_width);
        for (int block = 0; block < 3; ++block) {
            const auto prefix = "dec.blocks." + std::to_string(block);
            block_pw_[block] = pw(prefix + ".pw", trunk_channels, trunk_width);
            block_affine_[block] = affine(prefix + ".affine", trunk_channels);
            block_conv1_[block] = conv3(prefix + ".conv1", trunk_channels, trunk_width);
            block_conv2_[block] = conv3(prefix + ".conv2", trunk_width, trunk_width);
        }
        const std::string wide = "dec.blocks.3";
        up64_pw_ = pw(wide + ".pw", trunk_channels, narrow_width);
        up64_affine_ = affine(wide + ".affine", trunk_channels);
        up64_conv1_ = conv3(wide + ".conv1", trunk_channels, narrow_width);
        up64_conv2_ = conv3(wide + ".conv2", narrow_width, narrow_width);
        up64_deconv_ = dw(wide + ".deconv", 3, trunk_channels);
        up64_deconv_bias_ = f32(wide + ".deconv.bias", {trunk_channels});
        head_in_ = conv7("head.in_conv", narrow_width, head_dim);
        head_in_bias_ = f32("head.in_conv.bias", {head_dim});
        head_pre_norm_ = norm("head.blocks.0.norm1", head_dim);
        for (int block = 0; block < head_blocks; ++block) {
            const auto prefix = "head.blocks." + std::to_string(block);
            head_dw_[block] = dw(prefix + ".dw", 7, head_dim);
            head_dw_bias_[block] = f32(prefix + ".dw.bias", {head_dim});
            head_post_norm_[block] = block == 0 ? norm(prefix + ".norm2", head_dim)
                                                : norm(prefix + ".norm1", head_dim);
            head_pw1_[block] = linear(prefix + ".pw1", head_dim, head_hidden);
            head_pw2_[block] = linear(prefix + ".pw2", head_hidden, head_dim);
            head_gamma_[block] = weights_.make_f32(
                core::TensorShape::from_dims({1, head_dim}),
                source.require_f32(prefix + ".gamma", {head_dim}));
        }
        head_norm_ = norm("head.norm", head_dim);
        head_out_ = linear("head.out", head_dim, 2 * 321);
        damp_ = weights_.make_f32(core::TensorShape::from_dims({1}), {kDamp});
        eps_ = weights_.make_f32(core::TensorShape::from_dims({1}), {kEps});
        gain_ = weights_.make_f32(core::TensorShape::from_dims({1}), {kScalarGain});
        // make_f32 stores the row-major logical shape, so the raw layout is (C, 1).
        zero_up_ = weights_.make_f32(core::TensorShape::from_dims({1, up_channels}),
                                     std::vector<float>(up_channels, 0.0F));
        zero_wide_ = weights_.make_f32(core::TensorShape::from_dims({1, trunk_channels}),
                                       std::vector<float>(trunk_channels, 0.0F));
        if (v2g_) {
            // v2g replaces the InstanceNorm front and the two-path v2f up stage
            // with a gfront 1x1 plus the gup bottleneck/mid/upsample stack.
            gfront_ = pw("dec.gfront", 2 * kHidden + 3, up_channels, true);
            for (int block = 0; block < 4; ++block) {
                const auto n = std::to_string(block);
                gup_dw_[static_cast<size_t>(block)] = dw("dec.gup.dw" + n, 3, up_channels);
                gup_dw_bias_[static_cast<size_t>(block)] = f32("dec.gup.dw" + n + ".bias", {up_channels});
                gup_norm_[static_cast<size_t>(block)] = norm("dec.gup.norm" + n, up_channels);
                gup_up_[static_cast<size_t>(block)] = linear("dec.gup.up" + n, up_channels, gup_ffn);
                gup_down_[static_cast<size_t>(block)] = linear("dec.gup.down" + n, gup_ffn, up_channels);
            }
            gup_mid_norm_[0] = norm("dec.gup.mid0.norm", up_channels);
            gup_mid_conv_[0] = conv3("dec.gup.mid0.conv", up_channels, up_channels);
            gup_mid_norm_[1] = norm("dec.gup.mid1.norm", up_channels);
            gup_mid_conv_[1] = conv3("dec.gup.mid1.conv", up_channels, up_channels);
            gup_pre_norm_ = norm("dec.gup.pre_norm", up_channels);
            gup_pre_ = pw("dec.gup.pre", up_channels, up_out);
            gup_deconv_ = dw("dec.gup.deconv", 3, up_channels);
            gup_deconv_bias_ = f32("dec.gup.deconv.bias", {up_channels});
            gup_conv1_ = conv3("dec.gup.conv1", up_channels, up_out);
            gup_cnorm_ = norm("dec.gup.cnorm", up_out);
            gup_res_conv_[0] = conv3("dec.gup.res0", up_out, up_out);
            gup_res_norm_[0] = norm("dec.gup.res0.norm", up_out);
            gup_res_conv_[1] = conv3("dec.gup.res1", up_out, up_out);
            gup_res_norm_[1] = norm("dec.gup.res1.norm", up_out);
            gup_res_conv_[2] = conv3("dec.gup.res2", up_out, up_out);
        } else {
            // v2f/v2f_lite: InstanceNorm front, two-path up stage, trunk norms.
            front_norm1_ = norm("dec.trunk.norm", up_channels);
            front_norm2_ = norm("dec.trunk.norm2", up_channels);
            front_conv1_ = conv3("dec.trunk.conv1", up_channels, up_channels);
            front_conv2_ = conv3("dec.trunk.conv2", up_channels, up_channels);
            up_skip_ = pw("dec.up.skip", up_channels, up_out);
            up_pre_norm_ = norm("dec.up.pre_norm", up_channels);
            up_conv_in_ = conv3("dec.up.conv_in", up_channels, up_out);
            up_deconv_ = dw("dec.up.deconv", 3, up_channels);
            up_deconv_bias_ = f32("dec.up.deconv.bias", {up_channels});
            up_res_norms_[0] = norm("dec.up.res0.norm1", up_out);
            up_res_norms_[1] = norm("dec.up.res0.norm2", up_out);
            up_res_norms_[2] = norm("dec.up.res0.norm3", up_out);
            up_res_convs_[0] = conv3("dec.up.res0.conv1", up_out, up_out);
            up_res_convs_[1] = conv3("dec.up.res0.conv2", up_out, up_out);
            up_res_convs_[2] = conv3("dec.up.res0.conv3", up_out, up_out);
            in_norm_ = norm("dec.in_norm", trunk_input_channels);
            init_norm_ = norm("dec.init.norm", trunk_width);
            init_affine_ = affine("dec.init_affine", trunk_width);
            for (int block = 0; block < 3; ++block) {
                const auto prefix = "dec.blocks." + std::to_string(block);
                block_norm_[block] = norm(prefix + ".norm", trunk_channels);
                block_norm2_[block] = norm(prefix + ".norm2", trunk_width);
                block_affine2_[block] = affine(prefix + ".affine2", trunk_width);
            }
            up64_norm_ = norm(wide + ".norm", trunk_channels);
            up64_norm2_ = norm(wide + ".norm2", narrow_width);
            up64_affine2_ = affine(wide + ".affine2", narrow_width);
        }
        weights_.upload();
    }

    void reset() {
        graph_.reset();
        frames_ = 0;
    }
    size_t graph_builds() const { return builds_; }

    ggml_tensor * project(core::ModuleBuildContext & context, ggml_tensor * x,
                          const modules::LinearWeights & weights, int64_t in, int64_t out, int64_t length) const {
        return modules::LinearModule({in, out, weights.bias.has_value(), GGML_PREC_F32})
            .build(context, core::wrap_tensor(x, core::TensorShape::from_dims({1, length, in})), weights)
            .tensor;
    }

    // Same-padding 3x3 convolution as one matmul over the stacked shifted inputs.
    ggml_tensor * conv3(core::ModuleBuildContext & context, ggml_tensor * x,
                        const modules::LinearWeights & weights, int64_t in, int64_t out, int64_t length) const {
        auto * ctx = context.ggml;
        (void)out; // the packed weight fixes the output channels
        auto * padded = ggml_pad_ext(ctx, x, 0, 0, 1, 1, 0, 0, 0, 0);
        auto * stacked = ggml_cont(ctx, ggml_view_2d(ctx, padded, in, length, padded->nb[1], 0));
        for (int64_t k = 1; k < 3; ++k)
            stacked = ggml_concat(ctx, stacked,
                ggml_cont(ctx, ggml_view_2d(ctx, padded, in, length, padded->nb[1],
                             static_cast<size_t>(k) * padded->nb[1])), 0);
        auto * projected = ggml_mul_mat(ctx, weights.weight.tensor, stacked);
        return ggml_add(ctx, projected, weights.bias->tensor);
    }

    // Instance normalization over the time axis, two-pass like the export.
    ggml_tensor * inorm(core::ModuleBuildContext &, ggml_tensor * x, const modules::NormWeights & weights,
                        int64_t channels, int64_t length) const {
        auto * ctx = ctx_;
        const double inv = 1.0 / static_cast<double>(length);
        auto * mean = ggml_scale(ctx, ggml_sum_rows(ctx, ggml_cont(ctx, ggml_transpose(ctx, x))), inv);
        auto * centered = ggml_sub(ctx, x, ggml_reshape_2d(ctx, mean, channels, 1));
        auto * variance = ggml_scale(ctx, ggml_sum_rows(ctx, ggml_cont(ctx, ggml_transpose(ctx, ggml_sqr(ctx, centered)))), inv);
        auto * denom = ggml_sqrt(ctx, ggml_add(ctx, variance, eps_.tensor));
        auto * normalized = ggml_div(ctx, centered, ggml_reshape_2d(ctx, denom, channels, 1));
        return ggml_add(ctx, ggml_mul(ctx, normalized, ggml_reshape_2d(ctx, weights.weight->tensor, channels, 1)),
                        ggml_reshape_2d(ctx, weights.bias->tensor, channels, 1));
    }

    ggml_tensor * ln(core::ModuleBuildContext & context, ggml_tensor * x,
                     const modules::NormWeights & weights, int64_t length) const {
        return ln_channels(context, x, weights, head_dim, length);
    }

    // LayerNorm over an explicit channel count: the head is fixed at head_dim,
    // while the v2g gup stage runs 96- and 48-channel norms.
    ggml_tensor * ln_channels(core::ModuleBuildContext & context, ggml_tensor * x,
                              const modules::NormWeights & weights, int64_t channels, int64_t length) const {
        return modules::LayerNormModule({channels, kEps})
            .build(context, core::wrap_tensor(x, core::TensorShape::from_dims({1, length, channels})), weights)
            .tensor;
    }

    ggml_tensor * leaky(ggml_tensor * x) const { return ggml_leaky_relu(ctx_, x, 0.2F, false); }

    ggml_tensor * scale_bias(ggml_tensor * x, const std::pair<core::TensorValue, core::TensorValue> & pair) const {
        return ggml_add(ctx_, ggml_mul(ctx_, x, pair.first.tensor), pair.second.tensor);
    }

    ggml_tensor * damp(ggml_tensor * x) const { return ggml_mul(ctx_, x, damp_.tensor); }

    // Same-padding depthwise convolution over the channel axis, taps summed.
    // `dilation` spaces the taps d apart; the v2g gup bottlenecks use 1/2/4/8.
    ggml_tensor * depthwise(core::ModuleBuildContext & context, ggml_tensor * x, const core::TensorValue & columns,
                            ggml_tensor * bias, int64_t kernel, int64_t channels, int64_t length,
                            int64_t dilation = 1) const {
        auto * ctx = context.ggml;
        const int64_t pad = dilation * (kernel - 1) / 2;
        auto * padded = ggml_pad_ext(ctx, x, 0, 0, pad, pad, 0, 0, 0, 0);
        auto * out = ggml_reshape_2d(ctx, bias, channels, 1);
        for (int64_t k = 0; k < kernel; ++k) {
            auto * tap = ggml_cont(ctx, ggml_view_2d(ctx, padded, channels, length, padded->nb[1],
                                      static_cast<size_t>(k * dilation) * padded->nb[1]));
            auto * column = ggml_cont(ctx, ggml_view_2d(ctx, columns.tensor, channels, 1, columns.tensor->nb[1],
                                         static_cast<size_t>(k) * channels * sizeof(float)));
            out = ggml_add(ctx, ggml_mul(ctx, tap, column), out);
        }
        return out;
    }

    // Nearest 2x upsample along time via a gathered row index.
    ggml_tensor * upsample(ggml_tensor * x) const { return ggml_get_rows(ctx_, x, up_index_); }

    // Depthwise transposed convolution k3 stride 2 with output_padding 1, in the
    // phasing the kernel admits: out[2t] = w1*x[t], out[2t+1] = w0*x[t+1] + w2*x[t].
    ggml_tensor * conv_transpose_dw(core::ModuleBuildContext & context, ggml_tensor * x,
                                    const core::TensorValue & columns, ggml_tensor * bias,
                                    core::TensorValue zero, int64_t channels, int64_t length) const {
        auto * ctx = context.ggml;
        const auto column = [&](int k) {
            return ggml_cont(ctx, ggml_view_2d(ctx, columns.tensor, channels, 1, columns.tensor->nb[1],
                                static_cast<size_t>(k) * channels * sizeof(float)));
        };
        // x lives at frame resolution; the interleave below produces the 2x grid.
        const int64_t src_len = x->ne[1];
        auto * even = ggml_mul(ctx, x, column(1));
        auto * head_view = ggml_cont(ctx, ggml_view_2d(ctx, x, channels, src_len - 1, x->nb[1], x->nb[1]));

        auto * shifted = ggml_cont(ctx, ggml_concat(ctx, head_view, zero.tensor, 1));
        auto * odd = ggml_add(ctx, ggml_mul(ctx, shifted, column(0)), ggml_mul(ctx, x, column(2)));

        auto * interleaved = ggml_concat(ctx, even, odd, 1);
        (void)length;
        return ggml_add(ctx, ggml_get_rows(ctx, interleaved, conv_index_), bias);
    }

    ggml_tensor * gelu(core::ModuleBuildContext & context, ggml_tensor * x) const {
        return modules::GeluModule({modules::GeluApproximation::ExactErf})
            .build(context, core::wrap_tensor(x, core::TensorShape::from_dims({1, x->ne[1], x->ne[0]})))
            .tensor;
    }

    // Single-channel k3 stride-2 convolution (output_padding 1) over the padded
    // input, gathered with per-tap row indices: out[j] = b + sum_k w[k] * x[2j + k].
    ggml_tensor * conv_scalar(core::ModuleBuildContext & context, ggml_tensor * x, ggml_tensor * weight,
                              ggml_tensor * bias) const {
        auto * ctx = context.ggml;
        auto * padded = ggml_pad_ext(ctx, x, 0, 0, 1, 1, 0, 0, 0, 0);
        ggml_tensor * out = nullptr;
        for (int k = 0; k < 3; ++k) {
            auto * term = ggml_mul(ctx, ggml_get_rows(ctx, padded, tap_indices_[static_cast<size_t>(k)]),
                                   ggml_view_1d(ctx, weight, 1, static_cast<size_t>(k) * sizeof(float)));
            out = out == nullptr ? term : ggml_add(ctx, out, term);
        }
        return ggml_add(ctx, out, bias);
    }

    // 7-wide same-padding projection as one im2col matmul over stacked taps.
    ggml_tensor * conv7(core::ModuleBuildContext & context, ggml_tensor * x) const {
        auto * ctx = context.ggml;
        auto * padded = ggml_pad_ext(ctx, x, 0, 0, 3, 3, 0, 0, 0, 0);
        auto * stacked = ggml_cont(ctx, ggml_view_2d(ctx, padded, narrow_width, x->ne[1], padded->nb[1], 0));
        for (int64_t k = 1; k < 7; ++k)
            stacked = ggml_concat(ctx, stacked,
                ggml_cont(ctx, ggml_view_2d(ctx, padded, narrow_width, x->ne[1], padded->nb[1],
                             static_cast<size_t>(k) * padded->nb[1])), 0);
        return ggml_add(ctx, ggml_mul_mat(ctx, head_in_.tensor, stacked), head_in_bias_);
    }

    ggml_tensor * concat_channels(core::ModuleBuildContext & context, std::initializer_list<ggml_tensor *> parts) const {
        auto * ctx = context.ggml;
        auto it = parts.begin();
        auto * joined = *it++;
        for (; it != parts.end(); ++it) joined = ggml_concat(ctx, joined, *it, 0);
        return joined;
    }

    // Traces must own their storage: a view's buffer can be recycled by later nodes.
    void trace(core::ModuleBuildContext & context, const std::string & name, ggml_tensor * tensor) {
        traces_[name] = ggml_cont(context.ggml, tensor);
    }

    void build(int64_t frames) {
        reset();
        auto context = graph_.build_context();
        ctx_ = context.ggml;
        features_ = ggml_new_tensor_2d(ctx_, GGML_TYPE_F32, kFeatures, frames);
        ggml_set_input(features_);
        hidden_ = ggml_new_tensor_2d(ctx_, GGML_TYPE_F32, kHidden, frames);
        ggml_set_input(hidden_);
        up_index_ = ggml_new_tensor_1d(ctx_, GGML_TYPE_I32, 2 * frames);
        ggml_set_input(up_index_);
        for (int k = 0; k < 3; ++k) {
            tap_indices_[static_cast<size_t>(k)] = ggml_new_tensor_1d(ctx_, GGML_TYPE_I32, frames);
            ggml_set_input(tap_indices_[static_cast<size_t>(k)]);
        }
        conv_index_ = ggml_new_tensor_1d(ctx_, GGML_TYPE_I32, 2 * frames);
        ggml_set_input(conv_index_);
        traces_.clear();
        const int64_t doubled = 2 * frames;

        // Source summary and the 192-channel front at frame resolution.
        auto * src = project(context, features_, src_, kFeatures, narrow_width, frames);
        auto * front = inorm(context, hidden_, front_norm1_, up_channels, frames);
        front = leaky(front);
        front = conv3(context, front, front_conv1_, up_channels, up_channels, frames);
        front = inorm(context, front, front_norm2_, up_channels, frames);
        front = leaky(front);
        front = conv3(context, front, front_conv2_, up_channels, up_channels, frames);
        front = damp(ggml_add(ctx_, front, hidden_));
        trace(context, "front", front);

        // Nearest 2x upsample: skip projection plus the depthwise transposed path.
        auto * grown = upsample(front);
        auto * skip = project(context, grown, up_skip_, up_channels, up_out, doubled);
        auto * pre = inorm(context, front, up_pre_norm_, up_channels, frames);
        pre = leaky(pre);
        auto * transposed = conv_transpose_dw(context, pre, up_deconv_, up_deconv_bias_, zero_up_,
                                              up_channels, frames);
        auto * projected = conv3(context, transposed, up_conv_in_, up_channels, up_out, doubled);
        auto * first = conv3(context, leaky(inorm(context, projected, up_res_norms_[0], up_out, doubled)),
                             up_res_convs_[0], up_out, up_out, doubled);
        auto * residual = damp(ggml_add(ctx_, first, skip));
        auto * second = conv3(context, leaky(inorm(context, residual, up_res_norms_[1], up_out, doubled)),
                              up_res_convs_[1], up_out, up_out, doubled);
        auto * third = conv3(context, leaky(inorm(context, second, up_res_norms_[2], up_out, doubled)),
                             up_res_convs_[2], up_out, up_out, doubled);
        auto * wide_up = damp(ggml_add(ctx_, third, residual));
        trace(context, "up", wide_up);

        // Scalar heads at 2x resolution, folded back to frame resolution.
        auto * scalar0 = conv_scalar(context, project(context, wide_up, scalar0_proj_, up_out, 1, doubled),
                                     scalar0_down_, scalar0_down_bias_);
        trace(context, "scalar0", scalar0);
        // The 2x-rate scalar1 projection is the vocoder's F0 curve (q5).
        auto * f0 = ggml_mul(ctx_, project(context, wide_up, scalar1_proj_, up_out, 1, doubled), gain_.tensor);
        trace(context, "f0", f0);
        auto * scalar1 = conv_scalar(context, f0, scalar1_down_, scalar1_down_bias_);
        trace(context, "scalar1", scalar1);

        // 514-channel trunk input, rebuilt before every residual block.
        auto * trunk_in = concat_channels(context, {features_, scalar1, scalar0});
        auto * init = project(context, trunk_in, init_pw_, trunk_input_channels, trunk_width, frames);
        auto * stem = inorm(context, trunk_in, in_norm_, trunk_input_channels, frames);
        stem = leaky(scale_bias(stem, in_affine_));
        stem = conv3(context, stem, init_conv1_, trunk_input_channels, trunk_width, frames);
        stem = leaky(scale_bias(inorm(context, stem, init_norm_, trunk_width, frames), init_affine_));
        stem = conv3(context, stem, init_conv2_, trunk_width, trunk_width, frames);
        auto * stream = damp(ggml_add(ctx_, stem, init));
        trace(context, "init", stream);
        auto * concat = concat_channels(context, {stream, src, scalar1, scalar0});
        for (int block = 0; block < 3; ++block) {
            auto * shortcut = project(context, concat, block_pw_[block], trunk_channels, trunk_width, frames);
            auto * body = scale_bias(inorm(context, concat, block_norm_[block], trunk_channels, frames),
                                     block_affine_[block]);
            body = leaky(body);
            body = conv3(context, body, block_conv1_[block], trunk_channels, trunk_width, frames);
            body = leaky(scale_bias(inorm(context, body, block_norm2_[block], trunk_width, frames),
                                    block_affine2_[block]));
            body = conv3(context, body, block_conv2_[block], trunk_width, trunk_width, frames);
            stream = damp(ggml_add(ctx_, body, shortcut));
            trace(context, "block" + std::to_string(block), stream);
            concat = concat_channels(context, {stream, src, scalar1, scalar0});
        }

        // Widening block: upsample the 194-channel concat, narrow to 64 channels.
        auto * raised = upsample(concat);
        auto * raised_skip = project(context, raised, up64_pw_, trunk_channels, narrow_width, doubled);
        auto * narrowed = scale_bias(inorm(context, concat, up64_norm_, trunk_channels, frames), up64_affine_);
        narrowed = leaky(narrowed);
        auto * stretched = conv_transpose_dw(context, narrowed, up64_deconv_, up64_deconv_bias_, zero_wide_,
                                             trunk_channels, frames);
        stretched = conv3(context, stretched, up64_conv1_, trunk_channels, narrow_width, doubled);
        stretched = leaky(scale_bias(inorm(context, stretched, up64_norm2_, narrow_width, doubled), up64_affine2_));
        stretched = conv3(context, stretched, up64_conv2_, narrow_width, narrow_width, doubled);
        auto * head_input = damp(ggml_add(ctx_, stretched, raised_skip));
        trace(context, "up64", head_input);

        // ConvNeXt source-filter head at 2x resolution.
        auto * state = ln(context, conv7(context, head_input), head_pre_norm_, doubled);
        trace(context, "head_in", state);
        for (int block = 0; block < head_blocks; ++block) {
            auto * next = depthwise(context, state, head_dw_[block], head_dw_bias_[block], 7, head_dim, doubled);
            next = ln(context, next, head_post_norm_[block], doubled);
            next = project(context, next, head_pw1_[block], head_dim, head_hidden, doubled);
            next = gelu(context, next);
            next = project(context, next, head_pw2_[block], head_hidden, head_dim, doubled);
            state = ggml_add(ctx_, state, ggml_mul(ctx_, next, head_gamma_[block].tensor));
            trace(context, "head" + std::to_string(block), state);
        }
        state = ln(context, state, head_norm_, doubled);
        auto * out = project(context, state, head_out_, head_dim, 2 * 321, doubled);
        trace(context, "head_out", out);

        for (auto & item : traces_) {
            ggml_set_output(item.second);
            ggml_build_forward_expand(graph_.graph(), item.second);
        }
        graph_.allocate();
        frames_ = frames;
        ++builds_;
    }

    // v2g front: the decoder performs the frame expansion itself. run_v2g feeds
    // the gathered frame-level features/hidden, the three per-frame position
    // scalars and the token-mean hidden; this builds the gfront, the four gup
    // bottleneck blocks, the mid convolutions, the two-path upsample, the scalar
    // F0 heads, the norm-free trunk and the shared ConvNeXt head.
    void build_v2g(int64_t frames) {
        reset();
        auto context = graph_.build_context();
        ctx_ = context.ggml;
        features_ = ggml_new_tensor_2d(ctx_, GGML_TYPE_F32, kFeatures, frames);
        ggml_set_input(features_);
        hidden_ = ggml_new_tensor_2d(ctx_, GGML_TYPE_F32, kHidden, frames);
        ggml_set_input(hidden_);
        scalar_in_ = ggml_new_tensor_2d(ctx_, GGML_TYPE_F32, 3, frames);
        ggml_set_input(scalar_in_);
        token_mean_ = ggml_new_tensor_2d(ctx_, GGML_TYPE_F32, kHidden, frames);
        ggml_set_input(token_mean_);
        up_index_ = ggml_new_tensor_1d(ctx_, GGML_TYPE_I32, 2 * frames);
        ggml_set_input(up_index_);
        for (int64_t k = 0; k < 3; ++k) {
            tap_indices_[static_cast<size_t>(k)] = ggml_new_tensor_1d(ctx_, GGML_TYPE_I32, frames);
            ggml_set_input(tap_indices_[static_cast<size_t>(k)]);
        }
        conv_index_ = ggml_new_tensor_1d(ctx_, GGML_TYPE_I32, 2 * frames);
        ggml_set_input(conv_index_);
        traces_.clear();
        const int64_t doubled = 2 * frames;

        // Source summary and the gfront over [gathered hidden | scalars | mean].
        auto * src = project(context, features_, src_, kFeatures, narrow_width, frames);
        auto * gfront_in = concat_channels(context, {hidden_, scalar_in_, token_mean_});
        auto * front = project(context, gfront_in, gfront_, 2 * kHidden + 3, up_channels, frames);
        trace(context, "front", front);

        // Four bottleneck blocks: x + down(gelu(up(ln(dw(x))))). The depthwise
        // convolutions are dilated 1/2/4/8 (a WaveNet-style stack).
        static const int64_t kDilations[4] = {1, 2, 4, 8};
        auto * stage = front;
        for (int block = 0; block < 4; ++block) {
            const auto index = static_cast<size_t>(block);
            auto * conv = depthwise(context, stage, gup_dw_[index], gup_dw_bias_[index], 3, up_channels, frames,
                                    kDilations[block]);
            conv = ln_channels(context, conv, gup_norm_[index], up_channels, frames);
            conv = project(context, conv, gup_up_[index], up_channels, gup_ffn, frames);
            conv = gelu(context, conv);
            conv = project(context, conv, gup_down_[index], gup_ffn, up_channels, frames);
            stage = ggml_add(ctx_, stage, conv);
        }

        // Mid convolutions: damp(mid1(leaky(ln(mid0(leaky(ln(x)))))) + x).
        auto * mid = ln_channels(context, stage, gup_mid_norm_[0], up_channels, frames);
        mid = leaky(mid);
        mid = conv3(context, mid, gup_mid_conv_[0], up_channels, up_channels, frames);
        mid = ln_channels(context, mid, gup_mid_norm_[1], up_channels, frames);
        mid = leaky(mid);
        mid = conv3(context, mid, gup_mid_conv_[1], up_channels, up_channels, frames);
        auto * wide_in = damp(ggml_add(ctx_, mid, stage));

        // Two-path nearest 2x upsample to the 48-channel stream.
        auto * grown = upsample(wide_in);
        auto * path_a = project(context, grown, gup_pre_, up_channels, up_out, doubled);
        auto * pre = ln_channels(context, wide_in, gup_pre_norm_, up_channels, frames);
        pre = leaky(pre);
        auto * transposed = conv_transpose_dw(context, pre, gup_deconv_, gup_deconv_bias_, zero_up_,
                                              up_channels, frames);
        auto * projected = conv3(context, transposed, gup_conv1_, up_channels, up_out, doubled);
        auto * first = conv3(context, leaky(ln_channels(context, projected, gup_cnorm_, up_out, doubled)),
                             gup_res_conv_[0], up_out, up_out, doubled);
        auto * residual = damp(ggml_add(ctx_, first, path_a));
        auto * second = conv3(context, leaky(ln_channels(context, residual, gup_res_norm_[0], up_out, doubled)),
                              gup_res_conv_[1], up_out, up_out, doubled);
        auto * third = conv3(context, leaky(ln_channels(context, second, gup_res_norm_[1], up_out, doubled)),
                             gup_res_conv_[2], up_out, up_out, doubled);
        auto * wide_up = damp(ggml_add(ctx_, third, residual));
        trace(context, "up", wide_up);

        // Scalar heads at 2x resolution, folded back to frame resolution.
        auto * scalar0 = conv_scalar(context, project(context, wide_up, scalar0_proj_, up_out, 1, doubled),
                                     scalar0_down_, scalar0_down_bias_);
        trace(context, "scalar0", scalar0);
        auto * f0 = ggml_mul(ctx_, project(context, wide_up, scalar1_proj_, up_out, 1, doubled), gain_.tensor);
        trace(context, "f0", f0);
        auto * scalar1 = conv_scalar(context, f0, scalar1_down_, scalar1_down_bias_);
        trace(context, "scalar1", scalar1);

        // Norm-free trunk: the v2f stack minus every InstanceNorm/affine2.
        auto * trunk_in = concat_channels(context, {features_, scalar1, scalar0});
        auto * init = project(context, trunk_in, init_pw_, trunk_input_channels, trunk_width, frames);
        auto * stem = leaky(scale_bias(trunk_in, in_affine_));
        stem = conv3(context, stem, init_conv1_, trunk_input_channels, trunk_width, frames);
        stem = leaky(stem);
        stem = conv3(context, stem, init_conv2_, trunk_width, trunk_width, frames);
        auto * stream = damp(ggml_add(ctx_, stem, init));
        trace(context, "init", stream);
        auto * concat = concat_channels(context, {stream, src, scalar1, scalar0});
        for (int block = 0; block < 3; ++block) {
            const auto index = static_cast<size_t>(block);
            auto * shortcut = project(context, concat, block_pw_[index], trunk_channels, trunk_width, frames);
            auto * body = leaky(scale_bias(concat, block_affine_[index]));
            body = conv3(context, body, block_conv1_[index], trunk_channels, trunk_width, frames);
            body = leaky(body);
            body = conv3(context, body, block_conv2_[index], trunk_width, trunk_width, frames);
            stream = damp(ggml_add(ctx_, body, shortcut));
            trace(context, "block" + std::to_string(block), stream);
            concat = concat_channels(context, {stream, src, scalar1, scalar0});
        }

        // Widening block: 2x upsample the 194-channel concat, narrow to 64.
        auto * raised = upsample(concat);
        auto * raised_skip = project(context, raised, up64_pw_, trunk_channels, narrow_width, doubled);
        auto * narrowed = leaky(scale_bias(concat, up64_affine_));
        auto * stretched = conv_transpose_dw(context, narrowed, up64_deconv_, up64_deconv_bias_, zero_wide_,
                                             trunk_channels, frames);
        stretched = conv3(context, stretched, up64_conv1_, trunk_channels, narrow_width, doubled);
        stretched = leaky(stretched);
        stretched = conv3(context, stretched, up64_conv2_, narrow_width, narrow_width, doubled);
        auto * head_input = damp(ggml_add(ctx_, stretched, raised_skip));
        trace(context, "up64", head_input);

        // ConvNeXt source-filter head at 2x resolution (identical to v2f).
        auto * state = ln(context, conv7(context, head_input), head_pre_norm_, doubled);
        trace(context, "head_in", state);
        for (int block = 0; block < head_blocks; ++block) {
            const auto index = static_cast<size_t>(block);
            auto * next = depthwise(context, state, head_dw_[index], head_dw_bias_[index], 7, head_dim, doubled);
            next = ln(context, next, head_post_norm_[index], doubled);
            next = project(context, next, head_pw1_[index], head_dim, head_hidden, doubled);
            next = gelu(context, next);
            next = project(context, next, head_pw2_[index], head_hidden, head_dim, doubled);
            state = ggml_add(ctx_, state, ggml_mul(ctx_, next, head_gamma_[index].tensor));
            trace(context, "head" + std::to_string(block), state);
        }
        state = ln(context, state, head_norm_, doubled);
        auto * out = project(context, state, head_out_, head_dim, 2 * 321, doubled);
        trace(context, "head_out", out);

        for (auto & item : traces_) {
            ggml_set_output(item.second);
            ggml_build_forward_expand(graph_.graph(), item.second);
        }
        graph_.allocate();
        frames_ = frames;
        ++builds_;
    }

    DecoderResult run(const DecoderInput & input) {
        if (phonon_) return run_phonon(input);
        if (v2g_) return run_v2g(input);
        const auto frames = static_cast<int64_t>(input.features.size()) / kFeatures;
        if (frames < 1 || input.features.size() != static_cast<size_t>(frames) * kFeatures ||
            input.hidden.size() != static_cast<size_t>(frames) * kHidden)
            throw std::invalid_argument("invalid mesm-tts decoder input shape");
        finite(input.features);
        finite(input.hidden);
        if (frames_ != frames) build(frames);
        ggml_backend_tensor_set(features_, input.features.data(), 0, ggml_nbytes(features_));
        ggml_backend_tensor_set(hidden_, input.hidden.data(), 0, ggml_nbytes(hidden_));
        std::vector<int32_t> up_index(static_cast<size_t>(2 * frames)), conv_index(static_cast<size_t>(2 * frames));
        for (int64_t t = 0; t < frames; ++t) {
            up_index[static_cast<size_t>(2 * t)] = static_cast<int32_t>(t);
            up_index[static_cast<size_t>(2 * t + 1)] = static_cast<int32_t>(t);
            conv_index[static_cast<size_t>(2 * t)] = static_cast<int32_t>(t);
            conv_index[static_cast<size_t>(2 * t + 1)] = static_cast<int32_t>(frames + t);
        }
        ggml_backend_tensor_set(up_index_, up_index.data(), 0, ggml_nbytes(up_index_));
        ggml_backend_tensor_set(conv_index_, conv_index.data(), 0, ggml_nbytes(conv_index_));
        for (int k = 0; k < 3; ++k) {
            std::vector<int32_t> taps(static_cast<size_t>(frames));
            for (int64_t j = 0; j < frames; ++j) taps[static_cast<size_t>(j)] = static_cast<int32_t>(2 * j + k);
            ggml_backend_tensor_set(tap_indices_[static_cast<size_t>(k)], taps.data(), 0,
                                    ggml_nbytes(tap_indices_[static_cast<size_t>(k)]));
        }
        graph_.compute();
        DecoderResult result;
        result.frames = frames;
        for (const auto & item : traces_) {
            auto & values = result.traces[item.first];
            values.resize(ggml_nelements(item.second));
            ggml_backend_tensor_get(item.second, values.data(), 0, ggml_nbytes(item.second));
            finite(values);
        }
        result.head = result.traces["head_out"];
        result.f0 = result.traces["f0"];
        if (!retain_traces_) {
            for (auto it = result.traces.begin(); it != result.traces.end();) {
                if (it->first != "head_out" && it->first != "f0") it = result.traces.erase(it);
                else ++it;
            }
        }
        return result;
    }

    // Phonon front: the InstanceNorm-style front convs, the two-path up stage,
    // the 2x-rate scalar heads folded back to frame resolution, the linear-phase
    // position encoding, the content path (token features gathered to frames,
    // concatenated with the timing/position/scalar channels) and the
    // decoder-side WaveNet stack. The trunk and head land with the next
    // increment; until then the front's outputs are the result's traces.
    // One trunk residual block: 1x1 skip plus norm/affine/leaky -> conv3 ->
    // norm/affine/leaky -> conv3, damped onto the skip.
    ggml_tensor * trunk_block(core::ModuleBuildContext & context, ggml_tensor * input,
                              const modules::LinearWeights & pw, const modules::NormWeights & norm,
                              const std::pair<core::TensorValue, core::TensorValue> & affine,
                              const modules::LinearWeights & conv1, const modules::NormWeights & norm2,
                              const std::pair<core::TensorValue, core::TensorValue> & affine2,
                              const modules::LinearWeights & conv2, int64_t width, int64_t length) const {
        auto * skip = project(context, input, pw, width, trunk_w, length);
        auto * body = leaky(scale_bias(inorm(context, input, norm, width, length), affine));
        body = conv3(context, body, conv1, width, trunk_w, length);
        body = leaky(scale_bias(inorm(context, body, norm2, trunk_w, length), affine2));
        body = conv3(context, body, conv2, trunk_w, trunk_w, length);
        return damp(ggml_add(ctx_, body, skip));
    }

    void build_phonon(int64_t frames, int64_t tokens) {
        reset();
        auto context = graph_.build_context();
        ctx_ = context.ggml;
        hidden_ = ggml_new_tensor_2d(ctx_, GGML_TYPE_F32, kHidden, frames);
        ggml_set_input(hidden_);
        hidden_pre_ = ggml_new_tensor_2d(ctx_, GGML_TYPE_F32, kHidden, frames);
        ggml_set_input(hidden_pre_);
        token_features_ = ggml_new_tensor_2d(ctx_, GGML_TYPE_F32, content_proj_in, tokens);
        ggml_set_input(token_features_);
        frame_index_ = ggml_new_tensor_1d(ctx_, GGML_TYPE_I32, frames);
        ggml_set_input(frame_index_);
        timing_in_ = ggml_new_tensor_2d(ctx_, GGML_TYPE_F32, 3, frames);
        ggml_set_input(timing_in_);
        pos_in_ = ggml_new_tensor_1d(ctx_, GGML_TYPE_F32, frames);
        ggml_set_input(pos_in_);
        up_index_ = ggml_new_tensor_1d(ctx_, GGML_TYPE_I32, 2 * frames);
        ggml_set_input(up_index_);
        conv_index_ = ggml_new_tensor_1d(ctx_, GGML_TYPE_I32, 2 * frames);
        ggml_set_input(conv_index_);
        for (int k = 0; k < 3; ++k) {
            tap_indices_[static_cast<size_t>(k)] = ggml_new_tensor_1d(ctx_, GGML_TYPE_I32, frames);
            ggml_set_input(tap_indices_[static_cast<size_t>(k)]);
        }
        traces_.clear();
        const int64_t doubled = 2 * frames;

        // Front: conv k3 -> norm -> leaky -> conv k3 -> residual (the pre-norm
        // BiLSTM output) -> damp.
        auto * front = conv3(context, hidden_, phonon_front_conv1_, kHidden, kHidden, frames);
        front = leaky(inorm(context, front, phonon_front_norm_, kHidden, frames));
        front = conv3(context, front, phonon_front_conv2_, kHidden, kHidden, frames);
        front = damp(ggml_add(ctx_, front, hidden_pre_));

        // Two-path up stage: nearest 2x plus a 1x1 skip, against a depthwise
        // transposed path; the streams add without damping, then a residual
        // block damps.
        auto * grown = upsample(front);
        auto * skip = project(context, grown, phonon_up_skip_, kHidden, up_out, doubled);
        auto * pre = leaky(inorm(context, front, phonon_up_pre_norm_, kHidden, frames));
        auto * transposed =
            conv_transpose_dw(context, pre, phonon_up_deconv_, phonon_up_deconv_bias_, phonon_zero_up_,
                              kHidden, frames);
        auto * projected = conv3(context, transposed, phonon_up_conv_in_, kHidden, up_out, doubled);
        auto * first =
            conv3(context, leaky(inorm(context, projected, phonon_up_res_norms_[0], up_out, doubled)),
                  phonon_up_res_convs_[0], up_out, up_out, doubled);
        auto * stream = damp(ggml_add(ctx_, first, skip));
        auto * second =
            conv3(context, leaky(inorm(context, stream, phonon_up_res_norms_[1], up_out, doubled)),
                  phonon_up_res_convs_[1], up_out, up_out, doubled);
        auto * third =
            conv3(context, leaky(inorm(context, second, phonon_up_res_norms_[2], up_out, doubled)),
                  phonon_up_res_convs_[2], up_out, up_out, doubled);
        auto * wide = damp(ggml_add(ctx_, third, stream));

        // Scalar heads at 2x resolution: a gated log-energy and a mean, folded
        // back to frame resolution as (channel, parity) pairs.
        auto * energy = ggml_mul(ctx_, project(context, wide, phonon_scalar0_proj_, up_out, 1, doubled),
                                 gain_.tensor);
        trace(context, "energy", energy); // The post-gain scalar the carved vocoder consumes.
        auto * mask = ggml_relu(ctx_, ggml_sgn(ctx_, ggml_sub(ctx_, energy, clip10_.tensor)));
        // max(energy, 10) without ggml_clamp: clamp returns a view of its input
        // and clobbers the shared buffer in place.
        auto * clipped = ggml_add(ctx_, ggml_relu(ctx_, ggml_sub(ctx_, energy, clip10_.tensor)), clip10_.tensor);
        auto * gated_log = ggml_mul(ctx_, mask,
            ggml_log(ctx_, ggml_div(ctx_, clipped, div180_.tensor)));
        auto * scalar1_raw = project(context, wide, phonon_scalar1_proj_, up_out, 1, doubled);
        auto * mean = ggml_div(ctx_, scalar1_raw, div8_.tensor);
        trace(context, "front_scalars", concat_channels(context, {mask, gated_log, mean}));
        const auto pair = [&](ggml_tensor * scalar) {
            // {1, 2F} -> {2, F} view: column f holds the (even, odd) pair.
            return ggml_view_2d(ctx_, scalar, 2, frames, 2 * sizeof(float), 0);
        };
        auto * folded =
            concat_channels(context, {pair(mask), pair(gated_log), pair(mean)});
        trace(context, "front_folded", folded);

        // Linear-phase position encoding: ((600f + 300 - 960) / 1920) * 2pi.
        auto * phase = ggml_scale(ctx_, pos_in_, 600.0F);
        phase = ggml_add(ctx_, phase, phase300_.tensor);
        phase = ggml_sub(ctx_, phase, phase960_.tensor);
        phase = ggml_div(ctx_, phase, phase1920_.tensor);
        phase = ggml_scale(ctx_, phase, 6.2831855F);
        auto * positions = concat_channels(context, {
            ggml_reshape_2d(ctx_, ggml_sin(ctx_, phase), 1, frames),
            ggml_reshape_2d(ctx_, ggml_cos(ctx_, phase), 1, frames)});
        trace(context, "pos_enc", positions);

        // Content path: project the token features to 128 channels, gather to
        // frames and concatenate [content | timing | position | scalars].
        auto * content = project(context, token_features_, phonon_content_proj_, content_proj_in, content_out,
                                 tokens);
        auto * gathered = ggml_get_rows(ctx_, content, frame_index_);
        trace(context, "content_proj", gathered);
        auto * concat = concat_channels(context, {gathered, timing_in_, positions, folded});
        trace(context, "content_concat", concat);
        auto * mixed = project(context, concat, phonon_content_conv_, content_concat, kHidden, frames);

        // Content BiLSTM (the wnet residual source), then the decoder WaveNet
        // stack: dilated depthwise conv, norm, FFN, residual; a final norm.
        auto sequence = modules::BidirectionalLSTMModule(
                              modules::LSTMSequenceConfig{kHidden, content_hidden})
                            .build(context,
                                   core::wrap_tensor(mixed, core::TensorShape::from_dims({frames, kHidden})),
                                   phonon_zero_hidden_, phonon_zero_hidden_, phonon_zero_hidden_,
                                   phonon_zero_hidden_, phonon_content_lstm_)
                            .sequence;
        auto * stream2 = core::wrap_tensor(ggml_cont(ctx_, sequence.tensor), sequence.shape).tensor;
        trace(context, "content_lstm", stream2);
        const std::array<int64_t, 4> dilations{1, 2, 4, 8};
        for (int block = 0; block < 4; ++block) {
            auto * conv = depthwise(context, stream2, phonon_wnet_dw_[static_cast<size_t>(block)],
                                    phonon_wnet_dw_bias_[static_cast<size_t>(block)], 5, kHidden, frames,
                                    dilations[static_cast<size_t>(block)]);
            auto * normalized = ln_channels(context, conv, phonon_wnet_norm_[static_cast<size_t>(block)],
                                            kHidden, frames);
            auto * ffn = project(context, gelu(context,
                                 project(context, normalized, phonon_wnet_up_[static_cast<size_t>(block)],
                                         kHidden, phonon_wnet_ffn, frames)),
                phonon_wnet_down_[static_cast<size_t>(block)], phonon_wnet_ffn, kHidden, frames);
            stream2 = ggml_add(ctx_, stream2, ffn);
        }
        // The final norm's output is the trunk's input (zW), not the residual.
        stream2 = ln_channels(context, stream2, phonon_wnet_out_norm_, kHidden, frames);
        trace(context, "dec_wnet", stream2);

        // Trunk: two 1x1 projections of the wnet output, the summary, the
        // stride-2 smoothings of the raw scalars, then the 66/322-channel
        // residual blocks (each re-concatenating the summary and scalars).
        auto * proj0 = project(context, stream2, phonon_src0_, kHidden, src_out, frames);
        auto * proj1 = project(context, stream2, phonon_src1_, kHidden, src_out, frames);
        auto * summary_in = concat_channels(context, {proj1, proj0});
        auto * summary = project(context, summary_in, phonon_summary_, 2 * src_out, summary_ch, frames);
        auto * mean_down = conv_scalar(context, scalar1_raw, phonon_smooth0_.tensor, phonon_smooth0_bias_);
        auto * energy_down = conv_scalar(context, energy, phonon_smooth1_.tensor, phonon_smooth1_bias_);
        auto * stream3 =
            trunk_block(context, concat_channels(context, {summary_in, energy_down, mean_down}),
                        phonon_in_pw_, phonon_in_norm_, phonon_in_affine_, phonon_in_conv1_, phonon_in_norm2_,
                        phonon_in_affine2_, phonon_in_conv2_, in_w, frames);
        // Each block consumes the 322-channel re-concatenation; the up-block
        // consumes the last one too (not the 256-channel stream).
        auto * trunk_concat = concat_channels(context, {stream3, summary, energy_down, mean_down});
        for (int i = 0; i < 3; ++i) {
            stream3 = trunk_block(context, trunk_concat, phonon_block_pw_[static_cast<size_t>(i)],
                                  phonon_block_norm_[static_cast<size_t>(i)],
                                  phonon_block_affine_[static_cast<size_t>(i)],
                                  phonon_block_conv1_[static_cast<size_t>(i)],
                                  phonon_block_norm2_[static_cast<size_t>(i)],
                                  phonon_block_affine2_[static_cast<size_t>(i)],
                                  phonon_block_conv2_[static_cast<size_t>(i)], concat_w, frames);
            trunk_concat = concat_channels(context, {stream3, summary, energy_down, mean_down});
        }
        // Up block: nearest 2x plus a 1x1 skip against a depthwise transposed
        // path, narrowing to the head's input width.
        auto * raised = upsample(trunk_concat);
        auto * raised_skip = project(context, raised, phonon_up_pw_, concat_w, up_ch, doubled);
        auto * narrowed =
            leaky(scale_bias(inorm(context, trunk_concat, phonon_up_norm_, concat_w, frames), phonon_up_affine_));
        auto * stretched = conv_transpose_dw(context, narrowed, phonon_trunk_deconv_, phonon_trunk_deconv_bias_,
                                             phonon_zero_wide_, concat_w, frames);
        stretched = conv3(context, stretched, phonon_up_conv1_, concat_w, up_ch, doubled);
        stretched =
            leaky(scale_bias(inorm(context, stretched, phonon_up_norm2_, up_ch, doubled), phonon_up_affine2_));
        stretched = conv3(context, stretched, phonon_up_conv2_, up_ch, up_ch, doubled);
        auto * trunk_out = damp(ggml_add(ctx_, stretched, raised_skip));
        trace(context, "trunk_out", trunk_out);

        // Head: 7-wide input convolution, ConvNeXt blocks (block 0 carries the
        // extra pre-convolution norm), the final norm and the two projections.
        auto * padded = ggml_pad_ext(ctx_, trunk_out, 0, 0, 3, 3, 0, 0, 0, 0);
        auto * im = ggml_cont(ctx_, ggml_view_2d(ctx_, padded, up_ch, doubled, padded->nb[1], 0));
        for (int64_t k = 1; k < 7; ++k)
            im = ggml_concat(ctx_, im,
                ggml_cont(ctx_, ggml_view_2d(ctx_, padded, up_ch, doubled, padded->nb[1],
                             static_cast<size_t>(k) * padded->nb[1])), 0);
        auto * state = ggml_add(ctx_, ggml_mul_mat(ctx_, phonon_head_in_.tensor, im), phonon_head_in_bias_);
        state = ln_channels(context, state, phonon_head_pre_norm_, phonon_head_dim, doubled);
        for (int block = 0; block < phonon_head_blocks; ++block) {
            auto * next = depthwise(context, state, phonon_head_dw_[static_cast<size_t>(block)],
                                    phonon_head_dw_bias_[static_cast<size_t>(block)], 7, phonon_head_dim, doubled);
            next = ln_channels(context, next, phonon_head_norms_[static_cast<size_t>(block)], phonon_head_dim,
                               doubled);
            next = project(context, next, phonon_head_pw1_[static_cast<size_t>(block)], phonon_head_dim,
                           phonon_head_ffn, doubled);
            next = gelu(context, next);
            next = project(context, next, phonon_head_pw2_[static_cast<size_t>(block)], phonon_head_ffn,
                           phonon_head_dim, doubled);
            state = ggml_add(ctx_, state, ggml_mul(ctx_, next, phonon_head_gamma_[static_cast<size_t>(block)].tensor));
        }
        state = ln_channels(context, state, phonon_head_norm_, phonon_head_dim, doubled);
        trace(context, "head_out", project(context, state, phonon_head_out_, phonon_head_dim, head_out_dim, doubled));
        trace(context, "head_scalar",
              project(context, state, phonon_head_scalar_, phonon_head_dim, head_scalar_dim, doubled));

        for (auto & item : traces_) {
            ggml_set_output(item.second);
            ggml_build_forward_expand(graph_.graph(), item.second);
        }
        graph_.allocate();
        phonon_tokens_ = tokens;
        ++builds_;
    }

    DecoderResult run_phonon(const DecoderInput & input) {
        const int64_t tokens = static_cast<int64_t>(input.features.size()) / content_proj_in;
        const int64_t frames = input.frames;
        if (tokens < 1 || frames < 1 || input.features.size() != static_cast<size_t>(tokens) * content_proj_in ||
            input.hidden.size() != static_cast<size_t>(frames) * kHidden ||
            input.hidden_pre.size() != static_cast<size_t>(frames) * kHidden ||
            input.frame_index.size() != static_cast<size_t>(frames) ||
            input.timing.size() != static_cast<size_t>(frames) * 3)
            throw std::invalid_argument("invalid mesm-tts Phonon decoder input shape");
        finite(input.features);
        finite(input.hidden);
        finite(input.hidden_pre);
        finite(input.timing);
        for (const auto index : input.frame_index)
            if (index < 0 || index >= tokens) throw std::invalid_argument("mesm-tts frame index out of range");
        if (frames_ != frames || phonon_tokens_ != tokens) build_phonon(frames, tokens);
        ggml_backend_tensor_set(hidden_, input.hidden.data(), 0, ggml_nbytes(hidden_));
        ggml_backend_tensor_set(hidden_pre_, input.hidden_pre.data(), 0, ggml_nbytes(hidden_pre_));
        ggml_backend_tensor_set(token_features_, input.features.data(), 0, ggml_nbytes(token_features_));
        ggml_backend_tensor_set(frame_index_, input.frame_index.data(), 0, ggml_nbytes(frame_index_));
        ggml_backend_tensor_set(timing_in_, input.timing.data(), 0, ggml_nbytes(timing_in_));
        std::vector<float> positions(static_cast<size_t>(frames));
        for (int64_t f = 0; f < frames; ++f) positions[static_cast<size_t>(f)] = static_cast<float>(f);
        ggml_backend_tensor_set(pos_in_, positions.data(), 0, ggml_nbytes(pos_in_));
        std::vector<int32_t> up_index(static_cast<size_t>(2 * frames)), conv_index(static_cast<size_t>(2 * frames));
        for (int64_t t = 0; t < frames; ++t) {
            up_index[static_cast<size_t>(2 * t)] = static_cast<int32_t>(t);
            up_index[static_cast<size_t>(2 * t + 1)] = static_cast<int32_t>(t);
            conv_index[static_cast<size_t>(2 * t)] = static_cast<int32_t>(t);
            conv_index[static_cast<size_t>(2 * t + 1)] = static_cast<int32_t>(frames + t);
        }
        ggml_backend_tensor_set(up_index_, up_index.data(), 0, ggml_nbytes(up_index_));
        ggml_backend_tensor_set(conv_index_, conv_index.data(), 0, ggml_nbytes(conv_index_));
        for (int k = 0; k < 3; ++k) {
            std::vector<int32_t> taps(static_cast<size_t>(frames));
            for (int64_t j = 0; j < frames; ++j) taps[static_cast<size_t>(j)] = static_cast<int32_t>(2 * j + k);
            ggml_backend_tensor_set(tap_indices_[static_cast<size_t>(k)], taps.data(), 0,
                                    ggml_nbytes(tap_indices_[static_cast<size_t>(k)]));
        }
        graph_.compute();
        DecoderResult result;
        result.frames = frames;
        for (const auto & item : traces_) {
            auto & values = result.traces[item.first];
            values.resize(ggml_nelements(item.second));
            ggml_backend_tensor_get(item.second, values.data(), 0, ggml_nbytes(item.second));
            finite(values);
        }
        result.head = result.traces["head_out"];
        result.head_scalar = result.traces["head_scalar"];
        result.energy = result.traces["energy"];
        result.trunk = result.traces["trunk_out"];
        if (!retain_traces_) {
            // The trunk increment fills head/f0; keep only what exists.
            for (auto it = result.traces.begin(); it != result.traces.end();)
                it = result.traces.erase(it);
        }
        return result;
    }

    // v2g run: build the frame expansion on the CPU (the text side already
    // applied speed and rounded the durations), then drive build_v2g's graph.
    DecoderResult run_v2g(const DecoderInput & input) {
        const int64_t tokens = static_cast<int64_t>(input.durations.size());
        const int64_t frames = input.frames;
        if (tokens < 1 || frames < 1 || input.features.size() != static_cast<size_t>(tokens) * kFeatures ||
            input.hidden.size() != static_cast<size_t>(tokens) * static_cast<size_t>(kHidden))
            throw std::invalid_argument("invalid mesm-tts v2g decoder input shape");
        finite(input.features);
        finite(input.hidden);
        // Cumulative durations give the frame->token map and each token's start.
        std::vector<int64_t> ends(static_cast<size_t>(tokens), 0);
        int64_t total = 0;
        for (int64_t t = 0; t < tokens; ++t) {
            const int64_t duration = input.durations[static_cast<size_t>(t)];
            if (duration < 1) throw std::invalid_argument("mesm-tts v2g durations must be at least one");
            total += duration;
            ends[static_cast<size_t>(t)] = total;
        }
        if (total != frames) throw std::invalid_argument("mesm-tts v2g durations do not sum to the frame count");
        std::vector<float> mean_hidden(static_cast<size_t>(kHidden), 0.0F);
        for (int64_t t = 0; t < tokens; ++t)
            for (int64_t c = 0; c < kHidden; ++c)
                mean_hidden[static_cast<size_t>(c)] += input.hidden[static_cast<size_t>(t) * kHidden + c];
        const float inverse_tokens = 1.0F / static_cast<float>(tokens);
        for (float & value : mean_hidden) value *= inverse_tokens;
        std::vector<float> gathered_features(static_cast<size_t>(frames) * kFeatures);
        std::vector<float> gathered_hidden(static_cast<size_t>(frames) * kHidden);
        std::vector<float> scalars(static_cast<size_t>(frames) * 3);
        std::vector<float> token_mean(static_cast<size_t>(frames) * kHidden);
        int64_t token = 0;
        for (int64_t f = 0; f < frames; ++f) {
            while (token < tokens && ends[static_cast<size_t>(token)] <= f) ++token;
            const int64_t duration = input.durations[static_cast<size_t>(token)];
            const int64_t start = ends[static_cast<size_t>(token)] - duration;
            const float position = static_cast<float>(f - start);
            scalars[static_cast<size_t>(f) * 3 + 0] = (position + 0.5F) / static_cast<float>(duration);
            scalars[static_cast<size_t>(f) * 3 + 1] = static_cast<float>(duration) / 10.0F;
            scalars[static_cast<size_t>(f) * 3 + 2] = 1.0F / static_cast<float>(duration);
            for (int64_t c = 0; c < kFeatures; ++c)
                gathered_features[static_cast<size_t>(f) * kFeatures + c] =
                    input.features[static_cast<size_t>(token) * kFeatures + c];
            for (int64_t c = 0; c < kHidden; ++c) {
                const auto index = static_cast<size_t>(f) * kHidden + c;
                gathered_hidden[index] = input.hidden[static_cast<size_t>(token) * kHidden + c];
                token_mean[index] = mean_hidden[static_cast<size_t>(c)];
            }
        }
        if (frames_ != frames) build_v2g(frames);
        ggml_backend_tensor_set(features_, gathered_features.data(), 0, ggml_nbytes(features_));
        ggml_backend_tensor_set(hidden_, gathered_hidden.data(), 0, ggml_nbytes(hidden_));
        ggml_backend_tensor_set(scalar_in_, scalars.data(), 0, ggml_nbytes(scalar_in_));
        ggml_backend_tensor_set(token_mean_, token_mean.data(), 0, ggml_nbytes(token_mean_));
        std::vector<int32_t> up_index(static_cast<size_t>(2 * frames)), conv_index(static_cast<size_t>(2 * frames));
        for (int64_t t = 0; t < frames; ++t) {
            up_index[static_cast<size_t>(2 * t)] = static_cast<int32_t>(t);
            up_index[static_cast<size_t>(2 * t + 1)] = static_cast<int32_t>(t);
            conv_index[static_cast<size_t>(2 * t)] = static_cast<int32_t>(t);
            conv_index[static_cast<size_t>(2 * t + 1)] = static_cast<int32_t>(frames + t);
        }
        ggml_backend_tensor_set(up_index_, up_index.data(), 0, ggml_nbytes(up_index_));
        ggml_backend_tensor_set(conv_index_, conv_index.data(), 0, ggml_nbytes(conv_index_));
        for (int64_t k = 0; k < 3; ++k) {
            std::vector<int32_t> taps(static_cast<size_t>(frames));
            for (int64_t j = 0; j < frames; ++j) taps[static_cast<size_t>(j)] = static_cast<int32_t>(2 * j + k);
            ggml_backend_tensor_set(tap_indices_[static_cast<size_t>(k)], taps.data(), 0,
                                    ggml_nbytes(tap_indices_[static_cast<size_t>(k)]));
        }
        graph_.compute();
        DecoderResult result;
        result.frames = frames;
        for (const auto & item : traces_) {
            auto & values = result.traces[item.first];
            values.resize(ggml_nelements(item.second));
            ggml_backend_tensor_get(item.second, values.data(), 0, ggml_nbytes(item.second));
            finite(values);
        }
        result.head = result.traces["head_out"];
        result.f0 = result.traces["f0"];
        if (!retain_traces_) {
            for (auto it = result.traces.begin(); it != result.traces.end();) {
                if (it->first != "head_out" && it->first != "f0") it = result.traces.erase(it);
                else ++it;
            }
        }
        return result;
    }

  private:
    // Variant widths inferred from the weight shapes in the constructor.
    int64_t kHidden = 0;
    int up_channels = 0, up_out = 0;
    core::BackendWeightStore weights_;
    core::PreparedGraph graph_;
    ggml_context * ctx_ = nullptr;
    modules::LinearWeights src_, up_skip_, scalar0_proj_, scalar1_proj_, init_pw_, up64_pw_, head_out_;
    std::array<modules::LinearWeights, 3> block_pw_{};
    std::array<modules::LinearWeights, head_blocks> head_pw1_{}, head_pw2_{};
    modules::LinearWeights front_conv1_, front_conv2_, up_conv_in_, init_conv1_, init_conv2_, up64_conv1_, up64_conv2_;
    std::array<modules::LinearWeights, 3> block_conv1_{}, block_conv2_{}, up_res_convs_{};
    modules::NormWeights front_norm1_, front_norm2_, up_pre_norm_, in_norm_, init_norm_, head_norm_, head_pre_norm_;
    modules::NormWeights up64_norm_, up64_norm2_;
    std::array<modules::NormWeights, 3> up_res_norms_{}, block_norm_{}, block_norm2_{};
    std::array<modules::NormWeights, head_blocks> head_post_norm_{};
    std::pair<core::TensorValue, core::TensorValue> in_affine_, init_affine_, up64_affine_, up64_affine2_;
    std::array<std::pair<core::TensorValue, core::TensorValue>, 3> block_affine_{}, block_affine2_{};
    std::array<core::TensorValue, head_blocks> head_dw_{}, head_gamma_{};
    core::TensorValue up_deconv_, up64_deconv_, head_in_, damp_, gain_, zero_up_, zero_wide_, eps_;
    std::array<ggml_tensor *, head_blocks> head_dw_bias_{};
    ggml_tensor * scalar0_down_ = nullptr, * scalar0_down_bias_ = nullptr;
    ggml_tensor * scalar1_down_ = nullptr, * scalar1_down_bias_ = nullptr;
    ggml_tensor * up_deconv_bias_ = nullptr, * up64_deconv_bias_ = nullptr, * head_in_bias_ = nullptr;
    ggml_tensor * features_ = nullptr, * hidden_ = nullptr, * up_index_ = nullptr, * conv_index_ = nullptr;
    std::array<ggml_tensor *, 3> tap_indices_{};
    // v2g-only: the decoder performs the frame expansion itself, so it takes the
    // token-level features/hidden plus the gathered frame indices and the three
    // per-frame position scalars as inputs.
    bool v2g_ = false;
    int gup_ffn = 0;
    modules::LinearWeights gfront_, gup_pre_, gup_conv1_;
    std::array<modules::LinearWeights, 4> gup_up_, gup_down_{};
    std::array<modules::LinearWeights, 2> gup_mid_conv_{};
    std::array<modules::LinearWeights, 3> gup_res_conv_{};
    std::array<modules::NormWeights, 4> gup_norm_{};
    std::array<modules::NormWeights, 2> gup_mid_norm_{};
    std::array<modules::NormWeights, 2> gup_res_norm_{};
    modules::NormWeights gup_pre_norm_, gup_cnorm_;
    std::array<core::TensorValue, 4> gup_dw_{};
    core::TensorValue gup_deconv_;
    std::array<ggml_tensor *, 4> gup_dw_bias_{};
    ggml_tensor * gup_deconv_bias_ = nullptr;
    ggml_tensor * scalar_in_ = nullptr, * token_mean_ = nullptr;
    // Phonon-only: the front lands first; widths come from the content path.
    bool phonon_ = false;
    int64_t content_proj_in = 0, content_out = 0, content_hidden = 0, content_concat = 0;
    int64_t src_out = 0, summary_ch = 0, in_w = 0, trunk_w = 0, concat_w = 0, up_ch = 0;
    int64_t head_out_dim = 0, head_scalar_dim = 0;
    int phonon_wnet_ffn = 0, phonon_head_blocks = 0, phonon_head_dim = 0, phonon_head_ffn = 0;
    int64_t phonon_tokens_ = 0;
    modules::LinearWeights phonon_front_conv1_, phonon_front_conv2_, phonon_up_skip_, phonon_up_conv_in_,
        phonon_scalar0_proj_, phonon_scalar1_proj_, phonon_content_proj_, phonon_content_conv_,
        phonon_wnet_up_[4], phonon_wnet_down_[4];
    std::array<modules::LinearWeights, 3> phonon_up_res_convs_{};
    modules::NormWeights phonon_front_norm_, phonon_up_pre_norm_, phonon_wnet_out_norm_;
    std::array<modules::NormWeights, 3> phonon_up_res_norms_{};
    std::array<modules::NormWeights, 4> phonon_wnet_norm_{};
    std::array<core::TensorValue, 4> phonon_wnet_dw_{};
    core::TensorValue phonon_up_deconv_, phonon_zero_up_, phonon_zero_hidden_;
    core::TensorValue clip10_, div180_, div8_, phase300_, phase960_, phase1920_;
    std::array<ggml_tensor *, 4> phonon_wnet_dw_bias_{};
    ggml_tensor * phonon_up_deconv_bias_ = nullptr;
    modules::BidirectionalLSTMWeights phonon_content_lstm_;
    // Phonon trunk: the 66/322-channel residual blocks and the deconv up-block.
    modules::LinearWeights phonon_src0_, phonon_src1_, phonon_summary_, phonon_in_pw_, phonon_in_conv1_,
        phonon_in_conv2_, phonon_up_pw_, phonon_up_conv1_, phonon_up_conv2_;
    std::array<modules::LinearWeights, 3> phonon_block_pw_{}, phonon_block_conv1_{}, phonon_block_conv2_{};
    modules::NormWeights phonon_in_norm_, phonon_in_norm2_, phonon_up_norm_, phonon_up_norm2_;
    std::array<modules::NormWeights, 3> phonon_block_norm_{}, phonon_block_norm2_{};
    std::pair<core::TensorValue, core::TensorValue> phonon_in_affine_, phonon_in_affine2_, phonon_up_affine_,
        phonon_up_affine2_;
    std::array<std::pair<core::TensorValue, core::TensorValue>, 3> phonon_block_affine_{}, phonon_block_affine2_{};
    core::TensorValue phonon_smooth0_, phonon_smooth1_, phonon_trunk_deconv_, phonon_zero_wide_;
    ggml_tensor * phonon_smooth0_bias_ = nullptr, * phonon_smooth1_bias_ = nullptr;
    ggml_tensor * phonon_trunk_deconv_bias_ = nullptr;
    // Phonon head: ConvNeXt blocks (up to eight), the final norm and projections.
    core::TensorValue phonon_head_in_, phonon_head_dw_[8], phonon_head_gamma_[8];
    std::array<ggml_tensor *, 8> phonon_head_dw_bias_{};
    ggml_tensor * phonon_head_in_bias_ = nullptr;
    modules::NormWeights phonon_head_pre_norm_, phonon_head_norm_;
    std::array<modules::NormWeights, 8> phonon_head_norms_{};
    std::array<modules::LinearWeights, 8> phonon_head_pw1_{}, phonon_head_pw2_{};
    modules::LinearWeights phonon_head_out_, phonon_head_scalar_;
    ggml_tensor * token_features_ = nullptr, * frame_index_ = nullptr, * timing_in_ = nullptr, * pos_in_ = nullptr;
    ggml_tensor * hidden_pre_ = nullptr;
    std::map<std::string, ggml_tensor *> traces_;
    int64_t frames_ = 0;
    size_t builds_ = 0;
    bool retain_traces_ = true;
};

Decoder::Decoder(const assets::TensorSource & source, const core::ExecutionContext & execution, bool retain_traces)
    : impl_(std::make_unique<Impl>(source, execution, retain_traces)) {}
Decoder::~Decoder() = default;
DecoderResult Decoder::run(const DecoderInput & input) { return impl_->run(input); }
void Decoder::reset() { impl_->reset(); }
size_t Decoder::graph_builds() const { return impl_->graph_builds(); }

}  // namespace engine::community_models::mesm_tts