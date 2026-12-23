#include "engine/community_models/mesm_tts/text_side.h"

#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/attention/scaled_dot_product_attention.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/recurrent_modules.h"
#include "engine/framework/modules/weight_binding.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <cstdio>
#include <stdexcept>

namespace engine::community_models::mesm_tts {
namespace {

constexpr int64_t kMaxTokens = 512;
// Architecture constants shared by every Heart variant. The width constants
// (model_dim, proj_dim, mlp_dim, wnet_ffn, loop_ffn, lstm_hidden, head_dim)
// differ between v2f and v2f_lite and are inferred from the weight shapes in
// the Impl constructor instead.
constexpr int vocab = 178, token_dim = 128, heads = 4;
constexpr int dur_bins = 50;
constexpr int layers = 3, wnet_blocks = 4;
// The export normalizes the transformer stack with 1e-12 and the WaveNet stack with 1e-5.
constexpr float kTransformerEps = 1.0e-12F, kWaveNetEps = 1.0e-5F;
constexpr std::array<int64_t, wnet_blocks> kDilations{1, 2, 4, 1};

void finite(const std::vector<float> & values) {
    if (!std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); }))
        throw std::invalid_argument("mesm-tts text side produced nonfinite values");
}

// ONNX stores Linear weights transposed relative to PyTorch: [in, out] row-major.
modules::LinearWeights load_linear(core::BackendWeightStore & store, const assets::TensorSource & source,
                                   const std::string & name, int64_t in, int64_t out) {
    const auto onnx_weight = source.require_f32(name + ".weight", {in, out});
    std::vector<float> weight(static_cast<size_t>(in) * out);
    for (int64_t i = 0; i < in; ++i)
        for (int64_t o = 0; o < out; ++o)
            weight[static_cast<size_t>(o) * in + i] = onnx_weight[static_cast<size_t>(i) * out + o];
    modules::LinearWeights weights;
    weights.weight = store.make_f32(core::TensorShape::from_dims({out, in}), std::move(weight));
    weights.bias = store.load_f32_tensor(source, name + ".bias", {out});
    return weights;
}

// Depthwise kernel weights stored as [kernel, channels] so one tap is contiguous.
core::TensorValue load_depthwise(core::BackendWeightStore & store, const assets::TensorSource & source,
                                 const std::string & name, int64_t kernel, int64_t channels) {
    const auto onnx_weight = source.require_f32(name + ".weight", {channels, 1, kernel});
    std::vector<float> weight(static_cast<size_t>(kernel) * channels);
    for (int64_t c = 0; c < channels; ++c)
        for (int64_t k = 0; k < kernel; ++k)
            weight[static_cast<size_t>(k) * channels + c] = onnx_weight[static_cast<size_t>(c) * kernel + k];
    return store.make_f32(core::TensorShape::from_dims({kernel, channels}), std::move(weight));
}

}  // namespace

class TextSide::Impl {
  public:
    Impl(const assets::TensorSource & source, const core::ExecutionContext & execution, bool retain_traces)
        : weights_(execution.backend(), execution.backend_type(), "mesm_tts.text_side.weights", 32 * 1024 * 1024),
          duration_graph_(execution, {"mesm_tts.text_side.duration", 8 * 1024 * 1024, 32768}),
          frame_graph_(execution, {"mesm_tts.text_side.frames", 64 * 1024 * 1024, 262144}) {
        retain_traces_ = retain_traces;
        // Infer the variant widths from a few unambiguous weight shapes; the
        // loads below then validate every tensor against them.
        auto dim = [&](const std::string & name) {
            const auto shape = source.require_metadata(name).shape;
            if (shape.size() != 1)
                throw std::invalid_argument("mesm-tts text side: cannot infer width from " + name);
            return shape[0];
        };
        // v2g drops the length-regulator BiLSTM and carries a v2g-only front+up
        // stage; the stage's first weight is the unambiguous variant marker.
        v2g_ = source.has_tensor("dec.gfront.weight");
        // Phonon voices: no 512-dim MLP, a scalar exp duration head, a dedicated
        // final-WaveNet pre-norm, and an InstanceNorm+LeakyReLU frame path.
        phonon_ = source.has_tensor("ts.wnet.3.pre_norm.weight");
        model_dim = dim("ts.in_proj.bias");
        loop_ffn = dim("ts.loop.ffn_up.bias");
        if (!phonon_) {
            mlp_dim = dim("ts.mlp.up.bias");
            features_dim = dim("ts.mlp.down.bias");
        }
        proj_dim = dim("ts.proj.bias");
        wnet_ffn = dim("ts.wnet.0.ffn_up.bias");
        if (!v2g_) {
            const auto recurrent = source.require_metadata("dec.lstm.r").shape;
            if (recurrent.size() != 3 || recurrent[1] != 4 * recurrent[2])
                throw std::invalid_argument("mesm-tts text side: unexpected dec.lstm.r shape");
            lstm_hidden = recurrent[2];
        }
        head_dim = model_dim / heads;
        auto load = [&](const std::string & name, std::initializer_list<int64_t> shape) {
            return weights_.load_f32_tensor(source, name, shape).tensor;
        };
        embedding_ = load("ts.emb.weight", {vocab, token_dim});
        position_weight_ = load("ts.pos_emb.weight", {kMaxTokens, token_dim});
        modules::NormConfig emb_norm{token_dim, kTransformerEps};
        emb_norm_ = modules::binding::norm_from_source(weights_, source, "ts.emb_norm", token_dim);
        in_proj_ = load_linear(weights_, source, "ts.in_proj", token_dim, model_dim);
        loop_qkv_ = load_linear(weights_, source, "ts.loop.qkv", model_dim, 3 * model_dim);
        loop_attn_out_ = load_linear(weights_, source, "ts.loop.attn_out", model_dim, model_dim);
        loop_ffn_up_ = load_linear(weights_, source, "ts.loop.ffn_up", model_dim, loop_ffn);
        loop_ffn_down_ = load_linear(weights_, source, "ts.loop.ffn_down", loop_ffn, model_dim);
        // The export shares two LN parameter sets across the stack: attn_norm serves the
        // post-attention norm, ffn_norm the pre-attention norm (and the pre-MLP norm).
        loop_post_norm_ = modules::binding::norm_from_source(weights_, source, "ts.loop.attn_norm", model_dim);
        loop_pre_norm_ = modules::binding::norm_from_source(weights_, source, "ts.loop.ffn_norm", model_dim);
        if (!phonon_) {
            mlp_up_ = load_linear(weights_, source, "ts.mlp.up", model_dim, mlp_dim);
            // v2f's MLP down-projects back to mlp_dim (== features_dim); v2g widens to
            // the 512-dim frame features, so the output width comes from its own bias.
            mlp_down_ = load_linear(weights_, source, "ts.mlp.down", mlp_dim, features_dim);
        }
        proj_ = load_linear(weights_, source, "ts.proj", model_dim, proj_dim);
        for (int block = 0; block < wnet_blocks; ++block) {
            const auto prefix = "ts.wnet." + std::to_string(block);
            dw_[block] = load_depthwise(weights_, source, prefix + ".dw", 5, proj_dim);
            dw_bias_[block] = weights_.load_f32_tensor(source, prefix + ".dw.bias", {proj_dim}).tensor;
            norm_[block] = modules::binding::norm_from_source(weights_, source, prefix + ".norm", proj_dim);
            ffn_up_[block] = load_linear(weights_, source, prefix + ".ffn_up", proj_dim, wnet_ffn);
            ffn_down_[block] = load_linear(weights_, source, prefix + ".ffn_down", wnet_ffn, proj_dim);
        }
        // v2f keeps a dedicated post-convolution norm for the last WaveNet block;
        // v2g reuses a per-block norm2 there instead. Phonon splits the final
        // block's pre-norm (its conv input) from the post-convolution norm.
        out_norm_ = modules::binding::norm_from_source(weights_, source,
            v2g_ ? "ts.wnet.3.norm2" : (phonon_ ? "ts.wnet.3.norm" : "ts.wnet.out_norm"), proj_dim);
        if (phonon_) {
            wnet3_pre_norm_ =
                modules::binding::norm_from_source(weights_, source, "ts.wnet.3.pre_norm", proj_dim);
            trunk_norm_scale_ =
                weights_.load_f32_tensor(source, "dec.trunk.norm.weight", {proj_dim}).tensor;
            trunk_norm_bias_ = weights_.load_f32_tensor(source, "dec.trunk.norm.bias", {proj_dim}).tensor;
            // InstanceNorm eps, as a graph constant.
            trunk_eps_ = weights_.make_f32(core::TensorShape::from_dims({1}), std::vector<float>{1.0e-5F});
        }
        duration_ = load_linear(weights_, source, "ts.dur", proj_dim, phonon_ ? 1 : dur_bins);
        if (phonon_) dur_bias_ = weights_.load_f32_tensor(source, "ts.dur.bias", {1}).tensor;
        if (!v2g_) {
            // dec.lstm: [2, 4h, proj] gates, [2, 4h, h] recurrent, [2, 8h] biases (ih then hh).
            const auto lw = source.require_f32("dec.lstm.w", {2, 4 * lstm_hidden, proj_dim});
            const auto lr = source.require_f32("dec.lstm.r", {2, 4 * lstm_hidden, lstm_hidden});
            const auto lb = source.require_f32("dec.lstm.b", {2, 8 * lstm_hidden});
            const auto cell = [&](int direction) {
                modules::LSTMCellWeights cell_weights;
                const auto wbase = static_cast<size_t>(direction) * 4 * lstm_hidden * proj_dim;
                const auto rbase = static_cast<size_t>(direction) * 4 * lstm_hidden * lstm_hidden;
                const auto bbase = static_cast<size_t>(direction) * 8 * lstm_hidden;
                // The export stores gate blocks in i,o,f,g order; the framework cells expect i,f,g,o.
                const std::array<int, 4> gate_order{0, 2, 3, 1};
                const auto reorder = [&](const float * src, size_t rows, size_t cols) {
                    std::vector<float> dst(rows * cols);
                    for (int gate = 0; gate < 4; ++gate)
                        for (size_t row = 0; row < lstm_hidden; ++row)
                            for (size_t col = 0; col < cols; ++col)
                                dst[static_cast<size_t>(gate * lstm_hidden + row) * cols + col] =
                                    src[(static_cast<size_t>(gate_order[gate]) * lstm_hidden + row) * cols + col];
                    return dst;
                };
                cell_weights.weight_ih = weights_.make_f32(
                    core::TensorShape::from_dims({4 * lstm_hidden, proj_dim}),
                    reorder(lw.data() + wbase, 4 * lstm_hidden, proj_dim));
                cell_weights.weight_hh = weights_.make_f32(
                    core::TensorShape::from_dims({4 * lstm_hidden, lstm_hidden}),
                    reorder(lr.data() + rbase, 4 * lstm_hidden, lstm_hidden));
                const auto reorder_bias = [&](const float * src) {
                    std::vector<float> dst(4 * lstm_hidden);
                    for (int gate = 0; gate < 4; ++gate)
                        for (size_t row = 0; row < lstm_hidden; ++row)
                            dst[static_cast<size_t>(gate * lstm_hidden + row)] =
                                src[static_cast<size_t>(gate_order[gate]) * lstm_hidden + row];
                    return dst;
                };
                cell_weights.bias_ih = weights_.make_f32(core::TensorShape::from_dims({4 * lstm_hidden}),
                    reorder_bias(lb.data() + bbase));
                cell_weights.bias_hh = weights_.make_f32(core::TensorShape::from_dims({4 * lstm_hidden}),
                    reorder_bias(lb.data() + bbase + 4 * lstm_hidden));
                return cell_weights;
            };
            lstm_.forward = cell(0);
            lstm_.reverse = cell(1);
            const std::vector<float> zeros(lstm_hidden, 0.0F);
            zero_hidden_ = weights_.make_f32(core::TensorShape::from_dims({1, lstm_hidden}), zeros);
            zero_cell_ = zero_hidden_;
        }
        weights_.upload();
    }

    void reset() {
        duration_graph_.reset();
        frame_graph_.reset();
        tokens_ = 0;
    }
    size_t graph_builds() const { return builds_; }

    // Exact-erf GELU, matching the export's 0.5*x*(1 + erf(x / sqrt(2))).
    ggml_tensor * gelu(core::ModuleBuildContext & context, ggml_tensor * x) const {
        return modules::GeluModule({modules::GeluApproximation::ExactErf})
            .build(context, core::wrap_tensor(x, x_shape(x)))
            .tensor;
    }

    static core::TensorShape x_shape(ggml_tensor * x) {
        return core::TensorShape::from_dims({1, x->ne[1], x->ne[0]});
    }

    ggml_tensor * project(core::ModuleBuildContext & context, ggml_tensor * x,
                          const modules::LinearWeights & weights, int64_t in, int64_t out, int64_t length) const {
        return modules::LinearModule({in, out, true, GGML_PREC_F32})
            .build(context, core::wrap_tensor(x, core::TensorShape::from_dims({1, length, in})), weights)
            .tensor;
    }

    ggml_tensor * norm(core::ModuleBuildContext & context, ggml_tensor * x, const modules::NormWeights & weights,
                       int64_t dim, float eps, int64_t length) const {
        return modules::LayerNormModule({dim, eps})
            .build(context, core::wrap_tensor(x, core::TensorShape::from_dims({1, length, dim})), weights)
            .tensor;
    }

    // Depthwise causal-free k5 convolution, padding in the time axis and accumulating taps.
    ggml_tensor * depthwise(core::ModuleBuildContext & context, ggml_tensor * x, ggml_tensor * kernel,
                            ggml_tensor * bias, int64_t dilation) const {
        auto * ctx = context.ggml;
        const int64_t length = x->ne[1];
        const int64_t pad = 2 * dilation;
        auto * padded = ggml_pad_ext(ctx, x, 0, 0, pad, pad, 0, 0, 0, 0);
        auto * out = ggml_reshape_2d(ctx, bias, proj_dim, 1);
        for (int64_t k = 0; k < 5; ++k) {
            auto * tap = ggml_cont(ctx, ggml_view_2d(ctx, padded, proj_dim, length, padded->nb[1],
                                      static_cast<size_t>(k * dilation) * padded->nb[1]));
            auto * column = ggml_cont(ctx, ggml_view_2d(ctx, kernel, proj_dim, 1, kernel->nb[1],
                                         static_cast<size_t>(k) * proj_dim * sizeof(float)));
            out = ggml_add(ctx, ggml_mul(ctx, tap, column), out);
        }
        return out;
    }

    void build_duration(int64_t length) {
        duration_graph_.reset();
        auto context = duration_graph_.build_context();
        auto * ctx = context.ggml;
        ids_ = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, length);
        ggml_set_input(ids_);
        position_ = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, length);
        ggml_set_input(position_);
        traces_.clear();
        auto * emb = ggml_get_rows(ctx, embedding_, ids_);
        auto * pos = ggml_get_rows(ctx, position_weight_, position_);
        auto * x = norm(context, ggml_add(ctx, emb, pos), emb_norm_, token_dim, kTransformerEps, length);
        trace(context, "emb_ln", x);
        x = project(context, x, in_proj_, token_dim, model_dim, length);
        trace(context, "in_proj", x);
        modules::ScaledDotProductAttentionConfig attention;
        attention.head_dim = head_dim;
        for (int layer = 0; layer < layers; ++layer) {
            if (layer > 0) x = norm(context, x, loop_pre_norm_, model_dim, kTransformerEps, length);
            auto * qkv = ggml_cont(ctx, project(context, x, loop_qkv_, model_dim, 3 * model_dim, length));
            const auto split = [&](int part) {
                auto * view = ggml_cont(ctx, ggml_view_2d(ctx, qkv, model_dim, length, qkv->nb[1],
                                           static_cast<size_t>(part) * model_dim * sizeof(float)));
                view = ggml_reshape_3d(ctx, view, head_dim, heads, length);
                return ggml_cont(ctx, ggml_permute(ctx, view, 0, 2, 1, 3));
            };
            auto * q = split(0);
            auto * k = split(1);
            auto * v = split(2);
            modules::ScaledDotProductAttentionModule attention_module(attention);
            auto * attn = attention_module
                                .build(context, core::wrap_tensor(q, core::TensorShape::from_dims({1, heads, length, head_dim})),
                                       core::wrap_tensor(k, core::TensorShape::from_dims({1, heads, length, head_dim})),
                                       core::wrap_tensor(v, core::TensorShape::from_dims({1, heads, length, head_dim})))
                                .tensor;
            // The attention output is dense (dim, heads, time): features are h*dim+d.
            auto * merged = ggml_reshape_2d(ctx, ggml_cont(ctx, attn), model_dim, length);
            x = ggml_add(ctx, x, project(context, merged, loop_attn_out_, model_dim, model_dim, length));
            trace(context, "layer" + std::to_string(layer + 1) + "_attn", x);
            auto * normalized = norm(context, x, loop_post_norm_, model_dim, kTransformerEps, length);
            auto * ffn = project(context, gelu(context,
                                 project(context, normalized, loop_ffn_up_, model_dim, loop_ffn, length)),
                loop_ffn_down_, loop_ffn, model_dim, length);
            x = ggml_add(ctx, normalized, ffn);
            trace(context, "layer" + std::to_string(layer + 1) + "_out", x);
        }
        x = norm(context, x, loop_pre_norm_, model_dim, kTransformerEps, length);
        trace(context, phonon_ ? "proj_ln" : "mlp_ln", x);
        if (!phonon_) {
            auto * mlp = project(context, gelu(context, project(context, x, mlp_up_, model_dim, mlp_dim, length)),
                mlp_down_, mlp_dim, features_dim, length);
            trace(context, "mlp_out", mlp); // Raw (features_dim, length): the gather indexes the time axis.
        }
        auto * stream = project(context, x, proj_, model_dim, proj_dim, length);
        trace(context, "proj_out", stream); // Raw (proj_dim, length): the gather indexes the time axis.
        for (int block = 0; block < wnet_blocks; ++block) {
            if (block == wnet_blocks - 1) {
                // The export normalizes before the final block's convolution and
                // feeds that normalized stream to both the convolution and the LSTM.
                stream = norm(context, stream, phonon_ ? wnet3_pre_norm_ : norm_[block], proj_dim,
                    kWaveNetEps, length);
                trace(context, "lstm_norm", stream);
            }
            auto * conv = depthwise(context, stream, dw_[block].tensor, dw_bias_[block], kDilations[block]);
            auto * normalized = norm(context, conv, block == wnet_blocks - 1 ? out_norm_ : norm_[block],
                proj_dim, kWaveNetEps, length);
            auto * ffn = project(context, gelu(context,
                                 project(context, normalized, ffn_up_[block], proj_dim, wnet_ffn, length)),
                ffn_down_[block], wnet_ffn, proj_dim, length);
            stream = ggml_add(ctx, stream, ffn);
            trace(context, "wnet" + std::to_string(block + 1) + "_out", stream);
        }
        // The Phonon fixture anchor is the pre-bias projection (the export adds
        // ts.dur.bias in a separate node); run() applies exp and the bias there.
        auto * projected = phonon_ ? ggml_mul_mat(ctx, duration_.weight.tensor, stream)
                                   : project(context, stream, duration_, proj_dim, dur_bins, length);
        if (phonon_) {
            // Raw scalar projection; run() applies exp, the bias and the speed scale.
            trace(context, "dur_proj", projected);
        } else {
            trace(context, "dur_sums", ggml_sum_rows(ctx, ggml_sigmoid(ctx, projected)));
        }
        for (auto & item : traces_) {
            ggml_set_output(item.second);
            ggml_build_forward_expand(duration_graph_.graph(), item.second);
        }
        duration_graph_.allocate();
        tokens_ = length;
        ++builds_;
    }

    void build_frames(int64_t length, int64_t frames) {
        frame_graph_.reset();
        auto context = frame_graph_.build_context();
        auto * ctx = context.ggml;
        if (!phonon_) mlp_in_ = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, mlp_dim, length);
        if (!phonon_) ggml_set_input(mlp_in_);
        hidden_in_ = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, proj_dim, length);
        ggml_set_input(hidden_in_);
        frame_index_ = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, frames);
        ggml_set_input(frame_index_);
        frame_traces_.clear();
        if (!phonon_) {
            auto * features = ggml_get_rows(ctx, mlp_in_, frame_index_);
            frame_traces_["features"] = features;
        }
        auto * hidden = ggml_get_rows(ctx, hidden_in_, frame_index_);
        auto sequence = modules::BidirectionalLSTMModule(modules::LSTMSequenceConfig{proj_dim, lstm_hidden})
                            .build(context, core::wrap_tensor(hidden, core::TensorShape::from_dims({frames, proj_dim})),
                                   zero_hidden_, zero_cell_, zero_hidden_, zero_cell_, lstm_)
                            .sequence;
        sequence = core::wrap_tensor(ggml_cont(ctx, sequence.tensor), sequence.shape);
        if (phonon_) {
            // Instance normalization over the frame axis, two-pass like the export
            // (mirrors the decoder's inorm helper), then LeakyReLU(0.2): the
            // decoder's front conv consumes this, while the front's residual
            // adds the pre-norm BiLSTM output (exposed as hidden_pre).
            frame_traces_["hidden_pre"] = sequence.tensor;
            const double inv = 1.0 / static_cast<double>(frames);
            auto * mean = ggml_scale(ctx, ggml_sum_rows(ctx, ggml_cont(ctx, ggml_transpose(ctx, sequence.tensor))), inv);
            auto * centered = ggml_sub(ctx, sequence.tensor, ggml_reshape_2d(ctx, mean, proj_dim, 1));
            auto * variance =
                ggml_scale(ctx, ggml_sum_rows(ctx, ggml_cont(ctx, ggml_transpose(ctx, ggml_sqr(ctx, centered)))), inv);
            auto * denom = ggml_sqrt(ctx, ggml_add(ctx, variance, trunk_eps_.tensor));
            auto * normalized = ggml_div(ctx, centered, ggml_reshape_2d(ctx, denom, proj_dim, 1));
            auto * scaled = ggml_add(ctx, ggml_mul(ctx, normalized, trunk_norm_scale_), trunk_norm_bias_);
            sequence.tensor = ggml_leaky_relu(ctx, scaled, 0.2F, false);
        }
        frame_traces_["hidden"] = sequence.tensor;
        for (auto & item : frame_traces_) {
            ggml_set_output(item.second);
            ggml_build_forward_expand(frame_graph_.graph(), item.second);
        }
        frame_graph_.allocate();
        ++builds_;
    }

    TextSideResult run(const TextSideInput & input) {
        const auto length = static_cast<int64_t>(input.ids.size());
        if (length < 2 || length > kMaxTokens)
            throw std::invalid_argument("mesm-tts text side expects 2..512 token ids");
        if (!std::isfinite(input.speed) || input.speed <= 0.0F)
            throw std::invalid_argument("mesm-tts text side requires a finite positive speed");
        for (const auto id : input.ids)
            if (id < 0 || id >= vocab) throw std::invalid_argument("invalid mesm-tts token id");
        if (tokens_ != length) build_duration(length);
        ggml_backend_tensor_set(ids_, input.ids.data(), 0, ggml_nbytes(ids_));
        std::vector<int32_t> positions(static_cast<size_t>(length));
        std::iota(positions.begin(), positions.end(), 0);
        ggml_backend_tensor_set(position_, positions.data(), 0, ggml_nbytes(position_));
        duration_graph_.compute();

        TextSideResult result;
        auto read = [](ggml_tensor * tensor) {
            std::vector<float> values(ggml_nelements(tensor));
            ggml_backend_tensor_get(tensor, values.data(), 0, ggml_nbytes(tensor));
            finite(values);
            return values;
        };
        // round(exp(proj + bias) / speed) with ties-to-even, clipped to a minimum
        // of one half-frame; the frame count is the number of global pair
        // boundaries. v2f/v2g instead sum a sigmoid over duration bins.
        int64_t frames = 0;
        result.durations.reserve(static_cast<size_t>(length));
        int64_t total_half = 0;
        std::vector<float> projections, sums;
        float dur_bias = 0.0F;
        if (phonon_) ggml_backend_tensor_get(dur_bias_, &dur_bias, 0, sizeof(float));
        if (phonon_) {
            projections = read(traces_["dur_proj"]);
            for (const float value : projections) {
                const auto rounded = std::nearbyint(std::exp(value + dur_bias) / input.speed);
                const auto duration = std::max<int64_t>(1, rounded);
                result.durations.push_back(duration);
                total_half += duration;
            }
            frames = (total_half + 1) / 2;
        } else {
            // round(dur / speed) with ties-to-even, clipped to a minimum of one frame.
            sums = read(traces_["dur_sums"]);
            for (const float value : sums) {
                const auto rounded = std::nearbyint(value / input.speed);
                const auto duration = std::max<int64_t>(1, static_cast<int64_t>(rounded));
                result.durations.push_back(duration);
                frames += duration;
            }
        }
        result.frames = frames;
        for (const auto & item : traces_) {
            if (item.first != "dur_sums" && item.first != "dur_proj") result.traces[item.first] = read(item.second);
        }
        if (phonon_) result.traces["dur_proj"] = std::move(projections);
        else result.traces["dur_sums"] = std::move(sums);
        if (frames <= 0) throw std::runtime_error("mesm-tts durations produced no frames");

        if (v2g_) {
            // v2g has no length-regulator BiLSTM: the decoder performs the frame
            // expansion itself. Hand over the token-level MLP features and the
            // final WaveNet block's pre-convolution norm output (the "hidden" the
            // frame expansion gathers), both [tokens, channels] row-major.
            result.features = result.traces["mlp_out"];
            result.hidden = result.traces["lstm_norm"];
            result.traces["features"] = result.features;
            result.traces["hidden"] = result.hidden;
            if (!retain_traces_) {
                for (auto it = result.traces.begin(); it != result.traces.end();) {
                    if (it->first != "features" && it->first != "hidden") it = result.traces.erase(it);
                    else ++it;
                }
            }
            return result;
        }

        if (phonon_) {
            // The content path consumes the token-level pre-projection norm output.
            result.features = result.traces["proj_ln"];
        }

        if (frame_tokens_ != length || frame_frames_ != frames) build_frames(length, frames);
        // Frame f belongs to the first token whose pair boundary (cumulative
        // half-frames plus one, halved) exceeds f; a pair may straddle a token
        // boundary. v2f/v2g instead use the first token whose inclusive
        // cumulative frame count exceeds f.
        std::vector<int64_t> boundary(static_cast<size_t>(length), 0);
        int64_t total = 0;
        for (int64_t t = 0; t < length; ++t) {
            total += result.durations[static_cast<size_t>(t)];
            boundary[static_cast<size_t>(t)] = phonon_ ? (total + 1) / 2 : total;
        }
        std::vector<int32_t> index(static_cast<size_t>(frames));
        int64_t token = 0;
        for (int64_t f = 0; f < frames; ++f) {
            while (token + 1 < length && boundary[static_cast<size_t>(token)] <= f) ++token;
            index[static_cast<size_t>(f)] = static_cast<int32_t>(token);
        }
        if (phonon_) {
            // The content path concatenates per-frame regulator timing: the
            // pair position within the token, the token's pair width and its
            // reciprocal (width_t = boundary_t - boundary_{t-1}).
            result.timing.reserve(static_cast<size_t>(frames) * 3);
            for (int64_t f = 0; f < frames; ++f) {
                const auto t = static_cast<size_t>(index[static_cast<size_t>(f)]);
                const double prefix = t == 0 ? 0.0 : static_cast<double>(boundary[t - 1]);
                const double width = static_cast<double>(boundary[t]) - prefix;
                result.timing.push_back(static_cast<float>((f - prefix + 0.5) / width));
                result.timing.push_back(static_cast<float>(width / 10.0));
                result.timing.push_back(static_cast<float>(1.0 / width));
            }
            result.frame_index = index;
        }
        // The traces hold the raw (channels, time) layouts the gather expects.
        if (!phonon_)
            ggml_backend_tensor_set(mlp_in_, result.traces["mlp_out"].data(), 0, mlp_dim * length * sizeof(float));
        ggml_backend_tensor_set(hidden_in_, result.traces["lstm_norm"].data(), 0, proj_dim * length * sizeof(float));
        ggml_backend_tensor_set(frame_index_, index.data(), 0, frames * sizeof(int32_t));
        frame_graph_.compute();
        for (const auto & item : frame_traces_) {
            // Gather outputs are already row-major [frames, channels].
            result.traces[item.first] = read(item.second);
        }
        if (const auto features = result.traces.find("features"); features != result.traces.end())
            result.features = features->second;
        result.hidden = result.traces["hidden"];
        if (const auto pre = result.traces.find("hidden_pre"); pre != result.traces.end())
            result.hidden_pre = pre->second;
        if (!retain_traces_) {
            for (auto it = result.traces.begin(); it != result.traces.end();) {
                if (it->first != "features" && it->first != "hidden") it = result.traces.erase(it);
                else ++it;
            }
        }
        frame_tokens_ = length;
        frame_frames_ = frames;
        return result;
    }

  private:
    // Traces must own their storage: a view's buffer can be recycled by later nodes.
    void trace(core::ModuleBuildContext & context, const std::string & name, ggml_tensor * tensor) {
        traces_[name] = ggml_cont(context.ggml, tensor);
    }

    // Variant widths inferred from the weight shapes in the constructor.
    int64_t model_dim = 0, loop_ffn = 0, mlp_dim = 0, features_dim = 0, proj_dim = 0, wnet_ffn = 0,
            lstm_hidden = 0, head_dim = 0;
    bool v2g_ = false, phonon_ = false;
    modules::NormWeights wnet3_pre_norm_;
    ggml_tensor * trunk_norm_scale_ = nullptr, * trunk_norm_bias_ = nullptr, * dur_bias_ = nullptr;
    core::TensorValue trunk_eps_;
    core::BackendWeightStore weights_;
    core::PreparedGraph duration_graph_, frame_graph_;
    modules::LinearWeights in_proj_, loop_qkv_, loop_attn_out_, loop_ffn_up_, loop_ffn_down_, mlp_up_, mlp_down_,
        proj_, duration_;
    modules::NormWeights emb_norm_, loop_post_norm_, loop_pre_norm_, out_norm_;
    std::array<modules::NormWeights, wnet_blocks> norm_{};
    std::array<modules::LinearWeights, wnet_blocks> ffn_up_{}, ffn_down_{};
    std::array<core::TensorValue, wnet_blocks> dw_{};
    std::array<ggml_tensor *, wnet_blocks> dw_bias_{};
    modules::BidirectionalLSTMWeights lstm_;
    core::TensorValue zero_hidden_, zero_cell_;
    ggml_tensor * embedding_ = nullptr, * position_weight_ = nullptr;
    ggml_tensor * ids_ = nullptr, * position_ = nullptr;
    ggml_tensor * mlp_in_ = nullptr, * hidden_in_ = nullptr, * frame_index_ = nullptr;
    std::map<std::string, ggml_tensor *> traces_, frame_traces_;
    int64_t tokens_ = 0, frame_tokens_ = 0, frame_frames_ = 0;
    size_t builds_ = 0;
    bool retain_traces_ = true;
};

TextSide::TextSide(const assets::TensorSource & source, const core::ExecutionContext & execution, bool retain_traces)
    : impl_(std::make_unique<Impl>(source, execution, retain_traces)) {}
TextSide::~TextSide() = default;
TextSideResult TextSide::run(const TextSideInput & input) { return impl_->run(input); }
void TextSide::reset() { impl_->reset(); }
size_t TextSide::graph_builds() const { return impl_->graph_builds(); }

}  // namespace engine::community_models::mesm_tts