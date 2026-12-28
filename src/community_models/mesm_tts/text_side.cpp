#include "engine/community_models/mesm_tts/text_side.h"

#include "engine/framework/modules/streaming_conv_modules.h"
#include "engine/framework/modules/structural_modules.h"

#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/attention/scaled_dot_product_attention.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/recurrent_modules.h"
#include "weights.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace engine::community_models::mesm_tts {
namespace {

// The export normalizes the transformer stack with 1e-12 and the WaveNet stack with 1e-5.
constexpr float kTransformerEps = 1.0e-12F, kWaveNetEps = 1.0e-5F;
constexpr std::array<int64_t, wnet_blocks> kDilations{1, 2, 4, 1};

void finite(const std::vector<float> & values) {
    if (!std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); }))
        throw std::invalid_argument("mesm-tts text side produced nonfinite values");
}

}  // namespace

class TextSide::Impl {
  public:
    Impl(const ModelAssets & model, const core::ExecutionContext & execution)
        : w_(model, execution),
          duration_graph_(execution, {"mesm_tts.text_side.duration", 8 * 1024 * 1024, 32768}),
          frame_graph_(execution, {"mesm_tts.text_side.frames", 64 * 1024 * 1024, 262144}) {}

    void reset() {
        duration_graph_.reset();
        frame_graph_.reset();
        tokens_ = frame_tokens_ = frame_frames_ = 0;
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

    void build_duration(int64_t length) {
        duration_graph_.reset();
        tokens_ = 0;
        auto context = duration_graph_.build_context();
        auto * ctx = context.ggml;
        ids_ = core::make_tensor(context, GGML_TYPE_I32, core::TensorShape::from_dims({length}));
        ggml_set_input(ids_.tensor);
        position_ = core::make_tensor(context, GGML_TYPE_I32, core::TensorShape::from_dims({length}));
        ggml_set_input(position_.tensor);
        auto * emb = ggml_get_rows(ctx, w_.embedding, ids_.tensor);
        auto * pos = ggml_get_rows(ctx, w_.position_weight, position_.tensor);
        auto * x = norm(context, ggml_add(ctx, emb, pos), w_.emb_norm, token_dim, kTransformerEps, length);
        x = project(context, x, w_.in_proj, token_dim, w_.model_dim, length);
        modules::ScaledDotProductAttentionConfig attention;
        attention.head_dim = w_.head_dim;
        for (int layer = 0; layer < layers; ++layer) {
            if (layer > 0) x = norm(context, x, w_.loop_pre_norm, w_.model_dim, kTransformerEps, length);
            auto * qkv = ggml_cont(ctx, project(context, x, w_.loop_qkv, w_.model_dim, 3 * w_.model_dim, length));
            const auto split = [&](int part) {
                auto * view = ggml_cont(ctx, ggml_view_2d(ctx, qkv, w_.model_dim, length, qkv->nb[1],
                                           static_cast<size_t>(part) * w_.model_dim * sizeof(float)));
                view = ggml_reshape_3d(ctx, view, w_.head_dim, heads, length);
                return ggml_cont(ctx, ggml_permute(ctx, view, 0, 2, 1, 3));
            };
            auto * q = split(0);
            auto * k = split(1);
            auto * v = split(2);
            modules::ScaledDotProductAttentionModule attention_module(attention);
            auto * attn = attention_module
                                .build(context, core::wrap_tensor(q, core::TensorShape::from_dims({1, heads, length, w_.head_dim})),
                                       core::wrap_tensor(k, core::TensorShape::from_dims({1, heads, length, w_.head_dim})),
                                       core::wrap_tensor(v, core::TensorShape::from_dims({1, heads, length, w_.head_dim})))
                                .tensor;
            // The attention output is dense (dim, heads, time): features are h*dim+d.
            auto * merged = ggml_reshape_2d(ctx, ggml_cont(ctx, attn), w_.model_dim, length);
            x = ggml_add(ctx, x, project(context, merged, w_.loop_attn_out, w_.model_dim, w_.model_dim, length));
            auto * normalized = norm(context, x, w_.loop_post_norm, w_.model_dim, kTransformerEps, length);
            auto * ffn = project(context, gelu(context,
                                 project(context, normalized, w_.loop_ffn_up, w_.model_dim, w_.loop_ffn, length)),
                w_.loop_ffn_down, w_.loop_ffn, w_.model_dim, length);
            x = ggml_add(ctx, normalized, ffn);
        }
        x = norm(context, x, w_.loop_pre_norm, w_.model_dim, kTransformerEps, length);
        if (w_.architecture == Architecture::Phonon) {
            token_features_ = ggml_cont(ctx, x);
        } else {
            auto * mlp = project(context, gelu(context, project(context, x, w_.mlp_up, w_.model_dim, w_.mlp_dim, length)),
                w_.mlp_down, w_.mlp_dim, w_.features_dim, length);
            token_features_ = ggml_cont(ctx, mlp);
        }
        auto * stream = project(context, x, w_.proj, w_.model_dim, w_.proj_dim, length);
        for (int block = 0; block < wnet_blocks; ++block) {
            if (block == wnet_blocks - 1) {
                // The export normalizes before the final block's convolution and
                // feeds that normalized stream to both the convolution and the LSTM.
                stream = norm(context, stream, w_.norm[block], w_.proj_dim,
                    kWaveNetEps, length);
                token_hidden_ = ggml_cont(ctx, stream);
            }
            const int dilation = kDilations[block];
            const modules::TransposeModule swap({{0, 2, 1, 3}, 3});
            auto input = core::wrap_tensor(stream, core::TensorShape::from_dims({1, length, w_.proj_dim}));
            auto filtered = modules::DepthwiseConv1dModule({w_.proj_dim, 5, 1, 2 * dilation, dilation})
                .build(context, swap.build(context, input), w_.dw[block]);
            auto * conv = ggml_cont(ctx, swap.build(context, filtered).tensor);
            auto * normalized = norm(context, conv, block == wnet_blocks - 1 ? w_.out_norm : w_.norm[block],
                w_.proj_dim, kWaveNetEps, length);
            auto * ffn = project(context, gelu(context,
                                 project(context, normalized, w_.ffn_up[block], w_.proj_dim, w_.wnet_ffn, length)),
                w_.ffn_down[block], w_.wnet_ffn, w_.proj_dim, length);
            stream = ggml_add(ctx, stream, ffn);
        }
        // Phonon applies the bias before exponentiating the duration in run().
        auto * projected = w_.architecture == Architecture::Phonon ? ggml_mul_mat(ctx, w_.duration.weight.tensor, stream)
                                   : project(context, stream, w_.duration, w_.proj_dim, dur_bins, length);
        if (w_.architecture == Architecture::Phonon) {
            // Raw scalar projection; run() applies exp, the bias and the speed scale.
            durations_ = ggml_cont(ctx, projected);
        } else {
            const auto scores = modules::SigmoidModule().build(context, core::wrap_tensor(projected, x_shape(projected)));
            durations_ = ggml_cont(ctx, ggml_sum_rows(ctx, scores.tensor));
        }
        for (auto * tensor : {durations_, token_hidden_, token_features_}) {
            ggml_set_output(tensor);
            ggml_build_forward_expand(duration_graph_.graph(), tensor);
        }
        duration_graph_.allocate();
        tokens_ = length;
        ++builds_;
    }

    void build_frames(int64_t length, int64_t frames) {
        frame_graph_.reset();
        frame_tokens_ = frame_frames_ = 0;
        auto context = frame_graph_.build_context();
        auto * ctx = context.ggml;
        if (w_.architecture != Architecture::Phonon) mlp_in_ = core::make_tensor(context, GGML_TYPE_F32, core::TensorShape::from_dims({length, w_.mlp_dim}));
        if (w_.architecture != Architecture::Phonon) ggml_set_input(mlp_in_.tensor);
        hidden_in_ = core::make_tensor(context, GGML_TYPE_F32, core::TensorShape::from_dims({length, w_.proj_dim}));
        ggml_set_input(hidden_in_.tensor);
        frame_index_ = core::make_tensor(context, GGML_TYPE_I32, core::TensorShape::from_dims({frames}));
        ggml_set_input(frame_index_.tensor);
        if (w_.architecture != Architecture::Phonon) {
            auto * features = ggml_get_rows(ctx, mlp_in_.tensor, frame_index_.tensor);
            frame_features_ = features;
        }
        auto * hidden = ggml_get_rows(ctx, hidden_in_.tensor, frame_index_.tensor);
        auto sequence = modules::BidirectionalLSTMModule(modules::LSTMSequenceConfig{w_.proj_dim, w_.lstm_hidden})
                            .build(context, core::wrap_tensor(hidden, core::TensorShape::from_dims({frames, w_.proj_dim})),
                                   w_.zero_hidden, w_.zero_cell, w_.zero_hidden, w_.zero_cell, w_.lstm)
                            .sequence;
        sequence = core::wrap_tensor(ggml_cont(ctx, sequence.tensor), sequence.shape);
        if (w_.architecture == Architecture::Phonon) {
            // Instance normalization over the frame axis, two-pass like the export
            // (mirrors the decoder's inorm helper), then LeakyReLU(0.2): the
            // decoder's front conv consumes this, while the front's residual
            // adds the pre-norm BiLSTM output (exposed as hidden_pre).
            frame_pre_ = sequence.tensor;
            const double inv = 1.0 / static_cast<double>(frames);
            auto * mean = ggml_scale(ctx, ggml_sum_rows(ctx, ggml_cont(ctx, ggml_transpose(ctx, sequence.tensor))), inv);
            auto * centered = ggml_sub(ctx, sequence.tensor, ggml_reshape_2d(ctx, mean, w_.proj_dim, 1));
            auto * variance =
                ggml_scale(ctx, ggml_sum_rows(ctx, ggml_cont(ctx, ggml_transpose(ctx, ggml_sqr(ctx, centered)))), inv);
            auto * denom = ggml_sqrt(ctx, ggml_add(ctx, variance, w_.trunk_eps.tensor));
            auto * normalized = ggml_div(ctx, centered, ggml_reshape_2d(ctx, denom, w_.proj_dim, 1));
            auto * scaled = ggml_add(ctx, ggml_mul(ctx, normalized, w_.trunk_norm_scale), w_.trunk_norm_bias);
            sequence = modules::LeakyReluModule({0.2F}).build(context, core::wrap_tensor(scaled, sequence.shape));
        }
        frame_hidden_ = sequence.tensor;
        for (auto * tensor : {frame_features_, frame_hidden_, frame_pre_}) {
            if (!tensor) continue;
            ggml_set_output(tensor);
            ggml_build_forward_expand(frame_graph_.graph(), tensor);
        }
        frame_graph_.allocate();
        frame_tokens_ = length;
        frame_frames_ = frames;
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
        core::write_tensor_i32(ids_, input.ids);
        std::vector<int32_t> positions(static_cast<size_t>(length));
        std::iota(positions.begin(), positions.end(), 0);
        core::write_tensor_i32(position_, positions);
        duration_graph_.compute();

        TextSideResult result;
        auto read = [](ggml_tensor * tensor) {
            auto values = core::read_tensor_f32(tensor);
            finite(values);
            return values;
        };
        // round(exp(proj + bias) / speed) with ties-to-even, clipped to a minimum
        // of one half-frame; the frame count is the number of global pair
        // boundaries. v2f/v2g instead sum a sigmoid over duration bins.
        int64_t frames = 0;
        result.durations.reserve(static_cast<size_t>(length));
        int64_t total_half = 0;
        const auto scores = read(durations_);
        if (w_.architecture == Architecture::Phonon) {
            for (const float value : scores) {
                const auto rounded = std::nearbyint(std::exp(value + w_.dur_bias) / input.speed);
                const auto duration = std::max<int64_t>(1, rounded);
                result.durations.push_back(duration);
                total_half += duration;
            }
            frames = (total_half + 1) / 2;
        } else {
            // round(dur / speed) with ties-to-even, clipped to a minimum of one frame.
            for (const float value : scores) {
                const auto rounded = std::nearbyint(value / input.speed);
                const auto duration = std::max<int64_t>(1, static_cast<int64_t>(rounded));
                result.durations.push_back(duration);
                frames += duration;
            }
        }
        result.frames = frames;
        if (frames <= 0) throw std::runtime_error("mesm-tts durations produced no frames");
        const bool phonon = w_.architecture == Architecture::Phonon;
        auto features = read(token_features_);
        auto hidden = read(token_hidden_);
        if (w_.architecture == Architecture::HeartV2G) {
            result.features = std::move(features);
            result.hidden = std::move(hidden);
            return result;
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
            boundary[static_cast<size_t>(t)] = w_.architecture == Architecture::Phonon ? (total + 1) / 2 : total;
        }
        std::vector<int32_t> index(static_cast<size_t>(frames));
        int64_t token = 0;
        for (int64_t f = 0; f < frames; ++f) {
            while (token + 1 < length && boundary[static_cast<size_t>(token)] <= f) ++token;
            index[static_cast<size_t>(f)] = static_cast<int32_t>(token);
        }
        if (w_.architecture == Architecture::Phonon) {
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
        if (!phonon) core::write_tensor_f32(mlp_in_, features);
        core::write_tensor_f32(hidden_in_, hidden);
        core::write_tensor_i32(frame_index_, index);
        frame_graph_.compute();
        result.features = phonon ? std::move(features) : read(frame_features_);
        result.hidden = read(frame_hidden_);
        if (phonon) result.hidden_pre = read(frame_pre_);
        return result;
    }

  private:
    TextWeights w_;
    core::PreparedGraph duration_graph_, frame_graph_;
    core::TensorValue ids_, position_;
    core::TensorValue mlp_in_, hidden_in_, frame_index_;
    ggml_tensor * durations_ = nullptr, * token_features_ = nullptr, * token_hidden_ = nullptr;
    ggml_tensor * frame_features_ = nullptr, * frame_hidden_ = nullptr, * frame_pre_ = nullptr;
    int64_t tokens_ = 0, frame_tokens_ = 0, frame_frames_ = 0;
    size_t builds_ = 0;
};

TextSide::TextSide(const ModelAssets & model, const core::ExecutionContext & execution)
    : impl_(std::make_unique<Impl>(model, execution)) {}
TextSide::~TextSide() = default;
TextSideResult TextSide::run(const TextSideInput & input) { return impl_->run(input); }
void TextSide::reset() { impl_->reset(); }
size_t TextSide::graph_builds() const { return impl_->graph_builds(); }

}  // namespace engine::community_models::mesm_tts
