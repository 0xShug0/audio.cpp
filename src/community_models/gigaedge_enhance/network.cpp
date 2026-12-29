#include "engine/community_models/gigaedge_enhance/network.h"

#include "engine/community_models/gigaedge_enhance/rknn_quality48.h"
#include "weights.h"

#include "engine/framework/core/backend.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/conv_modules.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/streaming_conv_modules.h"
#include "engine/framework/modules/structural_modules.h"

#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace engine::community_models::gigaedge_enhance {
namespace {

using core::TensorShape;
using core::TensorValue;

constexpr float kEps = 1.0e-10f;
constexpr float kLog10Factor = 4.3429448190325182765f;  // 10 / ln(10)
constexpr float kTwoPi = 6.2831853071795864769f;
constexpr float kLayerNormEps = 1.0e-5f;
constexpr float kCirmLimit = 9.9f;

TensorShape shape1(int64_t a) { return TensorShape::from_dims({a}); }
TensorShape shape2(int64_t a, int64_t b) { return TensorShape::from_dims({a, b}); }
TensorShape shape3(int64_t a, int64_t b, int64_t c) { return TensorShape::from_dims({a, b, c}); }
TensorShape shape4(int64_t a, int64_t b, int64_t c, int64_t d) { return TensorShape::from_dims({a, b, c, d}); }

void fast8_dynamic_quantize_u8_cpu(ggml_tensor * dst, const ggml_tensor * src, int ith, int, void *) {
    if (ith != 0 || src->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return;
    const int64_t elements = ggml_nelements(src);
    if (elements <= 0) return;
    const float * input = static_cast<const float *>(src->data);
    float * output = static_cast<float *>(dst->data);
    float minimum = 0.0f;
    float maximum = 0.0f;
    for (int64_t i = 0; i < elements; ++i) {
        minimum = std::min(minimum, input[i]);
        maximum = std::max(maximum, input[i]);
    }
    const float scale = maximum == minimum ? 1.0f : (maximum - minimum) / 255.0f;
    const int zero_point = static_cast<int>(
        std::min(255.0f, std::max(0.0f, std::nearbyintf(-minimum / scale))));
    const float low = static_cast<float>(-zero_point);
    const float high = static_cast<float>(255 - zero_point);
    for (int64_t i = 0; i < elements; ++i) {
        const float quantized = std::min(high, std::max(low, std::nearbyintf(input[i] / scale)));
        output[i] = static_cast<float>(static_cast<int>(quantized)) * scale;
    }
}

struct Fast8FakeQuantParams {
    float scale;
    int zero_point;
};

void fast8_fake_quant_fixed_cpu(ggml_tensor * dst, const ggml_tensor * src, int ith, int, void * userdata) {
    if (ith != 0 || src->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return;
    const auto * params = static_cast<const Fast8FakeQuantParams *>(userdata);
    const auto * input = static_cast<const float *>(src->data);
    auto * output = static_cast<float *>(dst->data);
    const float low = static_cast<float>(-params->zero_point);
    const float high = static_cast<float>(255 - params->zero_point);
    for (int64_t i = 0; i < ggml_nelements(src); ++i) {
        const float rounded = std::min(high, std::max(low, std::nearbyintf(input[i] / params->scale)));
        output[i] = static_cast<float>(static_cast<int>(rounded)) * params->scale;
    }
}

struct PrefixValues {
    std::vector<float> mel_fb_in;
    std::vector<float> mel_mod;
    std::vector<float> sb_scale;
    std::vector<float> sb_bias;
};

struct GraphPrefix {
    TensorValue mel_fb_in;
    TensorValue mel_mod;
    TensorValue sb_scale;
    TensorValue sb_bias;
};

core::PreparedGraphConfig prepared_graph_config(bool prefix_only) {
    constexpr size_t kGraphNodes = 16384;
    return {
        prefix_only ? "gigaedge_enhance.rknn_prefix" : "gigaedge_enhance.network",
        kGraphNodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(kGraphNodes, false),
        kGraphNodes,
        64 * 1024,
    };
}

class Graph {
public:
    Graph(const core::ExecutionContext & execution, const NetworkWeights & weights, const Config & config,
          bool prefix_only)
        : execution_(execution), weights_(weights), config_(config), prefix_only_(prefix_only),
          graph_(execution, prepared_graph_config(prefix_only)), ctx_(graph_.build_context()) {
        if (prefix_only_ && (config_.hybrid || config_.fast8)) {
            throw std::runtime_error("GigaEdge Enhance RKNN prefix graph requires quality48");
        }
        const auto started = std::chrono::steady_clock::now();
        if (prefix_only_) {
            create_prefix_states();
            const auto freqs = config_.num_freqs;
            input_ = core::make_tensor(ctx_, GGML_TYPE_F32, shape1(freqs)).tensor;
            ggml_set_input(input_);
            auto mag = core::wrap_tensor(input_, shape1(freqs));
            auto prefix = discriminative_prefix(mag);
            const auto materialize = [&](const TensorValue & value) {
                return tv(ggml_cont(ctx_.ggml, value.tensor), value.shape);
            };
            prefix_outputs_ = {
                materialize(prefix.mel_fb_in),
                materialize(prefix.mel_mod),
                materialize(prefix.sb_scale),
                materialize(prefix.sb_bias),
            };
            for (auto & output : prefix_outputs_) {
                if (ggml_nelements(output.tensor) != config_.num_mels) {
                    throw std::runtime_error("GigaEdge Enhance unexpected prefix output shape");
                }
                ggml_set_output(output.tensor);
                ggml_build_forward_expand(graph_.graph(), output.tensor);
            }
        } else {
            const auto freqs = config_.num_freqs;
            if (config_.fast8) {
                create_fast8_states();
                input_ = core::make_tensor(ctx_, GGML_TYPE_F32, shape1(freqs)).tensor;
                ggml_set_input(input_);
                auto mag = core::wrap_tensor(input_, shape1(freqs));
                outputs_ = {core::ensure_backend_addressable_layout(ctx_, fast8_mask(mag))};
            } else {
                create_prefix_states();
                create_fb_model_states();
                create_blender_states();
                if (config_.hybrid) create_generator_states();
                if (config_.hybrid) {
                    input_ = core::make_tensor(ctx_, GGML_TYPE_F32, shape2(freqs, 2)).tensor;
                    ggml_set_input(input_);
                    auto ri = core::wrap_tensor(input_, shape2(freqs, 2));
                    outputs_ = {core::ensure_backend_addressable_layout(ctx_, hybrid_frame(ri))};
                } else {
                    input_ = core::make_tensor(ctx_, GGML_TYPE_F32, shape1(freqs)).tensor;
                    ggml_set_input(input_);
                    auto mag = core::wrap_tensor(input_, shape1(freqs));
                    outputs_ = {core::ensure_backend_addressable_layout(ctx_, discriminative_mask(mag))};
                }
            }
            if (outputs_.front().shape.last_dim() != 2 || outputs_.front().shape.dims[0] != freqs) {
                throw std::runtime_error("GigaEdge Enhance unexpected output shape");
            }
            ggml_set_output(outputs_.front().tensor);
            ggml_build_forward_expand(graph_.graph(), outputs_.front().tensor);
        }
        for (auto * update : updates_) ggml_build_forward_expand(graph_.graph(), update);
        graph_.allocate_persistent();
        graph_.allocate();
        // PreparedGraph allocation leaves persistent values uninitialized.
        graph_.clear_persistent();
        debug::timing_log_scalar("gigaedge_enhance.graph.build_ms", debug::elapsed_ms(started));
    }

    void clear_states() { graph_.clear_persistent(); }

    void initialize_prefix_states(const std::vector<float> & noise_psd) {
        const auto mel_bins = config_.num_mels;
        const auto set = [&](const TensorValue & target, const std::vector<float> & values) {
            if (!target.valid() || target.shape.num_elements() != mel_bins) {
                throw std::runtime_error("GigaEdge Enhance state initialization mismatch");
            }
            ggml_backend_tensor_set(target.tensor, values.data(), 0, values.size() * sizeof(float));
        };
        std::vector<float> prev_gamma(static_cast<size_t>(mel_bins), 1.0f);
        set(states_.fb_snr_noise_psd, noise_psd);
        set(states_.sb_snr_noise_psd, noise_psd);
        set(states_.fb_snr_prev_gamma, prev_gamma);
        set(states_.sb_snr_prev_gamma, prev_gamma);
        ggml_backend_synchronize(execution_.backend());
    }

    std::vector<float> run_quality(const std::vector<float> & magnitude) {
        if (prefix_only_) throw std::runtime_error("GigaEdge Enhance prefix graph has no full output");
        return run_frame(magnitude, static_cast<size_t>(config_.num_freqs), "magnitude");
    }

    std::vector<float> run_hybrid(const std::vector<float> & noisy_ri) {
        if (prefix_only_) throw std::runtime_error("GigaEdge Enhance prefix graph has no full output");
        return run_frame(noisy_ri, static_cast<size_t>(config_.num_freqs) * 2, "complex");
    }

    PrefixValues run_prefix(const std::vector<float> & magnitude) {
        if (!prefix_only_) throw std::runtime_error("GigaEdge Enhance graph is not the RKNN prefix graph");
        const auto freqs = config_.num_freqs;
        if (magnitude.size() != static_cast<size_t>(freqs) || prefix_outputs_.size() != 4) {
            throw std::runtime_error("GigaEdge Enhance prefix input or output size mismatch");
        }
        ggml_backend_tensor_set(input_, magnitude.data(), 0, magnitude.size() * sizeof(float));
        graph_.compute();
        const auto read = [&](const TensorValue & value) {
            if (ggml_nelements(value.tensor) != config_.num_mels)
                throw std::runtime_error("GigaEdge Enhance prefix output shape mismatch");
            std::vector<float> out(static_cast<size_t>(config_.num_mels));
            ggml_backend_tensor_get(value.tensor, out.data(), 0, out.size() * sizeof(float));
            return out;
        };
        return {
            read(prefix_outputs_[0]),
            read(prefix_outputs_[1]),
            read(prefix_outputs_[2]),
            read(prefix_outputs_[3]),
        };
    }

private:
    struct States {
        TensorValue fb_snr_noise_psd;
        TensorValue fb_snr_prev_gamma;
        TensorValue sb_snr_noise_psd;
        TensorValue sb_snr_prev_gamma;
        std::array<TensorValue, 2> fb_hidden;
        TensorValue sb_processor_history;
        std::vector<TensorValue> blender_history;
        std::array<TensorValue, 2> generator_hidden;
        std::array<TensorValue, 2> fast8_hidden;
        std::array<TensorValue, 2> fast8_cell;
        TensorValue fast8_conv1_history;
        TensorValue fast8_conv3_history;
    };

    TensorValue make_state(const TensorShape & shape) {
        auto value = core::make_tensor(graph_.persistent_build_context(), GGML_TYPE_F32, shape);
        ggml_set_input(value.tensor);
        return value;
    }

    void create_prefix_states() {
        const auto mel_bins = config_.num_mels;
        const auto width = shape1(mel_bins);
        states_.fb_snr_noise_psd = make_state(width);
        states_.fb_snr_prev_gamma = make_state(width);
        states_.sb_snr_noise_psd = make_state(width);
        states_.sb_snr_prev_gamma = make_state(width);
    }

    void create_fb_model_states() {
        const auto hidden = config_.fb_hidden_size;
        states_.fb_hidden[0] = make_state(shape2(1, hidden));
        states_.fb_hidden[1] = make_state(shape2(1, hidden));
    }

    void create_blender_states() {
        const auto channels = 2 * config_.num_mels;
        const auto sb_kernel = weights_.blender.sb_processor.depthwise1.weight.shape.dims[2];
        if (sb_kernel > 1) states_.sb_processor_history = make_state(shape2(config_.num_mels, sb_kernel - 1));
        states_.blender_history.resize(weights_.blender.blocks.size());
        for (size_t i = 0; i < weights_.blender.blocks.size(); ++i) {
            const auto kernel = weights_.blender.blocks[i].depthwise1.weight.shape.dims[2];
            if (kernel > 1) states_.blender_history[i] = make_state(shape2(channels, kernel - 1));
        }
    }

    void create_generator_states() {
        if (weights_.generator.temporal_blocks.size() != static_cast<size_t>(kGeneratorTemporalBlocks)) {
            throw std::runtime_error("GigaEdge Enhance invalid generator temporal block count");
        }
        const auto shape = shape2(config_.num_mels, kGeneratorTemporalHidden);
        for (auto & state : states_.generator_hidden) state = make_state(shape);
    }

    void create_fast8_states() {
        const auto hidden = config_.fb_hidden_size;
        const auto hidden_shape = shape2(1, hidden);
        for (size_t i = 0; i < states_.fast8_hidden.size(); ++i) {
            states_.fast8_hidden[i] = make_state(hidden_shape);
            states_.fast8_cell[i] = make_state(hidden_shape);
        }
        const auto history_shape = shape3(1, 2 * config_.num_mels, 2);
        states_.fast8_conv1_history = make_state(history_shape);
        states_.fast8_conv3_history = make_state(history_shape);
    }

    std::vector<float> run_frame(const std::vector<float> & values, size_t expected, const char * what) {
        if (values.size() != expected)
            throw std::runtime_error(std::string("GigaEdge Enhance ") + what + " input size mismatch");
        ggml_backend_tensor_set(input_, values.data(), 0, values.size() * sizeof(float));
        graph_.compute();
        std::vector<float> out(static_cast<size_t>(config_.num_freqs) * 2);
        ggml_backend_tensor_get(outputs_.front().tensor, out.data(), 0, out.size() * sizeof(float));
        return out;
    }

    TensorValue tv(ggml_tensor * tensor, const TensorShape & shape) const {
        return core::wrap_tensor(tensor, shape);
    }

    TensorValue reshape(TensorValue value, const TensorShape & shape) {
        return core::reshape_tensor(ctx_, cont(value), shape);
    }

    TensorValue cont(TensorValue value) { return core::ensure_backend_addressable_layout(ctx_, value); }

    TensorValue transpose(TensorValue value, std::initializer_list<int> axes_list) {
        std::array<int, 4> axes = {0, 1, 2, 3};
        size_t index = 0;
        for (int axis : axes_list) axes[index++] = axis;
        return modules::TransposeModule({axes, value.shape.rank}).build(ctx_, value);
    }

    TensorValue transpose_cont(TensorValue value, std::initializer_list<int> axes) {
        return cont(transpose(value, axes));
    }

    TensorValue slice(TensorValue value, int axis, int64_t start, int64_t length) {
        return cont(modules::SliceModule({axis, start, length}).build(ctx_, value));
    }

    TensorValue concat(TensorValue lhs, TensorValue rhs, int axis) {
        return modules::ConcatModule({axis}).build(ctx_, lhs, rhs);
    }

    TensorValue add(TensorValue lhs, TensorValue rhs) {
        return modules::AddModule().build(ctx_, lhs, rhs);
    }

    TensorValue mul(TensorValue lhs, TensorValue rhs) {
        return modules::MulModule().build(ctx_, lhs, rhs);
    }

    TensorValue sub(TensorValue lhs, TensorValue rhs) {
        return tv(ggml_sub(ctx_.ggml, cont(lhs).tensor, cont(rhs).tensor), lhs.shape);
    }

    TensorValue scale_bias(TensorValue value, float scale, float bias) {
        return modules::ScaleBiasModule({scale, bias}).build(ctx_, value);
    }

    TensorValue clamp_value(TensorValue value, float lo, float hi) {
        return tv(ggml_clamp(ctx_.ggml, cont(value).tensor, lo, hi), value.shape);
    }

    TensorValue sqr(TensorValue value) { return tv(ggml_sqr(ctx_.ggml, cont(value).tensor), value.shape); }
    TensorValue sqrt_value(TensorValue value) { return tv(ggml_sqrt(ctx_.ggml, cont(value).tensor), value.shape); }
    TensorValue log_value(TensorValue value) { return tv(ggml_log(ctx_.ggml, cont(value).tensor), value.shape); }
    TensorValue cos_value(TensorValue value) { return tv(ggml_cos(ctx_.ggml, cont(value).tensor), value.shape); }
    TensorValue sin_value(TensorValue value) { return tv(ggml_sin(ctx_.ggml, cont(value).tensor), value.shape); }
    TensorValue sigmoid_value(TensorValue value) { return tv(ggml_sigmoid(ctx_.ggml, cont(value).tensor), value.shape); }
    TensorValue tanh_value(TensorValue value) { return tv(ggml_tanh(ctx_.ggml, cont(value).tensor), value.shape); }
    TensorValue div_value(TensorValue lhs, TensorValue rhs) {
        return tv(ggml_div(ctx_.ggml, cont(lhs).tensor, cont(rhs).tensor), lhs.shape);
    }

    TensorValue linear(TensorValue input, const modules::LinearWeights & weights) {
        if (!weights.weight.valid() || weights.weight.shape.rank != 2) {
            throw std::runtime_error("GigaEdge Enhance invalid linear binding");
        }
        return modules::LinearModule({weights.weight.shape.dims[1], weights.weight.shape.dims[0],
            weights.bias.has_value(), GGML_PREC_DEFAULT}).build(ctx_, input, weights);
    }

    TensorValue layer_norm(TensorValue input, const modules::NormWeights & weights, int64_t hidden) {
        return modules::LayerNormModule({hidden, kLayerNormEps}).build(ctx_, input, weights);
    }

    TensorValue pointwise_conv(TensorValue input, const modules::Conv1dWeights & weights) {
        if (!weights.weight.valid() || weights.weight.shape.rank != 3) {
            throw std::runtime_error("GigaEdge Enhance invalid pointwise convolution binding");
        }
        return modules::PointwiseConv1dModule({weights.weight.shape.dims[1], weights.weight.shape.dims[0],
            weights.bias.has_value()}).build(ctx_, input, weights);
    }

    // Conv1dModule has no groups option; apply one Conv1dModule per group over output slices.
    TensorValue grouped_conv1d(TensorValue input, const modules::Conv1dWeights & weights, int64_t groups) {
        if (!weights.weight.valid() || weights.weight.shape.rank != 3 || !weights.bias.has_value() || groups <= 0) {
            throw std::runtime_error("GigaEdge Enhance invalid grouped convolution binding");
        }
        const int64_t out_channels = weights.weight.shape.dims[0];
        const int64_t in_per_group = weights.weight.shape.dims[1];
        const int64_t kernel = weights.weight.shape.dims[2];
        if (out_channels % groups != 0 || input.shape.dims[1] != in_per_group * groups) {
            throw std::runtime_error("GigaEdge Enhance grouped convolution shape mismatch");
        }
        const int64_t out_per_group = out_channels / groups;
        TensorValue output;
        for (int64_t group = 0; group < groups; ++group) {
            auto x = slice(input, 1, group * in_per_group, in_per_group);
            auto w = slice(weights.weight, 0, group * out_per_group, out_per_group);
            auto b = slice(*weights.bias, 0, group * out_per_group, out_per_group);
            auto y = modules::Conv1dModule({in_per_group, out_per_group, kernel, 1, 0, 1, true})
                .build(ctx_, x, {w, b});
            output = output.valid() ? concat(output, y, 1) : y;
        }
        return output;
    }

    void update_state(TensorValue value, TensorValue target) {
        if (!target.valid()) throw std::runtime_error("GigaEdge Enhance missing state tensor");
        auto src = reshape(cont(value), target.shape);
        updates_.push_back(ggml_cpy(ctx_.ggml, src.tensor, target.tensor));
    }

    TensorValue snr_xi(TensorValue mel, TensorValue noise, TensorValue previous_gamma) {
        const auto mel_bins = config_.num_mels;
        const TensorShape vector_shape = shape1(mel_bins);
        core::validate_shape(noise, vector_shape, "snr noise state");
        core::validate_shape(previous_gamma, vector_shape, "snr gamma state");

        auto px = clamp_value(sqr(mel), kEps, std::numeric_limits<float>::max());
        auto noise_clamped = clamp_value(noise, kEps, std::numeric_limits<float>::max());
        auto ratio = div_value(px, noise_clamped);
        auto gamma = clamp_value(ratio, 1.0f, std::numeric_limits<float>::max());
        auto gamma_db = scale_bias(log_value(clamp_value(gamma, kEps, std::numeric_limits<float>::max())),
            kLog10Factor, 0.0f);
        auto spp = sigmoid_value(scale_bias(gamma_db, 1.5f, -4.5f));
        auto xi_extra = clamp_value(scale_bias(gamma, 1.0f, -1.0f), 0.0f, std::numeric_limits<float>::max());
        auto xi = clamp_value(add(scale_bias(previous_gamma, 0.95f, 0.0f),
            scale_bias(xi_extra, 0.05f, 0.0f)), 0.0f, std::numeric_limits<float>::max());
        auto one_minus_spp = scale_bias(spp, -1.0f, 1.0f);
        auto new_noise = add(scale_bias(noise, 0.98f, 0.0f),
            scale_bias(mul(px, one_minus_spp), 0.02f, 0.0f));
        update_state(new_noise, noise);
        update_state(gamma, previous_gamma);
        return xi;
    }

    TensorValue fourier_features(TensorValue log_snr, const TensorValue & basis) {
        const auto mel_bins = config_.num_mels;
        if (!basis.valid() || basis.shape.rank != 1 || basis.shape.dims[0] <= 0) {
            throw std::runtime_error("GigaEdge Enhance invalid Fourier basis binding");
        }
        const auto fourier_dim = basis.shape.dims[0];
        auto b = reshape(basis, shape2(fourier_dim, 1));
        auto row = reshape(log_snr, shape2(1, mel_bins));
        const auto target = shape2(fourier_dim, mel_bins);
        auto outer = mul(modules::RepeatModule({target}).build(ctx_, b),
                         modules::RepeatModule({target}).build(ctx_, row));
        auto phase = scale_bias(outer, kTwoPi, 0.0f);
        return concat(cos_value(phase), sin_value(phase), 0);
    }

    TensorValue snr_mlp(TensorValue input, const SnrEmbeddingWeights & weights) {
        auto y = linear(input, weights.proj0);
        y = modules::SiluModule().build(ctx_, y);
        return linear(y, weights.proj2);
    }

    TensorValue gru_step(TensorValue input, const modules::GRUCellWeights & weights, TensorValue hidden_state) {
        if (!weights.input.bias.has_value() || !weights.recurrent.bias.has_value()) {
            throw std::runtime_error("GigaEdge Enhance GRU binding is missing a bias");
        }
        const auto input_size = weights.input_size;
        const auto hidden = weights.hidden_size;
        if (input.shape.last_dim() != input_size || hidden <= 0) {
            throw std::runtime_error("GigaEdge Enhance GRU input size mismatch");
        }
        const auto batch = input.shape.prefix_elements();
        const TensorShape hidden_shape = shape2(batch, hidden);
        const auto projected = linear(input, weights.input);
        // No shared GRU cell module exists; HIP/Vulkan lack GGML_OP_GRU_SCAN,
        // so express the single-step reset-after cell with elementwise ops there.
        if (execution_.backend_type() == core::BackendType::Hip ||
            execution_.backend_type() == core::BackendType::Vulkan) {
            auto input_gates = reshape(projected, shape2(batch, 3 * hidden));
            const auto recurrent = linear(hidden_state, weights.recurrent);
            auto reset_gate = sigmoid_value(add(
                slice(input_gates, 1, 0, hidden), slice(recurrent, 1, 0, hidden)));
            auto update_gate = sigmoid_value(add(
                slice(input_gates, 1, hidden, hidden), slice(recurrent, 1, hidden, hidden)));
            auto candidate = tanh_value(add(
                slice(input_gates, 1, 2 * hidden, hidden),
                mul(reset_gate, slice(recurrent, 1, 2 * hidden, hidden))));
            auto next = add(candidate, mul(update_gate, sub(hidden_state, candidate)));
            update_state(next, hidden_state);
            return next;
        }
        auto * recurrent = ggml_cont(ctx_.ggml, ggml_permute(ctx_.ggml,
            weights.recurrent.weight.tensor, 1, 0, 2, 3));
        auto * scan = ggml_gru_scan(ctx_.ggml, projected.tensor, recurrent,
            weights.recurrent.bias->tensor, hidden_state.tensor);
        auto sequence = tv(scan, hidden_shape);
        update_state(sequence, hidden_state);
        return sequence;
    }

    TensorValue sequence_model(TensorValue mel_fb_in) {
        const auto mel_bins = config_.num_mels;
        auto x = layer_norm(mel_fb_in, weights_.fb_model.layer_norm1, mel_bins);
        auto h0 = gru_step(x, weights_.fb_model.gru[0], states_.fb_hidden[0]);
        auto h1 = gru_step(h0, weights_.fb_model.gru[1], states_.fb_hidden[1]);
        auto out = linear(h1, weights_.fb_model.fc_output_layer);
        out = tanh_value(out);
        out = layer_norm(out, weights_.fb_model.layer_norm2, mel_bins);
        return reshape(out, shape1(mel_bins));
    }

    TensorValue basic_resblock(TensorValue x, const ResidualBlockWeights & weights, bool subband,
                               TensorValue * history_state) {
        const auto channels = weights.depthwise1.weight.shape.dims[0];
        const auto k1 = weights.depthwise1.weight.shape.dims[2];
        auto residual = x;
        auto xk = x;
        if (k1 > 1) {
            if (history_state == nullptr || !history_state->valid()) {
                throw std::runtime_error("GigaEdge Enhance missing residual history state");
            }
            const auto history = k1 - 1;
            auto buffer = reshape(*history_state, shape3(1, channels, history));
            xk = concat(buffer, x, 2);
            const auto start = x.shape.dims[2];
            auto tail = reshape(slice(xk, 2, start, history), shape2(channels, history));
            update_state(tail, *history_state);
        }
        auto y = modules::DepthwiseConv1dModule({channels, k1, 1, 0, 1, false}).build(ctx_, xk, weights.depthwise1);
        y = pointwise_conv(y, weights.pointwise1);
        y = subband ? modules::ReluModule().build(ctx_, y)
                    : modules::PReluModule({1}).build(ctx_, y, weights.act1);
        y = modules::DepthwiseConv1dModule({channels, 1, 1, 0, 1, false}).build(ctx_, y, weights.depthwise2);
        y = pointwise_conv(y, weights.pointwise2);
        y = add(y, residual);
        return subband ? sigmoid_value(y) : modules::PReluModule({1}).build(ctx_, y, weights.act2);
    }

    TensorValue blender(TensorValue mel_mod, TensorValue fb_mod) {
        const auto mel_bins = config_.num_mels;
        const auto freqs = config_.num_freqs;
        // Shape [1, C, T=1] for the block stack.
        auto sb_block = basic_resblock(reshape(mel_mod, shape3(1, mel_bins, 1)),
            weights_.blender.sb_processor, true,
            states_.sb_processor_history.valid() ? &states_.sb_processor_history : nullptr);
        auto sb = reshape(sb_block, shape2(mel_bins, 1));
        auto fb = reshape(fb_mod, shape2(mel_bins, 1));
        // PyTorch stack([fb, sb], dim=2): channel order interleaves fb/sb per mel bin.
        auto stacked = concat(fb, sb, 1);
        auto x = reshape(stacked, shape3(1, 2 * mel_bins, 1));
        for (size_t i = 0; i < weights_.blender.blocks.size(); ++i) {
            auto * history = states_.blender_history[i].valid() ? &states_.blender_history[i] : nullptr;
            x = basic_resblock(x, weights_.blender.blocks[i], false, history);
        }
        // Final grouped pointwise convolution: two groups of 769 output channels over 160 input channels.
        auto out = grouped_conv1d(x, weights_.blender.final_conv, 2);
        // out is [1, 2*num_freqs, 1] channel-first.
        // PyTorch reloads as [1, out_shape, 2, T] then permutes [0,1,3,2] -> [1, freqs, T, 2].
        auto reshaped = reshape(out, shape4(1, freqs, 2, 1));
        auto permuted = transpose_cont(reshaped, {0, 1, 3, 2});
        return cont(reshape(permuted, shape2(freqs, 2)));
    }

    GraphPrefix discriminative_prefix(TensorValue magnitude) {
        const auto mel_bins = config_.num_mels;
        auto mel_raw = linear(magnitude, weights_.prefix.mel_scale);
        auto mel = add(mul(mel_raw, weights_.prefix.fb_norm_gamma), weights_.prefix.fb_norm_beta);

        auto xi_fb = snr_xi(mel, states_.fb_snr_noise_psd, states_.fb_snr_prev_gamma);
        auto log_fb = log_value(scale_bias(xi_fb, 1.0f, 2.0f));
        auto feats_fb = fourier_features(log_fb, weights_.prefix.snr_fb.fourier_basis);
        auto reduced = modules::ReduceMeanModule({1}).build(ctx_, feats_fb);
        auto flat = reshape(reduced, shape1(feats_fb.shape.dims[0]));
        auto snr_fb = snr_mlp(flat, weights_.prefix.snr_fb);

        auto xi_sb = snr_xi(mel, states_.sb_snr_noise_psd, states_.sb_snr_prev_gamma);
        auto log_sb = log_value(scale_bias(xi_sb, 1.0f, 2.0f));
        auto feats_sb = fourier_features(log_sb, weights_.prefix.snr_sb.fourier_basis);
        auto sb_t = transpose_cont(feats_sb, {1, 0});
        auto sb_h = snr_mlp(sb_t, weights_.prefix.snr_sb);
        auto film_sb_t = linear(sb_h, weights_.prefix.sb_film);
        auto film_sb = transpose_cont(film_sb_t, {1, 0});
        auto gamma_sb = reshape(slice(film_sb, 0, 0, 1), shape1(mel_bins));
        auto beta_sb = reshape(slice(film_sb, 0, 1, 1), shape1(mel_bins));

        auto film_fb = linear(snr_fb, weights_.prefix.fb_film);
        auto gamma_fb = slice(film_fb, 0, 0, mel_bins);
        auto beta_fb = slice(film_fb, 0, mel_bins, mel_bins);
        auto mel_fb_in = add(mul(mel, scale_bias(gamma_fb, 1.0f, 1.0f)), beta_fb);
        auto sb_scale = scale_bias(gamma_sb, 1.0f, 1.0f);
        auto mel_mod = add(mul(mel, sb_scale), beta_sb);
        return {mel_fb_in, mel_mod, sb_scale, beta_sb};
    }

    TensorValue discriminative_mask(TensorValue magnitude) {
        auto prefix = discriminative_prefix(magnitude);
        auto fb_out = sequence_model(prefix.mel_fb_in);
        auto fb_mod = add(mul(fb_out, prefix.sb_scale), prefix.sb_bias);
        return blender(prefix.mel_mod, fb_mod);
    }

    TensorValue generator(TensorValue noisy_ri, TensorValue stage1_ri) {
        const auto freqs = config_.num_freqs;
        const auto mel_bins = config_.num_mels;
        constexpr int64_t kChannels = kGeneratorChannels;
        auto s1r = reshape(slice(stage1_ri, 1, 0, 1), shape1(freqs));
        auto s1i = reshape(slice(stage1_ri, 1, 1, 1), shape1(freqs));
        auto nr = reshape(slice(noisy_ri, 1, 0, 1), shape1(freqs));
        auto ni = reshape(slice(noisy_ri, 1, 1, 1), shape1(freqs));
        auto noisy_mag = sqrt_value(add(sqr(nr), sqr(ni)));
        auto stage1_mag = sqrt_value(add(sqr(s1r), sqr(s1i)));
        auto feature = concat(concat(concat(concat(concat(
            reshape(nr, shape2(freqs, 1)), reshape(ni, shape2(freqs, 1)), 1),
            reshape(s1r, shape2(freqs, 1)), 1),
            reshape(s1i, shape2(freqs, 1)), 1),
            reshape(noisy_mag, shape2(freqs, 1)), 1),
            reshape(stage1_mag, shape2(freqs, 1)), 1);
        auto x = transpose_cont(feature, {1, 0});  // {6, F}
        x = linear(x, weights_.generator.mel_analysis);  // {6, M}
        x = transpose_cont(x, {1, 0});  // {M, 6}
        x = linear(x, weights_.generator.input_projection);  // {M, C}

        for (int64_t i = 0; i < kGeneratorBlocks; ++i) {
            if (i % 2 == 0) {
                const auto & block = weights_.generator.frequency_blocks[static_cast<size_t>(i / 2)];
                auto residual = x;
                x = layer_norm(x, block.norm, kChannels);
                x = transpose_cont(x, {1, 0});  // {C, M}
                auto conv_in = reshape(x, shape3(1, kChannels, mel_bins));
                auto y = modules::DepthwiseConv1dModule({kChannels, kGeneratorFrequencyKernel, 1, 4, 1, true})
                    .build(ctx_, conv_in, block.depthwise);
                y = reshape(y, shape2(kChannels, mel_bins));
                y = transpose_cont(y, {1, 0});  // {M, C}
                y = linear(y, block.pointwise0);
                y = modules::SiluModule().build(ctx_, y);
                y = linear(y, block.pointwise3);
                x = add(residual, y);
            } else {
                const auto & block = weights_.generator.temporal_blocks[static_cast<size_t>((i - 1) / 2)];
                auto residual = x;
                x = layer_norm(x, block.norm, kChannels);
                auto seq = gru_step(x, block.gru, states_.generator_hidden[static_cast<size_t>((i - 1) / 2)]);
                auto y = linear(seq, block.proj);
                x = add(residual, y);
            }
        }
        x = layer_norm(x, weights_.generator.output_norm, kChannels);
        auto delta_mel = linear(x, weights_.generator.output_projection);
        delta_mel = transpose_cont(delta_mel, {1, 0});
        auto delta_ri = linear(delta_mel, weights_.generator.mel_to_linear);
        delta_ri = transpose_cont(delta_ri, {1, 0});
        return add(stage1_ri, delta_ri);
    }

    TensorValue fake_quant_fixed(TensorValue value, float scale, int zero_point) {
        auto contiguous = cont(value);
        auto & params = fake_quant_params_.emplace_back(Fast8FakeQuantParams{scale, zero_point});
        return tv(ggml_map_custom1(ctx_.ggml, contiguous.tensor,
            fast8_fake_quant_fixed_cpu, 1, &params), value.shape);
    }

    TensorValue dynamic_quantize_u8(TensorValue value) {
        auto contiguous = cont(value);
        return tv(ggml_map_custom1(ctx_.ggml, contiguous.tensor,
            fast8_dynamic_quantize_u8_cpu, 1, nullptr), value.shape);
    }

    TensorValue fast8_conv_with_quant(TensorValue input, size_t index) {
        const auto & spec = config_.convolutions.at(index);
        const auto & weights = weights_.fast8.convolutions.at(index);
        auto quantized_input = fake_quant_fixed(input, spec.input_scale, spec.input_zero_point);
        auto output = grouped_conv1d(quantized_input, weights, spec.group);
        return fake_quant_fixed(output, spec.output_scale, spec.output_zero_point);
    }

    TensorValue fast8_lstm_step(TensorValue input, const modules::LSTMCellWeights & weights,
                                TensorValue hidden_state, TensorValue cell_state) {
        const auto input_size = weights.weight_ih.shape.dims[1];
        const auto hidden = weights.weight_hh.shape.dims[1];
        auto quantized_input = dynamic_quantize_u8(input);
        auto quantized_hidden = dynamic_quantize_u8(hidden_state);
        // Dynamic activation Q/DQ is model-specific; the gate/cell math uses the shared LSTM cell.
        auto outputs = modules::LSTMCellModule({input_size, hidden})
            .build(ctx_, quantized_input, quantized_hidden, cell_state, weights);
        update_state(outputs.cell, cell_state);
        update_state(outputs.hidden, hidden_state);
        return outputs.hidden;
    }

    TensorValue fast8_mask(TensorValue magnitude) {
        const auto freqs = config_.num_freqs;
        const auto features = config_.num_mels;
        auto aligner = sigmoid_value(linear(magnitude, weights_.fast8.aligner));
        auto norm_input = reshape(aligner, shape2(1, features));
        auto norm1 = layer_norm(norm_input, weights_.fast8.layer_norm1, features);
        auto h0 = fast8_lstm_step(norm1, weights_.fast8.lstm[0], states_.fast8_hidden[0], states_.fast8_cell[0]);
        auto h1 = fast8_lstm_step(h0, weights_.fast8.lstm[1], states_.fast8_hidden[1], states_.fast8_cell[1]);
        auto projection_input = fake_quant_fixed(h1, config_.projection_input_scale, config_.projection_input_zero_point);
        auto projected = linear(projection_input, weights_.fast8.fc_output_layer);
        projected = fake_quant_fixed(projected, config_.projection_output_scale, config_.projection_output_zero_point);
        auto norm2 = layer_norm(projected, weights_.fast8.layer_norm2, features);

        auto history1 = reshape(states_.fast8_conv1_history, shape3(1, features, 4));
        auto history3 = reshape(states_.fast8_conv3_history, shape3(1, features, 4));
        auto branch1 = concat(history1, reshape(aligner, shape3(1, features, 1)), 2);
        auto branch2 = concat(history3, reshape(norm2, shape3(1, features, 1)), 2);
        update_state(reshape(slice(branch1, 2, 1, 4), shape3(1, 2 * features, 2)),
            states_.fast8_conv1_history);
        update_state(reshape(slice(branch2, 2, 1, 4), shape3(1, 2 * features, 2)),
            states_.fast8_conv3_history);

        auto branch1_out = fast8_conv_with_quant(branch1, 0);
        branch1_out = fast8_conv_with_quant(branch1_out, 1);
        auto x = concat(branch2, branch1_out, 1);
        for (size_t index = 2; index < weights_.fast8.convolutions.size(); ++index) {
            x = fast8_conv_with_quant(x, index);
        }
        auto out = reshape(x, shape4(1, freqs, 2, 1));
        out = transpose_cont(out, {0, 1, 3, 2});
        return reshape(out, shape2(freqs, 2));
    }

    TensorValue hybrid_frame(TensorValue noisy_ri) {
        const auto freqs = config_.num_freqs;
        auto nr = reshape(slice(noisy_ri, 1, 0, 1), shape1(freqs));
        auto ni = reshape(slice(noisy_ri, 1, 1, 1), shape1(freqs));
        auto mag = sqrt_value(add(sqr(nr), sqr(ni)));
        auto compressed = discriminative_mask(mag);
        auto clipped = clamp_value(compressed, -kCirmLimit, kCirmLimit);
        auto numerator = scale_bias(clipped, 1.0f, 10.0f);
        auto denominator = scale_bias(clipped, -1.0f, 10.0f);
        auto quotient = div_value(numerator, denominator);
        auto log_arg = scale_bias(quotient, 1.0f, 1.0e-8f);
        auto log_mask = scale_bias(log_value(log_arg), 10.0f, 0.0f);
        auto mr = reshape(slice(log_mask, 1, 0, 1), shape1(freqs));
        auto mi = reshape(slice(log_mask, 1, 1, 1), shape1(freqs));
        auto s1r = sub(mul(nr, mr), mul(ni, mi));
        auto s1i = add(mul(nr, mi), mul(ni, mr));
        auto s1_ri = concat(reshape(s1r, shape2(freqs, 1)), reshape(s1i, shape2(freqs, 1)), 1);
        return generator(noisy_ri, s1_ri);
    }

    const core::ExecutionContext & execution_;
    const NetworkWeights & weights_;
    const Config & config_;
    bool prefix_only_ = false;
    core::PreparedGraph graph_;
    core::ModuleBuildContext & ctx_;
    ggml_tensor * input_ = nullptr;
    std::vector<TensorValue> outputs_;
    std::vector<TensorValue> prefix_outputs_;
    std::vector<ggml_tensor *> updates_;
    std::deque<Fast8FakeQuantParams> fake_quant_params_;
    States states_;
};

}  // namespace

class Network::Impl {
public:
    Impl(std::shared_ptr<const Assets> assets, core::ExecutionContext & execution, std::string rknn_model_path)
        : config(assets->config), execution(execution),
          store(execution.backend(), execution.backend_type(), "gigaedge_enhance.weights", 16 * 1024 * 1024) {
        const bool rknn_prefix_only = !rknn_model_path.empty();
        if (rknn_prefix_only) {
            if (config.hybrid || config.fast8)
                throw std::runtime_error("GigaEdge Enhance RKNN supports only the quality48 checkpoint");
            if (config.fb_hidden_size != 256)
                throw std::runtime_error(
                    "GigaEdge Enhance RKNN requires the shipped quality48 topology (fb_hidden_size 256)");
            if (execution.backend_type() != core::BackendType::Cpu)
                throw std::runtime_error("GigaEdge Enhance RKNN requires the CPU backend for its host prefix");
            rknn = std::make_unique<RknnQuality48Network>(rknn_model_path);
        }
        load_network_weights(store, *assets->tensors, config, rknn_prefix_only, weights);
        store.upload();
        assets->tensors->release_storage();
        core::set_backend_threads(execution.backend(), execution.config().threads);
        graph = std::make_unique<Graph>(execution, weights, config, rknn_prefix_only);
    }

    ~Impl() = default;

    Config config;
    core::ExecutionContext & execution;
    core::BackendWeightStore store;
    NetworkWeights weights;
    std::unique_ptr<Graph> graph;
    std::unique_ptr<RknnQuality48Network> rknn;
    bool initialized = false;

    void reset() {
        graph->clear_states();
        if (rknn) rknn->reset();
        initialized = false;
    }

    std::vector<float> run_magnitude(const std::vector<float> & magnitude) {
        if (rknn) {
            auto prefix = graph->run_prefix(magnitude);
            return rknn->run(prefix.mel_fb_in, prefix.mel_mod, prefix.sb_scale, prefix.sb_bias);
        }
        return graph->run_quality(magnitude);
    }

    std::vector<float> run_complex(const std::vector<float> & noisy_ri) {
        if (rknn) throw std::runtime_error("GigaEdge Enhance RKNN supports only quality48");
        return graph->run_hybrid(noisy_ri);
    }

    void initialize_first_frame(const std::vector<float> & magnitude) {
        if (config.fast8 || initialized) return;
        if (magnitude.size() != static_cast<size_t>(config.num_freqs))
            throw std::runtime_error("GigaEdge Enhance first-frame magnitude size mismatch");
        std::vector<float> px0(static_cast<size_t>(config.num_mels), kEps);
        const auto & prefix = weights.prefix;
        for (int64_t m = 0; m < config.num_mels; ++m) {
            double value = 0.0;
            const auto base = static_cast<size_t>(m) * static_cast<size_t>(config.num_freqs);
            for (int64_t f = 0; f < config.num_freqs; ++f)
                value += static_cast<double>(prefix.mel_scale_values[base + static_cast<size_t>(f)]) * magnitude[f];
            const float normalized = static_cast<float>(value) *
                prefix.fb_norm_gamma_values[static_cast<size_t>(m)] +
                prefix.fb_norm_beta_values[static_cast<size_t>(m)];
            px0[static_cast<size_t>(m)] = std::max(normalized * normalized, kEps);
        }
        graph->initialize_prefix_states(px0);
        initialized = true;
    }
};

Network::Network(std::shared_ptr<const Assets> assets, core::ExecutionContext & execution,
                 std::string rknn_model_path)
    : impl_(std::make_unique<Impl>(std::move(assets), execution, std::move(rknn_model_path))) {}

Network::Network(std::shared_ptr<const Assets> assets, core::ExecutionContext & execution,
                 assets::TensorStorageType storage, std::string rknn_model_path)
    : Network(std::move(assets), execution, std::move(rknn_model_path)) {
    (void)storage;
}

Network::~Network() = default;

const Config & Network::config() const { return impl_->config; }

void Network::reset() { impl_->reset(); }

void Network::initialize_first_frame(const std::vector<float> & magnitude, int num_freqs) {
    (void)num_freqs;
    impl_->initialize_first_frame(magnitude);
}

std::vector<float> Network::run_magnitude(const std::vector<float> & magnitude) {
    return impl_->run_magnitude(magnitude);
}

std::vector<float> Network::run_complex(const std::vector<float> & noisy_ri) {
    return impl_->run_complex(noisy_ri);
}

}  // namespace engine::community_models::gigaedge_enhance
