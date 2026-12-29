#include "engine/community_models/gigaedge_enhance/network.h"

#include "engine/community_models/gigaedge_enhance/rknn_quality48.h"
#include "engine/framework/core/backend.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/conv_modules.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/streaming_conv_modules.h"
#include "engine/framework/modules/structural_modules.h"

#include "ggml-alloc.h"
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
#include <unordered_map>
#include <utility>
#include <vector>

namespace engine::community_models::gigaedge_enhance {
namespace {

using core::TensorShape;
using core::TensorValue;
using TensorMap = std::unordered_map<std::string, TensorValue>;

constexpr float kEps = 1.0e-10f;
constexpr float kLog10Factor = 4.3429448190325182765f;  // 10 / ln(10)
constexpr float kTwoPi = 6.2831853071795864769f;
constexpr float kLayerNormEps = 1.0e-5f;
constexpr float kCirmLimit = 9.9f;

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

class Graph {
public:
    Graph(core::ExecutionContext & execution, const TensorMap & weights, ggml_context * state_context,
          TensorMap & states, std::vector<ggml_backend_buffer_t> & state_buffers, const Config & config,
          bool prefix_only = false)
        : execution_(execution), weights_(weights), state_context_(state_context), states_(states),
          state_buffers_(state_buffers), config_(config), prefix_only_(prefix_only),
          context_(ggml_init({16384 * ggml_tensor_overhead() + ggml_graph_overhead_custom(16384, false), nullptr, true}),
                   ggml_free),
          ctx_{context_.get(), "gigaedge_enhance", execution.backend_type()} {
        if (!context_) throw std::runtime_error("GigaEdge Enhance graph allocation failed");
        const auto started = std::chrono::steady_clock::now();
        const int64_t freqs = config_.num_freqs;
        graph_ = ggml_new_graph_custom(ctx_.ggml, 16384, false);
        if (prefix_only_) {
            if (config_.hybrid || config_.fast8) {
                throw std::runtime_error("GigaEdge Enhance RKNN prefix graph requires quality48");
            }
            input_ = core::make_tensor(ctx_, GGML_TYPE_F32, TensorShape::from_dims({freqs})).tensor;
            ggml_set_input(input_);
            auto mag = core::wrap_tensor(input_, TensorShape::from_dims({freqs}));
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
                ggml_build_forward_expand(graph_, output.tensor);
            }
        } else {
            if (config_.hybrid) {
                input_ = core::make_tensor(ctx_, GGML_TYPE_F32, shape2(freqs, 2)).tensor;
                ggml_set_input(input_);
                auto ri = core::wrap_tensor(input_, shape2(freqs, 2));
                auto result = hybrid_frame(ri);
                outputs_ = {core::ensure_backend_addressable_layout(ctx_, result)};
            } else if (config_.fast8) {
                input_ = core::make_tensor(ctx_, GGML_TYPE_F32, TensorShape::from_dims({freqs})).tensor;
                ggml_set_input(input_);
                auto mag = core::wrap_tensor(input_, TensorShape::from_dims({freqs}));
                outputs_ = {core::ensure_backend_addressable_layout(ctx_, fast8_mask(mag))};
            } else {
                input_ = core::make_tensor(ctx_, GGML_TYPE_F32, TensorShape::from_dims({freqs})).tensor;
                ggml_set_input(input_);
                auto mag = core::wrap_tensor(input_, TensorShape::from_dims({freqs}));
                outputs_ = {core::ensure_backend_addressable_layout(ctx_, discriminative_mask(mag))};
            }
            if (outputs_.front().shape.last_dim() != 2 || outputs_.front().shape.dims[0] != freqs) {
                throw std::runtime_error("GigaEdge Enhance unexpected output shape");
            }
            ggml_set_output(outputs_.front().tensor);
            ggml_build_forward_expand(graph_, outputs_.front().tensor);
        }
        for (auto * update : updates_) ggml_build_forward_expand(graph_, update);
        core::validate_backend_graph_supported(execution_.backend(), graph_, "GigaEdge Enhance");
        allocator_.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(execution_.backend())));
        if (!ggml_gallocr_alloc_graph(allocator_.get(), graph_))
            throw std::runtime_error("GigaEdge Enhance graph allocation failed");
        debug::timing_log_scalar("gigaedge_enhance.graph.build_ms", debug::elapsed_ms(started));
    }

    ~Graph() {
        core::release_backend_graph_resources(execution_.backend(), graph_, true);
    }

    std::vector<float> run_quality(const std::vector<float> & magnitude) {
        if (prefix_only_) throw std::runtime_error("GigaEdge Enhance prefix graph has no full output");
        const auto freqs = config_.num_freqs;
        if (magnitude.size() != static_cast<size_t>(freqs))
            throw std::runtime_error("GigaEdge Enhance magnitude input size mismatch");
        ggml_backend_tensor_set(input_, magnitude.data(), 0, magnitude.size() * sizeof(float));
        if (core::compute_backend_graph(execution_.backend(), graph_) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("GigaEdge Enhance graph execution failed");
        std::vector<float> out(static_cast<size_t>(freqs) * 2);
        ggml_backend_tensor_get(outputs_.front().tensor, out.data(), 0, out.size() * sizeof(float));
        return out;
    }

    std::vector<float> run_hybrid(const std::vector<float> & noisy_ri) {
        if (prefix_only_) throw std::runtime_error("GigaEdge Enhance prefix graph has no hybrid output");
        const auto freqs = config_.num_freqs;
        if (noisy_ri.size() != static_cast<size_t>(freqs) * 2)
            throw std::runtime_error("GigaEdge Enhance complex input size mismatch");
        ggml_backend_tensor_set(input_, noisy_ri.data(), 0, noisy_ri.size() * sizeof(float));
        if (core::compute_backend_graph(execution_.backend(), graph_) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("GigaEdge Enhance graph execution failed");
        std::vector<float> out(static_cast<size_t>(freqs) * 2);
        ggml_backend_tensor_get(outputs_.front().tensor, out.data(), 0, out.size() * sizeof(float));
        return out;
    }

    PrefixValues run_prefix(const std::vector<float> & magnitude) {
        if (!prefix_only_) throw std::runtime_error("GigaEdge Enhance graph is not the RKNN prefix graph");
        const auto freqs = config_.num_freqs;
        if (magnitude.size() != static_cast<size_t>(freqs) ||
            prefix_outputs_.size() != 4) {
            throw std::runtime_error("GigaEdge Enhance prefix input or output size mismatch");
        }
        ggml_backend_tensor_set(input_, magnitude.data(), 0, magnitude.size() * sizeof(float));
        if (core::compute_backend_graph(execution_.backend(), graph_) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("GigaEdge Enhance prefix graph execution failed");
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

    TensorValue linear(TensorValue input, const std::string & weight, int64_t in_features, int64_t out_features) {
        return modules::LinearModule({in_features, out_features, false, GGML_PREC_DEFAULT})
            .build(ctx_, input, {weights_.at(weight), std::nullopt});
    }

    TensorValue linear_bias(TensorValue input, const std::string & weight, const std::string & bias,
                            int64_t in_features, int64_t out_features) {
        return modules::LinearModule({in_features, out_features, true, GGML_PREC_DEFAULT})
            .build(ctx_, input, {weights_.at(weight), weights_.at(bias)});
    }

    TensorValue layer_norm(TensorValue input, const std::string & prefix, int64_t hidden) {
        return modules::LayerNormModule({hidden, kLayerNormEps}).build(ctx_, input,
            {weights_.at(prefix + ".weight"), weights_.at(prefix + ".bias")});
    }

    TensorValue pointwise_conv_squeezed(TensorValue input, const std::string & weight,
                                        const std::string & bias, int64_t channels) {
        auto w = reshape(weights_.at(weight), shape3(channels, channels, 1));
        return modules::Conv1dModule({channels, channels, 1, 1, 0, 1, true})
            .build(ctx_, input, {w, weights_.at(bias)});
    }

    TensorValue state(const std::string & name, const TensorShape & shape) {
        auto found = states_.find(name);
        if (found != states_.end()) {
            core::validate_shape(found->second, shape, name.c_str());
            return found->second;
        }
        core::ModuleBuildContext state_ctx{state_context_, "gigaedge_enhance.state", execution_.backend_type()};
        auto value = core::make_tensor(state_ctx, GGML_TYPE_F32, shape);
        const auto buft = ggml_backend_get_default_buffer_type(execution_.backend());
        auto * buffer = ggml_backend_alloc_buffer(execution_.backend(),
            ggml_backend_buft_get_alloc_size(buft, value.tensor));
        if (!buffer) throw std::runtime_error("GigaEdge Enhance state allocation failed");
        state_buffers_.push_back(buffer);
        if (ggml_backend_tensor_alloc(buffer, value.tensor, ggml_backend_buffer_get_base(buffer)) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("GigaEdge Enhance state binding failed");
        ggml_backend_tensor_memset(value.tensor, 0, 0, ggml_nbytes(value.tensor));
        ggml_set_input(value.tensor);
        found = states_.emplace(name, value).first;
        return found->second;
    }

    void update_state(TensorValue value, const std::string & name, const TensorShape & shape) {
        auto target = state(name, shape);
        auto src = reshape(cont(value), shape);
        updates_.push_back(ggml_cpy(ctx_.ggml, src.tensor, target.tensor));
    }

    TensorValue snr_xi(TensorValue mel, const std::string & noise_name, const std::string & gamma_name) {
        const int64_t mel_bins = config_.num_mels;
        const TensorShape vector_shape = TensorShape::from_dims({mel_bins});
        auto noise = state(noise_name, vector_shape);
        auto previous_gamma = state(gamma_name, vector_shape);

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
        update_state(new_noise, noise_name, vector_shape);
        update_state(gamma, gamma_name, vector_shape);
        return xi;
    }

    TensorValue fourier_features(TensorValue log_snr, const std::string & b_name, int64_t fourier_dim) {
        const auto mel_bins = config_.num_mels;
        auto b = reshape(weights_.at(b_name), shape2(fourier_dim, 1));
        auto row = reshape(log_snr, shape2(1, mel_bins));
        const auto target = shape2(fourier_dim, mel_bins);
        auto outer = mul(modules::RepeatModule({target}).build(ctx_, b),
                         modules::RepeatModule({target}).build(ctx_, row));
        auto phase = scale_bias(outer, kTwoPi, 0.0f);
        return concat(cos_value(phase), sin_value(phase), 0);
    }

    TensorValue gru_step(TensorValue input, const std::string & prefix, int64_t hidden,
                         const std::string & state_name) {
        const auto input_size = input.shape.last_dim();
        const auto batch = input.shape.prefix_elements();
        auto projected = linear_bias(input, prefix + ".weight_ih", prefix + ".bias_ih",
            input_size, 3 * hidden);
        const TensorShape hidden_shape = shape2(batch, hidden);
        auto initial = state(state_name, hidden_shape);
        if (execution_.backend_type() == core::BackendType::Hip ||
            execution_.backend_type() == core::BackendType::Vulkan) {
            // HIP and Vulkan have no GGML_OP_GRU_SCAN dispatch; express the
            // single-step reset-after cell with supported elementwise ops.
            auto input_gates = reshape(projected, shape2(batch, 3 * hidden));
            auto recurrent = linear_bias(initial, prefix + ".weight_hh", prefix + ".bias_hh",
                hidden, 3 * hidden);
            auto reset_gate = sigmoid_value(add(
                slice(input_gates, 1, 0, hidden), slice(recurrent, 1, 0, hidden)));
            auto update_gate = sigmoid_value(add(
                slice(input_gates, 1, hidden, hidden), slice(recurrent, 1, hidden, hidden)));
            auto candidate = tanh_value(add(
                slice(input_gates, 1, 2 * hidden, hidden),
                mul(reset_gate, slice(recurrent, 1, 2 * hidden, hidden))));
            auto next = add(candidate, mul(update_gate, sub(initial, candidate)));
            update_state(next, state_name, hidden_shape);
            return next;
        }
        auto * recurrent = ggml_cont(ctx_.ggml, ggml_permute(ctx_.ggml,
            weights_.at(prefix + ".weight_hh").tensor, 1, 0, 2, 3));
        auto scan = ggml_gru_scan(ctx_.ggml, projected.tensor, recurrent,
            weights_.at(prefix + ".bias_hh").tensor, initial.tensor);
        auto sequence = tv(scan, hidden_shape);
        update_state(sequence, state_name, hidden_shape);
        return sequence;
    }

    TensorValue sequence_model(TensorValue mel_fb_in) {
        const auto mel_bins = config_.num_mels;
        const auto hidden = config_.fb_hidden_size;
        auto x = layer_norm(mel_fb_in, "fb_model.layer_norm1", mel_bins);
        auto h0 = gru_step(x, "fb_model.gru_0", hidden, "fb_hidden_0");
        auto h1 = gru_step(h0, "fb_model.gru_1", hidden, "fb_hidden_1");
        auto out = linear_bias(h1, "fb_model.fc_output_layer.weight",
            "fb_model.fc_output_layer.bias", hidden, mel_bins);
        out = tanh_value(out);
        out = layer_norm(out, "fb_model.layer_norm2", mel_bins);
        return reshape(out, TensorShape::from_dims({mel_bins}));
    }

    TensorValue basic_resblock(TensorValue x, const std::string & prefix, int64_t channels,
                               int64_t k1, bool subband, const std::string & buffer_name) {
        auto residual = x;
        auto xk = x;
        if (k1 > 1) {
            const auto history = k1 - 1;
            auto buffer = reshape(state(buffer_name, shape2(channels, history)), shape3(1, channels, history));
            xk = concat(buffer, x, 2);
            const auto start = x.shape.dims[2];
            auto tail = reshape(slice(xk, 2, start, history), shape2(channels, history));
            update_state(tail, buffer_name, shape2(channels, history));
        }
        auto y = modules::DepthwiseConv1dModule({channels, k1, 1, 0, 1, false}).build(ctx_, xk,
            {weights_.at(prefix + ".depthwise1.weight"), std::nullopt});
        y = pointwise_conv_squeezed(y, prefix + ".pointwise1.weight", prefix + ".pointwise1.bias", channels);
        if (subband) {
            y = modules::ReluModule().build(ctx_, y);
        } else {
            y = modules::PReluModule({1}).build(ctx_, y, weights_.at(prefix + ".act1.weight"));
        }
        y = modules::DepthwiseConv1dModule({channels, 1, 1, 0, 1, false}).build(ctx_, y,
            {weights_.at(prefix + ".depthwise2.weight"), std::nullopt});
        y = pointwise_conv_squeezed(y, prefix + ".pointwise2.weight", prefix + ".pointwise2.bias", channels);
        y = add(y, residual);
        if (subband) {
            y = sigmoid_value(y);
        } else {
            y = modules::PReluModule({1}).build(ctx_, y, weights_.at(prefix + ".act2.weight"));
        }
        return y;
    }

    TensorValue blender(TensorValue mel_mod, TensorValue fb_mod) {
        const auto mel_bins = config_.num_mels;
        const auto freqs = config_.num_freqs;
        // Shape [1, C, T=1] for the block stack.
        auto sb_block = basic_resblock(reshape(mel_mod, shape3(1, mel_bins, 1)),
            "blender.sb_processor.0", mel_bins, 1, true, "");
        auto sb = reshape(sb_block, shape2(mel_bins, 1));
        auto fb = reshape(fb_mod, shape2(mel_bins, 1));
        // PyTorch stack([fb, sb], dim=2): channel order interleaves fb/sb per mel bin.
        auto stacked = concat(fb, sb, 1);
        auto x = reshape(stacked, shape3(1, 2 * mel_bins, 1));
        for (int64_t i = 0; i < config_.blend_num_blocks; ++i) {
            const auto prefix = "blender.blocks." + std::to_string(i);
            const auto & dw1 = weights_.at(prefix + ".depthwise1.weight");
            const auto kernel = dw1.shape.dims[2];
            const std::string buffer = i == 1 ? "fb_conv1_buf" : (i == 3 ? "fb_conv3_buf" : "");
            x = basic_resblock(x, prefix, 2 * mel_bins, kernel, false, buffer);
        }
        // Final grouped pointwise convolution: two groups of 769 output channels over 160 input channels.
        auto w_final = weights_.at("blender.final.weight");
        auto b_final = weights_.at("blender.final.bias");
        const auto out_channels = w_final.shape.dims[0];
        const auto per_group = out_channels / 2;
        auto input0 = slice(x, 1, 0, mel_bins);
        auto input1 = slice(x, 1, mel_bins, mel_bins);
        auto w0 = reshape(slice(w_final, 0, 0, per_group), shape3(per_group, mel_bins, 1));
        auto w1 = reshape(slice(w_final, 0, per_group, per_group), shape3(per_group, mel_bins, 1));
        auto b0 = slice(b_final, 0, 0, per_group);
        auto b1 = slice(b_final, 0, per_group, per_group);
        auto out0 = modules::Conv1dModule({mel_bins, per_group, 1, 1, 0, 1, true})
            .build(ctx_, input0, {w0, b0});
        auto out1 = modules::Conv1dModule({mel_bins, per_group, 1, 1, 0, 1, true})
            .build(ctx_, input1, {w1, b1});
        auto out = concat(out0, out1, 1);
        // out is [1, 2*num_freqs, 1] channel-first.
        // PyTorch reloads as [1, out_shape, 2, T] then permutes [0,1,3,2] -> [1, freqs, T, 2].
        auto reshaped = reshape(out, shape4(1, freqs, 2, 1));
        auto permuted = transpose_cont(reshaped, {0, 1, 3, 2});
        return cont(reshape(permuted, shape2(freqs, 2)));
    }

    GraphPrefix discriminative_prefix(TensorValue magnitude) {
        const auto freqs = config_.num_freqs;
        const auto mel_bins = config_.num_mels;
        auto mel_raw = linear(magnitude, "mel_scale.fb", freqs, mel_bins);
        auto gamma_norm = reshape(weights_.at("fb_norm.gamma"), TensorShape::from_dims({mel_bins}));
        auto beta_norm = reshape(weights_.at("fb_norm.beta"), TensorShape::from_dims({mel_bins}));
        auto mel = add(mul(mel_raw, gamma_norm), beta_norm);

        auto xi_fb = snr_xi(mel, "fb_snr_noise_psd", "fb_snr_prev_gamma");
        auto log_fb = log_value(scale_bias(xi_fb, 1.0f, 2.0f));
        auto feats_fb = fourier_features(log_fb, "snr_emb_fb.fourier_B",
            weights_.at("snr_emb_fb.fourier_B").shape.dims[0]);
        auto reduced = modules::ReduceMeanModule({1}).build(ctx_, feats_fb);
        auto flat = reshape(reduced, TensorShape::from_dims({feats_fb.shape.dims[0]}));
        auto snr_fb = linear_bias(flat, "snr_emb_fb.proj.0.weight", "snr_emb_fb.proj.0.bias",
            feats_fb.shape.dims[0], 64);
        snr_fb = modules::SiluModule().build(ctx_, snr_fb);
        snr_fb = linear_bias(snr_fb, "snr_emb_fb.proj.2.weight", "snr_emb_fb.proj.2.bias", 64, 64);

        auto xi_sb = snr_xi(mel, "sb_snr_noise_psd", "sb_snr_prev_gamma");
        auto log_sb = log_value(scale_bias(xi_sb, 1.0f, 2.0f));
        auto feats_sb = fourier_features(log_sb, "snr_emb_sb.fourier_B",
            weights_.at("snr_emb_sb.fourier_B").shape.dims[0]);
        auto sb_t = transpose_cont(feats_sb, {1, 0});
        auto sb_h = linear_bias(sb_t, "snr_emb_sb.proj.0.weight", "snr_emb_sb.proj.0.bias",
            feats_sb.shape.dims[0], 32);
        sb_h = modules::SiluModule().build(ctx_, sb_h);
        sb_h = linear_bias(sb_h, "snr_emb_sb.proj.2.weight", "snr_emb_sb.proj.2.bias", 32, 32);
        auto film_sb_t = linear_bias(sb_h, "sb_film.weight", "sb_film.bias", 32, 2);
        auto film_sb = transpose_cont(film_sb_t, {1, 0});
        auto gamma_sb = reshape(slice(film_sb, 0, 0, 1), TensorShape::from_dims({mel_bins}));
        auto beta_sb = reshape(slice(film_sb, 0, 1, 1), TensorShape::from_dims({mel_bins}));

        auto film_fb = linear_bias(snr_fb, "fb_film.weight", "fb_film.bias", 64, 2 * mel_bins);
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
        constexpr int64_t kChannels = 64;
        constexpr int64_t kHidden = 64;
        auto s1r = reshape(slice(stage1_ri, 1, 0, 1), TensorShape::from_dims({freqs}));
        auto s1i = reshape(slice(stage1_ri, 1, 1, 1), TensorShape::from_dims({freqs}));
        auto nr = reshape(slice(noisy_ri, 1, 0, 1), TensorShape::from_dims({freqs}));
        auto ni = reshape(slice(noisy_ri, 1, 1, 1), TensorShape::from_dims({freqs}));
        auto noisy_mag = sqrt_value(add(sqr(nr), sqr(ni)));
        auto stage1_mag = sqrt_value(add(sqr(s1r), sqr(s1i)));
        auto feature = concat(concat(concat(concat(concat(
            reshape(nr, shape2(freqs, 1)), reshape(ni, shape2(freqs, 1)), 1),
            reshape(s1r, shape2(freqs, 1)), 1),
            reshape(s1i, shape2(freqs, 1)), 1),
            reshape(noisy_mag, shape2(freqs, 1)), 1),
            reshape(stage1_mag, shape2(freqs, 1)), 1);
        auto x = transpose_cont(feature, {1, 0});  // {6, F}
        x = linear(x, "generative.mel_analysis", freqs, mel_bins);  // {6, M}
        x = transpose_cont(x, {1, 0});  // {M, 6}
        x = linear_bias(x, "generative.input_projection.weight", "generative.input_projection.bias",
            6, kChannels);  // {M, C}

        for (int64_t i = 0; i < 5; ++i) {
            const auto prefix = "generative.blocks." + std::to_string(i);
            if (i % 2 == 0) {
                auto residual = x;
                x = layer_norm(x, prefix + ".norm", kChannels);
                x = transpose_cont(x, {1, 0});  // {C, M}
                auto conv_in = reshape(x, shape3(1, kChannels, mel_bins));
                auto y = modules::DepthwiseConv1dModule({kChannels, 9, 1, 4, 1, true}).build(ctx_, conv_in,
                    {weights_.at(prefix + ".depthwise.weight"), weights_.at(prefix + ".depthwise.bias")});
                y = reshape(y, shape2(kChannels, mel_bins));
                y = transpose_cont(y, {1, 0});  // {M, C}
                y = linear_bias(y, prefix + ".pointwise.0.weight", prefix + ".pointwise.0.bias", kChannels, 128);
                y = modules::SiluModule().build(ctx_, y);
                y = linear_bias(y, prefix + ".pointwise.3.weight", prefix + ".pointwise.3.bias", 128, kChannels);
                x = add(residual, y);
            } else {
                auto residual = x;
                x = layer_norm(x, prefix + ".norm", kChannels);
                auto seq = gru_step(x, prefix + ".gru", kHidden, prefix + ".hidden");
                auto y = linear_bias(seq, prefix + ".proj.weight", prefix + ".proj.bias", kHidden, kChannels);
                x = add(residual, y);
            }
        }
        x = layer_norm(x, "generative.output_norm", kChannels);
        auto delta_mel = linear_bias(x, "generative.output_projection.weight",
            "generative.output_projection.bias", kChannels, 2);
        delta_mel = transpose_cont(delta_mel, {1, 0});
        auto delta_ri = linear(delta_mel, "generative.mel_to_linear.weight", mel_bins, freqs);
        delta_ri = transpose_cont(delta_ri, {1, 0});
        return add(stage1_ri, delta_ri);
    }

    const Fast8ConvolutionSpec & fast8_conv_spec(const std::string & name) const {
        for (const auto & spec : config_.convolutions) {
            if (spec.name == name) return spec;
        }
        throw std::runtime_error("GigaEdge Enhance missing fast8 convolution metadata: " + name);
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

    TensorValue grouped_conv(TensorValue input, const std::string & name, int64_t group, int64_t kernel) {
        const auto & weight = weights_.at(name + ".weight");
        const auto & bias = weights_.at(name + ".bias");
        const int64_t in_channels = input.shape.dims[1];
        const int64_t out_channels = weight.shape.dims[0];
        if (in_channels % group != 0 || out_channels % group != 0 ||
            weight.shape.dims[1] * group != in_channels) {
            throw std::runtime_error("GigaEdge Enhance grouped convolution shape mismatch: " + name);
        }
        const int64_t in_per_group = in_channels / group;
        const int64_t out_per_group = out_channels / group;
        TensorValue output;
        for (int64_t index = 0; index < group; ++index) {
            auto x = slice(input, 1, index * in_per_group, in_per_group);
            auto w = slice(weight, 0, index * out_per_group, out_per_group);
            if (w.shape.rank == 2) w = reshape(w, shape3(out_per_group, in_per_group, 1));
            auto b = slice(bias, 0, index * out_per_group, out_per_group);
            auto y = modules::Conv1dModule({in_per_group, out_per_group, kernel, 1, 0, 1, true})
                .build(ctx_, x, {w, b});
            output = output.valid() ? concat(output, y, 1) : y;
        }
        return output;
    }

    TensorValue fast8_conv_with_quant(TensorValue input, const std::string & name) {
        const auto & spec = fast8_conv_spec(name);
        auto quantized_input = fake_quant_fixed(input, spec.input_scale, spec.input_zero_point);
        auto output = grouped_conv(quantized_input, name, spec.group, spec.kernel_size);
        return fake_quant_fixed(output, spec.output_scale, spec.output_zero_point);
    }

    TensorValue fast8_lstm_step(TensorValue input, const std::string & prefix, int64_t hidden,
                                const std::string & hidden_name, const std::string & cell_name,
                                int64_t input_size) {
        auto quantized_input = dynamic_quantize_u8(input);
        auto hidden_state = state(hidden_name, shape2(1, hidden));
        auto cell_state = state(cell_name, shape2(1, hidden));
        auto quantized_hidden = dynamic_quantize_u8(hidden_state);
        auto gates_x = linear_bias(quantized_input, prefix + ".weight_ih", prefix + ".bias_ih",
            input_size, 4 * hidden);
        auto gates_h = linear_bias(quantized_hidden, prefix + ".weight_hh", prefix + ".bias_hh",
            hidden, 4 * hidden);
        auto gates = add(gates_x, gates_h);
        auto input_gate = sigmoid_value(slice(gates, 1, 0, hidden));
        auto forget_gate = sigmoid_value(slice(gates, 1, hidden, hidden));
        auto candidate = tanh_value(slice(gates, 1, 2 * hidden, hidden));
        auto output_gate = sigmoid_value(slice(gates, 1, 3 * hidden, hidden));
        auto next_cell = add(mul(forget_gate, cell_state), mul(input_gate, candidate));
        auto next_hidden = mul(output_gate, tanh_value(next_cell));
        update_state(next_cell, cell_name, shape2(1, hidden));
        update_state(next_hidden, hidden_name, shape2(1, hidden));
        return next_hidden;
    }

    TensorValue fast8_mask(TensorValue magnitude) {
        const auto freqs = config_.num_freqs;
        const auto features = config_.num_mels;
        const auto hidden = config_.fb_hidden_size;
        auto aligner = sigmoid_value(linear_bias(magnitude, "aligner.weight", "aligner.bias", freqs, features));
        auto norm_input = reshape(aligner, shape2(1, features));
        auto norm1 = layer_norm(norm_input, "fb_model.layer_norm1", features);
        auto h0 = fast8_lstm_step(norm1, "fb_model.lstm_0", hidden, "fast8_hidden_0", "fast8_cell_0", features);
        auto h1 = fast8_lstm_step(h0, "fb_model.lstm_1", hidden, "fast8_hidden_1", "fast8_cell_1", hidden);
        auto projection_input = fake_quant_fixed(h1, config_.projection_input_scale, config_.projection_input_zero_point);
        auto projected = linear_bias(projection_input, "fb_model.fc_output_layer.weight",
            "fb_model.fc_output_layer.bias", hidden, features);
        projected = fake_quant_fixed(projected, config_.projection_output_scale, config_.projection_output_zero_point);
        auto norm2 = layer_norm(projected, "fb_model.layer_norm2", features);

        const auto history_shape = shape3(1, 256, 2);
        auto history1 = reshape(state("fast8_conv1_history", history_shape), shape3(1, features, 4));
        auto history3 = reshape(state("fast8_conv3_history", history_shape), shape3(1, features, 4));
        auto branch1 = concat(history1, reshape(aligner, shape3(1, features, 1)), 2);
        auto branch2 = concat(history3, reshape(norm2, shape3(1, features, 1)), 2);
        update_state(reshape(slice(branch1, 2, 1, 4), history_shape), "fast8_conv1_history", history_shape);
        update_state(reshape(slice(branch2, 2, 1, 4), history_shape), "fast8_conv3_history", history_shape);

        auto branch1_out = fast8_conv_with_quant(branch1, "conv1");
        branch1_out = fast8_conv_with_quant(branch1_out, "conv2");
        auto x = concat(branch2, branch1_out, 1);
        for (const char * name : {"conv1_1", "conv2_1", "conv1_2", "conv2_2", "conv1_3",
                                  "conv2_3", "conv1_4", "conv2_4", "conv1_5", "conv2_5", "final"}) {
            x = fast8_conv_with_quant(x, name);
        }
        auto out = reshape(x, shape4(1, freqs, 2, 1));
        out = transpose_cont(out, {0, 1, 3, 2});
        return reshape(out, shape2(freqs, 2));
    }

    TensorValue hybrid_frame(TensorValue noisy_ri) {
        const auto freqs = config_.num_freqs;
        auto nr = reshape(slice(noisy_ri, 1, 0, 1), TensorShape::from_dims({freqs}));
        auto ni = reshape(slice(noisy_ri, 1, 1, 1), TensorShape::from_dims({freqs}));
        auto mag = sqrt_value(add(sqr(nr), sqr(ni)));
        auto compressed = discriminative_mask(mag);
        auto clipped = clamp_value(compressed, -kCirmLimit, kCirmLimit);
        auto numerator = scale_bias(clipped, 1.0f, 10.0f);
        auto denominator = scale_bias(clipped, -1.0f, 10.0f);
        auto quotient = div_value(numerator, denominator);
        auto log_arg = scale_bias(quotient, 1.0f, 1.0e-8f);
        auto log_mask = scale_bias(log_value(log_arg), 10.0f, 0.0f);
        auto mr = reshape(slice(log_mask, 1, 0, 1), TensorShape::from_dims({freqs}));
        auto mi = reshape(slice(log_mask, 1, 1, 1), TensorShape::from_dims({freqs}));
        auto s1r = sub(mul(nr, mr), mul(ni, mi));
        auto s1i = add(mul(nr, mi), mul(ni, mr));
        auto s1_ri = concat(reshape(s1r, shape2(freqs, 1)), reshape(s1i, shape2(freqs, 1)), 1);
        return generator(noisy_ri, s1_ri);
    }

    core::ExecutionContext & execution_;
    const TensorMap & weights_;
    ggml_context * state_context_;
    TensorMap & states_;
    std::vector<ggml_backend_buffer_t> & state_buffers_;
    const Config & config_;
    bool prefix_only_ = false;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> context_{nullptr, ggml_free};
    core::ModuleBuildContext ctx_;
    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> allocator_{nullptr, ggml_gallocr_free};
    ggml_cgraph * graph_ = nullptr;
    ggml_tensor * input_ = nullptr;
    std::vector<TensorValue> outputs_;
    std::vector<TensorValue> prefix_outputs_;
    std::vector<ggml_tensor *> updates_;
    std::deque<Fast8FakeQuantParams> fake_quant_params_;
};

}  // namespace

class Network::Impl {
public:
    Impl(std::shared_ptr<const Assets> assets, core::ExecutionContext & execution,
         assets::TensorStorageType requested_storage, std::string rknn_model_path)
        : config(assets->config), execution(execution),
          store(execution.backend(), execution.backend_type(), "gigaedge_enhance.weights", 16 * 1024 * 1024),
          state_context(ggml_init({4 * 1024 * 1024, nullptr, true}), ggml_free) {
        if (!state_context) throw std::runtime_error("GigaEdge Enhance state context allocation failed");
        if (!rknn_model_path.empty()) {
            if (config.hybrid || config.fast8)
                throw std::runtime_error("GigaEdge Enhance RKNN supports only the quality48 checkpoint");
            if (config.fb_hidden_size != 256)
                throw std::runtime_error(
                    "GigaEdge Enhance RKNN requires the shipped quality48 topology (fb_hidden_size 256)");
            if (execution.backend_type() != core::BackendType::Cpu)
                throw std::runtime_error("GigaEdge Enhance RKNN requires the CPU backend for its host prefix");
            rknn = std::make_unique<RknnQuality48Network>(rknn_model_path);
        }
        const auto & source = *assets->tensors;
        for (const auto & tensor : source.tensors()) {
            weights.emplace(tensor.name, store.load_tensor(source, tensor.name,
                requested_storage == assets::TensorStorageType::F16 ? assets::TensorStorageType::F32
                                                                     : requested_storage,
                tensor.shape));
        }
        if (!config.fast8) {
            mel_scale_fb = source.require_f32("mel_scale.fb", {config.num_mels, config.num_freqs});
            fb_norm_gamma = source.require_f32("fb_norm.gamma", {1, config.num_mels, 1});
            fb_norm_beta = source.require_f32("fb_norm.beta", {1, config.num_mels, 1});
        }
        store.upload();
        assets->tensors->release_storage();
        core::set_backend_threads(execution.backend(), execution.config().threads);
        try {
            graph = std::make_unique<Graph>(
                execution, weights, state_context.get(), states, state_buffers, config, rknn != nullptr);
        } catch (...) {
            release_state_buffers();
            throw;
        }
    }

    ~Impl() {
        graph.reset();
        release_state_buffers();
    }

    void release_state_buffers() noexcept {
        for (auto * buffer : state_buffers) ggml_backend_buffer_free(buffer);
        state_buffers.clear();
    }

    Config config;
    core::ExecutionContext & execution;
    core::BackendWeightStore store;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> state_context;
    std::vector<ggml_backend_buffer_t> state_buffers;
    TensorMap weights;
    TensorMap states;
    std::vector<float> mel_scale_fb;
    std::vector<float> fb_norm_gamma;
    std::vector<float> fb_norm_beta;
    std::unique_ptr<Graph> graph;
    std::unique_ptr<RknnQuality48Network> rknn;
    bool initialized = false;

    void reset() {
        for (auto & entry : states) {
            ggml_backend_tensor_memset(entry.second.tensor, 0, 0, ggml_nbytes(entry.second.tensor));
        }
        ggml_backend_synchronize(execution.backend());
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
        std::vector<float> px0(config.num_mels, kEps);
        for (int m = 0; m < config.num_mels; ++m) {
            double value = 0.0;
            const auto base = static_cast<size_t>(m) * config.num_freqs;
            for (int f = 0; f < config.num_freqs; ++f)
                value += static_cast<double>(mel_scale_fb[base + f]) * magnitude[f];
            const float normalized = static_cast<float>(value) * fb_norm_gamma[m] + fb_norm_beta[m];
            px0[m] = std::max(normalized * normalized, kEps);
        }
        std::vector<float> ones(config.num_mels, 1.0f);
        auto set_state = [&](const char * name, const std::vector<float> & data) {
            auto found = states.find(name);
            if (found == states.end() || ggml_nbytes(found->second.tensor) != data.size() * sizeof(float))
                throw std::runtime_error("GigaEdge Enhance state initialization mismatch");
            ggml_backend_tensor_set(found->second.tensor, data.data(), 0, data.size() * sizeof(float));
        };
        set_state("fb_snr_noise_psd", px0);
        set_state("sb_snr_noise_psd", px0);
        set_state("fb_snr_prev_gamma", ones);
        set_state("sb_snr_prev_gamma", ones);
        ggml_backend_synchronize(execution.backend());
        initialized = true;
    }
};

Network::Network(std::shared_ptr<const Assets> assets, core::ExecutionContext & execution,
                 assets::TensorStorageType storage, std::string rknn_model_path)
    : impl_(std::make_unique<Impl>(std::move(assets), execution, storage, std::move(rknn_model_path))) {}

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
