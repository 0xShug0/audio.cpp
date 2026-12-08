#include "engine/models/dbs/graph.h"
#include "engine/framework/modules/optimizations/conv1d_direct.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/conv_modules.h"
#include "engine/framework/modules/streaming_conv_modules.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/recurrent_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include <cmath>
#include <stdexcept>

namespace engine::models::dbs {
namespace m = modules;
using core::TensorShape;
using core::TensorValue;
namespace {
TensorValue sequence(ggml_tensor * t) {
    return core::wrap_tensor(t, TensorShape::from_dims({t->ne[2], t->ne[1], t->ne[0]}));
}
}

ggml_tensor * GraphBuilder::weight(const std::string & name) const { return weights.at(name).tensor; }
ggml_tensor * GraphBuilder::permute(ggml_tensor * x, int a, int b, int c, int d) const {
    auto * output = ggml_cont(g, ggml_permute(g, x, a, b, c, d));
    if (ctx.backend_type == core::BackendType::Cuda)
        ggml_cont_set_lowering(output, GGML_CONT_LOWERING_CUDA_TILED);
    return output;
}
ggml_tensor * GraphBuilder::slice(ggml_tensor * x, int axis, int64_t start, int64_t count) const {
    auto shape = TensorShape::from_dims({x->ne[3], x->ne[2], x->ne[1], x->ne[0]});
    return m::SliceModule({3 - axis, start, count}).build(ctx, core::wrap_tensor(x, shape)).tensor;
}
ggml_tensor * GraphBuilder::pointwise(ggml_tensor * x, const std::string & name, bool bias) const {
    auto * w = weight(name + ".weight");
    if (ctx.backend_type == core::BackendType::Cpu) {
        namespace direct = m::conv1d_direct;
        const auto isa = direct::select(direct::Policy::Auto, ctx.backend_type);
        if (isa != direct::Isa::Off) {
            auto state = owner.region_state<std::vector<std::unique_ptr<direct::Params>>>();
            auto parameters = std::make_unique<direct::Params>();
            parameters->in_channels = x->ne[1];
            parameters->out_channels = weights.at(name + ".weight").shape.dims[0];
            parameters->kernel = 1;
            parameters->isa = isa;
            // A pointwise kernel cannot cross a sequence boundary. Flatten batches
            // into the time axis, retaining time-contiguous input for the CPU kernel.
            auto * frames = x->ne[2] == 1 ? x : permute(x, 0, 2, 1);
            frames = ggml_reshape_2d(g, frames, x->ne[0] * x->ne[2], x->ne[1]);
            auto * out = direct::conv(g, frames, nullptr, weight(name + ".direct_weight"),
                bias ? weight(name + ".bias") : nullptr, nullptr, parameters.get());
            ggml_set_name(out, ("dbs.direct1d." + name).c_str());
            state->push_back(std::move(parameters));
            if (x->ne[2] == 1) return ggml_reshape_3d(g, out, x->ne[0], out->ne[1], 1);
            out = ggml_reshape_3d(g, out, x->ne[0], x->ne[2], out->ne[1]);
            return permute(out, 0, 2, 1);
        }
    }
    auto input = core::wrap_tensor(permute(x, 1, 0, 2),
                                  TensorShape::from_dims({x->ne[2], x->ne[0], x->ne[1]}));
    const auto outputs = weights.at(name + ".weight").shape.dims[0];
    auto kernel = core::wrap_tensor(ggml_reshape_2d(g, w, x->ne[1], outputs),
                                   TensorShape::from_dims({outputs, x->ne[1]}));
    // All pointwise kernels have singleton spatial axes; logical I/O remain unchanged.
    auto output = m::LinearModule({x->ne[1], kernel.shape.dims[0], bias}).build(ctx, input,
        {kernel, bias ? std::optional<TensorValue>(weights.at(name + ".bias")) : std::nullopt});
    return permute(output.tensor, 1, 0, 2);
}
ggml_tensor * GraphBuilder::conv1(ggml_tensor * x, const std::string & name, int stride, int groups) const {
    auto w = weights.at(name + ".weight");
    const auto kernel = w.tensor->ne[0];
    const auto channels = x->ne[1];
    const auto outputs = w.tensor->ne[2];
    const auto found = weights.find(name + ".bias");
    const auto bias = found != weights.end() ? std::optional<TensorValue>(found->second) : std::nullopt;
    // Pointwise projections are one batched linear operation, not one graph per frame.
    if (kernel == 1 && stride == 1 && groups == 1) return pointwise(x, name, bias.has_value());
    if (kernel == 1 && groups == channels && outputs == channels) {
        auto * out = ggml_mul(g, x, ggml_reshape_3d(g, w.tensor, 1, channels, 1));
        return bias ? ggml_add(g, out, ggml_reshape_3d(g, bias->tensor, 1, channels, 1)) : out;
    }
    if (groups == channels && outputs == channels) {
        return m::DepthwiseConv1dModule({channels, kernel, stride, static_cast<int>(kernel / 2), 1, bias.has_value()})
            .build(ctx, sequence(x), {w, bias}).tensor;
    }
    if (groups == 1) {
        return m::Conv1dModule({channels, outputs, kernel, stride, static_cast<int>(kernel / 2), 1, bias.has_value()})
            .build(ctx, sequence(x), {w, bias}).tensor;
    }
    ggml_tensor * result = nullptr;
    for (int group = 0; group < groups; ++group) {
        auto * part = slice(x, 1, group * channels / groups, channels / groups);
        auto * kernel_part = slice(w.tensor, 2, group * outputs / groups, outputs / groups);
        std::optional<TensorValue> part_bias;
        if (bias) part_bias = core::wrap_tensor(ggml_reshape_1d(g, slice(bias->tensor, 0,
            group * outputs / groups, outputs / groups), outputs / groups), TensorShape::from_dims({outputs / groups}));
        if (kernel != 1 || stride != 1) throw std::runtime_error("DBS grouped projection requires a pointwise kernel");
        auto input = core::wrap_tensor(permute(part, 1, 0, 2),
            TensorShape::from_dims({part->ne[2], part->ne[0], channels / groups}));
        auto kernel_value = core::wrap_tensor(ggml_reshape_2d(g, ggml_cont(g, kernel_part), channels / groups, outputs / groups),
            TensorShape::from_dims({outputs / groups, channels / groups}));
        auto out = m::LinearModule({channels / groups, outputs / groups, bias.has_value()})
            .build(ctx, input, {kernel_value, part_bias});
        out.tensor = permute(out.tensor, 1, 0, 2);
        result = result ? ggml_concat(g, result, out.tensor, 1) : out.tensor;
    }
    return result;
}
ggml_tensor * GraphBuilder::conv2(ggml_tensor * x, const std::string & name, int stride) const {
    const auto & w = weights.at(name + ".weight");
    if (w.tensor->ne[0] == 1 && w.tensor->ne[1] == 1 && stride == 1) {
        auto * flat = ggml_reshape_3d(g, x, x->ne[0] * x->ne[1], x->ne[2], 1);
        auto * projected = pointwise(flat, name, weights.count(name + ".bias") != 0);
        return ggml_reshape_4d(g, projected, x->ne[0], x->ne[1], projected->ne[1], x->ne[3]);
    }
    m::Conv2dConfig c{x->ne[2], w.tensor->ne[3], w.tensor->ne[1], w.tensor->ne[0],
                         1, stride, static_cast<int>(w.tensor->ne[1] / 2), static_cast<int>(w.tensor->ne[0] / 2)};
    const auto bias = weights.find(name + ".bias");
    c.use_bias = bias != weights.end();
    return m::Conv2dModule(c).build(ctx,
        core::wrap_tensor(x, TensorShape::from_dims({x->ne[3], x->ne[2], x->ne[1], x->ne[0]})),
        {w, c.use_bias ? std::optional<TensorValue>(bias->second) : std::nullopt}).tensor;
}
ggml_tensor * GraphBuilder::group_norm(ggml_tensor * x, const std::string & name, float eps, bool image) const {
    const auto channels = image ? x->ne[2] : x->ne[1];
    auto value = image ? core::wrap_tensor(x, TensorShape::from_dims({x->ne[3], channels, x->ne[1], x->ne[0]}))
                       : sequence(x);
    ggml_tensor * normalized;
    if (image) {
        // Reduce each time row first. A single group can cover tens of millions
        // of values; reducing that whole group in one GPU block serializes it.
        const auto mean = [&](ggml_tensor * t) {
            auto rows = m::ReduceMeanModule({-1}).build(ctx,
                core::wrap_tensor(t, value.shape));
            auto packed = core::wrap_tensor(ggml_reshape_2d(g, rows.tensor, x->ne[1] * channels, x->ne[3]),
                TensorShape::from_dims({x->ne[3], x->ne[1] * channels}));
            return ggml_reshape_4d(g, m::ReduceMeanModule({-1}).build(ctx, packed).tensor, 1, 1, 1, x->ne[3]);
        };
        auto * centered = ggml_sub(g, x, mean(x));
        auto * variance = ggml_scale_bias(g, mean(ggml_sqr(g, centered)), 1, eps);
        if (ctx.backend_type == core::BackendType::Cuda || ctx.backend_type == core::BackendType::Cpu) {
            normalized = ggml_mul(g, centered, ggml_unary(g, variance, GGML_UNARY_OP_RSQRT));
        } else {
            normalized = ggml_div(g, centered, ggml_sqrt(g, variance));
        }
    } else {
        const auto width = x->ne[0] * channels;
        auto flattened = core::wrap_tensor(ggml_reshape_2d(g, x, width, x->ne[2]),
                                          TensorShape::from_dims({x->ne[2], width}));
        auto output = m::LayerNormModule({width, eps, false, false}).build(ctx, flattened, {});
        normalized = ggml_reshape_3d(g, output.tensor, x->ne[0], channels, x->ne[2]);
    }
    auto * scale = weight(name + ".weight");
    auto * bias = weight(name + ".bias");
    if (ctx.backend_type == core::BackendType::Cuda)
        return ggml_affine(g, normalized, ggml_reshape_1d(g, scale, channels),
                          ggml_reshape_1d(g, bias, channels), image ? 2 : 1);
    scale = image ? ggml_reshape_4d(g, scale, 1, 1, channels, 1) : ggml_reshape_3d(g, scale, 1, channels, 1);
    bias = image ? ggml_reshape_4d(g, bias, 1, 1, channels, 1) : ggml_reshape_3d(g, bias, 1, channels, 1);
    return ggml_add(g, ggml_mul(g, normalized, scale), bias);
}
ggml_tensor * GraphBuilder::channel_norm(ggml_tensor * x, const std::string & name, bool attention) const {
    auto input = core::wrap_tensor(permute(x, 1, 0, 2), TensorShape::from_dims({x->ne[2], x->ne[0], x->ne[1]}));
    const auto gamma = weight(name + (attention ? ".gamma" : ".weight"));
    const auto beta = weight(name + (attention ? ".beta" : ".bias"));
    if (ctx.backend_type == core::BackendType::Cuda) {
        auto out = m::LayerNormModule({x->ne[1], 1e-5F, false, false}).build(ctx, input, {});
        return permute(ggml_affine(g, out.tensor, ggml_reshape_1d(g, gamma, x->ne[1]),
                                  ggml_reshape_1d(g, beta, x->ne[1]), 0), 1, 0, 2);
    }
    auto out = m::LayerNormModule({x->ne[1], 1e-5F}).build(ctx, input,
        {core::wrap_tensor(ggml_reshape_1d(g, gamma, x->ne[1]), TensorShape::from_dims({x->ne[1]})),
         core::wrap_tensor(ggml_reshape_1d(g, beta, x->ne[1]), TensorShape::from_dims({x->ne[1]}))});
    return permute(out.tensor, 1, 0, 2);
}
ggml_tensor * GraphBuilder::prelu(ggml_tensor * x, const std::string & name) const {
    return m::LeakyReluModule({assets.scalar_weights.at(name + ".weight")}).build(ctx, sequence(x)).tensor;
}
ggml_tensor * GraphBuilder::bilstm(ggml_tensor * x, const std::string & name, bool last_only,
                                  [[maybe_unused]] LstmAlgorithm algorithm) const {
    // x = [features, time, batch]; framework uses [features, batch, time].
    const auto hidden = weight(name + ".weight_hh_l0")->ne[0];
    auto zero = core::wrap_tensor(ggml_fill(g, ggml_new_tensor_2d(g, GGML_TYPE_F32, hidden, x->ne[2]), 0),
                                  TensorShape::from_dims({x->ne[2], hidden}));
    const auto cell = [&](bool reverse) {
        const auto suffix = reverse ? "_l0_reverse" : "_l0";
        return m::LSTMCellWeights{weights.at(name + ".weight_ih" + suffix), weights.at(name + ".weight_hh" + suffix),
                                 weights.at(name + ".bias_ih" + suffix), weights.at(name + ".bias_hh" + suffix)};
    };
    auto input = core::wrap_tensor(permute(x, 0, 2, 1), TensorShape::from_dims({x->ne[1], x->ne[2], x->ne[0]}));
    const m::BidirectionalLSTMWeights parameters{cell(false), cell(true)};
#ifdef ENGINE_DBS_CUDNN
    if (cudnn_lstm) ggml_build_forward_expand(owner.graph(), input.tensor);
    const int first_node = ggml_graph_n_nodes(owner.graph());
#endif
    const auto out = m::BidirectionalLSTMModule({x->ne[0], hidden, false, true, true})
        .build(ctx, input, zero, zero, zero, zero, parameters);
#ifdef ENGINE_DBS_CUDNN
    if (cudnn_lstm) {
        core::GraphRegion region;
        region.outputs = {out.sequence.tensor, out.forward_hidden.tensor, out.reverse_hidden.tensor};
        for (auto * tensor : region.outputs) ggml_build_forward_expand(owner.graph(), tensor);
        for (int node = first_node; node < ggml_graph_n_nodes(owner.graph()); ++node)
            region.nodes.push_back(ggml_graph_node(owner.graph(), node));
        bind_cudnn_lstm(owner, std::move(region), input, out, parameters, algorithm);
    }
#endif
    return last_only ? ggml_concat(g, out.forward_hidden.tensor, out.reverse_hidden.tensor, 0)
                     : permute(out.sequence.tensor, 0, 2, 1);
}
ggml_tensor * GraphBuilder::token_features(ggml_tensor * spec, const std::string & name, bool tiger) const {
    auto * normed = group_norm(spec, name + ".encoder_proj.0", tiger ? 1e-8F : 1e-5F, true);
    return conv2(normed, name + ".encoder_proj.1"); // [time, frequency, channels]
}
ggml_tensor * GraphBuilder::routing_vectors(ggml_tensor * spec, ggml_tensor * energy,
                                             const Config & c, size_t region) const {
    const bool tiger = c.backbone == Backbone::Tiger;
    const std::string p = tiger ? "shared_router_backbone" : "chunkers." + std::to_string(region);
    const std::string cnn = p + (tiger ? ".cnn_extractor" : ".router");
    auto * x = spec;
    for (int layer = 0; layer < 2; ++layer) {
        x = conv2(x, cnn + "." + std::to_string(layer * 3), 2);
        const auto n = cnn + "." + std::to_string(layer * 3 + 1);
        if (tiger) {
            auto * gamma = weight(n + ".weight");
            auto * beta = weight(n + ".bias");
            auto * mean = weight(n + ".running_mean");
            auto * var = weight(n + ".running_var");
            auto * scale = ggml_div(g, gamma, ggml_sqrt(g, ggml_scale_bias(g, var, 1, 1e-5F)));
            auto * b = ggml_sub(g, beta, ggml_mul(g, mean, scale));
            x = ggml_add(g, ggml_mul(g, x, ggml_reshape_4d(g, scale, 1, 1, x->ne[2], 1)),
                         ggml_reshape_4d(g, b, 1, 1, x->ne[2], 1));
            x = ggml_relu(g, x);
        } else {
            x = group_norm(x, n, 1e-5F, true);
            x = m::GeluModule{}.build(ctx, core::wrap_tensor(x, TensorShape::from_dims({1, x->ne[2], x->ne[1], x->ne[0]}))).tensor;
        }
    }
    if (tiger) x = conv2(x, cnn + ".6");
    x = permute(x, 1, 2, 0); // [channels, time, frequency]
    if (c.regions[region].energy) {
        auto * e = pointwise(permute(energy, 1, 0, 2), p + ".energy_proj.0");
        e = tiger ? ggml_relu(g, e) : ggml_gelu_erf(g, e);
        e = ggml_reshape_3d(g, permute(e, 1, 0, 2), e->ne[1], 1, spec->ne[1]);
        e = ggml_repeat_4d(g, e, e->ne[0], x->ne[1], x->ne[2], 1);
        x = ggml_concat(g, x, e, 0);
    } else {
        auto * zero = ggml_fill(g, ggml_new_tensor_3d(g, GGML_TYPE_F32, c.dim / 4, x->ne[1], x->ne[2]), 0);
        x = ggml_concat(g, x, zero, 0);
    }
    x = bilstm(x, p + (tiger ? ".lstm" : ".temporal_rnn"), true,
               LstmAlgorithm::Standard);
    if (tiger) {
        auto * embed = slice(weight("shared_similarity_projection.band_embedding.weight"), 1,
                            static_cast<int64_t>(region), 1);
        x = ggml_add(g, x, embed);
    }
    auto * channels_first = permute(ggml_reshape_3d(g, x, c.dim, spec->ne[1], 1), 1, 0, 2);
    ggml_tensor * vectors = nullptr;
    for (const auto * component : {"q", "k"}) {
        auto * part = pointwise(channels_first, tiger ? std::string("shared_similarity_projection.W_") + component
                                                    : p + ".to_" + component, false);
        part = permute(part, 1, 0, 2);
        auto * norm = ggml_sqrt(g, ggml_clamp(g, ggml_sum_rows(g, ggml_sqr(g, part)), 1e-24F, INFINITY));
        part = ggml_div(g, part, norm);
        vectors = vectors ? ggml_concat(g, vectors, part, 0) : part;
    }
    return vectors;
}
}
