#include "engine/framework/modules/speech_decoders/vits_runtime.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/modules/weight_binding.h"
#include "engine/framework/modules/streaming_conv_modules.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/conv_modules.h"
#include "engine/framework/modules/lookup_modules.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/runtime/cache_slots.h"
#include "engine/framework/sampling/noise.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace engine::modules {
namespace {
constexpr size_t kWeightArenaBytes = 16ULL * 1024ULL * 1024ULL;
constexpr float kMinBin = 1.0e-3F;
constexpr int64_t kMaxLatentFrames = 4000;

struct Weights {
    core::BackendWeightStore store;
    std::unordered_map<std::string, Conv1dWeights> convs;
    std::unordered_map<std::string, core::TensorValue> tensors;
    HifiGanVocoderWeights vocoder;
    bool cpu_pointwise_matmul;

    Weights(const core::ExecutionContext & execution, const assets::TensorSource & source, const VitsConfig & config,
            bool encoder, bool flows, bool decoder)
        : store(execution.backend(), execution.backend_type(), "vits.weights", kWeightArenaBytes),
          cpu_pointwise_matmul(config.cpu_pointwise_matmul) {
        const auto encoder_prefix = config.binding.encoder + ".";
        const auto duration_prefix = config.binding.duration + ".";
        const auto flow_prefix = config.binding.flow + ".";
        const auto duration_flows = duration_prefix + "flows.";
        std::vector<std::string> selected;
        if (flows) {
            for (int index : config.stochastic_duration->inverse_flows)
                selected.push_back(duration_flows + std::to_string(index) + ".");
        }
        // Only upload stages assigned to this execution context.
        for (const auto & tensor : source.tensors()) {
            const auto & name = tensor.name;
            if (name.rfind(duration_flows, 0) == 0) {
                if (std::none_of(selected.begin(), selected.end(),
                                 [&](const auto & prefix) { return name.rfind(prefix, 0) == 0; }))
                    continue;
            } else if (name.rfind(encoder_prefix, 0) == 0 || name.rfind(duration_prefix, 0) == 0) {
                if (!encoder) continue;
            } else if (!decoder || name.rfind(flow_prefix, 0) != 0) {
                continue;
            }
            const auto & shape = tensor.shape;
            if (name.size() > 5 && name.compare(name.size() - 5, 5, ".bias") == 0) continue;
            if (shape.size() == 3 && name.size() > 7 && name.compare(name.size() - 7, 7, ".weight") == 0) {
                const auto prefix = name.substr(0, name.size() - 7);
                convs.emplace(prefix,
                              binding::conv1d_from_source(store, source, prefix, assets::TensorStorageType::Native,
                                                          shape[0], shape[1], shape[2], true));
            } else {
                tensors.emplace(name, store.load_tensor(source, name, assets::TensorStorageType::Native, shape));
            }
        }
        if (decoder) {
            auto & v = vocoder.config;
            v.sampling_rate = config.sample_rate;
            v.num_mels = config.inter_channels;
            v.upsample_initial_channel = config.upsample_initial_channels;
            v.upsample_rates = config.upsample_rates;
            v.upsample_kernel_sizes = config.upsample_kernel_sizes;
            v.resblock_kernel_sizes = config.resblock_kernel_sizes;
            v.resblock_dilation_sizes = config.resblock_dilations;
            v.resblock_kind = config.resblock_kind;
            v.tensor_prefix = config.binding.vocoder;
            v.conv_post_use_bias = false;
            v.post_leaky_relu_slope = 0.01f;
            v.lower_padded_conv_transpose_as_crop = true;
            bind_hifigan_weights(vocoder, store, source);
        }
        store.upload();
    }
};

core::TensorValue conv1d(core::ModuleBuildContext & ctx, const Weights & weights, const core::TensorValue & input,
                         const std::string & prefix, int64_t channels, int64_t kernel, int padding, int dilation = 1) {
    const auto & conv = weights.convs.at(prefix);
    const auto in = input.shape.dims[1];
    // CPU im2col and pointwise GEMM round differently. Keep the selected lowering
    // and restore contiguous time samples before adding the channel bias.
    auto x = kernel == 1 && (weights.cpu_pointwise_matmul || ctx.backend_type != core::BackendType::Cpu)
                 ? core::ensure_backend_addressable_layout(
                       ctx, PointwiseConv1dModule({in, channels, false, PointwiseConv1dImpl::Linear}).build(ctx, input, conv))
                 : Conv1dModule({in, channels, kernel, 1, padding, dilation, false}).build(ctx, input, conv);
    auto bias = core::reshape_tensor(ctx, conv.bias.value(), core::TensorShape::from_dims({1, channels, 1}));
    return AddModule(false, true).build(ctx, x, bias);
}

core::TensorValue scaled(core::ModuleBuildContext & ctx, const core::TensorValue & value, float scale) {
    const auto source = core::ensure_backend_addressable_layout(ctx, value);
    return core::wrap_tensor(ggml_scale(ctx.ggml, source.tensor, scale), value.shape, GGML_TYPE_F32);
}

core::TensorValue channel_layer_norm(core::ModuleBuildContext & ctx, const Weights & weights,
                                     const core::TensorValue & input, const std::string & prefix) {
    auto btc = TransposeModule({{0, 2, 1, 3}, 3}).build(ctx, input);
    btc = LayerNormModule({
                              input.shape.dims[1],
                              1.0e-5F,
                              true,
                              true,
                          })
              .build(ctx, btc,
                     {
                         weights.tensors.at(prefix + ".gamma"),
                         weights.tensors.at(prefix + ".beta"),
                     });
    return TransposeModule({{0, 2, 1, 3}, 3}).build(ctx, btc);
}

core::TensorValue depthwise_conv1d(core::ModuleBuildContext & ctx, const Weights & weights,
                                   const core::TensorValue & input, const std::string & prefix, int padding,
                                   int dilation) {
    const auto source = core::ensure_backend_addressable_layout(ctx, input);
    auto output = core::wrap_tensor(
        ggml_conv_1d_dw(ctx.ggml, core::ensure_backend_addressable_layout(ctx, weights.convs.at(prefix).weight).tensor,
                        source.tensor, 1, padding, dilation),
        input.shape, GGML_TYPE_F32);
    auto * bias = ggml_reshape_3d(ctx.ggml, weights.convs.at(prefix).bias->tensor, 1, input.shape.dims[1], 1);
    return core::wrap_tensor(ggml_cont(ctx.ggml, ggml_add(ctx.ggml, output.tensor, bias)), input.shape, GGML_TYPE_F32);
}

core::TensorValue dds_conv(core::ModuleBuildContext & ctx, const Weights & weights, core::TensorValue value,
                           const std::string & prefix, const VitsConfig & config) {
    const auto & dilations = config.stochastic_duration->dilations;
    for (size_t layer = 0; layer < dilations.size(); ++layer) {
        const int dilation = dilations[layer];
        auto branch = depthwise_conv1d(ctx, weights, value, prefix + ".convs_sep." + std::to_string(layer),
                                       (config.duration_kernel / 2) * dilation, dilation);
        branch = channel_layer_norm(ctx, weights, branch, prefix + ".norms_1." + std::to_string(layer));
        branch = GeluModule().build(ctx, branch);
        branch =
            conv1d(ctx, weights, branch, prefix + ".convs_1x1." + std::to_string(layer), value.shape.dims[1], 1, 0);
        branch = channel_layer_norm(ctx, weights, branch, prefix + ".norms_2." + std::to_string(layer));
        branch = GeluModule().build(ctx, branch);
        value = AddModule().build(ctx, value, branch);
    }
    return value;
}

// The relative key/value table spans offsets [-r,r]. Shift rows by one
// element in opposite directions for scores and probabilities. Materializing
// the skew here avoids a graph per row and misaligned Vulkan matmul inputs.
core::TensorValue relative_attention(core::ModuleBuildContext & ctx, const core::TensorValue & q,
                                     const core::TensorValue & k, const core::TensorValue & v,
                                     const core::TensorValue & keys, const core::TensorValue & values) {
    auto * g = ctx.ggml;
    const auto n = q.shape.dims[2], heads = q.shape.dims[1], d = q.shape.dims[3];
    const auto width = keys.shape.dims[1], radius = width / 2;
    auto * query = core::ensure_backend_addressable_layout(ctx, q).tensor;
    auto * scores = ggml_mul_mat(g, core::ensure_backend_addressable_layout(ctx, k).tensor, query);
    auto * relative = ggml_mul_mat(g, ggml_reshape_2d(g, keys.tensor, d, width), query);
    auto * padded = ggml_pad(g, relative, n - 1, 0, 0, 0);
    auto * shifted =
        ggml_view_3d(g, padded, n, n, heads, padded->nb[1] - sizeof(float), padded->nb[2], radius * sizeof(float));
    auto * probs = ggml_soft_max(g, ggml_add(g, scores, ggml_cont(g, shifted)));
    auto * probs_pad = ggml_pad_ext(g, probs, radius, radius, 0, 0, 0, 0, 0, 0);
    auto * windows = ggml_view_3d(g, probs_pad, width, n, heads, probs_pad->nb[1] + sizeof(float), probs_pad->nb[2], 0);
    auto * table = ggml_cont(g, ggml_transpose(g, ggml_reshape_2d(g, values.tensor, d, width)));
    auto * output = ggml_mul_mat(g, ggml_cont(g, ggml_transpose(g, v.tensor)), probs);
    return core::wrap_tensor(ggml_add(g, output, ggml_mul_mat(g, table, ggml_cont(g, windows))), q.shape,
                             GGML_TYPE_F32);
}

core::TensorValue attention(core::ModuleBuildContext & ctx, const Weights & weights, const VitsConfig & config,
                            const core::TensorValue & input, int layer) {
    const std::string prefix = config.binding.encoder + ".encoder.attn_layers." + std::to_string(layer);
    const int64_t channels = config.hidden_channels;
    const int64_t heads = config.attention_heads;
    const int64_t key_channels = channels / heads;
    const int64_t length = input.shape.dims[2];

    auto q = conv1d(ctx, weights, input, prefix + ".conv_q", channels, 1, 0);
    auto k = conv1d(ctx, weights, input, prefix + ".conv_k", channels, 1, 0);
    auto v = conv1d(ctx, weights, input, prefix + ".conv_v", channels, 1, 0);
    q = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, q),
                             core::TensorShape::from_dims({1, heads, key_channels, length}));
    k = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, k),
                             core::TensorShape::from_dims({1, heads, key_channels, length}));
    v = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, v),
                             core::TensorShape::from_dims({1, heads, key_channels, length}));
    q = TransposeModule({{0, 1, 3, 2}, 4}).build(ctx, q);
    k = TransposeModule({{0, 1, 3, 2}, 4}).build(ctx, k);
    v = TransposeModule({{0, 1, 3, 2}, 4}).build(ctx, v);
    q = scaled(ctx, q, 1.0F / std::sqrt(static_cast<float>(key_channels)));

    auto output = relative_attention(ctx, q, k, v, weights.tensors.at(prefix + ".emb_rel_k"),
                                     weights.tensors.at(prefix + ".emb_rel_v"));
    output = TransposeModule({{0, 1, 3, 2}, 4}).build(ctx, output);
    output = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, output),
                                  core::TensorShape::from_dims({1, channels, length}));
    return conv1d(ctx, weights, output, prefix + ".conv_o", channels, 1, 0);
}

core::TensorValue text_encoder(core::ModuleBuildContext & ctx, const Weights & weights, const VitsConfig & config,
                               const core::TensorValue & tokens) {
    auto embedded = EmbeddingModule({
                                        config.vocab_size,
                                        config.hidden_channels,
                                    })
                        .build(ctx, tokens, weights.tensors.at(config.binding.encoder + ".emb.weight"));
    embedded = scaled(ctx, embedded, std::sqrt(static_cast<float>(config.hidden_channels)));
    auto hidden = TransposeModule({{0, 2, 1, 3}, 3}).build(ctx, embedded);
    for (int layer = 0; layer < config.encoder_layers; ++layer) {
        hidden = channel_layer_norm(ctx, weights,
                                    AddModule().build(ctx, hidden, attention(ctx, weights, config, hidden, layer)),
                                    config.binding.encoder + ".encoder.norm_layers_1." + std::to_string(layer));
        auto ffn = conv1d(ctx, weights, hidden,
                          config.binding.encoder + ".encoder.ffn_layers." + std::to_string(layer) + ".conv_1",
                          config.filter_channels, config.encoder_kernel, config.encoder_kernel / 2);
        ffn = ReluModule().build(ctx, ffn);
        ffn = conv1d(ctx, weights, ffn,
                     config.binding.encoder + ".encoder.ffn_layers." + std::to_string(layer) + ".conv_2",
                     config.hidden_channels, config.encoder_kernel, config.encoder_kernel / 2);
        hidden = channel_layer_norm(ctx, weights, AddModule().build(ctx, hidden, ffn),
                                    config.binding.encoder + ".encoder.norm_layers_2." + std::to_string(layer));
    }
    return hidden;
}

core::TensorValue duration_conditioning(core::ModuleBuildContext & ctx, const Weights & weights,
                                        const VitsConfig & config, const core::TensorValue & hidden) {
    auto value = conv1d(ctx, weights, hidden, config.binding.duration + ".pre", config.hidden_channels, 1, 0);
    value = dds_conv(ctx, weights, value, config.binding.duration + ".convs", config);
    return conv1d(ctx, weights, value, config.binding.duration + ".proj", config.hidden_channels, 1, 0);
}

core::TensorValue duration_flow_parameters(core::ModuleBuildContext & ctx, const Weights & weights,
                                           const core::TensorValue & x0, const core::TensorValue & conditioning,
                                           int flow, const VitsConfig & config) {
    const std::string prefix = config.binding.duration + ".flows." + std::to_string(flow);
    auto value = conv1d(ctx, weights, x0, prefix + ".pre", conditioning.shape.dims[1], 1, 0);
    value = AddModule().build(ctx, value, conditioning);
    value = dds_conv(ctx, weights, value, prefix + ".convs", config);
    return conv1d(ctx, weights, value, prefix + ".proj", 3 * config.stochastic_duration->spline_bins - 1, 1, 0);
}

core::TensorValue duration_predictor(core::ModuleBuildContext & ctx, const Weights & weights, const VitsConfig & config,
                                     const core::TensorValue & hidden) {
    auto value = conv1d(ctx, weights, hidden, config.binding.duration + ".conv_1", config.duration_channels,
                        config.duration_kernel, config.duration_kernel / 2);
    value = ReluModule().build(ctx, value);
    value = channel_layer_norm(ctx, weights, value, config.binding.duration + ".norm_1");
    value = conv1d(ctx, weights, value, config.binding.duration + ".conv_2", config.duration_channels,
                   config.duration_kernel, config.duration_kernel / 2);
    value = ReluModule().build(ctx, value);
    value = channel_layer_norm(ctx, weights, value, config.binding.duration + ".norm_2");
    return conv1d(ctx, weights, value, config.binding.duration + ".proj", 1, 1, 0);
}

core::TensorValue flip_channels(core::ModuleBuildContext & ctx, const core::TensorValue & input,
                                const core::TensorValue & reverse_indices) {
    const int64_t channels = input.shape.dims[1];
    const int64_t frames = input.shape.dims[2];
    const auto matrix = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, input),
                                             core::TensorShape::from_dims({channels, frames}));
    auto gathered = core::wrap_tensor(ggml_get_rows(ctx.ggml, matrix.tensor, reverse_indices.tensor),
                                      core::TensorShape::from_dims({channels, frames}), input.type);
    return core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, gathered), input.shape);
}

core::TensorValue wavenet(core::ModuleBuildContext & ctx, const Weights & weights, const VitsConfig & config,
                          core::TensorValue hidden, const std::string & prefix) {
    core::TensorValue output = scaled(ctx, hidden, 0.0F);
    for (int layer = 0; layer < config.flow_layers; ++layer) {
        const auto in = conv1d(ctx, weights, hidden, prefix + ".in_layers." + std::to_string(layer),
                               2 * config.hidden_channels, config.flow_kernel, config.flow_kernel / 2);
        auto tanh_part = SliceModule({
                                         1,
                                         0,
                                         config.hidden_channels,
                                     })
                             .build(ctx, in);
        auto sigmoid_part = SliceModule({
                                            1,
                                            config.hidden_channels,
                                            config.hidden_channels,
                                        })
                                .build(ctx, in);
        tanh_part = TanhModule().build(ctx, tanh_part);
        sigmoid_part = SigmoidModule().build(ctx, sigmoid_part);
        const auto acts = MulModule().build(ctx, tanh_part, sigmoid_part);
        const int64_t output_channels =
            layer + 1 < config.flow_layers ? 2 * config.hidden_channels : config.hidden_channels;
        const auto res_skip =
            conv1d(ctx, weights, acts, prefix + ".res_skip_layers." + std::to_string(layer), output_channels, 1, 0);
        if (layer + 1 < config.flow_layers) {
            hidden = AddModule().build(ctx, hidden,
                                       SliceModule({
                                                       1,
                                                       0,
                                                       config.hidden_channels,
                                                   })
                                           .build(ctx, res_skip));
            output = AddModule().build(ctx, output,
                                       SliceModule({
                                                       1,
                                                       config.hidden_channels,
                                                       config.hidden_channels,
                                                   })
                                           .build(ctx, res_skip));
        } else {
            output = AddModule().build(ctx, output, res_skip);
        }
    }
    return output;
}

core::TensorValue reverse_flow(core::ModuleBuildContext & ctx, const Weights & weights, const VitsConfig & config,
                               core::TensorValue input, const core::TensorValue & reverse_indices) {
    const int64_t half = config.inter_channels / 2;
    for (int flow = static_cast<int>(config.flow_count) - 1; flow >= 0; --flow) {
        input = flip_channels(ctx, input, reverse_indices);
        const std::string prefix = config.binding.flow + ".flows." + std::to_string(flow * 2);
        const auto x0 = SliceModule({1, 0, half}).build(ctx, input);
        auto x1 = SliceModule({1, half, half}).build(ctx, input);
        auto hidden = conv1d(ctx, weights, x0, prefix + ".pre", config.hidden_channels, 1, 0);
        hidden = wavenet(ctx, weights, config, hidden, prefix + ".enc");
        const auto mean = conv1d(ctx, weights, hidden, prefix + ".post", half, 1, 0);
        x1 = core::wrap_tensor(ggml_sub(ctx.ggml, x1.tensor, mean.tensor), x1.shape, GGML_TYPE_F32);
        input = ConcatModule({1}).build(ctx, x0, x1);
    }
    return input;
}

struct EncoderGraph {
    core::PreparedGraph graph;
    core::TensorValue tokens, stats, duration;
    EncoderGraph(const core::ExecutionContext & execution, const Weights & weights, const VitsConfig & config,
                 int64_t n)
        : graph(execution, {"vits.encoder", 8 << 20, 8192}) {
        auto & ctx = graph.build_context();
        tokens = core::make_tensor(ctx, GGML_TYPE_I32, core::TensorShape::from_dims({1, n}));
        ggml_set_input(tokens.tensor);
        const auto hidden = text_encoder(ctx, weights, config, tokens);
        stats = conv1d(ctx, weights, hidden, config.binding.encoder + ".proj", 2 * config.inter_channels, 1, 0);
        duration = config.stochastic_duration ? duration_conditioning(ctx, weights, config, hidden)
                                              : duration_predictor(ctx, weights, config, hidden);
        for (auto & output : {stats, duration}) {
            ggml_set_output(output.tensor);
            ggml_build_forward_expand(graph.graph(), output.tensor);
        }
        graph.allocate();
    }
};

struct DurationFlowGraph {
    core::PreparedGraph graph;
    core::TensorValue x0, conditioning, parameters;
    DurationFlowGraph(const core::ExecutionContext & execution, const Weights & weights, int64_t n,
                      const VitsConfig & config, int flow)
        : graph(execution, {"vits.duration_flow", 2 << 20, 2048}) {
        auto & ctx = graph.build_context();
        x0 = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({1, 1, n}));
        conditioning =
            core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({1, config.hidden_channels, n}));
        ggml_set_input(x0.tensor);
        ggml_set_input(conditioning.tensor);
        parameters = duration_flow_parameters(ctx, weights, x0, conditioning, flow, config);
        ggml_set_output(parameters.tensor);
        ggml_build_forward_expand(graph.graph(), parameters.tensor);
        graph.allocate();
    }
};

struct DecoderGraph {
    core::PreparedGraph graph;
    core::TensorValue latent, waveform;
    DecoderGraph(const core::ExecutionContext & execution, const Weights & weights, const VitsConfig & config,
                 int64_t frames)
        : graph(execution, {"vits.decoder", 16 << 20, 16384, 4096}) {
        auto & ctx = graph.build_context();
        latent =
            core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({1, config.inter_channels, frames}));
        ggml_set_input(latent.tensor);
        auto indices = core::make_tensor(graph.persistent_build_context(), GGML_TYPE_I32,
                                         core::TensorShape::from_dims({config.inter_channels}));
        graph.allocate_persistent();
        std::vector<int32_t> reverse(config.inter_channels);
        std::iota(reverse.rbegin(), reverse.rend(), 0);
        core::write_tensor_i32(indices, reverse);
        auto z = reverse_flow(ctx, weights, config, latent, indices);
        waveform = build_hifigan_graph(ctx, weights.vocoder, z);
        ggml_set_output(waveform.tensor);
        ggml_build_forward_expand(graph.graph(), waveform.tensor);
        graph.allocate();
    }
};
struct ExpandedPrior {
    int64_t frames = 0;
    std::vector<float> latent;
};

float inverse_rational_quadratic(float input, const float * parameters, int64_t stride, int bins, float scale,
                                 float * scratch) {
    constexpr float bound = 5.0F;
    constexpr float min_derivative = 1.0e-3F;
    if (input < -bound || input > bound) return input;
    auto normalize = [&](const float * raw, float * values) {
        for (int i = 0; i < bins; ++i)
            values[i] = raw[i * stride] / scale;
        const float maximum = *std::max_element(values, values + bins);
        float sum = 0.0F;
        for (int i = 0; i < bins; ++i) {
            values[i] = std::exp(values[i] - maximum);
            sum += values[i];
        }
        for (int i = 0; i < bins; ++i)
            values[i] = kMinBin + (1.0F - kMinBin * bins) * values[i] / sum;
    };
    auto * widths = scratch;
    auto * heights = widths + bins;
    auto * derivatives = heights + bins;
    normalize(parameters, widths);
    normalize(parameters + bins * stride, heights);
    derivatives[0] = derivatives[bins] = 1.0F;
    for (int i = 1; i < bins; ++i)
        derivatives[i] = min_derivative + std::log1p(std::exp(parameters[(2 * bins + i - 1) * stride]));
    float cumulative_width = -bound;
    float cumulative_height = -bound;
    int bin = bins - 1;
    for (int i = 0; i < bins; ++i) {
        const float next = cumulative_height + 2.0F * bound * heights[i];
        if (input < next + 1.0e-6F) {
            bin = i;
            break;
        }
        cumulative_width += 2.0F * bound * widths[i];
        cumulative_height = next;
    }
    const float width = 2.0F * bound * widths[bin];
    const float height = 2.0F * bound * heights[bin];
    const float delta = height / width;
    const float d0 = derivatives[bin];
    const float d1 = derivatives[bin + 1];
    const float shifted = input - cumulative_height;
    const float a = shifted * (d0 + d1 - 2.0F * delta) + height * (delta - d0);
    const float b = height * d0 - shifted * (d0 + d1 - 2.0F * delta);
    const float c = -delta * shifted;
    const float discriminant = std::max(0.0F, b * b - 4.0F * a * c);
    const float root = (2.0F * c) / (-b - std::sqrt(discriminant));
    return cumulative_width + std::clamp(root, 0.0F, 1.0F) * width;
}

ExpandedPrior expand_prior(const VitsConfig & config, const std::vector<float> & stats,
                           const std::vector<float> & log_duration, const VitsGenerationOptions & options) {
    const int64_t token_count = static_cast<int64_t>(log_duration.size());
    const size_t expected_stats = static_cast<size_t>(2 * config.inter_channels * token_count);
    if (stats.size() != expected_stats || token_count <= 0) {
        throw std::runtime_error("VITS duration graph returned invalid output");
    }
    std::vector<int64_t> durations(static_cast<size_t>(token_count), 0);
    int64_t total = 0;
    for (int64_t token = 0; token < token_count; ++token) {
        const double value = std::exp(static_cast<double>(log_duration[static_cast<size_t>(token)])) /
                             static_cast<double>(options.speaking_rate);
        if (!std::isfinite(value) || value < 0.0) {
            throw std::runtime_error("VITS duration predictor produced a non-finite duration");
        }
        if (value > static_cast<double>(kMaxLatentFrames)) {
            throw std::runtime_error("VITS expanded latent exceeds the 4000-frame limit");
        }
        const int64_t duration = static_cast<int64_t>(std::ceil(value));
        if (duration > kMaxLatentFrames - total) {
            throw std::runtime_error("VITS expanded latent exceeds the 4000-frame limit");
        }
        durations[static_cast<size_t>(token)] = duration;
        total += duration;
    }
    if (total <= 0) {
        throw std::runtime_error("VITS duration predictor produced no audio frames");
    }

    auto noise = sampling::generate_normal_noise(static_cast<size_t>(config.inter_channels * total), options.seed);
    ExpandedPrior out;
    out.frames = total;
    out.latent.resize(noise.size());
    int64_t frame = 0;
    for (int64_t token = 0; token < token_count; ++token) {
        for (int64_t offset = 0; offset < durations[static_cast<size_t>(token)]; ++offset) {
            for (int64_t channel = 0; channel < config.inter_channels; ++channel) {
                const size_t stat_index = static_cast<size_t>(channel * token_count + token);
                const size_t log_index = static_cast<size_t>((channel + config.inter_channels) * token_count + token);
                const size_t output_index = static_cast<size_t>(channel * total + frame);
                const float mean = stats[stat_index];
                const float log_scale = stats[log_index];
                const float latent = mean + noise[output_index] * std::exp(log_scale) * options.variation;
                if (!std::isfinite(latent)) {
                    throw std::runtime_error("VITS prior expansion produced a non-finite latent");
                }
                out.latent[output_index] = latent;
            }
            ++frame;
        }
    }
    return out;
}

} // namespace

struct VitsRuntime::State {
    VitsConfig config;
    VitsExecutionPlan plan;
    std::string label;
    const core::ExecutionContext & execution;
    std::optional<core::ExecutionContext> host;
    std::optional<Weights> device_weights, host_weights;
    bool host_encoder, host_flows;

    runtime::CacheSlots<int64_t, std::unique_ptr<EncoderGraph>> encoders{4};
    std::vector<std::unique_ptr<DurationFlowGraph>> flows;
    runtime::CacheSlots<int64_t, std::unique_ptr<DecoderGraph>> decoders{2};

    State(const assets::TensorSource & source, VitsConfig cfg, const core::ExecutionContext & backend,
          VitsExecutionPlan placement, std::string name)
        : config(std::move(cfg)), plan(std::move(placement)), label(std::move(name)), execution(backend) {
        // Keep duration alignment on CPU by default for CUDA. TF32 differences
        // can change the integer frame count after ceil().
        host_encoder = execution.backend_type() != core::BackendType::Cpu &&
                       (plan.duration_encoder ? *plan.duration_encoder == core::BackendType::Cpu
                                              : execution.backend_type() == core::BackendType::Cuda);
        host_flows = config.stochastic_duration && execution.backend_type() != core::BackendType::Cpu &&
                     plan.duration_flows == core::BackendType::Cpu;
        if (config.stochastic_duration) {
            const int bins = config.stochastic_duration->spline_bins;
            if (bins < 1 || bins * kMinBin >= 1.0F)
                throw std::invalid_argument("VITS spline bins must fit the minimum bin width");
            flows.resize(config.stochastic_duration->inverse_flows.size());
            debug::trace_log_scalar(label + ".duration_encoder_on_host", host_encoder);
            debug::trace_log_scalar(label + ".duration_flows_on_host", host_flows);
        }
        if (!host_encoder || (config.stochastic_duration && !host_flows) || !plan.decode)
            device_weights.emplace(execution, source, config, !host_encoder, config.stochastic_duration && !host_flows,
                                   !plan.decode);
        if (host_encoder || host_flows) {
            host.emplace(core::BackendConfig{core::BackendType::Cpu, 0, backend.config().threads});
            host_weights.emplace(*host, source, config, host_encoder, host_flows, false);
        }
        source.release_storage();
    }

    std::vector<float> sample_duration(const std::vector<float> & conditioning, int64_t token_count,
                                       const VitsGenerationOptions & options) {
        auto z = sampling::generate_normal_noise(static_cast<size_t>(2 * token_count), options.seed);
        for (float & value : z) {
            value *= options.duration_variation;
        }
        auto flip = [&]() {
            for (int64_t token = 0; token < token_count; ++token) {
                std::swap(z[static_cast<size_t>(token)], z[static_cast<size_t>(token_count + token)]);
            }
        };
        flip();

        const auto & duration = *config.stochastic_duration;
        std::vector<float> scratch(3 * duration.spline_bins + 1);
        const float scale = std::sqrt(static_cast<float>(config.hidden_channels));
        for (size_t i = 0; i < flows.size(); ++i) {
            auto & slot = flows[i];
            if (!slot || slot->x0.shape.last_dim() != token_count) {
                slot.reset();
                slot = std::make_unique<DurationFlowGraph>(host_flows ? *host : execution,
                                                           host_flows ? *host_weights : *device_weights, token_count,
                                                           config, duration.inverse_flows[i]);
            }
            core::write_tensor_f32(slot->x0, z.data(), token_count);
            core::write_tensor_f32(slot->conditioning, conditioning);
            slot->graph.compute();
            const auto parameters = core::read_tensor_f32(slot->parameters.tensor);
            for (int64_t token = 0; token < token_count; ++token) {
                auto & value = z[token_count + token];
                value = inverse_rational_quadratic(value, parameters.data() + token, token_count, duration.spline_bins,
                                                   scale, scratch.data());
            }
            flip();
        }
        std::vector<float> log_duration(z.begin(), z.begin() + token_count);
        for (float & value : log_duration) {
            value = (value - duration.affine_mean) * duration.affine_scale;
        }

        return log_duration;
    }
};

VitsRuntime::VitsRuntime(const assets::TensorSource & source, VitsConfig config, const core::ExecutionContext & backend,
                         VitsExecutionPlan plan, std::string label)
    : state_(std::make_unique<State>(source, std::move(config), backend, std::move(plan), std::move(label))) {}
VitsRuntime::~VitsRuntime() = default;

runtime::AudioBuffer VitsRuntime::synthesize(const std::vector<int32_t> & ids, const VitsGenerationOptions & options) {
    if (ids.empty()) throw std::runtime_error("VITS requires at least one text token");
    auto & s = *state_;
    const int64_t n = ids.size();
    const auto start = std::chrono::steady_clock::now();
    std::vector<float> stats, duration;
    if (!s.plan.encode || !s.plan.encode(ids, stats, duration)) {
        auto * entry = s.encoders.find(n);
        debug::trace_log_scalar(s.label + ".duration_graph.cache_hit", entry != nullptr);
        if (!entry) {
            s.encoders.put(n, std::make_unique<EncoderGraph>(s.host_encoder ? *s.host : s.execution,
                                                             s.host_encoder ? *s.host_weights : *s.device_weights,
                                                             s.config, n));
            entry = s.encoders.find(n);
        }
        auto & encoder = **entry;
        core::write_tensor_i32(encoder.tokens, ids);
        encoder.graph.compute();
        stats = core::read_tensor_f32(encoder.stats.tensor);
        duration = core::read_tensor_f32(encoder.duration.tensor);
    }
    debug::timing_log_scalar(s.label + ".duration_ms", debug::elapsed_ms(start));
    if (s.config.stochastic_duration) duration = s.sample_duration(duration, n, options);
    auto prior = expand_prior(s.config, stats, duration, options);
    const auto decode_start = std::chrono::steady_clock::now();
    runtime::AudioBuffer out;
    out.sample_rate = s.config.sample_rate;
    out.channels = 1;
    if (s.plan.decode)
        out.samples = s.plan.decode(prior.latent.data(), s.config.inter_channels, prior.frames);
    else {
        auto * entry = s.decoders.find(prior.frames);
        debug::trace_log_scalar(s.label + ".decoder_graph.cache_hit", entry && *entry);
        if (!entry) {
            // Evict before allocation so a shape change never holds three decoder workspaces.
            s.decoders.put(prior.frames, nullptr);
            entry = s.decoders.find(prior.frames);
        }
        if (!*entry) *entry = std::make_unique<DecoderGraph>(s.execution, *s.device_weights, s.config, prior.frames);
        auto & decoder = **entry;
        core::write_tensor_f32(decoder.latent, prior.latent);
        decoder.graph.compute();
        out.samples = core::read_tensor_f32(decoder.waveform.tensor);
    }
    debug::timing_log_scalar(s.label + ".decoder_ms", debug::elapsed_ms(decode_start));
    debug::trace_log_scalar(s.label + ".token_count", n);
    debug::trace_log_scalar(s.label + ".latent_frames", prior.frames);
    debug::trace_log_scalar(s.label + ".output_samples", out.samples.size());
    debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(start));
    return out;
}
size_t VitsRuntime::cached_graph_count() const {
    return state_->encoders.size() + state_->decoders.size() +
           std::count_if(state_->flows.begin(), state_->flows.end(), [](const auto & flow) { return flow != nullptr; });
}

void VitsRuntime::release_runtime_graphs() {
    state_->encoders.clear();
    state_->decoders.clear();
    for (auto & flow : state_->flows)
        flow.reset();
}

void apply_vits_edge_fade(std::vector<float> & samples, int sample_rate, float milliseconds) {
    if (samples.empty() || sample_rate <= 0 || milliseconds <= 0.0F) {
        return;
    }
    const size_t frames =
        std::min(samples.size() / 2, static_cast<size_t>(std::llround(static_cast<double>(sample_rate) *
                                                                      static_cast<double>(milliseconds) / 1000.0)));
    if (frames == 0) {
        return;
    }
    for (size_t index = 0; index < frames; ++index) {
        const float gain = frames == 1 ? 1.0F : static_cast<float>(index) / static_cast<float>(frames - 1);
        samples[index] *= gain;
        samples[samples.size() - 1 - index] *= gain;
    }
}

} // namespace engine::modules
