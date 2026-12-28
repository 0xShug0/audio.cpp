#include "engine/framework/modules/speech_encoders/zipformer_encoder_runtime.h"

#include "engine/framework/modules/weight_binding.h"
#include "engine/framework/io/json.h"

#include "engine/framework/core/backend.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"

#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace engine::modules {

ZipformerEncoderConfig ZipformerEncoderConfig::from_json(const io::json::Value & root, bool streaming) {
    namespace json = io::json;
    ZipformerEncoderConfig config;
    config.streaming = streaming;
    config.chunk_size = json::optional_i64(root, "chunk_size", config.chunk_size);
    config.chunk_shift = json::optional_i64(root, "chunk_shift", config.chunk_shift);
    const auto channels = json::require_i64_array(root, "encoder_dims");
    const auto field = [&](const char * key) {
        auto values = json::require_i64_array(root, key);
        if (values.size() != channels.size())
            throw std::runtime_error(std::string("Zipformer inconsistent stack count for ") + key);
        return values;
    };
    const auto query = field("query_head_dims");
    const auto value = field("value_head_dims");
    const auto heads = field("num_heads");
    const auto layers = field("num_encoder_layers");
    const auto kernels = field("cnn_module_kernels");
    const auto context = field("left_context_len");
    const auto factors = field("downsampling_factors");
    for (size_t i = 0; i < channels.size(); ++i)
        config.stacks.push_back(
            {channels[i], query[i], value[i], heads[i], layers[i], kernels[i], context[i], factors[i]});
    return config;
}

namespace {

constexpr int64_t kFeatureDim = 80;
constexpr int64_t kEmbedCacheFrames = 3;
constexpr int64_t kEmbedChannels = 128;
constexpr int64_t kEmbedFrequency = 19;

constexpr size_t kGraphContextBytes = 32ull * 1024ull * 1024ull;
constexpr size_t kGraphNodes = 16384;

struct LayerWeights {
    ZipformerRelativeAttentionWeights attention;
    ZipformerNonlinearAttentionWeights nonlinear;
    std::array<ZipformerProjectionPair, 3> feed_forward;
    std::array<ZipformerProjectionPair, 2> self_attention;
    std::array<ZipformerConvolutionWeights, 2> convolution;
    BiasNormWeights norm;
    core::TensorValue bypass_mid, bypass;
};

struct StackWeights {
    std::vector<LayerWeights> layers;
    std::vector<float> downsample;
    core::TensorValue bypass;
};

struct SubsamplingWeights {
    std::array<Conv2dWeights, 3> conv;
    Conv2dWeights depthwise, expand, project;
    LinearWeights out;
    BiasNormWeights norm;
};

struct EncoderWeights {
    SubsamplingWeights embedding;
    std::vector<StackWeights> stacks;
    std::vector<float> downsample;
    LinearWeights out;

    EncoderWeights(core::BackendWeightStore & store, const assets::TensorSource & source,
                   const ZipformerEncoderConfig & config) {
        using Storage = assets::TensorStorageType;
        const auto norm = [&](const std::string & key, int64_t channels) {
            return BiasNormWeights{store.load_f32_tensor(source, key + ".bias", {channels}),
                                   source.require_f32(key + ".log_scale", {1}).front()};
        };
        const std::string embed = "encoder.encoder_embed.";
        const auto conv = [&](const char * key, int64_t out, int64_t in, int64_t kernel) {
            return binding::conv2d_from_source(store, source, embed + key, Storage::F32, out, in, kernel, kernel,
                                               true);
        };
        embedding.conv = {conv("conv.0", 8, 1, 3), conv("conv.4", 32, 8, 3), conv("conv.7", 128, 32, 3)};
        embedding.depthwise = conv("convnext.depthwise_conv", 128, 1, 7);
        embedding.expand = conv("convnext.pointwise_conv1", 384, 128, 1);
        embedding.project = conv("convnext.pointwise_conv2", 128, 384, 1);
        const auto input_dim = config.stacks.front().channels;
        embedding.out = binding::linear_from_source(store, source, embed + "out", Storage::F32, input_dim,
                                                    kEmbedChannels * kEmbedFrequency, true);
        embedding.norm = norm(embed + "out_norm", input_dim);

        const auto linear = [&](const std::string & key) {
            const auto shape = source.require_metadata(key + ".weight").shape;
            const auto w =
                binding::linear_from_source(store, source, key, Storage::Native, shape.at(0), shape.at(1), true);
            return ZipformerLinearWeights{w.weight, *w.bias};
        };
        const auto pair = [&](const std::string & key) {
            return ZipformerProjectionPair{linear(key + ".in_proj"), linear(key + ".out_proj")};
        };
        stacks.resize(config.stacks.size());
        for (size_t i = 0; i < stacks.size(); ++i) {
            const auto & cfg = config.stacks[i];
            const auto root = "encoder.encoder.encoders." + std::to_string(i);
            auto & stack = stacks[i];
            if (cfg.downsampling > 1) {
                stack.downsample = source.require_f32(root + ".downsample.weights", {cfg.downsampling});
                stack.bypass = store.load_f32_tensor(source, root + ".out_combiner.bypass_scale", {cfg.channels});
            }
            stack.layers.resize(cfg.layers);
            for (size_t j = 0; j < stack.layers.size(); ++j) {
                auto & layer = stack.layers[j];
                const auto key = root + (i == 0 ? ".layers." : ".encoder.layers.") + std::to_string(j);
                layer.attention = {
                    linear(key + ".self_attn_weights.in_proj"),
                    source.require_f32(key + ".self_attn_weights.linear_pos.weight",
                                       {cfg.heads * config.position_head_dim, config.position_dim})};
                layer.nonlinear = {linear(key + ".nonlin_attention.in_proj"),
                                   linear(key + ".nonlin_attention.out_proj")};
                layer.feed_forward[0] = pair(key + ".feed_forward1");
                for (int n = 0; n < 2; ++n) {
                    const auto suffix = std::to_string(n + 1);
                    layer.self_attention[n] = pair(key + ".self_attn" + suffix);
                    layer.feed_forward[n + 1] = pair(key + ".feed_forward" + std::to_string(n + 2));
                    auto & c = layer.convolution[n];
                    const auto base = key + ".conv_module" + suffix;
                    const auto depth = base + ".depthwise_conv";
                    c.in_proj = linear(base + ".in_proj");
                    c.out_proj = linear(base + ".out_proj");
                    c.chunkwise_conv = binding::depthwise_conv1d_from_source(
                        store, source, config.streaming ? depth + ".chunkwise_conv" : depth, Storage::F32,
                        cfg.channels, cfg.kernel, true);
                    if (config.streaming) {
                        c.causal_conv = binding::depthwise_conv1d_from_source(
                            store, source, depth + ".causal_conv", Storage::F32, cfg.channels, cfg.kernel / 2 + 1,
                            true);
                        c.chunk_scale_left = source.require_f32(depth + ".chunk_scale_left");
                        c.chunk_scale_right = source.require_f32(depth + ".chunk_scale_right");
                    }
                }
                layer.norm = norm(key + ".norm", cfg.channels);
                layer.bypass_mid = store.load_f32_tensor(source, key + ".bypass_mid.bypass_scale", {cfg.channels});
                layer.bypass = store.load_f32_tensor(source, key + ".bypass.bypass_scale", {cfg.channels});
            }
        }
        downsample = source.require_f32("encoder.encoder.downsample_output.weights", {2});
        const auto projection = linear("encoder.encoder_proj");
        out = {projection.weight, projection.bias};
    }
};

struct GraphConstant {
    ggml_tensor * tensor = nullptr;
    std::vector<float> values;
};

struct StateUpdate {
    ggml_tensor * input;
    ggml_tensor * output;
};

struct LayerStateValue {
    core::TensorValue key;
    core::TensorValue nonlin;
    core::TensorValue val1;
    core::TensorValue val2;
    core::TensorValue conv1;
    core::TensorValue conv2;
};

struct LayerResult {
    core::TensorValue output;
    LayerStateValue state;
};

struct StackMask {
    ggml_tensor * input = nullptr;
    core::TensorValue value;
    int64_t frames = 0;
    int64_t left_context = 0;
    int64_t downsampling = 1;
    std::vector<float> host;
};

core::TensorValue scale(core::ModuleBuildContext & context, const core::TensorValue & input, float value) {
    // Normalize singleton strides too: ggml_scale requires padded-1D layout.
    const auto source =
        core::reshape_tensor(context, core::ensure_backend_addressable_layout(context, input), input.shape);
    return core::wrap_tensor(ggml_scale(context.ggml, source.tensor, value), input.shape, GGML_TYPE_F32);
}

core::TensorValue graph_constant(core::ModuleBuildContext & context, std::vector<GraphConstant> & constants,
                                 const core::TensorShape & shape, std::vector<float> values) {
    auto result = core::make_tensor(context, GGML_TYPE_F32, shape);
    ggml_set_input(result.tensor);
    constants.push_back(GraphConstant{result.tensor, std::move(values)});
    return result;
}

core::TensorValue state_tensor(core::ModuleBuildContext & context, const core::TensorShape & shape) {
    auto value = core::make_tensor(context, GGML_TYPE_F32, shape);
    ggml_set_input(value.tensor);
    ggml_set_output(value.tensor);
    return value;
}

ZipformerStatefulOutputs offline_convolution(core::ModuleBuildContext & context, const core::TensorValue & input,
                                             const ZipformerConvolutionWeights & conv, int64_t kernel) {
    const int64_t channels = input.shape.last_dim();
    auto projected = LinearModule({channels, 2 * channels, true})
                         .build(context, input, {conv.in_proj.weight, conv.in_proj.bias});
    auto value = SliceModule({2, 0, channels}).build(context, projected);
    auto gate = SliceModule({2, channels, channels}).build(context, projected);
    value = MulModule(false, context.backend_type == core::BackendType::Cpu)
                .build(context, value, SigmoidModule().build(context, gate));
    const auto & weights = conv.chunkwise_conv;
    if (context.backend_type == core::BackendType::Cpu) {
        value = core::reshape_tensor(context, core::ensure_backend_addressable_layout(context, value),
                                     core::TensorShape::from_dims({1, 1, input.shape.dims[0], channels}));
        value = Pad2dModule({0, 0, kernel / 2, kernel / 2}).build(context, value);
        value = core::reshape_tensor(
            context, value, core::TensorShape::from_dims({1, input.shape.dims[0] + kernel - 1, channels}));
        value = DepthwiseConv1dModule({channels, kernel, 1, 0, 1, false})
                    .build_time_major(context, value, {weights.weight, std::nullopt});
        value = AddModule(false, true)
                    .build(context, value,
                           core::reshape_tensor(context, *weights.bias,
                                                core::TensorShape::from_dims({1, 1, channels})));
        value = core::reshape_tensor(context, value, input.shape);
    } else {
        value = TransposeModule({{1, 2, 0, 3}, 3}).build(context, value);
        value = DepthwiseConv1dModule({channels, kernel, 1, static_cast<int>(kernel / 2), 1, true})
                    .build(context, value, weights);
        value = TransposeModule({{2, 0, 1, 3}, 3}).build(context, value);
    }
    value = core::reshape_tensor(context, core::ensure_backend_addressable_layout(context, value), input.shape);
    value = SwooshRModule().build(context, value);
    return {
        LinearModule({channels, channels, true}).build(context, value, {conv.out_proj.weight, conv.out_proj.bias}),
        {}};
}

LayerResult zipformer_layer(core::ModuleBuildContext & context, core::ModuleBuildContext & constant_context,
                            std::vector<GraphConstant> & constants, const core::TensorValue & input,
                            const LayerStateValue & state, const core::TensorValue & padding_mask,
                            const LayerWeights & layer, const ZipformerStackConfig & stack,
                            const ZipformerEncoderConfig & config) {
    const auto original = input;
    ZipformerConstantFactory constant_factory = [&](const core::TensorShape & shape, std::vector<float> values) {
        return graph_constant(constant_context, constants, shape, std::move(values));
    };
    const auto attention =
        ZipformerRelativeAttentionModule(
            {stack.heads, stack.query_head_dim, config.position_dim, config.position_head_dim, config.attention})
            .build(context, constant_factory, input, state.key, padding_mask, layer.attention);
    const ZipformerFeedForwardModule ff;
    const AddModule add;
    auto output = add.build(context, input, ff.build(context, input, layer.feed_forward[0]).output);
    const auto nonlinear = ZipformerNonlinearAttentionModule().build(context, output, attention.weights.front(),
                                                                     state.nonlin, layer.nonlinear);
    output = add.build(context, output, nonlinear.output);
    LayerStateValue next;
    next.key = attention.key_state;
    next.nonlin = nonlinear.state;
    for (int i = 0; i < 2; ++i) {
        const auto att =
            ZipformerSelfAttentionModule().build(context, output, attention, i ? state.val2 : state.val1,
                                                 layer.self_attention[i], stack.heads, stack.value_head_dim);
        (i ? next.val2 : next.val1) = att.state;
        output = add.build(context, output, att.output);
        const auto conv = config.streaming
                              ? ZipformerConvolutionModule({stack.kernel})
                                    .build(context, constant_factory, output, i ? state.conv2 : state.conv1,
                                           layer.convolution[i])
                              : offline_convolution(context, output, layer.convolution[i], stack.kernel);
        (i ? next.conv2 : next.conv1) = conv.state;
        output = add.build(context, output, conv.output);
        output = add.build(context, output, ff.build(context, output, layer.feed_forward[i + 1]).output);
        if (i == 0) output = ScaledBypassModule().build(context, original, output, layer.bypass_mid);
    }
    output = BiasNormModule({stack.channels}).build(context, output, layer.norm);
    return {ScaledBypassModule().build(context, original, output, layer.bypass), next};
}

core::TensorValue convert_channels(core::ModuleBuildContext & context, const core::TensorValue & input,
                                   int64_t channels) {
    const int64_t current = input.shape.last_dim();
    if (current == channels) {
        return input;
    }
    if (current > channels) {
        return SliceModule({2, 0, channels}).build(context, input);
    }
    std::array<int32_t, 4> left = {0, 0, 0, 0};
    std::array<int32_t, 4> right = {0, 0, 0, 0};
    right[core::logical_axis_to_ggml_axis(3, 2)] = static_cast<int32_t>(channels - current);
    const auto source = core::ensure_backend_addressable_layout(context, input);
    auto shape = input.shape;
    shape.dims[2] = channels;
    return core::wrap_tensor(ggml_pad_ext(context.ggml, source.tensor, left[0], right[0], left[1], right[1],
                                          left[2], right[2], left[3], right[3]),
                             shape, GGML_TYPE_F32);
}

core::TensorValue downsample(core::ModuleBuildContext & context, const core::TensorValue & input,
                             const std::vector<float> & weights) {
    if (weights.empty()) {
        throw std::runtime_error("downsample weights are unavailable");
    }
    const int64_t factor = static_cast<int64_t>(weights.size());
    const int64_t output_frames = (input.shape.dims[0] + factor - 1) / factor;
    const int64_t channels = input.shape.last_dim();
    const int64_t padding = output_frames * factor - input.shape.dims[0];
    auto padded = input;
    if (padding != 0) {
        auto last = SliceModule({0, input.shape.dims[0] - 1, 1}).build(context, input);
        last = RepeatModule({core::TensorShape::from_dims({padding, 1, channels})}).build(context, last);
        padded = ConcatModule({0}).build(context, input, last);
    }
    auto grouped = core::reshape_tensor(context, core::ensure_backend_addressable_layout(context, padded),
                                        core::TensorShape::from_dims({output_frames, factor, channels}));
    core::TensorValue output;
    // Preserve the original ordered weighted sum, but process all frames together.
    for (int64_t index = 0; index < factor; ++index) {
        auto phase = SliceModule({1, index, 1}).build(context, grouped);
        phase = scale(context, phase, weights[static_cast<size_t>(index)]);
        output = output.valid() ? AddModule().build(context, output, phase) : phase;
    }
    return output;
}

core::TensorValue upsample(core::ModuleBuildContext & context, const core::TensorValue & input, int64_t factor,
                           int64_t target_frames) {
    auto repeated =
        core::reshape_tensor(context, core::ensure_backend_addressable_layout(context, input),
                             core::TensorShape::from_dims({input.shape.dims[0], 1, 1, input.shape.last_dim()}));
    repeated =
        RepeatModule({core::TensorShape::from_dims({input.shape.dims[0], factor, 1, input.shape.last_dim()})})
            .build(context, repeated);
    repeated = core::reshape_tensor(
        context, repeated,
        core::TensorShape::from_dims({input.shape.dims[0] * factor, 1, input.shape.last_dim()}));
    return SliceModule({0, 0, target_frames}).build(context, repeated);
}

class ZipformerGraph {
  public:
    ZipformerGraph(core::ExecutionContext & execution, const ZipformerEncoderConfig & config,
                   const EncoderWeights & weights, const std::string & name, int64_t input_frames)
        : backend_(execution.backend()), input_dim_(config.stacks.front().channels), input_frames_(input_frames),
          prepared_(execution, {name + ".zipformer", kGraphContextBytes, kGraphNodes, 1024 * 1024}) {
        if (input_frames_ <= 0) {
            throw std::runtime_error("Zipformer input frame count is invalid");
        }
        auto & build = prepared_.build_context();
        std::vector<GraphConstant> constants;
        auto input =
            core::make_tensor(build, GGML_TYPE_F32, core::TensorShape::from_dims({input_frames_, 1, input_dim_}));
        input_ = input.tensor;
        ggml_set_input(input_);
        auto current = input;
        std::vector<core::TensorValue> stack_outputs;
        for (size_t stack = 0; stack < config.stacks.size(); ++stack) {
            const auto & cfg = config.stacks[stack];
            const auto & block = weights.stacks[stack];
            const auto channels = cfg.channels;
            const auto factor = cfg.downsampling;
            current = convert_channels(build, current, channels);
            const auto stack_input = current;
            if (factor > 1) current = downsample(build, current, block.downsample);
            const auto left_context = cfg.left_context;
            core::TensorValue padding_mask;
            if (config.streaming) {
                StackMask stack_mask;
                stack_mask.value =
                    core::make_tensor(build, GGML_TYPE_F32,
                                      core::TensorShape::from_dims(
                                          {1, current.shape.dims[0], left_context + current.shape.dims[0]}));
                stack_mask.input = stack_mask.value.tensor;
                ggml_set_input(stack_mask.input);
                stack_mask.frames = current.shape.dims[0];
                stack_mask.left_context = left_context;
                stack_mask.downsampling = factor;
                stack_mask.host.assign(ggml_nelements(stack_mask.input), 0.0F);
                padding_mask = stack_mask.value;
                stack_masks_.push_back(std::move(stack_mask));
            }
            for (const auto & layer : block.layers) {
                LayerStateValue state;
                if (config.streaming) {
                    const auto history = [&](int64_t width) {
                        return state_tensor(build, core::TensorShape::from_dims({left_context, 1, width}));
                    };
                    state.key = history(cfg.heads * cfg.query_head_dim);
                    state.nonlin = history(layer.nonlinear.in_proj.weight.shape.dims[0] / 3);
                    state.val1 = history(cfg.heads * cfg.value_head_dim);
                    state.val2 = history(cfg.heads * cfg.value_head_dim);
                    const auto conv_shape = core::TensorShape::from_dims({1, channels, cfg.kernel / 2});
                    state.conv1 = state_tensor(build, conv_shape);
                    state.conv2 = state_tensor(build, conv_shape);
                }
                const auto result = zipformer_layer(build, prepared_.persistent_build_context(), constants,
                                                    current, state, padding_mask, layer, cfg, config);
                current = result.output;
                if (config.streaming) {
                    const auto & next = result.state;
                    states_.push_back({state.key.tensor, next.key.tensor});
                    states_.push_back({state.nonlin.tensor, next.nonlin.tensor});
                    states_.push_back({state.val1.tensor, next.val1.tensor});
                    states_.push_back({state.val2.tensor, next.val2.tensor});
                    states_.push_back({state.conv1.tensor, next.conv1.tensor});
                    states_.push_back({state.conv2.tensor, next.conv2.tensor});
                }
            }
            if (factor > 1) {
                current = upsample(build, current, factor, stack_input.shape.dims[0]);
                current = ScaledBypassModule().build(build, stack_input, current, block.bypass);
            }
            stack_outputs.push_back(current);
        }

        std::vector<core::TensorValue> full_pieces;
        full_pieces.push_back(stack_outputs.back());
        int64_t current_dim = config.stacks.back().channels;
        for (int64_t stack = static_cast<int64_t>(stack_outputs.size()) - 2; stack >= 0; --stack) {
            const int64_t stack_dim = config.stacks[static_cast<size_t>(stack)].channels;
            if (stack_dim > current_dim) {
                full_pieces.push_back(SliceModule({2, current_dim, stack_dim - current_dim})
                                          .build(build, stack_outputs[static_cast<size_t>(stack)]));
                current_dim = stack_dim;
            }
        }
        current = full_pieces.front();
        for (size_t index = 1; index < full_pieces.size(); ++index) {
            current = ConcatModule({2}).build(build, current, full_pieces[index]);
        }
        current = downsample(build, current, weights.downsample);
        current = LinearModule({current.shape.last_dim(), weights.out.weight.shape.dims[0], true})
                      .build(build, current, weights.out);
        output_frames_ = current.shape.dims[0];
        output_dim_ = current.shape.dims[2];
        output_ = current.tensor;
        ggml_set_output(output_);
        auto * graph = prepared_.graph();
        ggml_build_forward_expand(graph, output_);
        // Every old-state reader must complete before the first state write.
        for (const auto & state : states_) {
            ggml_set_output(state.output);
            ggml_build_forward_expand(graph, state.output);
        }
        for (const auto & state : states_)
            ggml_build_forward_expand(graph, ggml_cpy(build.ggml, state.output, state.input));
        prepared_.allocate_persistent();
        prepared_.allocate();
        reset();
        for (const auto & constant : constants) {
            ggml_backend_tensor_set(constant.tensor, constant.values.data(), 0,
                                    constant.values.size() * sizeof(float));
        }
    }

    ZipformerChunk run(const std::vector<float> & input) {
        if (input.size() != static_cast<size_t>(input_frames_ * input_dim_)) {
            throw std::runtime_error("Zipformer input shape does not match the package chunk size");
        }
        ggml_backend_tensor_set_async(backend_, input_, input.data(), 0, input.size() * sizeof(float));
        for (auto & mask : stack_masks_) {
            const int64_t valid_left = std::min(mask.left_context, processed_frames_ / mask.downsampling);
            std::fill(mask.host.begin(), mask.host.end(), 0.0F);
            for (int64_t target = 0; target < mask.frames; ++target) {
                for (int64_t source = 0; source < mask.left_context - valid_left; ++source) {
                    mask.host[static_cast<size_t>(target * mask.value.shape.last_dim() + source)] = -1000.0F;
                }
            }
            ggml_backend_tensor_set_async(backend_, mask.input, mask.host.data(), 0,
                                          mask.host.size() * sizeof(float));
        }
        prepared_.compute();
        ZipformerChunk result;
        result.frames = output_frames_;
        result.channels = output_dim_;
        result.values.resize(static_cast<size_t>(output_frames_ * output_dim_));
        ggml_backend_tensor_get_async(backend_, output_, result.values.data(), 0,
                                      result.values.size() * sizeof(float));
        ggml_backend_synchronize(backend_);
        processed_frames_ += input_frames_;
        return result;
    }

    void reset() {
        processed_frames_ = 0;
        for (const auto & state : states_)
            ggml_backend_tensor_memset(state.input, 0, 0, ggml_nbytes(state.input));
    }

  private:
    ggml_backend_t backend_ = nullptr;

    std::vector<StateUpdate> states_;
    std::vector<StackMask> stack_masks_;
    int64_t processed_frames_ = 0;
    int64_t input_dim_;
    int64_t input_frames_ = 0;
    int64_t output_frames_ = 0;
    int64_t output_dim_ = 0;
    ggml_tensor * input_ = nullptr;
    ggml_tensor * output_ = nullptr;
    core::PreparedGraph prepared_;
};

class SubsamplingGraph {
  public:
    SubsamplingGraph(core::ExecutionContext & execution, const SubsamplingWeights & weights,
                     const std::string & name, int64_t channels, int64_t input_frames, int64_t subsampled_frames,
                     bool streaming, Conv2dLayout layout)
        : backend_(execution.backend()), channels_(channels), input_frames_(input_frames),
          subsampled_frames_(subsampled_frames),
          prepared_(execution, {name + ".subsampling", 16ull * 1024 * 1024, 8192}) {
        if (input_frames_ <= 0 || subsampled_frames_ <= 0 ||
            (streaming && subsampled_frames_ <= kEmbedCacheFrames)) {
            throw std::runtime_error("subsampling graph dimensions are invalid");
        }
        auto & build = prepared_.build_context();
        const bool channel_fast = layout == Conv2dLayout::ChannelsLast;
        const auto shape = channel_fast ? core::TensorShape::from_dims({1, input_frames_, kFeatureDim, 1})
                                        : core::TensorShape::from_dims({1, 1, input_frames_, kFeatureDim});
        auto output = core::make_tensor(build, GGML_TYPE_F32, shape);
        input_ = output.tensor;
        ggml_set_input(input_);

        const auto impl = channel_fast ? Conv2dImpl::ChannelFast : Conv2dImpl::Default;
        std::array<Conv2dConfig, 3> stages{{
            {1, 8, 3, 3, 1, 1, 0, 1, 1, 1, true},
            {8, 32, 3, 3, 2, 2, 0, 0, 1, 1, true},
            {32, 128, 3, 3, 1, 2, 0, 0, 1, 1, true},
        }};
        for (size_t i = 0; i < stages.size(); ++i) {
            stages[i].impl = impl;
            output = Conv2dModule(stages[i]).build(build, output, weights.conv[i], layout);
            output = SwooshRModule().build(build, output);
        }
        if (channel_fast) {
            output = TransposeModule({{0, 3, 1, 2}, 4}).build(build, output);
            output = core::ensure_backend_addressable_layout(build, output);
        }

        const auto bypass = SliceModule({2, 0, subsampled_frames_}).build(build, output);
        auto padded = output;
        if (streaming) {
            auto cache = core::make_tensor(
                build, GGML_TYPE_F32,
                core::TensorShape::from_dims({1, kEmbedChannels, kEmbedCacheFrames, kEmbedFrequency}));
            cache_ = cache.tensor;
            ggml_set_input(cache_);
            ggml_set_output(cache_);
            auto new_cache = core::ensure_backend_addressable_layout(
                build,
                SliceModule({2, subsampled_frames_ - kEmbedCacheFrames, kEmbedCacheFrames}).build(build, output));
            new_cache_ = new_cache.tensor;
            padded = ConcatModule({2}).build(build, cache, output);
        }
        DepthwiseConv2dConfig depthwise_config{128, 7, 7, 1, 1, streaming ? 0 : 3, 3, 1, 1, true};
        depthwise_config.impl = impl;
        const DepthwiseConv2dModule depthwise(depthwise_config);
        const auto depthwise_weights = weights.depthwise;
        if (channel_fast && build.backend_type == core::BackendType::Cpu) {
            padded = TransposeModule({{0, 2, 3, 1}, 4}).build(build, padded);
            output = depthwise.build(build, padded, depthwise_weights, Conv2dLayout::ChannelsLast);
        } else {
            output = depthwise.build(build, padded, depthwise_weights);
            output = TransposeModule({{0, 2, 3, 1}, 4}).build(build, output);
        }
        // Pointwise convolutions are channel projections. Keep channel-fast
        // activations through both projections instead of building im2col matrices.
        auto pointwise1 = weights.expand;
        output =
            LinearModule({128, 384, true})
                .build(build, output,
                       {core::reshape_tensor(build, pointwise1.weight, core::TensorShape::from_dims({384, 128})),
                        pointwise1.bias});
        output = SwooshLModule().build(build, output);
        auto pointwise2 = weights.project;
        output =
            LinearModule({384, 128, true})
                .build(build, output,
                       {core::reshape_tensor(build, pointwise2.weight, core::TensorShape::from_dims({128, 384})),
                        pointwise2.bias});
        output = TransposeModule({{0, 1, 3, 2}, 4}).build(build, output);
        const auto time_major_bypass = TransposeModule({{0, 2, 1, 3}, 4}).build(build, bypass);
        output = AddModule().build(build, time_major_bypass, output);
        output = core::reshape_tensor(build, core::ensure_backend_addressable_layout(build, output),
                                      core::TensorShape::from_dims({1, subsampled_frames_, 128 * 19}));
        output =
            LinearModule({kEmbedChannels * kEmbedFrequency, channels_, true}).build(build, output, weights.out);
        output = BiasNormModule({channels_}).build(build, output, weights.norm);
        output_ = output.tensor;
        ggml_set_output(output_);
        if (streaming) ggml_set_output(new_cache_);

        auto * graph = prepared_.graph();
        ggml_build_forward_expand(graph, output_);
        if (streaming) ggml_build_forward_expand(graph, ggml_cpy(build.ggml, new_cache_, cache_));
        prepared_.allocate();
        reset();
    }

    ZipformerChunk run(const std::vector<float> & features) {
        if (features.size() != static_cast<size_t>(input_frames_ * kFeatureDim)) {
            throw std::runtime_error("subsampling feature shape does not match the package chunk size");
        }
        ggml_backend_tensor_set_async(backend_, input_, features.data(), 0, features.size() * sizeof(float));
        prepared_.compute();
        ZipformerChunk result;
        result.frames = subsampled_frames_;
        result.channels = channels_;
        result.values.resize(static_cast<size_t>(subsampled_frames_ * channels_));
        ggml_backend_tensor_get_async(backend_, output_, result.values.data(), 0,
                                      result.values.size() * sizeof(float));
        ggml_backend_synchronize(backend_);
        return result;
    }

    void reset() {
        if (cache_) ggml_backend_tensor_memset(cache_, 0, 0, ggml_nbytes(cache_));
    }

  private:
    ggml_backend_t backend_ = nullptr;
    ggml_tensor * input_ = nullptr;
    ggml_tensor * cache_ = nullptr;
    ggml_tensor * new_cache_ = nullptr;
    ggml_tensor * output_ = nullptr;
    int64_t channels_;
    int64_t input_frames_ = 0;
    int64_t subsampled_frames_ = 0;
    core::PreparedGraph prepared_;
};

} // namespace

struct ZipformerEncoderRuntime::Impl {
    core::ExecutionContext & execution;
    ZipformerEncoderConfig config;
    std::string name;
    core::BackendWeightStore store;
    EncoderWeights weights;
    std::unique_ptr<SubsamplingGraph> embedding;
    std::unique_ptr<ZipformerGraph> encoder;
    std::vector<float> window;
    int64_t feature_frames = 0;
    int64_t encoder_frames = 0;

    Impl(core::ExecutionContext & ctx, const assets::TensorSource & source, const ZipformerEncoderConfig & cfg,
         std::string label)
        : execution(ctx), config(cfg), name(std::move(label)),
          store(ctx.backend(), ctx.backend_type(), name + ".encoder", 10ull * 1024 * 1024),
          weights(store, source, config) {
        store.upload();
        if (config.streaming) {
            window.resize(config.chunk_size * kFeatureDim);
        }
    }

    void prepare_embedding(int64_t frames) {
        if (embedding && feature_frames == frames) return;
        embedding.reset();
        embedding = std::make_unique<SubsamplingGraph>(
            execution, weights.embedding, name, config.stacks.front().channels, frames,
            config.streaming ? config.chunk_shift / 2 : (frames - 7) / 2, config.streaming,
            config.subsampling_layout);
        feature_frames = frames;
    }

    void prepare_encoder(int64_t frames) {
        if (encoder && encoder_frames == frames) return;
        encoder.reset();
        encoder = std::make_unique<ZipformerGraph>(execution, config, weights, name, frames);
        encoder_frames = frames;
    }
};

ZipformerEncoderRuntime::ZipformerEncoderRuntime(core::ExecutionContext & execution,
                                                 const assets::TensorSource & source,
                                                 const ZipformerEncoderConfig & config, std::string name) {
    if (config.streaming &&
        (config.chunk_shift <= 0 || config.chunk_shift % 4 != 0 || config.chunk_size != config.chunk_shift + 13))
        throw std::runtime_error("Zipformer streaming chunk metadata is invalid");
    if (config.stacks.empty() || config.stacks.front().downsampling != 1)
        throw std::runtime_error("Zipformer requires a base-rate first stack");
    for (const auto & stack : config.stacks) {
        if (stack.downsampling <= 0 ||
            stack.left_context * stack.downsampling != config.stacks.front().left_context)
            throw std::runtime_error("Zipformer downsampling metadata is inconsistent");
        if (stack.layers <= 0 || stack.channels <= 0 || stack.kernel <= 0 || stack.heads <= 0 ||
            stack.query_head_dim <= 0 || stack.value_head_dim <= 0 ||
            (config.streaming && stack.left_context <= 0))
            throw std::runtime_error("Invalid Zipformer stack dimensions");
    }
    impl_ = std::make_unique<Impl>(execution, source, config, std::move(name));
}

size_t ZipformerEncoderRuntime::cached_graph_count() const {
    return static_cast<size_t>(impl_->embedding != nullptr) + static_cast<size_t>(impl_->encoder != nullptr);
}

ZipformerEncoderRuntime::~ZipformerEncoderRuntime() = default;

ZipformerChunk ZipformerEncoderRuntime::subsample(const std::vector<float> & features) {
    const auto & config = impl_->config;
    impl_->prepare_embedding(config.streaming ? config.chunk_size
                                              : static_cast<int64_t>(features.size() / kFeatureDim));
    const auto start = std::chrono::steady_clock::now();
    auto result = impl_->embedding->run(features);
    debug::timing_log_scalar(impl_->name + ".subsampling_ms", debug::elapsed_ms(start));
    return result;
}

ZipformerChunk ZipformerEncoderRuntime::encode_embeddings(const std::vector<float> & embeddings) {
    const auto & config = impl_->config;
    impl_->prepare_encoder(config.streaming
                               ? config.chunk_shift / 2
                               : static_cast<int64_t>(embeddings.size() / config.stacks.front().channels));
    const auto start = std::chrono::steady_clock::now();
    auto result = impl_->encoder->run(embeddings);
    debug::timing_log_scalar(impl_->name + ".zipformer_ms", debug::elapsed_ms(start));
    return result;
}

ZipformerChunk ZipformerEncoderRuntime::encode(const ZipformerChunk & features, int64_t offset) {
    const auto & cfg = impl_->config;
    if (features.channels != kFeatureDim || offset < 0 || offset >= features.frames ||
        features.frames != static_cast<int64_t>(features.values.size() / kFeatureDim) ||
        features.values.size() % kFeatureDim != 0 || (!cfg.streaming && offset != 0))
        throw std::invalid_argument("Zipformer invalid feature window");
    if (!cfg.streaming) return encode_embeddings(subsample(features.values).values);

    const auto remaining = features.frames - offset;
    const auto count = std::min(cfg.chunk_size, remaining) * kFeatureDim;
    auto & window = impl_->window;
    std::copy_n(features.values.data() + offset * kFeatureDim, count, window.data());
    std::fill(window.begin() + count, window.end(), 0.0F);
    auto result = encode_embeddings(subsample(window).values);
    result.frames = std::min(result.frames, (std::min(cfg.chunk_shift, remaining) + 3) / 4);
    result.values.resize(result.frames * result.channels);
    return result;
}

void ZipformerEncoderRuntime::reset() {
    if (impl_->embedding) impl_->embedding->reset();
    if (impl_->encoder) impl_->encoder->reset();
}

void ZipformerEncoderRuntime::release_graphs() {
    impl_->encoder.reset();
    impl_->embedding.reset();
}

} // namespace engine::modules
