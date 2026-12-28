#include "engine/community_models/tinyasr/encoder.h"

#include "engine/framework/core/backend.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/conv_modules.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/zipformer_modules.h"

#include <algorithm>
#include <cmath>
#include <deque>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace engine::community_models::tinyasr {
namespace {

constexpr int64_t kMels = 80;
constexpr int64_t kEmbedChannels = 128;
constexpr int64_t kEmbedBins = 19;  // 80 mel bins after the three convolutions
constexpr int64_t kOutputDownsampling = 2;  // 50 Hz inside the encoder, 25 Hz at its output
constexpr size_t kGraphNodes = 16384;

using Tensor = core::TensorValue;

core::TensorShape shape(std::initializer_list<int64_t> dims) {
    return core::TensorShape::from_dims(dims);
}

Tensor reshape(core::ModuleBuildContext & ctx, const Tensor & x, std::initializer_list<int64_t> dims) {
    return core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, x), shape(dims));
}

Tensor add(core::ModuleBuildContext & ctx, const Tensor & a, const Tensor & b) {
    return modules::AddModule().build(ctx, a, b);
}

// Values the graph builder needs on the host: constants folded into other tensors.
bool is_host_value(std::string_view name) {
    const auto ends_with = [&](std::string_view suffix) {
        return name.size() >= suffix.size() && name.substr(name.size() - suffix.size()) == suffix;
    };
    return ends_with("linear_pos.weight") || ends_with("log_scale") || ends_with("chunkwise_conv_scale") ||
           ends_with("downsample.bias") || name == "encoder.downsample_output.bias";
}

}  // namespace

// One graph for every length: rebuilding it for another number of frames keeps the scratch buffer.
class Encoder::Graph {
public:
    Graph(const Config & config, const Params & params, const core::ExecutionContext & execution, kernels::Isa isa)
        : config_(config), params_(params), isa_(isa),
          graph_(execution, {"tinyasr.encoder", 16 * 1024 * 1024, kGraphNodes}),
          ctx_(graph_.build_context()) {
        constants_ = [this](const core::TensorShape & s, std::vector<float> values) {
            auto tensor = core::make_tensor(ctx_, GGML_TYPE_F32, s);
            ggml_set_input(tensor.tensor);
            constant_values_.emplace_back(tensor.tensor, std::move(values));
            return tensor;
        };
    }

    void prepare(int64_t frames) {
        if (frames == frames_) {
            return;
        }
        frames_ = 0;  // stays so if building fails
        constant_values_.clear();
        graph_.reset();
        im2col_shapes_.clear();
        features_ = core::make_tensor(ctx_, GGML_TYPE_F32, shape({1, frames, kMels, 1}));
        language_ = core::make_tensor(ctx_, GGML_TYPE_F32, shape({1, 1, config_.encoder_dims.front()}));
        ggml_set_input(features_.tensor);
        ggml_set_input(language_.tensor);
        values_ = zipformer(add_broadcast(embed(features_), language_));
        projected_ = linear(values_, "joiner.encoder_proj");
        for (const auto & output : {values_, projected_}) {
            ggml_set_output(output.tensor);
            ggml_build_forward_expand(graph_.graph(), output.tensor);
        }
        core::validate_backend_graph_with_cpu_extra_buffers(graph_.execution().backend(), graph_.graph(),
                                                            "tinyasr.encoder");
        graph_.allocate();
        frames_ = frames;
    }

    void set_threads(int threads) {
        if (threads != threads_) {
            core::set_backend_threads(graph_.execution().backend(), threads);
            threads_ = threads;
            frames_ = 0;  // the plan of the graph has the old number
        }
    }

    EncoderOutput run(const std::vector<float> & features, const std::vector<float> & language) {
        ggml_backend_tensor_set(features_.tensor, features.data(), 0, features.size() * sizeof(float));
        ggml_backend_tensor_set(language_.tensor, language.data(), 0, language.size() * sizeof(float));
        // Later nodes may reuse the memory of the inputs, so every run writes them again.
        for (const auto & [tensor, values] : constant_values_) {
            ggml_backend_tensor_set(tensor, values.data(), 0, values.size() * sizeof(float));
        }
        graph_.compute();
        EncoderOutput result;
        result.frames = values_.shape.dims[0];
        const auto read = [](const Tensor & tensor, std::vector<float> & values) {
            values.resize(static_cast<size_t>(tensor.shape.dims[0] * tensor.shape.last_dim()));
            ggml_backend_tensor_get(tensor.tensor, values.data(), 0, values.size() * sizeof(float));
        };
        read(values_, result.values);
        read(projected_, result.projected);
        return result;
    }

private:
    const Param & param(const std::string & name) const {
        const auto it = params_.find(name);
        if (it == params_.end()) {
            throw std::runtime_error("missing TinyASR tensor: " + name);
        }
        return it->second;
    }

    modules::ZipformerLinearWeights linear_weights(const std::string & prefix) const {
        return {param(prefix + ".weight").tensor, param(prefix + ".bias").tensor};
    }

    Tensor linear(const Tensor & x, const std::string & prefix) {
        const auto weights = linear_weights(prefix);
        return modules::LinearModule({x.shape.last_dim(), weights.weight.shape.dims[0], true})
            .build(ctx_, x, {weights.weight, weights.bias});
    }

    // swoosh(linear(x))
    Tensor linear_swoosh(const Tensor & x, const std::string & prefix, kernels::Swoosh kind) {
        if (isa_ == kernels::Isa::Off) {
            return swoosh(linear(x, prefix), {}, kind);
        }
        const auto weights = linear_weights(prefix);
        const auto y = modules::LinearModule({x.shape.last_dim(), weights.weight.shape.dims[0], false})
                           .build(ctx_, x, {weights.weight, std::nullopt});
        return swoosh(y, weights.bias, kind);
    }

    // `x` must have no other consumer: the kernel works in place. The bias is only for the kernel.
    Tensor swoosh(const Tensor & x, const Tensor & bias, kernels::Swoosh kind) {
        if (isa_ == kernels::Isa::Off) {
            return kind == kernels::Swoosh::Left ? modules::SwooshLModule().build(ctx_, x)
                                                 : modules::SwooshRModule().build(ctx_, x);
        }
        const auto y = kernel_input(x);
        return core::wrap_tensor(kernels::swoosh(ctx_.ggml, y.tensor, bias.tensor, kind, isa_), y.shape, GGML_TYPE_F32);
    }

    Tensor add_broadcast(const Tensor & x, const Tensor & y) {
        return modules::AddModule(false, true).build(ctx_, x, y);
    }

    Tensor kernel_input(const Tensor & x) {
        return core::ensure_backend_addressable_layout(ctx_, x);
    }

    Tensor bias_norm(const Tensor & x, const std::string & prefix) {
        if (isa_ != kernels::Isa::Off) {
            return core::wrap_tensor(
                kernels::bias_norm(ctx_.ggml, kernel_input(x).tensor, param(prefix + ".bias").tensor.tensor,
                                   &param(prefix + ".log_scale").host.at(0)),
                x.shape, GGML_TYPE_F32);
        }
        return modules::BiasNormModule({x.shape.last_dim()})
            .build(ctx_, x, {param(prefix + ".bias").tensor, param(prefix + ".log_scale").host.at(0)});
    }

    // Conv2dSubsampling: three valid convolutions, one ConvNeXt block, projection. Output [(frames - 7) / 2, 1, dim].
    Tensor embed(const Tensor & features) {
        const auto conv = [&](const Tensor & x, modules::Conv2dConfig config, const std::string & name) {
            config.impl = modules::Conv2dImpl::ChannelFast;
            const auto weights = linear_weights(name);
            const auto y = isa_ != kernels::Isa::Off
                ? kernels::convolution2d(ctx_, x, config, weights.weight, im2col_shapes_)
                : modules::Conv2dModule(config).build(ctx_, x, {weights.weight, weights.bias},
                                                      modules::Conv2dLayout::ChannelsLast);
            return swoosh(y, weights.bias, kernels::Swoosh::Right);
        };
        auto x = conv(features, {1, 8, 3, 3, 1, 1, 0, 1, 1, 1, true}, "encoder_embed.conv.0");
        x = conv(x, {8, 32, 3, 3, 2, 2, 0, 0, 1, 1, true}, "encoder_embed.conv.4");
        x = conv(x, {32, kEmbedChannels, 3, 3, 1, 2, 0, 0, 1, 1, true}, "encoder_embed.conv.7");
        x = core::ensure_backend_addressable_layout(ctx_, x);

        modules::DepthwiseConv2dConfig depthwise{kEmbedChannels, 7, 7, 1, 1, 3, 3, 1, 1, true};
        depthwise.impl = modules::Conv2dImpl::ChannelFast;
        const auto depthwise_weights = linear_weights("encoder_embed.convnext.depthwise_conv");
        auto y = modules::DepthwiseConv2dModule(depthwise)
                     .build(ctx_, x, {depthwise_weights.weight, depthwise_weights.bias},
                            modules::Conv2dLayout::ChannelsLast);
        y = linear_swoosh(y, "encoder_embed.convnext.pointwise_conv1", kernels::Swoosh::Left);
        y = linear(y, "encoder_embed.convnext.pointwise_conv2");
        x = add(ctx_, x, y);
        // [1, time, bins, channels] -> [time, 1, channels * bins]
        const int64_t frames = x.shape.dims[1];
        x = modules::TransposeModule({{0, 1, 3, 2}, 4}).build(ctx_, x);
        x = reshape(ctx_, x, {frames, 1, kEmbedChannels * kEmbedBins});
        return bias_norm(linear(x, "encoder_embed.out"), "encoder_embed.out_norm");
    }

    modules::ZipformerProjectionPair projections(const std::string & prefix) const {
        return {linear_weights(prefix + ".in_proj"), linear_weights(prefix + ".out_proj")};
    }

    Tensor feed_forward(const Tensor & x, const std::string & prefix) {
        if (isa_ == kernels::Isa::Off) {
            return add(ctx_, x, modules::ZipformerFeedForwardModule().build(ctx_, x, projections(prefix)).output);
        }
        const auto y = linear_swoosh(x, prefix + ".in_proj", kernels::Swoosh::Left);
        return add(ctx_, x, linear(y, prefix + ".out_proj"));
    }

    Tensor self_attention(const Tensor & x, const modules::ZipformerRelativeAttentionOutputs & attention, size_t stack,
                          const std::string & prefix) {
        return add(ctx_, x, modules::ZipformerSelfAttentionModule()
                                .build(ctx_, x, attention, {}, projections(prefix), config_.num_heads[stack],
                                       config_.value_head_dims[stack])
                                .output);
    }

    // The whole segment is one chunk of the chunk-causal convolution, so the frames before it are zeros.
    Tensor convolution(const Tensor & x, const std::string & prefix, int64_t kernel) {
        const int64_t channels = x.shape.last_dim();
        const auto & edges = param(prefix + ".chunkwise_conv_scale").host;
        if (static_cast<int64_t>(edges.size()) != 2 * channels * kernel) {
            throw std::runtime_error("TinyASR tensor " + prefix + ".chunkwise_conv_scale has an unexpected size");
        }
        if (isa_ != kernels::Isa::Off) {
            return add(ctx_, x, linear(convolution_kernel(x, prefix, kernel, edges), prefix + ".out_proj"));
        }
        const auto middle = edges.begin() + static_cast<std::ptrdiff_t>(channels * kernel);
        const auto conv = [&](const std::string & name) {
            return modules::DepthwiseConv1dWeights{param(prefix + name + ".weight").tensor,
                                                   param(prefix + name + ".bias").tensor};
        };
        const modules::ZipformerConvolutionWeights weights{linear_weights(prefix + ".in_proj"),
                                                           conv(".causal_conv"),
                                                           conv(".chunkwise_conv"),
                                                           {edges.begin(), middle},
                                                           {middle, edges.end()},
                                                           linear_weights(prefix + ".out_proj")};
        const auto left_context = constants_(shape({1, channels, kernel / 2}),
                                             std::vector<float>(static_cast<size_t>(channels * (kernel / 2)), 0.0F));
        return add(ctx_, x, modules::ZipformerConvolutionModule({kernel})
                                .build(ctx_, constants_, x, left_context, weights).output);
    }

    // ZipformerConvolutionModule up to its output projection.
    Tensor convolution_kernel(const Tensor & x, const std::string & prefix, int64_t kernel,
                              const std::vector<float> & edges) {
        const int64_t channels = x.shape.last_dim();
        const auto projected = linear(x, prefix + ".in_proj");
        const auto gate = modules::SigmoidModule().build(
            ctx_, modules::SliceModule({2, channels, channels}).build(ctx_, projected));
        auto value = modules::SliceModule({2, 0, channels}).build(ctx_, projected);
        value = modules::MulModule().build(ctx_, value, gate);
        value = kernel_input(modules::TransposeModule({{1, 2, 0, 3}, 3}).build(ctx_, value));
        const int64_t left = kernel / 2;
        const auto zeros = constants_(shape({1, channels, left}),
                                      std::vector<float>(static_cast<size_t>(channels * left), 0.0F));
        const auto causal =
            modules::DepthwiseConv1dModule({channels, left + 1, 1, 0, 1, false})
                .build(ctx_, modules::ConcatModule({2}).build(ctx_, zeros, value),
                       {param(prefix + ".causal_conv.weight").tensor, std::nullopt});
        const auto chunk = modules::DepthwiseConv1dModule({channels, kernel, 1, static_cast<int>(left), 1, false})
                               .build(ctx_, value, {param(prefix + ".chunkwise_conv.weight").tensor, std::nullopt});
        return core::wrap_tensor(
            kernels::convolution_output(ctx_.ggml, kernel_input(causal).tensor,
                                        param(prefix + ".causal_conv.bias").tensor.tensor, kernel_input(chunk).tensor,
                                        param(prefix + ".chunkwise_conv.bias").tensor.tensor, &edges, isa_),
            x.shape, GGML_TYPE_F32);
    }

    Tensor bypass(const Tensor & original, const Tensor & x, const std::string & name, int64_t factor = 1) {
        if (isa_ != kernels::Isa::Off) {
            return core::wrap_tensor(
                kernels::bypass(ctx_.ggml, kernel_input(original).tensor, kernel_input(x).tensor,
                                param(name + ".bypass_scale").tensor.tensor, factor),
                original.shape, GGML_TYPE_F32);
        }
        return modules::ScaledBypassModule().build(ctx_, original,
                                                   factor > 1 ? upsample(x, factor, original.shape.dims[0]) : x,
                                                   param(name + ".bypass_scale").tensor);
    }

    // Zipformer2EncoderLayer in evaluation mode.
    Tensor layer(const Tensor & input, size_t stack, const std::string & prefix) {
        const auto attention =
            modules::ZipformerRelativeAttentionModule({config_.num_heads[stack], config_.query_head_dims[stack],
                                                       config_.pos_dim, config_.pos_head_dims[stack],
                                                       modules::ZipformerAttentionImpl::Batched})
                .build(ctx_, constants_, input, {}, {},
                       {linear_weights(prefix + ".self_attn_weights.in_proj"),
                        param(prefix + ".self_attn_weights.linear_pos.weight").host});
        const int64_t kernel = config_.cnn_module_kernels[stack];
        auto x = feed_forward(input, prefix + ".feed_forward1");
        x = add(ctx_, x, modules::ZipformerNonlinearAttentionModule()
                             .build(ctx_, x, attention.weights.front(), {},
                                    {linear_weights(prefix + ".nonlin_attention.in_proj"),
                                     linear_weights(prefix + ".nonlin_attention.out_proj")})
                             .output);
        x = self_attention(x, attention, stack, prefix + ".self_attn1");
        x = convolution(x, prefix + ".conv_module1", kernel);
        x = feed_forward(x, prefix + ".feed_forward2");
        x = bypass(input, x, prefix + ".bypass_mid");
        x = self_attention(x, attention, stack, prefix + ".self_attn2");
        x = convolution(x, prefix + ".conv_module2", kernel);
        x = feed_forward(x, prefix + ".feed_forward3");
        if (isa_ != kernels::Isa::Off) {
            return core::wrap_tensor(
                kernels::bias_norm(ctx_.ggml, kernel_input(x).tensor, param(prefix + ".norm.bias").tensor.tensor,
                                   &param(prefix + ".norm.log_scale").host.at(0), kernel_input(input).tensor,
                                   param(prefix + ".bypass.bypass_scale").tensor.tensor),
                input.shape, GGML_TYPE_F32);
        }
        return bypass(input, bias_norm(x, prefix + ".norm"), prefix + ".bypass");
    }

    Tensor convert_channels(const Tensor & x, int64_t channels) {
        const int64_t current = x.shape.last_dim();
        if (current > channels) {
            return modules::SliceModule({2, 0, channels}).build(ctx_, x);
        }
        if (current == channels) {
            return x;
        }
        const int64_t frames = x.shape.dims[0];
        const auto padded = modules::Pad2dModule({0, channels - current, 0, 0})
                                .build(ctx_, reshape(ctx_, x, {1, 1, frames, current}));
        return reshape(ctx_, padded, {frames, 1, channels});
    }

    // SimpleDownsample: weighted average of `factor` frames; the last frame is repeated to fill the last group.
    Tensor downsample(const Tensor & x, const std::string & name, int64_t factor) {
        const auto & logits = param(name).host;
        if (static_cast<int64_t>(logits.size()) != factor) {
            throw std::runtime_error("TinyASR tensor " + name + " does not match its downsampling factor");
        }
        const int64_t frames = x.shape.dims[0];
        const int64_t channels = x.shape.last_dim();
        const int64_t groups = (frames + factor - 1) / factor;
        auto padded = x;
        if (const int64_t missing = groups * factor - frames; missing > 0) {
            const auto last = modules::SliceModule({0, frames - 1, 1}).build(ctx_, x);
            padded = modules::ConcatModule({0}).build(
                ctx_, x, modules::RepeatModule({shape({missing, 1, channels})}).build(ctx_, last));
        }
        padded = reshape(ctx_, padded, {groups, factor, channels});
        std::vector<float> weights(logits.size());
        const float maximum = *std::max_element(logits.begin(), logits.end());
        float total = 0.0F;
        for (size_t i = 0; i < weights.size(); ++i) {
            total += weights[i] = std::exp(logits[i] - maximum);
        }
        Tensor result;
        for (int64_t i = 0; i < factor; ++i) {
            const auto frame = reshape(ctx_, modules::SliceModule({1, i, 1}).build(ctx_, padded), {groups, 1, channels});
            const auto term = core::wrap_tensor(
                ggml_scale(ctx_.ggml, frame.tensor, weights[static_cast<size_t>(i)] / total), frame.shape, GGML_TYPE_F32);
            result = result.valid() ? add(ctx_, result, term) : term;
        }
        return result;
    }

    Tensor upsample(const Tensor & x, int64_t factor, int64_t frames) {
        const int64_t groups = x.shape.dims[0];
        const int64_t channels = x.shape.last_dim();
        auto y = reshape(ctx_, x, {groups, 1, channels});
        y = modules::RepeatModule({shape({groups, factor, channels})}).build(ctx_, y);
        return modules::SliceModule({0, 0, frames}).build(ctx_, reshape(ctx_, y, {groups * factor, 1, channels}));
    }

    Tensor zipformer(Tensor x) {
        std::vector<Tensor> outputs;
        for (size_t stack = 0; stack < config_.encoder_dims.size(); ++stack) {
            const auto prefix = "encoder." + std::to_string(stack);
            const int64_t factor = config_.downsampling_factors[stack];
            x = convert_channels(x, config_.encoder_dims[stack]);
            const auto input = x;
            if (factor > 1) {
                x = downsample(x, prefix + ".downsample.bias", factor);
            }
            for (int64_t i = 0; i < config_.num_encoder_layers[stack]; ++i) {
                x = layer(x, stack, prefix + ".layer." + std::to_string(i));
            }
            if (factor > 1) {
                x = bypass(input, x, prefix + ".out_combiner", factor);
            }
            outputs.push_back(x);
        }
        // Full-dimension output: each channel comes from the last stack that is wide enough to hold it.
        x = outputs.back();
        for (size_t i = outputs.size() - 1; i-- > 0;) {
            const int64_t have = x.shape.last_dim();
            const int64_t width = config_.encoder_dims[i];
            if (width > have) {
                x = modules::ConcatModule({2}).build(
                    ctx_, x, modules::SliceModule({2, have, width - have}).build(ctx_, outputs[i]));
            }
        }
        return downsample(x, "encoder.downsample_output.bias", kOutputDownsampling);
    }

    const Config & config_;
    const Params & params_;
    const kernels::Isa isa_;
    core::PreparedGraph graph_;
    core::ModuleBuildContext & ctx_;
    modules::ZipformerConstantFactory constants_;
    std::vector<std::pair<ggml_tensor *, std::vector<float>>> constant_values_;
    std::deque<kernels::Im2col> im2col_shapes_;  // read by the graph
    int64_t frames_ = 0;
    int threads_ = graph_.execution().config().threads;
    Tensor features_, language_, values_, projected_;
};

Encoder::Encoder(const Assets & assets, core::ExecutionContext & execution, kernels::Isa isa, bool cpu_repack)
    : config_(assets.config),
      store_(execution.backend(), execution.backend_type(), "tinyasr.encoder.weights", 1024 * 1024) {
    const auto & source = *assets.weights;
    core::BackendWeightStore::MatmulWeights matrices;
    for (const auto & info : source.tensors()) {
        const auto & name = info.name;
        if (name.rfind("encoder.", 0) != 0 && name.rfind("encoder_embed.", 0) != 0 &&
            name.rfind("joiner.encoder_proj.", 0) != 0) {
            continue;
        }
        Param value;
        if (is_host_value(name)) {
            value.host = source.require_f32(name, info.shape);
        } else if (info.shape.size() == 2) {
            auto & store = cpu_repack ? matrix_store(execution, info) : store_;
            value.tensor = store.load_tensor(source, name, assets::TensorStorageType::Native, info.shape);
            ggml_set_name(value.tensor.tensor, name.c_str());
            if (&store != &store_) {
                ++repacked_matrices_;
            } else if (cpu_repack) {
                matrices.push_back(value.tensor.tensor);
            }
        } else {
            value.tensor = store_.load_f32_tensor(source, name, info.shape);
        }
        params_.emplace(name, std::move(value));
    }
    store_.upload(matrices);
    for (auto & [buffer_type, store] : extra_stores_) {
        store->upload();
    }
    const auto shape = source.require_metadata("lang_embed.weight").shape;
    const auto table = source.require_f32("lang_embed.weight", shape);
    if (shape.size() != 2 || shape[0] < static_cast<int64_t>(config_.languages.size()) ||
        shape[1] != config_.encoder_dims.front()) {
        throw std::runtime_error("TinyASR language embedding has an unexpected shape");
    }
    for (size_t i = 0; i < config_.languages.size(); ++i) {
        const auto row = table.begin() + static_cast<std::ptrdiff_t>(i) * shape[1];
        language_embeddings_.emplace_back(row, row + shape[1]);
    }
    graph_ = std::make_unique<Graph>(config_, params_, execution, isa);
}

Encoder::~Encoder() = default;

void Encoder::set_threads(int threads) {
    graph_->set_threads(threads);
}

// The matrices of the encoder are only used whole, as the first operand of a product, which is all that the extra
// buffers of ggml support.
core::BackendWeightStore & Encoder::matrix_store(const core::ExecutionContext & execution,
                                                 const assets::TensorMetadata & info) {
    const auto type = assets::ggml_type_for_tensor_storage(assets::tensor_storage_type_for_dtype(info.dtype));
    if (!ggml_is_quantized(type)) {
        return store_;
    }
    const bool optimized = std::string_view(ggml_backend_get_impl(execution.backend())) == "optimized_v1";
    for (auto * buffer_type : core::cpu_extra_buffer_types(execution.backend())) {
        const std::string name = ggml_backend_buft_name(buffer_type);
        // optimized_v1 packs Q8_0 for its own kernels, see BackendWeightStore::upload(). They are faster than these.
        if (optimized && type == GGML_TYPE_Q8_0 && name == "AMX") {
            continue;
        }
        if (!core::buffer_type_supports_matmul_weight(execution.backend(), buffer_type, type, info.shape[1],
                                                      info.shape[0])) {
            continue;
        }
        for (auto & [known, store] : extra_stores_) {
            if (known == buffer_type) {
                return *store;
            }
        }
        extra_stores_.emplace_back(buffer_type, std::make_unique<core::BackendWeightStore>(
                                                    execution.backend(), execution.backend_type(),
                                                    "tinyasr.encoder.weights." + name, 1024 * 1024, buffer_type));
        return *extra_stores_.back().second;
    }
    return store_;
}

EncoderOutput Encoder::run(const std::vector<float> & features, int64_t language) {
    const auto frames = static_cast<int64_t>(features.size()) / kMels;
    if (frames < kMinFeatureFrames || frames * kMels != static_cast<int64_t>(features.size())) {
        throw std::runtime_error("TinyASR encoder received an invalid number of feature frames");
    }
    graph_->prepare(frames);
    return graph_->run(features, language_embeddings_.at(static_cast<size_t>(language)));
}

}  // namespace engine::community_models::tinyasr
