#include "engine/framework/modules/speaker_encoders/ecapa_tdnn_runtime.h"

#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/optimizations/fast_conv_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/weight_binding.h"

#include <chrono>
#include <limits>
#include <stdexcept>
#include <utility>

namespace engine::modules::ecapa_tdnn {
namespace {

using core::TensorValue;
using Clock = std::chrono::steady_clock;

struct Conv {
    Conv1dConfig config;
    Conv1dWeights weights;
    std::optional<ChannelAffineWeights> norm;
    bool fast = false;

    TensorValue build(core::ModuleBuildContext & ctx, TensorValue x) const {
        if (fast) {
            return FastConv1dModule(config, FastConv1dKind::MinittsFast1dIm2col).build(ctx, x, weights);
        }
        const auto pad = config.dilation * (config.kernel_size - 1) / 2;
        if (pad) x = ReflectPad1dModule({pad, pad}).build(ctx, x);
        return Conv1dModule(config).build(ctx, x, weights);
    }

    TensorValue tdnn(core::ModuleBuildContext & ctx, TensorValue x) const {
        x = ReluModule{}.build(ctx, build(ctx, x));
        if (norm) x = BatchNorm1dEvalModule({config.out_channels}).build(ctx, x, {norm->scale, norm->bias});
        return x;
    }
};

struct Block {
    Conv first, second;
    std::vector<Conv> branches;
    SqueezeExcite1dWeights se;
    LinearWeights reduce, expand;
};

}  // namespace

struct EcapaRuntime::Weights {
    core::BackendWeightStore store;
    Conv input, mfa, attention, score, output;
    std::array<Block, 3> blocks;
    ChannelAffineWeights norm;
    TensorValue epsilon;

    Weights(core::ExecutionContext & execution, const EcapaOptions & options)
        : store(execution.backend(), execution.backend_type(), options.label + ".weights", options.weight_context_bytes) {}
};

EcapaRuntime::EcapaRuntime(const assets::TensorSource & source, core::ExecutionContext & execution,
                           EcapaConfig config, EcapaOptions options, std::set<std::string> * consumed)
    : execution_(execution), config_(config), options_(std::move(options)),
      weights_(std::make_unique<Weights>(execution, options_)) {
    auto & w = *weights_;
    auto & store = w.store;
    const auto & opt = options_;
    const bool blocks = opt.layout == CheckpointLayout::Blocks;
    const bool sequential = opt.layout == CheckpointLayout::SequentialLayers;
    const auto c = config.channels;
    const auto se = config.se_channels;
    const auto m = config.mfa_channels;
    if (config.scale < 2 || c % config.scale != 0) throw std::invalid_argument("ECAPA invalid Res2Net scale");
    const auto width = c / config.scale;
    auto conv = [&](const std::string & key, int64_t out, int64_t in, int64_t k = 1,
                    int64_t dilation = 1, bool matrix = false) {
        const auto name = opt.prefix + key;
        const auto weight = name + ".weight";
        const auto bias = name + ".bias";
        if (consumed) {
            consumed->insert(weight);
            consumed->insert(bias);
        }
        Conv result;
        result.fast = !blocks;
        const auto pad = blocks ? 0 : dilation * (k - 1) / 2;
        result.config = {in, out, k, 1, static_cast<int>(pad), static_cast<int>(dilation), true};
        if (!opt.kernel_first && !matrix) {
            result.weights = binding::conv1d_from_source(store, source, name, opt.conv_type, out, in, k, true);
            return result;
        }
        const auto shape = core::TensorShape::from_dims({out, in, k});
        if (k == 1) {
            result.weights.weight = store.load_tensor_as_shape(source, weight, opt.conv_type, {out, in}, shape);
        } else {
            const auto values = source.require_f32(weight, {k, out, in});
            std::vector<float> reordered(values.size());
            for (int64_t tap = 0; tap < k; ++tap) {
                for (int64_t i = 0; i < out * in; ++i) {
                    reordered[i * k + tap] = values[tap * out * in + i];
                }
            }
            result.weights.weight = store.make_from_f32(shape, opt.conv_type, std::move(reordered));
        }
        result.weights.bias = store.load_f32_tensor(source, bias, {out});
        return result;
    };
    auto tdnn = [&](const std::string & key, int64_t out, int64_t in, int64_t kernel) {
        auto layer = conv(key + ".conv", out, in, kernel);
        if (!blocks) layer.norm = binding::batch_norm_eval_from_source(store, source, opt.prefix + key + ".bn", out, 1e-5f);
        return layer;
    };
    w.input = tdnn(blocks ? "blocks.0" : "layer1", c, config.feature_dim, config.input_kernel);
    for (size_t i = 0; i < w.blocks.size(); ++i) {
        auto & layer = w.blocks[i];
        std::string base = blocks ? "blocks." + std::to_string(i + 1) + "." : "layer" + std::to_string(i + 2) + ".";
        if (sequential) base += "se_res2block.";
        layer.first = tdnn(base + (blocks ? "tdnn1" : sequential ? "0" : "Conv1dReluBn1"), c, c, 1);
        for (int64_t j = 0; j < config.scale - 1; ++j) {
            const auto index = std::to_string(j);
            const auto path = base + (sequential ? "1." : "Res2Conv1dReluBn.");
            auto branch = conv(blocks ? base + "res2net_block.blocks." + index + ".conv" : path + "convs." + index,
                               width, width, config.kernels[i], config.dilations[i]);
            if (!blocks) branch.norm = binding::batch_norm_eval_from_source(store, source, opt.prefix + path + "bns." + index, width, 1e-5f);
            layer.branches.push_back(std::move(branch));
        }
        layer.second = tdnn(base + (blocks ? "tdnn2" : sequential ? "2" : "Conv1dReluBn2"), c, c, 1);
        if (sequential) {
            layer.reduce = binding::linear_from_source(store, source, opt.prefix + base + "3.linear1", opt.linear_type, se, c, true);
            layer.expand = binding::linear_from_source(store, source, opt.prefix + base + "3.linear2", opt.linear_type, c, se, true);
        } else {
            const auto path = base + (blocks ? "se_block.conv" : "SE_Connect.linear");
            layer.se = {conv(path + "1", se, c, 1, 1, !blocks).weights, conv(path + "2", c, se, 1, 1, !blocks).weights};
        }
    }
    w.mfa = conv(blocks ? "mfa.conv" : "conv", m, c * 3);
    if (config.pooling != Pooling::None) {
        const bool global = config.pooling == Pooling::GlobalContext;
        w.attention = conv(global ? "asp.tdnn.conv" : "pooling.linear1", config.attention_channels, global ? 3 * m : m);
        w.score = conv(global ? "asp.conv" : "pooling.linear2", m, config.attention_channels);
        if (!global) w.norm = binding::batch_norm_eval_from_source(store, source, opt.prefix + "bn", 2 * m, 1e-5f);
        w.output = conv(global ? "fc" : "linear", config.embedding_dim, 2 * m, 1, 1, !global);
        if (config.variance_floor == VarianceFloor::AddEpsilon) {
            w.epsilon = store.make_f32(core::TensorShape::from_dims({1, 1, 1}), {config.stats_eps});
        }
    }
    store.upload();
}

TensorValue EcapaRuntime::build_features(core::ModuleBuildContext & ctx, TensorValue input) const {
    const auto & w = *weights_;
    const auto c = config_.channels;
    const auto se = config_.se_channels;
    const auto width = c / config_.scale;
    // Block TDNNs bypass the first slice, Conv-ReLU-BN layers bypass the last.
    const int64_t first = options_.layout == CheckpointLayout::Blocks ? 1 : 0;
    auto x = w.input.tdnn(ctx, input);
    TensorValue features;
    for (const auto & layer : w.blocks) {
        auto y = layer.first.tdnn(ctx, x);
        TensorValue merged, previous;
        for (int64_t i = 0; i < config_.scale; ++i) {
            auto chunk = SliceModule({1, i * width, width}).build(ctx, y);
            const auto branch = i - first;
            if (branch >= 0 && branch < config_.scale - 1) {
                if (branch > 0) chunk = AddModule{}.build(ctx, chunk, previous);
                chunk = layer.branches[branch].tdnn(ctx, chunk);
                previous = chunk;
            }
            merged = merged.valid() ? ConcatModule({1}).build(ctx, merged, chunk) : chunk;
        }
        y = layer.second.tdnn(ctx, merged);
        if (options_.layout == CheckpointLayout::SequentialLayers) {
            auto gate = ReduceMeanModule({2}).build(ctx, y);
            gate = TransposeModule({{0, 2, 1, 3}, 3}).build(ctx, gate);
            gate = LinearModule({c, se, true}).build(ctx, gate, layer.reduce);
            gate = ReluModule{}.build(ctx, gate);
            gate = LinearModule({se, c, true}).build(ctx, gate, layer.expand);
            gate = SigmoidModule{}.build(ctx, gate);
            // CPU repeat requires contiguous innermost strides.
            gate = core::reshape_tensor(ctx, gate, core::TensorShape::from_dims({1, c, 1}));
            y = MulModule{}.build(ctx, y, RepeatModule({y.shape}).build(ctx, gate));
        } else {
            y = SqueezeExcite1dModule({c, se, true}).build(ctx, y, layer.se);
        }
        x = ResidualAddModule{}.build(ctx, y, x);
        features = features.valid() ? ConcatModule({1}).build(ctx, features, x) : x;
    }
    return w.mfa.tdnn(ctx, features);
}

struct EcapaRuntime::Graph {
    core::PreparedGraph plan;
    int64_t frames;
    TensorValue input, output;

    Graph(const EcapaRuntime & runtime, int64_t count)
        : plan(runtime.execution_, {runtime.options_.label, runtime.options_.graph_context_bytes, 4096}),
          frames(count) {
        const auto & config = runtime.config_;
        const auto & w = *runtime.weights_;
        auto & ctx = plan.build_context();
        input = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({1, config.feature_dim, count}));
        ggml_set_input(input.tensor);
        auto x = runtime.build_features(ctx, input);
        auto squared_distance = [&](TensorValue mean) {
            auto broadcast = RepeatModule({x.shape}).build(ctx, mean);
            auto delta = core::wrap_tensor(ggml_sub(ctx.ggml, x.tensor, broadcast.tensor), x.shape, GGML_TYPE_F32);
            return MulModule{}.build(ctx, delta, delta);
        };
        auto stddev = [&](TensorValue variance) {
            if (config.variance_floor == VarianceFloor::Clamp) {
                variance = core::wrap_tensor(ggml_clamp(ctx.ggml, variance.tensor, config.stats_eps,
                    std::numeric_limits<float>::max()), variance.shape, GGML_TYPE_F32);
            } else {
                variance = AddModule{}.build(ctx, variance, RepeatModule({variance.shape}).build(ctx, w.epsilon));
            }
            return SqrtModule{}.build(ctx, variance);
        };
        TensorValue attention;
        if (config.pooling == Pooling::GlobalContext) {
            auto mean = ReduceMeanModule({2}).build(ctx, x);
            auto sigma = stddev(ReduceMeanModule({2}).build(ctx, squared_distance(mean)));
            attention = ConcatModule({1}).build(ctx, x, RepeatModule({x.shape}).build(ctx, mean));
            attention = ConcatModule({1}).build(ctx, attention, RepeatModule({x.shape}).build(ctx, sigma));
            attention = w.attention.tdnn(ctx, attention);
        } else {
            attention = w.attention.build(ctx, x);
        }
        attention = TanhModule{}.build(ctx, attention);
        auto alpha = SoftmaxModule{}.build(ctx, w.score.build(ctx, attention));
        auto mean = ReduceSumModule({2}).build(ctx, MulModule{}.build(ctx, x, alpha));
        auto variance = ReduceSumModule({2}).build(ctx, MulModule{}.build(ctx, squared_distance(mean), alpha));
        auto pooled = ConcatModule({1}).build(ctx, mean, stddev(variance));
        if (config.pooling == Pooling::Simple) {
            pooled = BatchNorm1dEvalModule({2 * config.mfa_channels}).build(ctx, pooled, {w.norm.scale, w.norm.bias});
        }
        output = w.output.build(ctx, pooled);
        ggml_set_output(output.tensor);
        ggml_build_forward_expand(plan.graph(), output.tensor);
        plan.allocate();
    }
};

EcapaRuntime::~EcapaRuntime() = default;

void EcapaRuntime::release_runtime_graphs() {
    graph_.reset();
}

std::vector<float> EcapaRuntime::embed_features(const std::vector<float> & features, int64_t frames, FeatureLayout layout) {
    if (config_.pooling == Pooling::None) throw std::logic_error("ECAPA embedding requires a pooling head");
    if (frames <= 0 || features.size() != static_cast<size_t>(frames * config_.feature_dim)) {
        throw std::invalid_argument("ECAPA feature tensor size mismatch");
    }
    // Padding to a larger cached shape changes SE means and attentive pooling.
    const auto start = Clock::now();
    const bool rebuild = !graph_ || graph_->frames != frames;
    if (rebuild) {
        release_runtime_graphs();
        graph_ = std::make_unique<Graph>(*this, frames);
    }
    debug::timing_log_scalar(options_.label + ".graph.build_ms", rebuild ? debug::elapsed_ms(start) : 0.0);
    if (layout == FeatureLayout::TimeFirst) {
        std::vector<float> channels_first(features.size());
        for (int64_t t = 0; t < frames; ++t) {
            for (int64_t c = 0; c < config_.feature_dim; ++c) {
                channels_first[c * frames + t] = features[t * config_.feature_dim + c];
            }
        }
        core::write_tensor_f32(graph_->input, channels_first);
    } else {
        core::write_tensor_f32(graph_->input, features);
    }
    graph_->plan.compute();
    return core::read_tensor_f32(graph_->output.tensor);
}

}  // namespace engine::modules::ecapa_tdnn
