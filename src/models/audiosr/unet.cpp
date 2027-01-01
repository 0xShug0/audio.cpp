#include "engine/models/audiosr/unet.h"

#include "engine/framework/core/backend.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/unet.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/conv_modules.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/weight_binding.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace engine::models::audiosr {
namespace {

namespace binding = engine::modules::binding;
namespace core = engine::core;
namespace modules = engine::modules;

constexpr int64_t kUnetInputBlocks = 12;
constexpr int64_t kUnetOutputBlocks = 12;
constexpr int64_t kUnetMiddleBlocks = 4;
constexpr int64_t kUnetGroups = 32;
constexpr float kUnetNormEps = 1.0e-6F;
constexpr int64_t kTimeEmbeddingDim = 128;
constexpr int64_t kTimeHiddenDim = 512;
#if defined(INTPTR_MAX) && (INTPTR_MAX == INT32_MAX)
constexpr size_t kDefaultWeightStoreBytes = 1024ull * 1024ull * 1024ull;
#else
constexpr size_t kDefaultWeightStoreBytes = 4096ull * 1024ull * 1024ull;
#endif


struct CrossAttentionWeights {
    modules::LinearWeights q;
    modules::LinearWeights k;
    modules::LinearWeights v;
    modules::LinearWeights out;
};

struct TransformerBlockWeights {
    modules::NormWeights norm1;
    CrossAttentionWeights attn1;
    modules::NormWeights norm2;
    CrossAttentionWeights attn2;
    modules::NormWeights norm3;
    modules::LinearWeights ff_in;
    modules::LinearWeights ff_out;
};

struct SpatialTransformerWeights {
    modules::NormWeights norm;
    modules::Conv2dWeights proj_in;
    TransformerBlockWeights block;
    modules::Conv2dWeights proj_out;
};

struct UnetBlockWeights {
    modules::UNetResBlock2dWeights res;
    std::vector<SpatialTransformerWeights> transformers;
    std::optional<modules::Conv2dWeights> sample_conv;
    int64_t in_channels = 0;
    int64_t out_channels = 0;
    bool is_downsample = false;
    bool is_upsample = false;
};

struct UnetWeights {
    std::shared_ptr<core::BackendWeightStore> store;
    modules::LinearWeights time0;
    modules::LinearWeights time2;
    modules::Conv2dWeights input_conv;
    UnetBlockWeights input_blocks[kUnetInputBlocks - 1];
    UnetBlockWeights middle_blocks[kUnetMiddleBlocks];
    UnetBlockWeights output_blocks[kUnetOutputBlocks];
    modules::NormWeights out_norm;
    modules::Conv2dWeights out_conv;
};

struct BlockSpec {
    int64_t in_channels = 0;
    int64_t out_channels = 0;
    int64_t transformers = 0;
    bool sample = false;
    bool downsample_only = false;
};

modules::UNetResBlock2dWeights load_resblock(
    core::BackendWeightStore & store,
    const engine::assets::TensorSource & source,
    const std::string & prefix,
    engine::assets::TensorStorageType type,
    int64_t in_channels,
    int64_t out_channels) {
    modules::UNetResBlock2dWeights out;
    out.in_norm = binding::norm_from_source(store, source, prefix + ".in_layers.0", in_channels);
    out.in_conv = binding::conv2d_from_source(store, source, prefix + ".in_layers.2", type, out_channels, in_channels, 3, 3, true);
    out.projection = binding::linear_from_source(store, source, prefix + ".emb_layers.1", type, out_channels, kTimeHiddenDim, true);
    out.out_norm = binding::norm_from_source(store, source, prefix + ".out_layers.0", out_channels);
    out.out_conv = binding::conv2d_from_source(store, source, prefix + ".out_layers.3", type, out_channels, out_channels, 3, 3, true);
    if (in_channels != out_channels) {
        out.skip = binding::conv2d_from_source(store, source, prefix + ".skip_connection", type, out_channels, in_channels, 1, 1, true);
    }
    return out;
}

CrossAttentionWeights load_cross_attention(
    core::BackendWeightStore & store,
    const engine::assets::TensorSource & source,
    const std::string & prefix,
    engine::assets::TensorStorageType type,
    int64_t channels) {
    CrossAttentionWeights out;
    out.q = binding::linear_from_source(store, source, prefix + ".to_q", type, channels, channels, false);
    out.k = binding::linear_from_source(store, source, prefix + ".to_k", type, channels, channels, false);
    out.v = binding::linear_from_source(store, source, prefix + ".to_v", type, channels, channels, false);
    out.out = binding::linear_from_source(store, source, prefix + ".to_out.0", type, channels, channels, true);
    return out;
}

SpatialTransformerWeights load_spatial_transformer(
    core::BackendWeightStore & store,
    const engine::assets::TensorSource & source,
    const std::string & prefix,
    engine::assets::TensorStorageType type,
    int64_t channels) {
    SpatialTransformerWeights out;
    out.norm = binding::norm_from_source(store, source, prefix + ".norm", channels);
    out.proj_in = binding::conv2d_from_source(store, source, prefix + ".proj_in", type, channels, channels, 1, 1, true);
    const std::string block = prefix + ".transformer_blocks.0";
    out.block.norm1 = binding::norm_from_source(store, source, block + ".norm1", channels);
    out.block.attn1 = load_cross_attention(store, source, block + ".attn1", type, channels);
    out.block.norm2 = binding::norm_from_source(store, source, block + ".norm2", channels);
    out.block.attn2 = load_cross_attention(store, source, block + ".attn2", type, channels);
    out.block.norm3 = binding::norm_from_source(store, source, block + ".norm3", channels);
    out.block.ff_in = binding::linear_from_source(store, source, block + ".ff.net.0.proj", type, channels * 8, channels, true);
    out.block.ff_out = binding::linear_from_source(store, source, block + ".ff.net.2", type, channels, channels * 4, true);
    out.proj_out = binding::conv2d_from_source(store, source, prefix + ".proj_out", type, channels, channels, 1, 1, true);
    return out;
}

UnetBlockWeights load_block(
    core::BackendWeightStore & store,
    const engine::assets::TensorSource & source,
    const std::string & prefix,
    engine::assets::TensorStorageType type,
    BlockSpec spec) {
    UnetBlockWeights out;
    out.in_channels = spec.in_channels;
    out.out_channels = spec.out_channels;
    if (spec.downsample_only) {
        out.sample_conv = binding::conv2d_from_source(
            store,
            source,
            prefix + ".0.op",
            type,
            spec.out_channels,
            spec.in_channels,
            3,
            3,
            true);
        out.is_downsample = true;
        return out;
    }
    out.res = load_resblock(store, source, prefix + ".0", type, spec.in_channels, spec.out_channels);
    for (int64_t index = 0; index < spec.transformers; ++index) {
        out.transformers.push_back(load_spatial_transformer(
            store,
            source,
            prefix + "." + std::to_string(index + 1),
            type,
            spec.out_channels));
    }
    if (spec.sample) {
        const int64_t sample_index = 1 + spec.transformers;
        out.sample_conv = binding::conv2d_from_source(
            store,
            source,
            prefix + "." + std::to_string(sample_index) + ".conv",
            type,
            spec.out_channels,
            spec.out_channels,
            3,
            3,
            true);
    }
    return out;
}

UnetWeights load_weights(
    const AudioSRAssets & assets,
    ggml_backend_t backend,
    core::BackendType backend_type,
    engine::assets::TensorStorageType type) {
    if (assets.weights == nullptr) {
        throw std::runtime_error("AudioSR UNet requires tensor source");
    }
    UnetWeights weights;
    weights.store = std::make_shared<core::BackendWeightStore>(
        backend,
        backend_type,
        "audiosr.unet.weights",
        kDefaultWeightStoreBytes);
    const auto & source = *assets.weights;
    const std::string prefix = "model.diffusion_model";
    weights.time0 = binding::linear_from_source(*weights.store, source, prefix + ".time_embed.0", type, kTimeHiddenDim, kTimeEmbeddingDim, true);
    weights.time2 = binding::linear_from_source(*weights.store, source, prefix + ".time_embed.2", type, kTimeHiddenDim, kTimeHiddenDim, true);
    weights.input_conv = binding::conv2d_from_source(*weights.store, source, prefix + ".input_blocks.0.0", type, 128, 32, 3, 3, true);
    const std::array<BlockSpec, kUnetInputBlocks - 1> input_specs{{
        {128, 128, 0, false},
        {128, 128, 0, false},
        {128, 128, 0, false, true},
        {128, 256, 2, false},
        {256, 256, 2, false},
        {256, 256, 0, false, true},
        {256, 384, 2, false},
        {384, 384, 2, false},
        {384, 384, 0, false, true},
        {384, 640, 2, false},
        {640, 640, 2, false},
    }};
    for (int64_t index = 1; index < kUnetInputBlocks; ++index) {
        weights.input_blocks[index - 1] = load_block(
            *weights.store,
            source,
            prefix + ".input_blocks." + std::to_string(index),
            type,
            input_specs[static_cast<size_t>(index - 1)]);
        weights.input_blocks[index - 1].is_downsample = input_specs[static_cast<size_t>(index - 1)].downsample_only;
    }
    weights.middle_blocks[0].in_channels = 640;
    weights.middle_blocks[0].out_channels = 640;
    weights.middle_blocks[0].res = load_resblock(*weights.store, source, prefix + ".middle_block.0", type, 640, 640);
    weights.middle_blocks[1].transformers.push_back(load_spatial_transformer(*weights.store, source, prefix + ".middle_block.1", type, 640));
    weights.middle_blocks[2].transformers.push_back(load_spatial_transformer(*weights.store, source, prefix + ".middle_block.2", type, 640));
    weights.middle_blocks[3].in_channels = 640;
    weights.middle_blocks[3].out_channels = 640;
    weights.middle_blocks[3].res = load_resblock(*weights.store, source, prefix + ".middle_block.3", type, 640, 640);
    const std::array<BlockSpec, kUnetOutputBlocks> output_specs{{
        {1280, 640, 2, false},
        {1280, 640, 2, false},
        {1024, 640, 2, true},
        {1024, 384, 2, false},
        {768, 384, 2, false},
        {640, 384, 2, true},
        {640, 256, 2, false},
        {512, 256, 2, false},
        {384, 256, 2, true},
        {384, 128, 0, false},
        {256, 128, 0, false},
        {256, 128, 0, false},
    }};
    for (int64_t index = 0; index < kUnetOutputBlocks; ++index) {
        weights.output_blocks[index] = load_block(
            *weights.store,
            source,
            prefix + ".output_blocks." + std::to_string(index),
            type,
            output_specs[static_cast<size_t>(index)]);
        weights.output_blocks[index].is_upsample = output_specs[static_cast<size_t>(index)].sample;
    }
    weights.out_norm = binding::norm_from_source(*weights.store, source, prefix + ".out.0", 128);
    weights.out_conv = binding::conv2d_from_source(*weights.store, source, prefix + ".out.2", type, 16, 128, 3, 3, true);
    weights.store->upload();
    return weights;
}

std::vector<float> timestep_embedding(int64_t timestep) {
    std::vector<float> out(static_cast<size_t>(kTimeEmbeddingDim), 0.0F);
    const int64_t half = kTimeEmbeddingDim / 2;
    const float scale = std::log(10000.0F) / static_cast<float>(half);
    for (int64_t index = 0; index < half; ++index) {
        const float freq = std::exp(-scale * static_cast<float>(index));
        const float value = static_cast<float>(timestep) * freq;
        out[static_cast<size_t>(index)] = std::cos(value);
        out[static_cast<size_t>(half + index)] = std::sin(value);
    }
    return out;
}

core::TensorValue linear_attention(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    const CrossAttentionWeights & weights,
    int64_t channels,
    int64_t heads) {
    auto q = modules::LinearModule({channels, channels, false}).build(ctx, input, weights.q);
    auto k = modules::LinearModule({channels, channels, false}).build(ctx, input, weights.k);
    auto v = modules::LinearModule({channels, channels, false}).build(ctx, input, weights.v);
    const int64_t batch = input.shape.dims[0];
    const int64_t tokens = input.shape.dims[1];
    const int64_t head_dim = channels / heads;
    q = modules::ReshapeModule({core::TensorShape::from_dims({batch, tokens, heads, head_dim})}).build(ctx, q);
    k = modules::ReshapeModule({core::TensorShape::from_dims({batch, tokens, heads, head_dim})}).build(ctx, k);
    v = modules::ReshapeModule({core::TensorShape::from_dims({batch, tokens, heads, head_dim})}).build(ctx, v);
    q = modules::TransposeModule({{0, 2, 1, 3}, 4}).build(ctx, q);
    k = modules::TransposeModule({{0, 2, 1, 3}, 4}).build(ctx, k);
    v = modules::TransposeModule({{0, 2, 1, 3}, 4}).build(ctx, v);
    q = core::ensure_backend_addressable_layout(ctx, q);
    k = core::ensure_backend_addressable_layout(ctx, k);
    v = core::ensure_backend_addressable_layout(ctx, v);
    q = modules::ReshapeModule({core::TensorShape::from_dims({batch * heads, tokens, head_dim})}).build(ctx, q);
    k = modules::ReshapeModule({core::TensorShape::from_dims({batch * heads, tokens, head_dim})}).build(ctx, k);
    v = modules::ReshapeModule({core::TensorShape::from_dims({batch * heads, tokens, head_dim})}).build(ctx, v);
    const auto k_t = modules::TransposeModule({{0, 2, 1, 3}, 3}).build(ctx, k);
    auto scores = modules::MatMulModule().build(ctx, q, k_t);
    scores = core::wrap_tensor(
        ggml_scale(ctx.ggml, scores.tensor, 1.0F / std::sqrt(static_cast<float>(head_dim))),
        scores.shape,
        GGML_TYPE_F32);
    scores = modules::SoftmaxModule().build(ctx, scores);
    auto attn = modules::MatMulModule().build(ctx, scores, v);
    attn = core::ensure_backend_addressable_layout(ctx, attn);
    attn = modules::ReshapeModule({core::TensorShape::from_dims({batch, heads, tokens, head_dim})}).build(ctx, attn);
    attn = modules::TransposeModule({{0, 2, 1, 3}, 4}).build(ctx, attn);
    attn = core::ensure_backend_addressable_layout(ctx, attn);
    attn = modules::ReshapeModule({core::TensorShape::from_dims({batch, tokens, channels})}).build(ctx, attn);
    return modules::LinearModule({channels, channels, true}).build(ctx, attn, weights.out);
}

core::TensorValue geglu(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    const modules::LinearWeights & weights,
    int64_t channels) {
    auto projected = modules::LinearModule({channels, channels * 8, true}).build(ctx, input, weights);
    auto x = modules::SliceModule({2, 0, channels * 4}).build(ctx, projected);
    auto gate = modules::SliceModule({2, channels * 4, channels * 4}).build(ctx, projected);
    gate = modules::GeluModule({modules::GeluApproximation::ExactErf}).build(ctx, gate);
    return modules::MulModule().build(ctx, x, gate);
}

core::TensorValue transformer_block(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    const TransformerBlockWeights & weights,
    int64_t channels) {
    const int64_t heads = channels / 32;
    auto x = input;
    auto h = modules::LayerNormModule({channels, 1.0e-5F, true, true}).build(ctx, x, weights.norm1);
    h = linear_attention(ctx, h, weights.attn1, channels, heads);
    x = modules::AddModule().build(ctx, x, h);
    h = modules::LayerNormModule({channels, 1.0e-5F, true, true}).build(ctx, x, weights.norm2);
    h = linear_attention(ctx, h, weights.attn2, channels, heads);
    x = modules::AddModule().build(ctx, x, h);
    h = modules::LayerNormModule({channels, 1.0e-5F, true, true}).build(ctx, x, weights.norm3);
    h = geglu(ctx, h, weights.ff_in, channels);
    h = modules::LinearModule({channels * 4, channels, true}).build(ctx, h, weights.ff_out);
    return modules::AddModule().build(ctx, x, h);
}

core::TensorValue spatial_transformer(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    const SpatialTransformerWeights & weights,
    int64_t channels) {
    const int64_t batch = input.shape.dims[0];
    const int64_t height = input.shape.dims[2];
    const int64_t width = input.shape.dims[3];
    auto x = modules::GroupNormModule({channels, kUnetGroups, kUnetNormEps, true, true}).build(ctx, input, weights.norm);
    x = modules::Conv2dModule({channels, channels, 1, 1, 1, 1, 0, 0, 1, 1, true}).build(ctx, x, weights.proj_in);
    x = core::ensure_backend_addressable_layout(ctx, x);
    x = modules::ReshapeModule({core::TensorShape::from_dims({batch, channels, height * width})}).build(ctx, x);
    x = modules::TransposeModule({{0, 2, 1, 3}, 3}).build(ctx, x);
    x = core::ensure_backend_addressable_layout(ctx, x);
    x = transformer_block(ctx, x, weights.block, channels);
    x = modules::TransposeModule({{0, 2, 1, 3}, 3}).build(ctx, x);
    x = core::ensure_backend_addressable_layout(ctx, x);
    x = modules::ReshapeModule({core::TensorShape::from_dims({batch, channels, height, width})}).build(ctx, x);
    x = modules::Conv2dModule({channels, channels, 1, 1, 1, 1, 0, 0, 1, 1, true}).build(ctx, x, weights.proj_out);
    return modules::AddModule().build(ctx, input, x);
}

core::TensorValue run_block(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    const core::TensorValue & embedding,
    const UnetBlockWeights & weights) {
    auto x = modules::UNetResBlock2dModule({kUnetGroups, kUnetNormEps, modules::UNetConditioning::AddBeforeNorm})
        .build(ctx, input, embedding, weights.res);
    for (const auto & transformer : weights.transformers) {
        x = spatial_transformer(ctx, x, transformer, weights.out_channels);
    }
    if (weights.is_upsample) {
        if (!weights.sample_conv.has_value()) {
            throw std::runtime_error("AudioSR UNet upsample block is missing sample convolution");
        }
        x = modules::NearestUpsample2dModule({x.shape.dims[2] * 2, x.shape.dims[3] * 2}).build(ctx, x);
        x = modules::Conv2dModule({weights.out_channels, weights.out_channels, 3, 3, 1, 1, 1, 1, 1, 1, true})
                .build(ctx, x, *weights.sample_conv);
    }
    return x;
}

core::TensorValue run_downsample_block(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    const core::TensorValue & embedding,
    const UnetBlockWeights & weights) {
    if (!weights.is_downsample) {
        return run_block(ctx, input, embedding, weights);
    }
    return modules::Conv2dModule({weights.in_channels, weights.out_channels, 3, 3, 2, 2, 1, 1, 1, 1, true})
        .build(ctx, input, *weights.sample_conv);
}

core::TensorValue build_unet(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & noisy,
    const core::TensorValue & condition,
    const core::TensorValue & timestep_embedding,
    const UnetWeights & weights,
    float condition_scale) {
    auto emb = modules::LinearModule({kTimeEmbeddingDim, kTimeHiddenDim, true}).build(ctx, timestep_embedding, weights.time0);
    emb = modules::SiluModule().build(ctx, emb);
    emb = modules::LinearModule({kTimeHiddenDim, kTimeHiddenDim, true}).build(ctx, emb, weights.time2);
    emb = modules::SiluModule().build(ctx, emb);
    auto condition_scaled = core::wrap_tensor(
        ggml_scale(ctx.ggml, condition.tensor, condition_scale),
        condition.shape,
        condition.type);
    auto x = modules::ConcatModule({1}).build(ctx, noisy, condition_scaled);
    x = modules::Conv2dModule({32, 128, 3, 3, 1, 1, 1, 1, 1, 1, true}).build(ctx, x, weights.input_conv);
    static_assert(kUnetInputBlocks == kUnetOutputBlocks);
    modules::UNetStages stages;
    stages.encoder = [&](size_t i, core::TensorValue h) {
        if (i == 0) return h;
        return run_downsample_block(ctx, h, emb, weights.input_blocks[i - 1]);
    };
    stages.middle = [&](core::TensorValue h) {
        h = run_block(ctx, h, emb, weights.middle_blocks[0]);
        h = spatial_transformer(ctx, h, weights.middle_blocks[1].transformers[0], 640);
        h = spatial_transformer(ctx, h, weights.middle_blocks[2].transformers[0], 640);
        return run_block(ctx, h, emb, weights.middle_blocks[3]);
    };
    stages.decoder = [&](size_t i, core::TensorValue h) {
        return run_block(ctx, h, emb, weights.output_blocks[i]);
    };
    x = modules::UNetModule({kUnetInputBlocks}).build(ctx, x, stages);
    x = modules::GroupNormModule({128, kUnetGroups, kUnetNormEps, true, true}).build(ctx, x, weights.out_norm);
    x = modules::SiluModule().build(ctx, x);
    x = modules::Conv2dModule({128, 16, 3, 3, 1, 1, 1, 1, 1, 1, true}).build(ctx, x, weights.out_conv);
    return x;
}

}  // namespace

struct AudioSRUnetRuntime::Impl {
    Impl(
        std::shared_ptr<const AudioSRAssets> assets,
        core::ExecutionContext & execution,
        engine::assets::TensorStorageType weight_type)
        : assets(std::move(assets)),
          execution(execution) {
        if (this->assets == nullptr) {
            throw std::runtime_error("AudioSR UNet requires assets");
        }
        weights = load_weights(*this->assets, execution.backend(), execution.backend_type(), weight_type);
    }

    std::shared_ptr<const AudioSRAssets> assets;
    core::ExecutionContext & execution;
    UnetWeights weights;
    std::unique_ptr<core::PreparedGraph> graph;
    core::TensorValue noisy, condition, time, output;

    void ensure_graph(const core::TensorShape & shape);
};

void AudioSRUnetRuntime::Impl::ensure_graph(const core::TensorShape & shape) {
    if (graph && noisy.shape.dims == shape.dims) return;
    graph.reset();
    const auto start = std::chrono::steady_clock::now();
    auto next = std::make_unique<core::PreparedGraph>(execution, core::PreparedGraphConfig{"audiosr.unet", 64ull << 20, 65536});
    auto & ctx = next->build_context();
    noisy = core::make_tensor(ctx, GGML_TYPE_F32, shape);
    condition = core::make_tensor(ctx, GGML_TYPE_F32, shape);
    time = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({1, kTimeEmbeddingDim}));
    ggml_set_input(noisy.tensor);
    ggml_set_input(condition.tensor);
    ggml_set_input(time.tensor);
    output = build_unet(ctx, noisy, condition, time, weights, assets->config.vae_scale_factor);
    output = core::ensure_backend_addressable_layout(ctx, output);
    core::validate_shape(output, shape, "audiosr.unet prediction");
    if (output.type != GGML_TYPE_F32) throw std::runtime_error("audiosr.unet prediction requires F32 output");
    ggml_set_output(output.tensor);
    ggml_build_forward_expand(next->graph(), output.tensor);
    next->allocate();
    graph = std::move(next);
    debug::timing_log_scalar("audiosr.unet.graph.build_ms", debug::elapsed_ms(start));
}

AudioSRUnetRuntime::AudioSRUnetRuntime(
    std::shared_ptr<const AudioSRAssets> assets,
    core::ExecutionContext & execution,
    engine::assets::TensorStorageType weight_type)
    : impl_(std::make_unique<Impl>(std::move(assets), execution, weight_type)) {}

AudioSRUnetRuntime::~AudioSRUnetRuntime() = default;

std::vector<float> AudioSRUnetRuntime::predict_v(
    const AudioSRLatent & noisy,
    int64_t timestep,
    const AudioSRLatent & condition) {
    const auto & config = impl_->assets->config;
    const auto shape = core::TensorShape::from_dims({1, config.latent_channels, noisy.height, noisy.width});
    if (noisy.channels != config.latent_channels || condition.channels != noisy.channels ||
        condition.height != noisy.height || condition.width != noisy.width ||
        static_cast<int64_t>(noisy.values.size()) != shape.num_elements() ||
        condition.values.size() != noisy.values.size()) {
        throw std::runtime_error("AudioSR UNet input shape mismatch");
    }
    impl_->ensure_graph(shape);
    const auto time = timestep_embedding(timestep);
    core::set_backend_threads(impl_->execution.backend(), impl_->execution.config().threads);
    core::write_tensor_f32(impl_->noisy, noisy.values);
    core::write_tensor_f32(impl_->condition, condition.values);
    core::write_tensor_f32(impl_->time, time);
    const auto start = std::chrono::steady_clock::now();
    impl_->graph->compute();
    debug::timing_log_scalar("audiosr.unet.graph.compute_ms", debug::elapsed_ms(start));
    return core::read_tensor_f32(impl_->output.tensor);
}

void AudioSRUnetRuntime::release_runtime_graphs() {
    impl_->graph.reset();
}

}  // namespace engine::models::audiosr
