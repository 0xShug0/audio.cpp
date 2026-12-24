#include "engine/framework/codecs/mimi_codec_runtime.h"

#include "mimi_transformer.h"
#include "engine/framework/audio/conversion.h"
#include "engine/framework/core/backend.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/transformers/transformer_blocks.h"
#include "engine/framework/modules/lookup_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/weight_binding.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace engine::codecs {
namespace {

constexpr float kCodebookEps = 1.0e-5F;
namespace binding = engine::modules::binding;

core::TensorValue make_qkv_slice(
    core::BackendWeightStore & store,
    const assets::TensorSource & source,
    const std::string & name,
    assets::TensorStorageType storage_type,
    int64_t hidden_size,
    int64_t slice_index) {
    const auto packed = source.require_f32(name, {3 * hidden_size, hidden_size});
    std::vector<float> slice(static_cast<size_t>(hidden_size * hidden_size));
    const size_t offset = static_cast<size_t>(slice_index * hidden_size * hidden_size);
    std::copy_n(packed.begin() + static_cast<std::ptrdiff_t>(offset), slice.size(), slice.begin());
    return store.make_from_f32(
        core::TensorShape::from_dims({hidden_size, hidden_size}),
        storage_type,
        std::move(slice));
}

modules::AttentionWeights load_attention(
    core::BackendWeightStore & store,
    const assets::TensorSource & source,
    const std::string & prefix,
    assets::TensorStorageType storage_type,
    int64_t hidden_size) {
    const std::string packed_name = prefix + "self_attn.in_proj_weight";
    modules::AttentionWeights weights;
    weights.q_weight = make_qkv_slice(store, source, packed_name, storage_type, hidden_size, 0);
    weights.k_weight = make_qkv_slice(store, source, packed_name, storage_type, hidden_size, 1);
    weights.v_weight = make_qkv_slice(store, source, packed_name, storage_type, hidden_size, 2);
    weights.out_weight = binding::tensor_from_named_source(
        store,
        source,
        prefix + "self_attn.out_proj.weight",
        storage_type);
    return weights;
}

modules::TransformerEncoderBlockWeights load_transformer_layer(
    core::BackendWeightStore & store,
    const assets::TensorSource & source,
    const std::string & prefix,
    assets::TensorStorageType storage_type,
    int64_t hidden_size) {
    modules::TransformerEncoderBlockWeights layer;
    layer.norm1 = binding::norm_from_named_source(store, source, prefix + "norm1.weight", prefix + "norm1.bias");
    layer.self_attention = load_attention(store, source, prefix, storage_type, hidden_size);
    layer.layer_scale1 = binding::layer_scale_from_named_source(store, source, prefix + "layer_scale_1.scale");
    layer.norm2 = binding::norm_from_named_source(store, source, prefix + "norm2.weight", prefix + "norm2.bias");
    layer.feed_forward = modules::FeedForwardWeights{
        binding::tensor_from_named_source(store, source, prefix + "linear1.weight", storage_type),
        std::nullopt,
        binding::tensor_from_named_source(store, source, prefix + "linear2.weight", storage_type),
        std::nullopt,
    };
    layer.layer_scale2 = binding::layer_scale_from_named_source(store, source, prefix + "layer_scale_2.scale");
    return layer;
}

SEANetResidualWeights load_residual_block(
    core::BackendWeightStore & store,
    const assets::TensorSource & source,
    const std::string & prefix,
    assets::TensorStorageType storage_type) {
    return {
        binding::conv1d_from_named_source(store, source, prefix + ".block.1.conv.conv.weight", prefix + ".block.1.conv.conv.bias", storage_type),
        binding::conv1d_from_named_source(store, source, prefix + ".block.3.conv.conv.weight", prefix + ".block.3.conv.conv.bias", storage_type),
    };
}

std::vector<float> normalized_codebook(
    const assets::TensorSource & source,
    const std::string & prefix,
    int64_t size,
    int64_t dim) {
    const auto cluster_usage = source.require_f32(prefix + "cluster_usage", {size});
    const auto embedding_sum = source.require_f32(prefix + "embedding_sum", {size, dim});
    std::vector<float> embedding(embedding_sum.size(), 0.0F);
    for (int64_t code = 0; code < size; ++code) {
        const float denom = std::max(cluster_usage[static_cast<size_t>(code)], kCodebookEps);
        for (int64_t col = 0; col < dim; ++col) {
            const size_t offset = static_cast<size_t>(code * dim + col);
            embedding[offset] = embedding_sum[offset] / denom;
        }
    }
    return embedding;
}

MimiCodecCodebookWeights load_codebook(
    core::BackendWeightStore & store,
    const assets::TensorSource & source,
    const std::string & prefix,
    int64_t size,
    int64_t dim) {
    auto embedding = normalized_codebook(source, prefix, size, dim);
    return {
        store.make_f32(
            core::TensorShape::from_dims({size, dim}),
            std::vector<float>(embedding)),
        std::move(embedding),
    };
}

void load_encoder_weights(
    MimiCodecEncoderWeights & weights,
    core::BackendWeightStore & store,
    const assets::TensorSource & source,
    const MimiCodecConfig & config,
    const MimiCodecWeightBinding & weight_binding,
    assets::TensorStorageType storage_type) {
    weights.input_projection = binding::conv1d_from_named_source(
        store,
        source,
        weight_binding.encoder_input_projection_weight,
        weight_binding.encoder_input_projection_bias,
        storage_type);
    weights.residual_blocks.reserve(weight_binding.encoder_residual_prefixes.size());
    for (const auto & prefix : weight_binding.encoder_residual_prefixes) {
        weights.residual_blocks.push_back(load_residual_block(store, source, prefix, storage_type));
    }
    if (weight_binding.encoder_downsample_weight_names.size() != weight_binding.encoder_downsample_bias_names.size()) {
        throw std::runtime_error("Mimi codec encoder downsample binding size mismatch");
    }
    weights.downsample_layers.reserve(weight_binding.encoder_downsample_weight_names.size());
    for (size_t index = 0; index < weight_binding.encoder_downsample_weight_names.size(); ++index) {
        weights.downsample_layers.push_back(binding::conv1d_from_named_source(
            store,
            source,
            weight_binding.encoder_downsample_weight_names[index],
            weight_binding.encoder_downsample_bias_names[index],
            storage_type));
    }
    weights.output_projection = binding::conv1d_from_named_source(
        store,
        source,
        weight_binding.encoder_output_projection_weight,
        weight_binding.encoder_output_projection_bias,
        storage_type);
    weights.transformer_layers.reserve(static_cast<size_t>(config.transformer_layers));
    for (int64_t layer = 0; layer < config.transformer_layers; ++layer) {
        weights.transformer_layers.push_back(load_transformer_layer(
            store,
            source,
            weight_binding.encoder_transformer_layer_prefix + std::to_string(layer) + ".",
            storage_type,
            config.hidden_size));
    }
    weights.downsample_conv = binding::conv1d_from_named_source(
        store,
        source,
        weight_binding.downsample_weight,
        std::nullopt,
        storage_type);
}

void load_quantizer_weights(
    MimiCodecQuantizerWeights & weights,
    core::BackendWeightStore & store,
    const assets::TensorSource & source,
    const MimiCodecConfig & config,
    const MimiCodecWeightBinding & weight_binding,
    assets::TensorStorageType storage_type) {
    weights.semantic_codebooks.push_back(load_codebook(
        store,
        source,
        weight_binding.semantic_codebook_prefix,
        config.codebook_size,
        config.latent_size));
    weights.acoustic_codebooks.reserve(static_cast<size_t>(config.total_codebooks - 1));
    for (int64_t layer = 0; layer < config.total_codebooks - 1; ++layer) {
        weights.acoustic_codebooks.push_back(load_codebook(
            store,
            source,
            weight_binding.acoustic_codebook_layer_prefix + std::to_string(layer) + weight_binding.acoustic_codebook_suffix,
            config.codebook_size,
            config.latent_size));
    }
    weights.semantic_input_proj = binding::conv1d_from_named_source(
        store,
        source,
        weight_binding.semantic_input_projection_weight,
        std::nullopt,
        storage_type);
    weights.acoustic_input_proj = binding::conv1d_from_named_source(
        store,
        source,
        weight_binding.acoustic_input_projection_weight,
        std::nullopt,
        storage_type);
    weights.semantic_output_proj = binding::conv1d_from_named_source(
        store,
        source,
        weight_binding.semantic_output_projection_weight,
        std::nullopt,
        storage_type);
    weights.acoustic_output_proj = binding::conv1d_from_named_source(
        store,
        source,
        weight_binding.acoustic_output_projection_weight,
        std::nullopt,
        storage_type);
}

void quantize_frame(std::vector<float> residual, const std::vector<MimiCodecCodebookWeights> & codebooks,
                    size_t count, std::vector<int32_t> & codes) {
    const size_t width = residual.size();
    for (size_t q = 0; q < count; ++q) {
        const auto & table = codebooks.at(q).host_embedding;
        size_t best = 0;
        float best_dist = std::numeric_limits<float>::infinity();
        for (size_t offset = 0; offset < table.size(); offset += width) {
            float dist = 0.0F;
            for (size_t dim = 0; dim < width; ++dim) {
                const float delta = residual[dim] - table[offset + dim];
                dist += delta * delta;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best = offset;
            }
        }
        codes.push_back(static_cast<int32_t>(best / width));
        for (size_t dim = 0; dim < width; ++dim) residual[dim] -= table[best + dim];
    }
}

void load_decoder_weights(
    MimiCodecDecoderWeights & weights,
    core::BackendWeightStore & store,
    const assets::TensorSource & source,
    const MimiCodecConfig & config,
    const MimiCodecWeightBinding & weight_binding,
    assets::TensorStorageType storage_type) {
    weights.transformer_layers.reserve(static_cast<size_t>(config.transformer_layers));
    for (int64_t layer = 0; layer < config.transformer_layers; ++layer) {
        weights.transformer_layers.push_back(load_transformer_layer(
            store,
            source,
            weight_binding.decoder_transformer_layer_prefix + std::to_string(layer) + ".",
            storage_type,
            config.hidden_size));
    }
    const auto taps = 2 * config.downsample_stride;
    auto upsample_weight = source.require_f32(
        weight_binding.decoder_upsample_weight,
        {config.hidden_size, 1, taps});
    for (int64_t channel = 0; channel < config.hidden_size; ++channel) {
        auto * kernel = upsample_weight.data() + static_cast<size_t>(channel) * taps;
        std::reverse(kernel, kernel + taps);
    }
    weights.upsample_conv = {
        store.make_from_f32(
            core::TensorShape::from_dims({config.hidden_size, 1, 1, taps}),
            storage_type,
            upsample_weight),
        std::nullopt,
    };
    weights.seanet.input_projection = binding::conv1d_from_named_source(
        store,
        source,
        weight_binding.decoder_input_projection_weight,
        weight_binding.decoder_input_projection_bias,
        storage_type);
    if (weight_binding.decoder_upsample_weight_names.size() != weight_binding.decoder_upsample_bias_names.size() ||
        weight_binding.decoder_upsample_weight_names.size() != weight_binding.decoder_residual_prefixes.size()) {
        throw std::runtime_error("Mimi codec decoder stage binding size mismatch");
    }
    weights.seanet.stages.reserve(weight_binding.decoder_upsample_weight_names.size());
    for (size_t stage = 0; stage < weight_binding.decoder_upsample_weight_names.size(); ++stage) {
        SEANetDecoderStageWeights stage_weights;
        stage_weights.upsample = binding::conv_transpose1d_from_named_source(
            store,
            source,
            weight_binding.decoder_upsample_weight_names[stage],
            weight_binding.decoder_upsample_bias_names[stage],
            storage_type);
        stage_weights.residual_blocks.push_back(load_residual_block(
            store,
            source,
            weight_binding.decoder_residual_prefixes[stage],
            storage_type));
        weights.seanet.stages.push_back(std::move(stage_weights));
    }
    weights.seanet.output_projection = binding::conv1d_from_named_source(
        store,
        source,
        weight_binding.decoder_output_projection_weight,
        weight_binding.decoder_output_projection_bias,
        storage_type);
}

}  // namespace

std::shared_ptr<const MimiCodecWeights> load_mimi_codec_weights(
    const assets::TensorSource & source,
    const MimiCodecConfig & config,
    MimiCodecWeightBinding weight_binding,
    ggml_backend_t backend,
    core::BackendType backend_type,
    size_t context_bytes,
    assets::TensorStorageType storage_type) {
    auto weights = std::make_shared<MimiCodecWeights>();
    weights->store = std::make_shared<core::BackendWeightStore>(
        backend,
        backend_type,
        "MimiCodec.weights",
        context_bytes);
    load_encoder_weights(weights->encoder, *weights->store, source, config, weight_binding, storage_type);
    load_quantizer_weights(weights->quantizer, *weights->store, source, config, weight_binding, storage_type);
    load_decoder_weights(weights->decoder, *weights->store, source, config, weight_binding, storage_type);
    weights->store->upload();
    return weights;
}

MimiCodecComponent MimiCodecComponent::load_from_tensor_source(
    std::shared_ptr<const assets::TensorSource> source,
    MimiCodecConfig config,
    MimiCodecWeightBinding weight_binding,
    ggml_backend_t backend,
    core::BackendType backend_type,
    size_t context_bytes,
    assets::TensorStorageType storage_type) {
    if (source == nullptr) {
        throw std::runtime_error("MimiCodecComponent requires a tensor source");
    }
    auto weights = load_mimi_codec_weights(
        *source,
        config,
        std::move(weight_binding),
        backend,
        backend_type,
        context_bytes,
        storage_type);
    return MimiCodecComponent(std::move(config), std::move(weights));
}

MimiCodecComponent::MimiCodecComponent(
    MimiCodecConfig config,
    std::shared_ptr<const MimiCodecWeights> weights)
    : config_(std::move(config)),
      weights_(std::move(weights)) {
    if (weights_ == nullptr) {
        throw std::runtime_error("MimiCodecComponent requires loaded weights");
    }
}

const MimiCodecConfig & MimiCodecComponent::config() const noexcept {
    return config_;
}

const std::shared_ptr<const MimiCodecWeights> & MimiCodecComponent::weights() const noexcept {
    return weights_;
}

MimiCodecEncoderWeights load_mimi_encoder_weights(core::BackendWeightStore & store,
    const assets::TensorSource & source, int64_t stages, int64_t layers,
    assets::TensorStorageType matrix, assets::TensorStorageType conv) {
    MimiCodecEncoderWeights w;
    const auto bind = [&](const std::string & path) {
        const auto name = "mimi.encoder.model." + path + ".conv";
        return binding::conv1d_from_named_source(store, source, name + ".weight", name + ".bias", conv);
    };
    w.input_projection = bind("0");
    for (int64_t i = 0; i < stages; ++i) {
        const auto block = std::to_string(3 * i + 1) + ".block.";
        w.residual_blocks.push_back({bind(block + "1"), bind(block + "3")});
        w.downsample_layers.push_back(bind(std::to_string(3 * i + 3)));
    }
    w.output_projection = bind(std::to_string(3 * stages + 2));
    for (int64_t i = 0; i < layers; ++i) {
        const auto p = "mimi.encoder_transformer.transformer.layers." + std::to_string(i) + ".";
        modules::TransformerEncoderBlockWeights layer;
        layer.norm1 = binding::norm_from_named_source(store, source, p + "norm1.weight", p + "norm1.bias");
        layer.self_attention.qkv_weight = binding::tensor_from_named_source(store, source, p + "self_attn.in_proj.weight", matrix);
        layer.self_attention.out_weight = binding::tensor_from_named_source(store, source, p + "self_attn.out_proj.weight", matrix);
        layer.layer_scale1 = binding::optional_layer_scale_from_named_source(store, source, p + "layer_scale_1.scale");
        layer.norm2 = binding::norm_from_named_source(store, source, p + "norm2.weight", p + "norm2.bias");
        layer.feed_forward = {
            binding::tensor_from_named_source(store, source, p + "linear1.weight", matrix), std::nullopt,
            binding::tensor_from_named_source(store, source, p + "linear2.weight", matrix), std::nullopt};
        layer.layer_scale2 = binding::optional_layer_scale_from_named_source(store, source, p + "layer_scale_2.scale");
        w.transformer_layers.push_back(std::move(layer));
    }
    w.downsample_conv = {binding::tensor_from_named_source(store, source, "mimi.downsample.conv.conv.weight", conv),
                         std::nullopt};
    return w;
}

namespace {
using core::TensorValue;
using core::TensorShape;

struct EncoderGraph {
    core::PreparedGraph graph;
    TensorValue input, output, acoustic, history_index;
    mimi::RingAttention ring;
    std::vector<std::pair<TensorValue, TensorValue>> updates;

    // Whole prompts use causal padding. Streaming blocks retain exactly the
    // input suffix needed by each convolution, including the residual path.
    TensorValue conv(core::ModuleBuildContext & ctx, TensorValue x, const modules::Conv1dWeights & w,
                     int stride, bool replicate = false) {
        const auto & d = w.weight.shape.dims;
        if (!history_index.valid()) {
            const auto pad = replicate ? modules::StreamingPadMode::Replicate : modules::StreamingPadMode::Constant;
            return modules::StreamingConv1dModule({d[1], d[0], d[2], stride, 1, w.bias.has_value(), pad}).build(ctx, x, w);
        }
        const int64_t length = d[2] - stride;
        if (length > 0) {
            const auto shape = TensorShape::from_dims({1, d[1], length});
            auto previous = core::make_tensor(graph.persistent_build_context(), GGML_TYPE_F32, shape);
            auto prefix = previous;
            if (replicate) {
                // The first block uses the first sample, subsequent blocks use history.
                auto first = modules::RepeatModule({shape}).build(ctx, modules::SliceModule({2, 0, 1}).build(ctx, x));
                auto choices = modules::ConcatModule({0}).build(ctx, first, previous);
                auto flat = core::reshape_tensor(ctx, choices, TensorShape::from_dims({2, d[1] * length}));
                auto selected = modules::EmbeddingModule({2, d[1] * length}).build(ctx, history_index, flat);
                prefix = core::reshape_tensor(ctx, selected, shape);
            }
            auto frames = x.shape.dims[2];
            x = modules::ConcatModule({2}).build(ctx, prefix, x);
            updates.emplace_back(previous, modules::SliceModule({2, frames, length}).build(ctx, x));
        }
        return modules::Conv1dModule({d[1], d[0], d[2], stride, 0, 1, w.bias.has_value()}).build(ctx, x, w);
    }

    EncoderGraph(const core::ExecutionContext & execution, const MimiEncoderConfig & c,
        const MimiCodecEncoderWeights & w, const TensorValue & projection, const MimiCodecQuantizerWeights * rvq,
        size_t arena, int64_t samples)
        : graph(execution, {"mimi.encoder", arena, 32768, rvq ?
            (8 + 3 * c.stage_strides.size() + 2 * w.transformer_layers.size()) * ggml_tensor_overhead() : 0}) {
        auto & ctx = graph.build_context();
        if (rvq) history_index = core::make_tensor(graph.persistent_build_context(), GGML_TYPE_I32, TensorShape::from_dims({1}));
        input = core::make_tensor(ctx, GGML_TYPE_F32, TensorShape::from_dims({1, 1, samples}));
        ggml_set_input(input.tensor);
        auto x = conv(ctx, input, w.input_projection, 1);
        const modules::EluModule elu;
        for (size_t i = 0; i < c.stage_strides.size(); ++i) {
            const auto & block = w.residual_blocks.at(i);
            auto y = conv(ctx, elu.build(ctx, x), block.conv1, 1);
            y = conv(ctx, elu.build(ctx, y), block.conv2, 1);
            x = modules::ResidualAddModule().build(ctx, x, y);
            x = conv(ctx, elu.build(ctx, x), w.downsample_layers.at(i), c.stage_strides[i]);
        }
        x = conv(ctx, elu.build(ctx, x), w.output_projection, 1);
        const auto hidden = x.shape.dims[1], frames = x.shape.dims[2];
        TensorValue positions, mask;
        if (rvq) {
            x = ring.build(graph, x, w.transformer_layers, c.num_heads, c.intermediate_size, c.context);
        } else {
            positions = core::make_tensor(ctx, GGML_TYPE_I32, TensorShape::from_dims({frames}));
            mask = core::make_tensor(ctx, GGML_TYPE_F32, TensorShape::from_dims({1, 1, frames, frames}));
            for (auto * t : {positions.tensor, mask.tensor}) {
                ggml_set_input(t);
                ggml_set_output(t);
            }
            x = modules::TransposeModule({{0, 2, 1, 3}, 3}).build(ctx, x);
            modules::TransformerEncoderBlockConfig tc{hidden, c.num_heads, c.intermediate_size, 1.e-5F, false};
            tc.gelu_approximation = c.gelu_approximation;
            const modules::StreamingTransformerEncoderBlockModule transformer(tc);
            for (const auto & layer : w.transformer_layers)
                x = transformer.build(ctx, x, positions, mimi::bind_layer(ctx, layer, hidden),
                                      std::nullopt, std::nullopt, mask).output;
            x = modules::TransposeModule({{0, 2, 1, 3}, 3}).build(ctx, x);
        }
        x = conv(ctx, x, w.downsample_conv, c.downsample_stride, true);
        x = modules::TransposeModule({{0, 2, 1, 3}, 3}).build(ctx, x);
        if (rvq) {
            x = core::reshape_tensor(ctx, x, TensorShape::from_dims({1, hidden}));
            const auto project = [&](const modules::Conv1dWeights & weight) {
                const auto dim = weight.weight.shape.dims[0];
                auto matrix = core::reshape_tensor(ctx, weight.weight, TensorShape::from_dims({dim, hidden}));
                return modules::LinearModule({hidden, dim, weight.bias.has_value(), GGML_PREC_F32})
                    .build(ctx, x, {matrix, weight.bias});
            };
            output = project(rvq->semantic_input_proj);
            acoustic = project(rvq->acoustic_input_proj);
        } else {
            output = modules::LinearModule({x.shape.dims[2], projection.shape.dims[0], false})
                .build(ctx, x, {projection, std::nullopt});
        }
        ggml_set_output(output.tensor);
        ggml_build_forward_expand(graph.graph(), output.tensor);
        if (rvq) {
            ggml_set_output(acoustic.tensor);
            ggml_build_forward_expand(graph.graph(), acoustic.tensor);
            for (auto * update : ring.updates) ggml_build_forward_expand(graph.graph(), update);
            for (const auto & u : updates)
                ggml_build_forward_expand(graph.graph(), ggml_cpy(ctx.ggml, u.second.tensor, u.first.tensor));
            graph.allocate_persistent();
        }
        graph.allocate();
        if (rvq) graph.clear_persistent();
        else {
            std::vector<int32_t> offsets(frames);
            std::iota(offsets.begin(), offsets.end(), 0);
            core::write_tensor_i32(positions, offsets);
            std::vector<float> bias(frames * frames, -INFINITY);
            for (int64_t q = 0; q < frames; ++q) {
                const auto first = std::max<int64_t>(0, q + 1 - c.context);
                std::fill(bias.begin() + q * frames + first, bias.begin() + q * frames + q + 1, 0.f);
            }
            core::write_tensor_f32(mask, bias);
        }
    }
};
} // namespace

struct MimiEncoderRuntime::Impl {
    const core::ExecutionContext & execution;
    MimiEncoderConfig config;
    MimiCodecEncoderWeights weights;
    core::TensorValue projection;
    size_t arena;
    std::shared_ptr<const MimiCodecWeights> codec;
    MimiCodecConfig format;
    int64_t frame_samples;
    std::unique_ptr<EncoderGraph> offline, streaming;
    std::vector<float> partial;

    Impl(const core::ExecutionContext & e, MimiEncoderConfig c, MimiCodecEncoderWeights w,
         TensorValue p, size_t bytes) : execution(e), config(std::move(c)), weights(std::move(w)),
         projection(p), arena(bytes), frame_samples(config.downsample_stride) {
        for (auto stride : config.stage_strides) frame_samples *= stride;
    }

    std::vector<int32_t> encode_frames(const float * samples, int64_t count, bool stream) {
        auto & cached = stream ? streaming : offline;
        if (!cached) cached = std::make_unique<EncoderGraph>(execution, config, weights, projection,
            &codec->quantizer, arena, frame_samples);
        auto & g = *cached;
        if (!stream) {
            g.graph.clear_persistent();
            g.ring.end = 0;
        }
        std::vector<int32_t> codes;
        codes.reserve(count * format.codebooks);
        for (int64_t t = 0; t < count; ++t) {
            ggml_backend_tensor_set(g.input.tensor, samples + t * frame_samples, 0, frame_samples * sizeof(float));
            g.ring.prepare();
            core::write_tensor_i32(g.history_index, {g.ring.end ? 1 : 0});
            g.graph.compute();
            g.ring.end += g.ring.frames;
            quantize_frame(core::read_tensor_f32(g.output.tensor), codec->quantizer.semantic_codebooks, 1, codes);
            quantize_frame(core::read_tensor_f32(g.acoustic.tensor), codec->quantizer.acoustic_codebooks,
                           format.codebooks - 1, codes);
        }
        return codes;
    }
};

MimiEncoderRuntime::MimiEncoderRuntime(const core::ExecutionContext & execution, MimiEncoderConfig config,
    MimiCodecEncoderWeights weights, TensorValue projection, size_t arena)
    : impl_(std::make_unique<Impl>(execution, std::move(config), std::move(weights), projection, arena)) {}

MimiEncoderRuntime::MimiEncoderRuntime(const core::ExecutionContext & execution,
    std::shared_ptr<const MimiCodecWeights> weights, const MimiCodecConfig & config, size_t arena)
    : MimiEncoderRuntime(execution, {config.num_heads, config.intermediate_size, config.context,
          config.stage_strides, config.downsample_stride}, weights->encoder, {}, arena) {
    impl_->codec = std::move(weights);
    impl_->format = config;
}

MimiEncoderRuntime::~MimiEncoderRuntime() = default;

std::vector<float> MimiEncoderRuntime::encode_prompt(const std::vector<float> & mono) {
    auto & r = *impl_;
    if (r.codec || mono.empty()) throw std::invalid_argument("Mimi prompt encoder requires continuous input");
    if (!r.offline || r.offline->input.shape.dims[2] != static_cast<int64_t>(mono.size())) {
        r.offline.reset();
        r.offline = std::make_unique<EncoderGraph>(r.execution, r.config, r.weights, r.projection, nullptr, r.arena, mono.size());
    }
    core::write_tensor_f32(r.offline->input, mono);
    r.offline->graph.compute();
    return core::read_tensor_f32(r.offline->output.tensor);
}

std::vector<int32_t> MimiEncoderRuntime::encode(const runtime::AudioBuffer & audio) {
    auto & r = *impl_;
    if (!r.codec) throw std::logic_error("Mimi code encoding requires quantizer weights");
    auto mono = audio::convert_interleaved_audio_to_mono_linear_resampled(
        audio.samples, audio.sample_rate, audio.channels, r.format.sample_rate);
    if (mono.empty()) throw std::runtime_error("Mimi codec encoder received empty audio");
    const auto frames = (mono.size() + r.frame_samples - 1) / r.frame_samples;
    mono.resize(frames * r.frame_samples, 0.f);
    return r.encode_frames(mono.data(), frames, false);
}

void MimiEncoderRuntime::reset_streaming() {
    impl_->partial.clear();
    if (impl_->streaming) {
        impl_->streaming->graph.clear_persistent();
        impl_->streaming->ring.end = 0;
    }
}

void MimiEncoderRuntime::clear_runtime_cache() {
    impl_->offline.reset();
    impl_->streaming.reset();
    impl_->partial.clear();
}

std::vector<int32_t> MimiEncoderRuntime::encode_streaming(const runtime::AudioBuffer & audio, bool flush) {
    auto & r = *impl_;
    if (!r.codec) throw std::logic_error("Mimi code encoding requires quantizer weights");
    if (audio.sample_rate <= 0 || audio.channels <= 0)
        throw std::runtime_error("Mimi codec streaming encoder received invalid audio format");
    auto mono = audio::convert_interleaved_audio_to_mono_linear_resampled(
        audio.samples, audio.sample_rate, audio.channels, r.format.sample_rate);
    r.partial.insert(r.partial.end(), mono.begin(), mono.end());
    if (flush && r.partial.size() % r.frame_samples)
        r.partial.resize(r.partial.size() + r.frame_samples - r.partial.size() % r.frame_samples, 0.f);
    const auto frames = r.partial.size() / r.frame_samples;
    if (!frames) return {};
    auto result = r.encode_frames(r.partial.data(), frames, true);
    r.partial.erase(r.partial.begin(), r.partial.begin() + frames * r.frame_samples);
    return result;
}
} // namespace engine::codecs
