#include "engine/framework/codecs/qwen3_audio_tokenizer_runtime.h"

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/audio/conversion.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/constant_tensor_cache.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/attention/scaled_dot_product_attention.h"
#include "engine/framework/modules/conditioning_modules.h"
#include "engine/framework/modules/conv_modules.h"
#include "engine/framework/modules/feed_forward_modules.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/positional_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/streaming_conv_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/transformers/causal_decoder.h"
#include "engine/framework/modules/weight_binding.h"

#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <chrono>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace engine::codecs {

Qwen3AudioTokenizerEncoderConfig parse_qwen3_audio_tokenizer_encoder_config(const io::json::Value & root) {
    namespace json = io::json;
    const auto & encoder = root.require("encoder_config");
    Qwen3AudioTokenizerEncoderConfig config;
    config.sample_rate = json::require_i64(encoder, "sampling_rate");
    config.filters = json::require_i64(encoder, "num_filters");
    config.kernel_size = json::require_i64(encoder, "kernel_size");
    config.last_kernel_size = json::require_i64(encoder, "last_kernel_size");
    config.residual_kernel_size = json::require_i64(encoder, "residual_kernel_size");
    config.compress = json::require_i64(encoder, "compress");
    config.strides = json::require_i64_array(encoder, "upsampling_ratios");
    std::reverse(config.strides.begin(), config.strides.end());
    config.hidden_size = json::require_i64(encoder, "hidden_size");
    config.intermediate_size = json::require_i64(encoder, "intermediate_size");
    config.num_layers = json::require_i64(encoder, "num_hidden_layers");
    config.num_heads = json::require_i64(encoder, "num_attention_heads");
    config.norm_eps = json::optional_f32(encoder, "norm_eps", config.norm_eps);
    config.codebook_dim = json::require_i64(encoder, "codebook_dim");
    config.codebook_size = json::require_i64(encoder, "codebook_size");
    config.active_quantizers = json::require_i64(root.require("decoder_config"), "num_quantizers");
    return config;
}

namespace {

using Clock = std::chrono::steady_clock;
namespace binding = modules::binding;

constexpr float kCodebookEps = 1.0e-5F;

struct ConvWeights {
    modules::Conv1dWeights data;
    int stride;
    modules::StreamingPadMode pad_mode;
};

struct ResBlockWeights {
    ConvWeights conv1;
    ConvWeights conv2;
};

struct TransformerLayerWeights {
    modules::AttentionWeights attention;
    modules::FeedForwardWeights mlp;
    assets::TensorDataF32 norm1_weight;
    assets::TensorDataF32 norm1_bias;
    assets::TensorDataF32 norm2_weight;
    assets::TensorDataF32 norm2_bias;
    assets::TensorDataF32 scale1;
    assets::TensorDataF32 scale2;
};

struct CodebookWeights {
    std::vector<float> cluster_usage;
    std::vector<float> embedding_sum;
};

}  // namespace

struct Qwen3SpeechTokenizerEncoderWeights {
    Qwen3AudioTokenizerEncoderConfig config;
    std::shared_ptr<core::BackendWeightStore> store;
    std::vector<ConvWeights> encoder_convs;
    std::vector<ResBlockWeights> residual_blocks;
    std::vector<TransformerLayerWeights> transformer_layers;
    ConvWeights downsample;
    ConvWeights semantic_projection;
    ConvWeights acoustic_projection;
    std::vector<CodebookWeights> semantic_codebooks;
    std::vector<CodebookWeights> acoustic_codebooks;
};

namespace {

core::TensorValue reshape_heads(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    int64_t heads,
    int64_t head_dim) {
    return core::reshape_tensor(
        ctx,
        core::ensure_backend_addressable_layout(ctx, input),
        core::TensorShape::from_dims({input.shape.dims[0], input.shape.dims[1], heads, head_dim}));
}

core::TensorValue speech_conv(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    const ConvWeights & conv) {
    const auto & dims = conv.data.weight.shape.dims;
    const int64_t left_pad = dims[2] - conv.stride;
    const int64_t right_pad = (conv.stride - (input.shape.dims[2] % conv.stride)) % conv.stride;
    return modules::StreamingConv1dModule({
        dims[1], dims[0], dims[2], conv.stride, 1, conv.data.bias.has_value(), conv.pad_mode,
        modules::StreamingConv1dPaddingMode::Explicit, left_pad, right_pad,
    }).build(ctx, input, conv.data);
}

core::TensorValue speech_residual_block(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    const ResBlockWeights & block) {
    auto x = modules::EluModule{}.build(ctx, input);
    x = speech_conv(ctx, x, block.conv1);
    x = modules::EluModule{}.build(ctx, x);
    x = speech_conv(ctx, x, block.conv2);
    return modules::AddModule{}.build(ctx, input, x);
}

core::TensorValue mimi_self_attention(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    const core::TensorValue & positions,
    const modules::AttentionWeights & weights,
    const Qwen3AudioTokenizerEncoderConfig & config,
    bool flash_attention,
    const std::optional<core::TensorValue> & attention_mask) {
    const auto heads = config.num_heads;
    const auto head_dim = config.hidden_size / heads;
    const modules::LinearModule projection(binding::linear_config(config.hidden_size, config.hidden_size, false));
    auto q = projection.build(ctx, input, {weights.q_weight, weights.q_bias});
    auto k = projection.build(ctx, input, {weights.k_weight, weights.k_bias});
    auto v = projection.build(ctx, input, {weights.v_weight, weights.v_bias});
    q = modules::RoPEModule({head_dim, GGML_ROPE_TYPE_NEOX}).build(ctx, reshape_heads(ctx, q, heads, head_dim), positions);
    k = modules::RoPEModule({head_dim, GGML_ROPE_TYPE_NEOX}).build(ctx, reshape_heads(ctx, k, heads, head_dim), positions);
    v = reshape_heads(ctx, v, heads, head_dim);
    auto q_heads = modules::TransposeModule({{0, 2, 1, 3}, q.shape.rank}).build(ctx, q);
    auto k_heads = modules::TransposeModule({{0, 2, 1, 3}, k.shape.rank}).build(ctx, k);
    auto v_heads = modules::TransposeModule({{0, 2, 1, 3}, v.shape.rank}).build(ctx, v);
    auto context = modules::ScaledDotProductAttentionModule({
        head_dim,
        flash_attention
            ? modules::ScaledDotProductAttentionLowering::Flash
            : modules::ScaledDotProductAttentionLowering::Explicit,
        GGML_PREC_F32,
        modules::AttentionCausality::Causal,
    }).build(ctx, q_heads, k_heads, v_heads, attention_mask);
    context = core::ensure_backend_addressable_layout(ctx, context);
    context = core::reshape_tensor(ctx, context, core::TensorShape::from_dims({input.shape.dims[0], input.shape.dims[1], config.hidden_size}));
    return projection.build(ctx, context, {weights.out_weight, weights.out_bias});
}

core::TensorValue transformer_block(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    const core::TensorValue & positions,
    const TransformerLayerWeights & weights,
    const Qwen3AudioTokenizerEncoderConfig & config,
    core::ConstantTensorCache & constants,
    bool flash_attention,
    const std::optional<core::TensorValue> & attention_mask) {
    const modules::LayerNormModule norm({config.hidden_size, config.norm_eps, true, true});
    auto x = norm.build(ctx, input, binding::norm_data(constants, weights.norm1_weight, weights.norm1_bias));
    auto attn_out = modules::LayerScaleModule{}.build(
        ctx,
        mimi_self_attention(ctx, x, positions, weights.attention, config, flash_attention, attention_mask),
        binding::layer_scale_data(constants, weights.scale1));
    x = modules::AddModule{}.build(ctx, input, attn_out);
    auto y = norm.build(ctx, x, binding::norm_data(constants, weights.norm2_weight, weights.norm2_bias));
    y = modules::FeedForwardModule({config.hidden_size, config.intermediate_size, false,
        modules::GeluApproximation::ExactErf}).build(ctx, y, weights.mlp);
    y = modules::LayerScaleModule{}.build(ctx, y, binding::layer_scale_data(constants, weights.scale2));
    return modules::AddModule{}.build(ctx, x, y);
}

std::vector<float> codebook_embedding(const CodebookWeights & weights, const Qwen3AudioTokenizerEncoderConfig & config) {
    if (static_cast<int64_t>(weights.cluster_usage.size()) != config.codebook_size ||
        static_cast<int64_t>(weights.embedding_sum.size()) != config.codebook_size * config.codebook_dim) {
        throw std::runtime_error("Qwen3 speech tokenizer codebook has invalid shape");
    }
    std::vector<float> embedding(weights.embedding_sum.size(), 0.0F);
    for (int64_t code = 0; code < config.codebook_size; ++code) {
        const float denom = std::max(weights.cluster_usage[static_cast<size_t>(code)], kCodebookEps);
        for (int64_t dim = 0; dim < config.codebook_dim; ++dim) {
            const size_t offset = static_cast<size_t>(code * config.codebook_dim + dim);
            embedding[offset] = weights.embedding_sum[offset] / denom;
        }
    }
    return embedding;
}

int32_t nearest_code(const std::vector<float> & residual, const std::vector<float> & embedding,
                     const Qwen3AudioTokenizerEncoderConfig & config) {
    int32_t best = 0;
    float best_distance = std::numeric_limits<float>::infinity();
    for (int64_t code = 0; code < config.codebook_size; ++code) {
        float distance = 0.0F;
        for (int64_t dim = 0; dim < config.codebook_dim; ++dim) {
            const float diff =
                residual[static_cast<size_t>(dim)] - embedding[static_cast<size_t>(code * config.codebook_dim + dim)];
            distance += diff * diff;
        }
        if (distance < best_distance) {
            best_distance = distance;
            best = static_cast<int32_t>(code);
        }
    }
    return best;
}

std::vector<int32_t> quantize_projected(
    const std::vector<float> & semantic,
    const std::vector<float> & acoustic,
    int64_t frames,
    const Qwen3SpeechTokenizerEncoderWeights & weights) {
    const auto & config = weights.config;
    std::vector<std::vector<float>> semantic_embeddings;
    std::vector<std::vector<float>> acoustic_embeddings;
    semantic_embeddings.reserve(weights.semantic_codebooks.size());
    acoustic_embeddings.reserve(weights.acoustic_codebooks.size());
    for (const auto & codebook : weights.semantic_codebooks) {
        semantic_embeddings.push_back(codebook_embedding(codebook, config));
    }
    for (const auto & codebook : weights.acoustic_codebooks) {
        acoustic_embeddings.push_back(codebook_embedding(codebook, config));
    }

    if (semantic_embeddings.empty() || static_cast<int64_t>(acoustic_embeddings.size()) < config.active_quantizers - 1) {
        throw std::runtime_error("Qwen3 speech tokenizer has insufficient quantizer codebooks");
    }
    if (static_cast<int64_t>(semantic.size()) != config.codebook_dim * frames ||
        static_cast<int64_t>(acoustic.size()) != config.codebook_dim * frames) {
        throw std::runtime_error("Qwen3 speech tokenizer projected tensor size mismatch");
    }

    std::vector<int32_t> codes(static_cast<size_t>(frames * config.active_quantizers), 0);
    std::vector<float> residual(static_cast<size_t>(config.codebook_dim), 0.0F);
    for (int64_t frame = 0; frame < frames; ++frame) {
        for (int64_t dim = 0; dim < config.codebook_dim; ++dim) {
            residual[static_cast<size_t>(dim)] = semantic[static_cast<size_t>(dim * frames + frame)];
        }
        const int32_t semantic_code = nearest_code(residual, semantic_embeddings[0], config);
        codes[static_cast<size_t>(frame * config.active_quantizers)] = semantic_code;

        for (int64_t dim = 0; dim < config.codebook_dim; ++dim) {
            residual[static_cast<size_t>(dim)] = acoustic[static_cast<size_t>(dim * frames + frame)];
        }
        for (int64_t group = 1; group < config.active_quantizers; ++group) {
            const auto & embedding = acoustic_embeddings[static_cast<size_t>(group - 1)];
            const int32_t code = nearest_code(residual, embedding, config);
            codes[static_cast<size_t>(frame * config.active_quantizers + group)] = code;
            for (int64_t dim = 0; dim < config.codebook_dim; ++dim) {
                residual[static_cast<size_t>(dim)] -= embedding[static_cast<size_t>(code * config.codebook_dim + dim)];
            }
        }
    }
    return codes;
}

std::shared_ptr<const Qwen3SpeechTokenizerEncoderWeights> load_weights(
    const assets::TensorSource & source,
    ggml_backend_t backend,
    core::BackendType backend_type,
    assets::TensorStorageType linear_weight_storage_type,
    assets::TensorStorageType conv_weight_storage_type,
    const Qwen3AudioTokenizerEncoderConfig & config) {
    auto weights = std::make_shared<Qwen3SpeechTokenizerEncoderWeights>();
    weights->store = std::make_shared<core::BackendWeightStore>(
        backend,
        backend_type,
        "qwen3_tts.speech_tokenizer_encoder.weights",
        32ull * 1024ull * 1024ull);

    weights->config = config;
    auto & store = *weights->store;
    const auto hidden = config.hidden_size;
    const auto conv = [&](const std::string & name, int64_t out, int64_t in, int64_t kernel,
                          int stride = 1, bool bias = true, modules::StreamingPadMode pad = modules::StreamingPadMode::Constant) {
        return ConvWeights{binding::conv1d_from_source(store, source, name, conv_weight_storage_type,
                                                       out, in, kernel, bias), stride, pad};
    };
    const auto layer_name = [](size_t index) { return "encoder.encoder.layers." + std::to_string(index); };
    auto channels = config.filters;
    weights->encoder_convs.push_back(conv(layer_name(0) + ".conv", channels, 1, config.kernel_size));
    for (size_t i = 0; i < config.strides.size(); ++i) {
        const auto stride = config.strides[i];
        weights->encoder_convs.push_back(conv(layer_name(3 * i + 3) + ".conv", channels * 2, channels, 2 * stride, stride));
        channels *= 2;
    }
    weights->encoder_convs.push_back(conv(layer_name(3 * config.strides.size() + 2) + ".conv",
                                          hidden, channels, config.last_kernel_size));
    channels = config.filters;
    for (size_t i = 0; i < config.strides.size(); ++i) {
        const auto prefix = layer_name(3 * i + 1) + ".block.";
        const auto compressed = channels / config.compress;
        weights->residual_blocks.push_back({
            conv(prefix + "1.conv", compressed, channels, config.residual_kernel_size),
            conv(prefix + "3.conv", channels, compressed, 1)});
        channels *= 2;
    }

    for (int64_t layer = 0; layer < config.num_layers; ++layer) {
        const std::string prefix = "encoder.encoder_transformer.layers." + std::to_string(layer);
        TransformerLayerWeights block;
        const auto attn = prefix + ".self_attn.";
        block.attention = binding::attention_from_source(store, source, attn + "q_proj", attn + "k_proj",
            attn + "v_proj", attn + "o_proj", linear_weight_storage_type, hidden, hidden, hidden, false, false);
        block.mlp = binding::feed_forward_from_source(store, source, prefix + ".mlp.fc1", prefix + ".mlp.fc2",
                                                      linear_weight_storage_type, hidden, config.intermediate_size, false);
        block.norm1_weight = source.require_f32_tensor(prefix + ".input_layernorm.weight", {hidden});
        block.norm1_bias = source.require_f32_tensor(prefix + ".input_layernorm.bias", {hidden});
        block.norm2_weight = source.require_f32_tensor(prefix + ".post_attention_layernorm.weight", {hidden});
        block.norm2_bias = source.require_f32_tensor(prefix + ".post_attention_layernorm.bias", {hidden});
        block.scale1 = source.require_f32_tensor(prefix + ".self_attn_layer_scale.scale", {hidden});
        block.scale2 = source.require_f32_tensor(prefix + ".mlp_layer_scale.scale", {hidden});
        weights->transformer_layers.push_back(std::move(block));
    }

    weights->downsample = conv("encoder.downsample.conv", hidden, hidden, 4, 2, false,
                               modules::StreamingPadMode::Replicate);
    weights->semantic_projection = conv("encoder.quantizer.semantic_residual_vector_quantizer.input_proj",
                                        config.codebook_dim, hidden, 1, 1, false);
    weights->acoustic_projection = conv("encoder.quantizer.acoustic_residual_vector_quantizer.input_proj",
                                        config.codebook_dim, hidden, 1, 1, false);

    CodebookWeights semantic;
    semantic.cluster_usage = source.require_f32(
        "encoder.quantizer.semantic_residual_vector_quantizer.layers.0.codebook.cluster_usage",
        {config.codebook_size});
    semantic.embedding_sum = source.require_f32(
        "encoder.quantizer.semantic_residual_vector_quantizer.layers.0.codebook.embed_sum",
        {config.codebook_size, config.codebook_dim});
    weights->semantic_codebooks.push_back(std::move(semantic));

    for (int64_t layer = 0; layer < config.active_quantizers - 1; ++layer) {
        const std::string prefix =
            "encoder.quantizer.acoustic_residual_vector_quantizer.layers." + std::to_string(layer) + ".codebook.";
        CodebookWeights acoustic;
        acoustic.cluster_usage = source.require_f32(prefix + "cluster_usage", {config.codebook_size});
        acoustic.embedding_sum = source.require_f32(prefix + "embed_sum", {config.codebook_size, config.codebook_dim});
        weights->acoustic_codebooks.push_back(std::move(acoustic));
    }

    weights->store->upload();
    return weights;
}

}  // namespace

class Qwen3SpeechTokenizerEncoderGraph {
public:
    Qwen3SpeechTokenizerEncoderGraph(
        std::shared_ptr<const Qwen3SpeechTokenizerEncoderWeights> weights,
        int64_t sample_capacity,
        core::ExecutionContext & execution_context,
        core::ConstantTensorCache & constants,
        size_t graph_arena_bytes,
        bool flash_attention)
        : weights_(std::move(weights)),
          sample_capacity_(sample_capacity),
          plan_(execution_context, {"qwen3_tts.speech_tokenizer_encoder", graph_arena_bytes, 32768}),
          compute_threads_(std::max(1, execution_context.config().threads)),
          flash_attention_(flash_attention) {
        if (weights_ == nullptr) {
            throw std::runtime_error("Qwen3 speech tokenizer graph requires weights");
        }
        if (sample_capacity_ <= 0) {
            throw std::runtime_error("Qwen3 speech tokenizer graph requires positive sample capacity");
        }
        auto & build_ctx = plan_.build_context();
        auto x = core::make_tensor(build_ctx, GGML_TYPE_F32, core::TensorShape::from_dims({1, 1, sample_capacity_}));
        input_ = x.tensor;

        constants.begin_graph();
        x = speech_conv(build_ctx, x, weights_->encoder_convs[0]);
        for (size_t i = 0; i < weights_->residual_blocks.size(); ++i) {
            x = speech_residual_block(build_ctx, x, weights_->residual_blocks[i]);
            x = modules::EluModule{}.build(build_ctx, x);
            x = speech_conv(build_ctx, x, weights_->encoder_convs[i + 1]);
        }
        x = modules::EluModule{}.build(build_ctx, x);
        x = speech_conv(build_ctx, x, weights_->encoder_convs.back());

        auto seq = modules::TransposeModule({{0, 2, 1, 3}, x.shape.rank}).build(build_ctx, x);
        seq = core::ensure_backend_addressable_layout(build_ctx, seq);
        transformer_frames_ = seq.shape.dims[1];
        positions_ = ggml_new_tensor_1d(build_ctx.ggml, GGML_TYPE_I32, transformer_frames_);
        // Uploaded once: keep these constants alive across cached graph executions.
        ggml_set_input(positions_);
        ggml_set_output(positions_);
        auto positions_value = core::wrap_tensor(positions_, core::TensorShape::from_dims({transformer_frames_}), GGML_TYPE_I32);
        std::optional<core::TensorValue> attention_mask = std::nullopt;
        if (flash_attention_) {
            attention_mask_ = ggml_new_tensor_4d(build_ctx.ggml, GGML_TYPE_F16, transformer_frames_, transformer_frames_, 1, 1);
            ggml_set_input(attention_mask_);
            ggml_set_output(attention_mask_);
            attention_mask = core::wrap_tensor(
                attention_mask_,
                core::TensorShape::from_dims({1, 1, transformer_frames_, transformer_frames_}),
                GGML_TYPE_F16);
        }
        for (const auto & layer : weights_->transformer_layers) {
            seq = transformer_block(build_ctx, seq, positions_value, layer, weights_->config, constants, flash_attention_, attention_mask);
        }
        x = modules::TransposeModule({{0, 2, 1, 3}, seq.shape.rank}).build(build_ctx, seq);
        x = core::ensure_backend_addressable_layout(build_ctx, x);
        x = speech_conv(build_ctx, x, weights_->downsample);
        auto semantic = speech_conv(build_ctx, x, weights_->semantic_projection);
        auto acoustic = speech_conv(build_ctx, x, weights_->acoustic_projection);
        frames_ = semantic.shape.dims[2];
        semantic_output_ = semantic.tensor;
        acoustic_output_ = acoustic.tensor;
        ggml_set_output(semantic_output_);
        ggml_set_output(acoustic_output_);
        ggml_build_forward_expand(plan_.graph(), semantic_output_);
        ggml_build_forward_expand(plan_.graph(), acoustic_output_);
        constants.finish_graph();
        constants.ensure_uploaded();

        plan_.allocate();
        std::vector<int32_t> positions(static_cast<size_t>(transformer_frames_), 0);
        for (int64_t i = 0; i < transformer_frames_; ++i) {
            positions[static_cast<size_t>(i)] = static_cast<int32_t>(i);
        }
        ggml_backend_tensor_set(positions_, positions.data(), 0, positions.size() * sizeof(int32_t));
        if (attention_mask_ != nullptr) {
            auto mask = modules::causal_prefill_mask_values(1, transformer_frames_);
            ggml_backend_tensor_set(attention_mask_, mask.data(), 0, mask.size() * sizeof(ggml_fp16_t));
        }
    }

    bool matches(const Qwen3SpeechTokenizerEncoderWeights & weights, int64_t samples, ggml_backend_t backend, int threads) const {
        return weights_.get() == &weights && sample_capacity_ == samples && plan_.execution().backend() == backend &&
            compute_threads_ == std::max(1, threads);
    }

    std::pair<std::vector<float>, std::vector<float>> run(const std::vector<float> & waveform) {
        if (static_cast<int64_t>(waveform.size()) > sample_capacity_) {
            throw std::runtime_error("Qwen3 speech tokenizer waveform exceeds graph capacity");
        }
        std::vector<float> padded(static_cast<size_t>(sample_capacity_), 0.0F);
        std::copy(waveform.begin(), waveform.end(), padded.begin());
        ggml_backend_tensor_set(input_, padded.data(), 0, padded.size() * sizeof(float));
        plan_.compute();
        ggml_backend_synchronize(plan_.execution().backend());
        std::vector<float> semantic(static_cast<size_t>(weights_->config.codebook_dim * frames_), 0.0F);
        std::vector<float> acoustic(static_cast<size_t>(weights_->config.codebook_dim * frames_), 0.0F);
        ggml_backend_tensor_get(semantic_output_, semantic.data(), 0, semantic.size() * sizeof(float));
        ggml_backend_tensor_get(acoustic_output_, acoustic.data(), 0, acoustic.size() * sizeof(float));
        return {std::move(semantic), std::move(acoustic)};
    }

    int64_t frames() const noexcept {
        return frames_;
    }

private:
    std::shared_ptr<const Qwen3SpeechTokenizerEncoderWeights> weights_;
    int64_t sample_capacity_ = 0;
    int64_t frames_ = 0;
    int64_t transformer_frames_ = 0;
    ggml_tensor * input_ = nullptr;
    ggml_tensor * positions_ = nullptr;
    ggml_tensor * attention_mask_ = nullptr;
    ggml_tensor * semantic_output_ = nullptr;
    ggml_tensor * acoustic_output_ = nullptr;
    core::PreparedGraph plan_;
    int compute_threads_ = 1;
    bool flash_attention_ = false;
};

Qwen3SpeechTokenizerEncoderRuntime::Qwen3SpeechTokenizerEncoderRuntime(
    std::shared_ptr<const assets::TensorSource> source,
    core::ExecutionContext & execution_context,
    size_t graph_arena_bytes,
    assets::TensorStorageType linear_weight_storage_type,
    assets::TensorStorageType conv_weight_storage_type,
    bool flash_attention,
    Qwen3AudioTokenizerEncoderConfig config)
    : execution_context_(&execution_context),
      graph_arena_bytes_(graph_arena_bytes),
      flash_attention_(flash_attention) {
    if (source == nullptr) {
        throw std::runtime_error("Qwen3 speech tokenizer encoder requires a tensor source");
    }
    if (config.compress <= 0 || config.num_heads <= 0 || config.hidden_size % config.num_heads != 0 ||
        config.active_quantizers < 1 || std::any_of(config.strides.begin(), config.strides.end(),
            [](int64_t stride) { return stride <= 0; })) {
        throw std::runtime_error("Invalid Qwen3 speech tokenizer encoder dimensions");
    }
    weights_ = load_weights(
        *source,
        execution_context_->backend(),
        execution_context_->backend_type(),
        linear_weight_storage_type,
        conv_weight_storage_type, config);
    constants_ = std::make_unique<core::ConstantTensorCache>(
        execution_context_->backend(),
        std::max(1, execution_context_->config().threads),
        "qwen3_tts.speech_tokenizer_encoder.constants",
        768ull * 1024ull * 1024ull);
}

Qwen3SpeechTokenizerEncoderRuntime::~Qwen3SpeechTokenizerEncoderRuntime() = default;

void Qwen3SpeechTokenizerEncoderRuntime::release_runtime_graph() {
    graph_.reset();
}

Qwen3SpeechCodes Qwen3SpeechTokenizerEncoderRuntime::encode(const runtime::AudioBuffer & audio) const {
    if (execution_context_ == nullptr) {
        throw std::runtime_error("Qwen3 speech tokenizer execution context is missing");
    }
    if (audio.sample_rate <= 0 || audio.channels <= 0 || audio.samples.empty()) {
        throw std::runtime_error("Qwen3 speech tokenizer requires non-empty reference audio");
    }
    const auto waveform = engine::audio::convert_interleaved_audio_to_mono_linear_resampled(
        audio.samples,
        audio.sample_rate,
        audio.channels,
        static_cast<int>(weights_->config.sample_rate));
    const int64_t sample_capacity = static_cast<int64_t>(waveform.size());
    const int threads = std::max(1, execution_context_->config().threads);
    if (graph_ == nullptr || !graph_->matches(*weights_, sample_capacity, execution_context_->backend(), threads)) {
        const auto build_start = Clock::now();
        graph_.reset();
        graph_ = std::make_unique<Qwen3SpeechTokenizerEncoderGraph>(
            weights_,
            sample_capacity,
            *execution_context_,
            *constants_,
            graph_arena_bytes_,
            flash_attention_);
        debug::timing_log_scalar(
            "qwen3_tts.speech_tokenizer_encoder.graph.build_ms",
            engine::debug::elapsed_ms(build_start, Clock::now()));
    } else {
        debug::timing_log_scalar("qwen3_tts.speech_tokenizer_encoder.graph.build_ms", 0.0);
    }
    auto projected = graph_->run(waveform);
    Qwen3SpeechCodes out;
    out.frames = graph_->frames();
    out.code_groups = weights_->config.active_quantizers;
    out.codes = quantize_projected(projected.first, projected.second, out.frames, *weights_);
    return out;
}

}  // namespace engine::codecs
