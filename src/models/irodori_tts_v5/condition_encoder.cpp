#include "engine/models/irodori_tts_v5/condition_encoder.h"

#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/positional_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/text_encoders/modernbert_runtime.h"
#include "engine/framework/modules/weight_binding.h"
#include "graph.h"

#include <ggml.h>

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace engine::models::irodori_tts_v5 {
namespace {

namespace binding = modules::binding;

constexpr size_t kWeightContextBytes = 32ull * 1024ull * 1024ull;
// Masked attention logits.
constexpr float kMaskedLogit = -1.0e9F;

// PretrainedConditionProjector (residual_mlp): a linear projection of the
// backbone states plus an RMSNorm -> up -> SiLU -> down residual branch.
struct ProjectorWeights {
    modules::LinearWeights projector;
    core::TensorValue residual_norm;
    modules::LinearWeights residual_up;
    modules::LinearWeights residual_down;
};

struct SelfAttentionWeights {
    modules::LinearWeights wq, wk, wv, wo, gate;
    core::TensorValue q_norm, k_norm;
};

struct LatentBlockWeights {
    core::TensorValue attention_norm;
    SelfAttentionWeights attention;
    core::TensorValue mlp_norm;
    modules::LinearWeights mlp_w1, mlp_w2, mlp_w3;
};

// A LatentEncoder: the speaker encoder, or the encoder of the preceding audio.
struct LatentEncoderShape {
    int64_t in_dim = 0;
    int64_t dim = 0;
    int64_t heads = 0;
    int64_t ffn = 0;
    int64_t patch = 1;
};

struct LatentEncoderWeights {
    LatentEncoderShape shape;
    modules::LinearWeights in_proj;
    std::vector<LatentBlockWeights> blocks;
    core::TensorValue norm;
};

int64_t projector_hidden(const IrodoriV5Config & config, int64_t output_dim) {
    return std::max<int64_t>(
        1, static_cast<int64_t>(std::round(static_cast<double>(output_dim) * config.pretrained_projector_hidden_ratio)));
}

ProjectorWeights load_projector(core::BackendWeightStore & store, const assets::TensorSource & source,
                                const std::string & prefix, assets::TensorStorageType storage_type,
                                const IrodoriV5Config & config, int64_t output_dim) {
    const int64_t bert = config.backbone.hidden_size;
    const int64_t hidden = projector_hidden(config, output_dim);
    ProjectorWeights weights;
    weights.projector = binding::linear_from_source(store, source, prefix + ".projector", storage_type, output_dim,
                                                    bert, true);
    weights.residual_norm = store.load_f32_tensor(source, prefix + ".residual_norm.weight", {bert});
    weights.residual_up = binding::linear_from_source(store, source, prefix + ".residual_up", storage_type, hidden,
                                                      bert, true);
    weights.residual_down = binding::linear_from_source(store, source, prefix + ".residual_down", storage_type,
                                                        output_dim, hidden, true);
    return weights;
}

LatentEncoderWeights load_latent_encoder(core::BackendWeightStore & store, const assets::TensorSource & source,
                                         const std::string & encoder, const std::string & norm,
                                         assets::TensorStorageType storage_type, int64_t dim, int64_t heads,
                                         double mlp_ratio, int64_t latent_dim, int64_t patch, int64_t layers) {
    LatentEncoderWeights weights;
    weights.shape = {latent_dim * patch, dim, heads,
                     static_cast<int64_t>(static_cast<double>(dim) * mlp_ratio), patch};
    const int64_t ffn = weights.shape.ffn;
    const int64_t head_dim = dim / heads;
    weights.in_proj = binding::linear_from_source(store, source, encoder + ".in_proj", storage_type, dim,
                                                  weights.shape.in_dim, true);
    for (int64_t layer = 0; layer < layers; ++layer) {
        const std::string prefix = encoder + ".blocks." + std::to_string(layer);
        LatentBlockWeights block;
        block.attention_norm = store.load_f32_tensor(source, prefix + ".attention_norm.weight", {dim});
        for (auto [target, name] : {std::pair{&block.attention.wq, "wq"}, {&block.attention.wk, "wk"},
                                    {&block.attention.wv, "wv"}, {&block.attention.wo, "wo"},
                                    {&block.attention.gate, "gate"}}) {
            *target = binding::linear_from_source(store, source, prefix + ".attention." + name, storage_type, dim,
                                                  dim, false);
        }
        block.attention.q_norm = store.load_f32_tensor(source, prefix + ".attention.q_norm.weight", {heads, head_dim});
        block.attention.k_norm = store.load_f32_tensor(source, prefix + ".attention.k_norm.weight", {heads, head_dim});
        block.mlp_norm = store.load_f32_tensor(source, prefix + ".mlp_norm.weight", {dim});
        block.mlp_w1 = binding::linear_from_source(store, source, prefix + ".mlp.w1", storage_type, ffn, dim, false);
        block.mlp_w2 = binding::linear_from_source(store, source, prefix + ".mlp.w2", storage_type, dim, ffn, false);
        block.mlp_w3 = binding::linear_from_source(store, source, prefix + ".mlp.w3", storage_type, ffn, dim, false);
        weights.blocks.push_back(std::move(block));
    }
    weights.norm = store.load_f32_tensor(source, norm + ".weight", {dim});
    return weights;
}

core::TensorValue linear(core::ModuleBuildContext & ctx, const core::TensorValue & input,
                         const modules::LinearWeights & weights, int64_t in_features, int64_t out_features, bool bias) {
    return modules::LinearModule(binding::linear_config(in_features, out_features, bias)).build(ctx, input, weights);
}

core::TensorValue build_projector(core::ModuleBuildContext & ctx, const core::TensorValue & backbone_state,
                                  const core::TensorValue & mask, const ProjectorWeights & weights,
                                  const IrodoriV5Config & config, int64_t output_dim) {
    const int64_t bert = config.backbone.hidden_size;
    const int64_t hidden = projector_hidden(config, output_dim);
    auto projected = linear(ctx, backbone_state, weights.projector, bert, output_dim, true);
    auto residual = modules::RMSNormModule({bert, config.norm_eps, true, false})
                        .build(ctx, backbone_state, {weights.residual_norm, std::nullopt});
    residual = linear(ctx, residual, weights.residual_up, bert, hidden, true);
    residual = modules::SiluModule{}.build(ctx, residual);
    residual = linear(ctx, residual, weights.residual_down, hidden, output_dim, true);
    projected = modules::AddModule{}.build(ctx, projected, residual);
    return modules::MaskingModule{}.build(ctx, projected, mask);
}

core::TensorValue reshape_heads(core::ModuleBuildContext & ctx, const core::TensorValue & input, int64_t heads,
                                int64_t head_dim) {
    auto contiguous = core::ensure_backend_addressable_layout(ctx, input);
    return core::reshape_tensor(
        ctx, contiguous, core::TensorShape::from_dims({input.shape.dims[0], input.shape.dims[1], heads, head_dim}));
}

// RMSNorm over the head dimension with a scale per (head, channel).
core::TensorValue head_rms_norm(core::ModuleBuildContext & ctx, const core::TensorValue & input,
                                const core::TensorValue & weight, float eps) {
    auto normalized = core::wrap_tensor(
        ggml_rms_norm(ctx.ggml, core::ensure_backend_addressable_layout(ctx, input).tensor, eps), input.shape,
        GGML_TYPE_F32);
    auto weight_view = core::reshape_tensor(
        ctx, weight, core::TensorShape::from_dims({1, 1, input.shape.dims[2], input.shape.dims[3]}));
    return core::wrap_tensor(
        ggml_mul(ctx.ggml, normalized.tensor, modules::RepeatModule({normalized.shape}).build(ctx, weight_view).tensor),
        input.shape, GGML_TYPE_F32);
}

core::TensorValue attention_from_heads(core::ModuleBuildContext & ctx, const core::TensorValue & q_heads,
                                       const core::TensorValue & k_heads, const core::TensorValue & v_heads,
                                       int64_t head_dim, const core::TensorValue & attention_mask) {
    const modules::MatMulModule matmul;
    auto scores = matmul.build(ctx, q_heads, modules::TransposeModule({{0, 1, 3, 2}, k_heads.shape.rank}).build(ctx, k_heads));
    scores = core::wrap_tensor(ggml_scale(ctx.ggml, scores.tensor, 1.0F / std::sqrt(static_cast<float>(head_dim))),
                               scores.shape, GGML_TYPE_F32);
    scores = modules::AddModule{}.build(ctx, scores, attention_mask);
    scores = core::ensure_backend_addressable_layout(ctx, scores);
    auto attn = core::wrap_tensor(ggml_soft_max(ctx.ggml, scores.tensor), scores.shape, GGML_TYPE_F32);
    return matmul.build(ctx, attn, v_heads);
}

// Gated self-attention with per-head q/k RMSNorm and rotary positions.
core::TensorValue build_self_attention(core::ModuleBuildContext & ctx, const core::TensorValue & input,
                                       const core::TensorValue & attention_mask, const core::TensorValue & positions,
                                       const SelfAttentionWeights & weights, int64_t hidden_size, int64_t heads,
                                       float norm_eps) {
    const int64_t head_dim = hidden_size / heads;
    auto q = linear(ctx, input, weights.wq, hidden_size, hidden_size, false);
    auto k = linear(ctx, input, weights.wk, hidden_size, hidden_size, false);
    auto v = linear(ctx, input, weights.wv, hidden_size, hidden_size, false);
    const auto gate = modules::SigmoidModule{}.build(ctx, linear(ctx, input, weights.gate, hidden_size, hidden_size, false));

    q = head_rms_norm(ctx, reshape_heads(ctx, q, heads, head_dim), weights.q_norm, norm_eps);
    k = head_rms_norm(ctx, reshape_heads(ctx, k, heads, head_dim), weights.k_norm, norm_eps);
    v = reshape_heads(ctx, v, heads, head_dim);
    q = modules::RoPEModule({head_dim, GGML_ROPE_TYPE_NORMAL, 10000.0F}).build(ctx, q, positions);
    k = modules::RoPEModule({head_dim, GGML_ROPE_TYPE_NORMAL, 10000.0F}).build(ctx, k, positions);

    auto q_heads = modules::TransposeModule({{0, 2, 1, 3}, q.shape.rank}).build(ctx, q);
    auto k_heads = modules::TransposeModule({{0, 2, 1, 3}, k.shape.rank}).build(ctx, k);
    auto v_heads = modules::TransposeModule({{0, 2, 1, 3}, v.shape.rank}).build(ctx, v);
    auto context = attention_from_heads(ctx, q_heads, k_heads, v_heads, head_dim, attention_mask);
    context = modules::TransposeModule({{0, 2, 1, 3}, context.shape.rank}).build(ctx, context);
    context = core::ensure_backend_addressable_layout(ctx, context);
    context = core::reshape_tensor(
        ctx, context, core::TensorShape::from_dims({input.shape.dims[0], input.shape.dims[1], hidden_size}));
    context = modules::MulModule{}.build(ctx, context, gate);
    return linear(ctx, context, weights.wo, hidden_size, hidden_size, false);
}

core::TensorValue build_swiglu(core::ModuleBuildContext & ctx, const core::TensorValue & input,
                               const LatentBlockWeights & weights, int64_t hidden_size, int64_t ffn_dim) {
    auto gate = modules::SiluModule{}.build(ctx, linear(ctx, input, weights.mlp_w1, hidden_size, ffn_dim, false));
    auto up = linear(ctx, input, weights.mlp_w3, hidden_size, ffn_dim, false);
    return linear(ctx, modules::MulModule{}.build(ctx, gate, up), weights.mlp_w2, ffn_dim, hidden_size, false);
}

core::TensorValue build_latent_block(core::ModuleBuildContext & ctx, const core::TensorValue & input,
                                     const core::TensorValue & mask, const core::TensorValue & attention_mask,
                                     const core::TensorValue & positions, const LatentBlockWeights & weights,
                                     const LatentEncoderShape & shape, float norm_eps) {
    auto attn_in = modules::RMSNormModule({shape.dim, norm_eps, true, false})
                       .build(ctx, input, {weights.attention_norm, std::nullopt});
    auto x = modules::AddModule{}.build(ctx, input,
                                        build_self_attention(ctx, attn_in, attention_mask, positions, weights.attention,
                                                             shape.dim, shape.heads, norm_eps));
    auto mlp_in = modules::RMSNormModule({shape.dim, norm_eps, true, false}).build(ctx, x, {weights.mlp_norm, std::nullopt});
    x = modules::AddModule{}.build(ctx, x, build_swiglu(ctx, mlp_in, weights, shape.dim, shape.ffn));
    return modules::MaskingModule{}.build(ctx, x, mask);
}

// Python's LatentEncoder: in_proj scaled by 1/6, blocks, then the output norm.
core::TensorValue build_latent_encoder(core::ModuleBuildContext & ctx, const core::TensorValue & latent,
                                       const core::TensorValue & mask, const core::TensorValue & attention_mask,
                                       const core::TensorValue & positions, const LatentEncoderWeights & weights,
                                       float norm_eps) {
    const auto & shape = weights.shape;
    auto hidden = linear(ctx, latent, weights.in_proj, shape.in_dim, shape.dim, true);
    hidden = core::wrap_tensor(ggml_scale(ctx.ggml, hidden.tensor, 1.0F / 6.0F), hidden.shape, GGML_TYPE_F32);
    hidden = modules::MaskingModule{}.build(ctx, hidden, mask);
    for (const auto & block : weights.blocks) {
        hidden = build_latent_block(ctx, hidden, mask, attention_mask, positions, block, shape, norm_eps);
    }
    hidden = modules::RMSNormModule({shape.dim, norm_eps, true, false}).build(ctx, hidden, {weights.norm, std::nullopt});
    return modules::MaskingModule{}.build(ctx, hidden, mask);
}

// Additive attention logits: 0 where |q - k| <= window (window 0: everywhere).
std::vector<float> attention_mask(int64_t heads, int64_t tokens, int64_t window) {
    std::vector<float> out(static_cast<size_t>(heads * tokens * tokens), 0.0F);
    if (window <= 0) {
        return out;
    }
    for (int64_t h = 0; h < heads; ++h) {
        for (int64_t q = 0; q < tokens; ++q) {
            for (int64_t k = 0; k < tokens; ++k) {
                if (std::abs(q - k) > window) {
                    out[static_cast<size_t>((h * tokens + q) * tokens + k)] = kMaskedLogit;
                }
            }
        }
    }
    return out;
}

std::vector<int32_t> iota(int64_t count) {
    std::vector<int32_t> out(static_cast<size_t>(count));
    for (int64_t i = 0; i < count; ++i) {
        out[static_cast<size_t>(i)] = static_cast<int32_t>(i);
    }
    return out;
}

}  // namespace

std::vector<float> patch_v5_latent(const std::vector<float> & latent, int64_t frames, int64_t latent_dim,
                                   int64_t patch, int64_t & patches) {
    if (frames <= 0 || patch <= 0 || static_cast<int64_t>(latent.size()) != frames * latent_dim) {
        throw std::runtime_error("Irodori-TTS v5 latent shape mismatch");
    }
    patches = (frames + patch - 1) / patch;
    std::vector<float> out(static_cast<size_t>(patches * patch * latent_dim), 0.0F);
    std::copy(latent.begin(), latent.end(), out.begin());
    return out;
}

class IrodoriV5ConditionEncoder::Impl {
public:
    Impl(std::shared_ptr<const IrodoriV5Assets> assets, core::ExecutionContext & execution_context,
         size_t graph_arena_bytes, size_t weight_context_bytes, assets::TensorStorageType storage_type)
        : assets_(std::move(assets)), backend_(execution_context.backend()),
          backend_type_(execution_context.backend_type()),
          threads_(std::max(1, execution_context.config().threads)), graph_arena_bytes_(graph_arena_bytes),
          backbone_(assets_->config.backbone) {
        const auto & config = assets_->config;
        const auto & source = *assets_->model_weights;
        store_ = std::make_shared<core::BackendWeightStore>(
            backend_, backend_type_, "irodori_tts_v5.condition_encoder.weights",
            weight_context_bytes == 0 ? kWeightContextBytes : weight_context_bytes);
        auto & store = *store_;
        text_backbone_ = modules::load_modernbert_encoder_weights(store, source, "pretrained_text_backbone.backbone",
                                                                  config.backbone, storage_type);
        caption_backbone_ = modules::load_modernbert_encoder_weights(
            store, source, "pretrained_caption_backbone.backbone", config.backbone, storage_type);
        text_projector_ = load_projector(store, source, "text_encoder", storage_type, config, config.text_dim);
        voice_projector_ = load_projector(store, source, "caption_encoder", storage_type, config, config.caption_dim);
        style_projector_ = load_projector(store, source, "style_encoder", storage_type, config, config.caption_dim);
        text_norm_ = store.load_f32_tensor(source, "text_norm.weight", {config.text_dim});
        voice_norm_ = store.load_f32_tensor(source, "caption_norm.weight", {config.caption_dim});
        style_norm_ = store.load_f32_tensor(source, "style_norm.weight", {config.caption_dim});
        speaker_ = load_latent_encoder(store, source, "speaker_encoder", "speaker_norm", storage_type,
                                       config.speaker_dim, config.speaker_heads, config.speaker_mlp_ratio,
                                       config.latent_dim, config.speaker_patch_size, config.speaker_layers);
        prefix_ = load_latent_encoder(store, source, "prefix_encoder", "prefix_norm", storage_type, config.prefix_dim,
                                      config.prefix_heads, config.prefix_mlp_ratio, config.latent_dim,
                                      config.prefix_patch_size, config.prefix_layers);
        store.upload();
    }

    IrodoriV5States encode_tokens(const std::vector<int32_t> & ids, bool caption, bool style) {
        const auto & config = assets_->config;
        const int64_t tokens = static_cast<int64_t>(ids.size());
        if (tokens <= 0) {
            throw std::runtime_error("Irodori-TTS v5 condition encoder needs at least one token");
        }
        const int64_t heads = config.backbone.attention_heads;
        const int64_t out_dim = caption ? config.caption_dim : config.text_dim;
        StaticGraph graph(backend_, backend_type_, threads_, graph_arena_bytes_,
                          caption ? "irodori_tts_v5.caption_encoder" : "irodori_tts_v5.text_encoder");
        auto input_ids = graph.input(GGML_TYPE_I32, core::TensorShape::from_dims({1, tokens}));
        auto mask = graph.input(GGML_TYPE_I32, core::TensorShape::from_dims({1, tokens}));
        // The backbone wires only the mask kinds its layers use; an unused input
        // would have no buffer to write into.
        const auto & kinds = config.backbone.layer_attention;
        const bool has_full =
            std::find(kinds.begin(), kinds.end(), modules::ModernBertAttentionKind::Full) != kinds.end();
        const bool has_sliding =
            std::find(kinds.begin(), kinds.end(), modules::ModernBertAttentionKind::Sliding) != kinds.end();
        const auto mask_shape = core::TensorShape::from_dims({1, heads, tokens, tokens});
        core::TensorValue full_mask;
        core::TensorValue sliding_mask;
        if (has_full) {
            full_mask = graph.input(GGML_TYPE_F32, mask_shape);
        }
        if (has_sliding) {
            sliding_mask = graph.input(GGML_TYPE_F32, mask_shape);
        }
        auto positions = graph.input(GGML_TYPE_I32, core::TensorShape::from_dims({tokens}));
        auto ctx = graph.context();
        auto backbone = backbone_.build(ctx, input_ids, mask, full_mask, sliding_mask, positions,
                                        caption ? caption_backbone_ : text_backbone_);
        const auto & projector = !caption ? text_projector_ : (style ? style_projector_ : voice_projector_);
        auto state = build_projector(ctx, backbone, mask, projector, config, out_dim);
        state = modules::RMSNormModule({out_dim, config.norm_eps, true, false})
                    .build(ctx, state, {!caption ? text_norm_ : (style ? style_norm_ : voice_norm_), std::nullopt});
        graph.finalize({&state});
        core::write_tensor_i32(input_ids, ids);
        core::write_tensor_i32(mask, std::vector<int32_t>(static_cast<size_t>(tokens), 1));
        if (has_full) {
            core::write_tensor_f32(full_mask, attention_mask(heads, tokens, 0));
        }
        if (has_sliding) {
            core::write_tensor_f32(sliding_mask, attention_mask(heads, tokens, config.backbone.sliding_window));
        }
        core::write_tensor_i32(positions, iota(tokens));
        graph.compute();
        IrodoriV5States out;
        out.values = core::read_tensor_f32(state.tensor);
        out.tokens = tokens;
        out.dim = out_dim;
        return out;
    }

    IrodoriV5States encode_latent(const std::vector<float> & latent, int64_t frames, bool prefix) {
        const auto & config = assets_->config;
        const auto & encoder = prefix ? prefix_ : speaker_;
        const auto & shape = encoder.shape;
        int64_t patches = 0;
        const auto patched = patch_v5_latent(latent, frames, config.latent_dim, shape.patch, patches);
        StaticGraph graph(backend_, backend_type_, threads_, graph_arena_bytes_,
                          prefix ? "irodori_tts_v5.prefix_encoder" : "irodori_tts_v5.speaker_encoder");
        auto input = graph.input(GGML_TYPE_F32, core::TensorShape::from_dims({1, patches, shape.in_dim}));
        auto mask = graph.input(GGML_TYPE_I32, core::TensorShape::from_dims({1, patches}));
        auto attn_mask = graph.input(GGML_TYPE_F32, core::TensorShape::from_dims({1, shape.heads, patches, patches}));
        auto positions = graph.input(GGML_TYPE_I32, core::TensorShape::from_dims({patches}));
        auto ctx = graph.context();
        auto state = build_latent_encoder(ctx, input, mask, attn_mask, positions, encoder, config.norm_eps);
        graph.finalize({&state});
        core::write_tensor_f32(input, patched);
        core::write_tensor_i32(mask, std::vector<int32_t>(static_cast<size_t>(patches), 1));
        core::write_tensor_f32(attn_mask, attention_mask(shape.heads, patches, 0));
        core::write_tensor_i32(positions, iota(patches));
        graph.compute();
        IrodoriV5States out;
        out.values = core::read_tensor_f32(state.tensor);
        out.tokens = patches;
        out.dim = shape.dim;
        return out;
    }

    IrodoriV5States encode_speaker(const std::vector<float> & latent, int64_t frames) {
        auto encoded = encode_latent(latent, frames, false);
        const int64_t dim = encoded.dim;
        // Python's _prepend_masked_mean_token. The sum is accumulated in double;
        // torch's float sum is pairwise, which double tracks closer than a
        // sequential float sum.
        IrodoriV5States out;
        out.tokens = encoded.tokens + 1;
        out.dim = dim;
        out.values.assign(static_cast<size_t>(out.tokens * dim), 0.0F);
        for (int64_t d = 0; d < dim; ++d) {
            double sum = 0.0;
            for (int64_t token = 0; token < encoded.tokens; ++token) {
                sum += encoded.values[static_cast<size_t>(token * dim + d)];
            }
            out.values[static_cast<size_t>(d)] = static_cast<float>(sum) / static_cast<float>(encoded.tokens);
        }
        std::copy(encoded.values.begin(), encoded.values.end(), out.values.begin() + static_cast<std::ptrdiff_t>(dim));
        return out;
    }

private:
    std::shared_ptr<const IrodoriV5Assets> assets_;
    ggml_backend_t backend_ = nullptr;
    core::BackendType backend_type_ = core::BackendType::Cpu;
    int threads_ = 1;
    size_t graph_arena_bytes_ = 0;
    modules::ModernBertEncoderModule backbone_;
    std::shared_ptr<core::BackendWeightStore> store_;
    modules::ModernBertEncoderWeights text_backbone_;
    modules::ModernBertEncoderWeights caption_backbone_;
    ProjectorWeights text_projector_;
    ProjectorWeights voice_projector_;
    ProjectorWeights style_projector_;
    core::TensorValue text_norm_;
    core::TensorValue voice_norm_;
    core::TensorValue style_norm_;
    LatentEncoderWeights speaker_;
    LatentEncoderWeights prefix_;
};

IrodoriV5ConditionEncoder::IrodoriV5ConditionEncoder(std::shared_ptr<const IrodoriV5Assets> assets,
                                                     core::ExecutionContext & execution_context,
                                                     size_t graph_arena_bytes, size_t weight_context_bytes,
                                                     assets::TensorStorageType weight_storage_type)
    : impl_(std::make_unique<Impl>(std::move(assets), execution_context, graph_arena_bytes, weight_context_bytes,
                                   weight_storage_type)) {}

IrodoriV5ConditionEncoder::~IrodoriV5ConditionEncoder() = default;

IrodoriV5States IrodoriV5ConditionEncoder::encode_text(const std::vector<int32_t> & token_ids) {
    return impl_->encode_tokens(token_ids, false, false);
}

IrodoriV5States IrodoriV5ConditionEncoder::encode_caption(const std::vector<int32_t> & token_ids, bool style) {
    return impl_->encode_tokens(token_ids, true, style);
}

IrodoriV5States IrodoriV5ConditionEncoder::encode_speaker(const std::vector<float> & latent, int64_t frames) {
    return impl_->encode_speaker(latent, frames);
}

IrodoriV5States IrodoriV5ConditionEncoder::encode_prefix(const std::vector<float> & latent, int64_t frames) {
    return impl_->encode_latent(latent, frames, true);
}

}  // namespace engine::models::irodori_tts_v5
