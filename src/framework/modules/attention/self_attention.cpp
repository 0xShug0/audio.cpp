#include "attention_internal.h"

#include "engine/framework/modules/attention/grouped_query_attention.h"

#include <algorithm>

#if defined(__ANDROID__) && defined(__aarch64__)
#include "ggml-cpu.h"
#include <arm_neon.h>
#endif

namespace engine::modules {

using namespace attention::internal;

namespace {

#if defined(__ANDROID__) && defined(__aarch64__)
constexpr int64_t kMaxDecodeCacheSteps = 2048;

template <int VectorCount>
void sum_decode_values(float * output, const float * previous, size_t stride, const float * current,
                       const float * scores, int64_t valid, float inv_sum) {
    float32x4_t accumulators[VectorCount]{};
    for (int64_t step = 0; step <= valid; ++step) {
        const auto * value = step == valid ? current : previous + step * stride;
        const float weight = scores[step] * inv_sum;
        for (int i = 0; i < VectorCount; ++i) {
            accumulators[i] = vfmaq_n_f32(accumulators[i], vld1q_f32(value + i * 4), weight);
        }
    }
    for (int i = 0; i < VectorCount; ++i) {
        vst1q_f32(output + i * 4, accumulators[i]);
    }
}

void cpu_decode_attention(ggml_tensor * dst, int ith, int nth, void *) {
    const auto * q = dst->src[0];
    const auto * k = dst->src[1];
    const auto * v = dst->src[2];
    const auto * cached_k = dst->src[3];
    const auto * cached_v = dst->src[4];
    const auto * mask = static_cast<const float *>(dst->src[5]->data);
    const int64_t head_dim = q->ne[0];
    const int64_t capacity = cached_k->ne[2];
    int64_t valid = 0;
    while (valid < capacity && mask[valid] == 0.0f) {
        ++valid;
    }

    const auto dot = ggml_get_type_traits_cpu(GGML_TYPE_F32)->vec_dot;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const auto head_row = [](const ggml_tensor * tensor, int64_t head, int64_t step) {
        return reinterpret_cast<const float *>(static_cast<const char *>(tensor->data) +
            head * tensor->nb[1] + step * tensor->nb[2]);
    };

    // Read cached rows directly and handle the new token as the last row. The
    // mask hides the unused suffix, so it never reaches KQ or the value sum.
    float scores[kMaxDecodeCacheSteps + 1];
    for (int64_t head = ith; head < q->ne[1]; head += nth) {
        const auto * query = head_row(q, head, 0);
        dot(head_dim, &scores[valid], 0, query, 0, head_row(k, head, 0), 0, 1);
        scores[valid] *= scale;
        float max_score = scores[valid];
        for (int64_t step = 0; step < valid; ++step) {
            dot(head_dim, &scores[step], 0, query, 0, head_row(cached_k, head, step), 0, 1);
            scores[step] *= scale;
            max_score = std::max(max_score, scores[step]);
        }
        double sum = 0.0;
        for (int64_t step = 0; step <= valid; ++step) {
            scores[step] = std::exp(scores[step] - max_score);
            sum += scores[step];
        }

        auto * output = static_cast<float *>(dst->data) + head * head_dim;
        const float inv_sum = 1.0f / static_cast<float>(sum);
        const auto * previous = head_row(cached_v, head, 0);
        const auto * current = head_row(v, head, 0);
        const size_t stride = cached_v->nb[2] / sizeof(float);
        int64_t d = 0;
        for (; d + 32 <= head_dim; d += 32) {
            sum_decode_values<8>(output + d, previous + d, stride, current + d, scores, valid, inv_sum);
        }
        for (; d < head_dim; d += 4) {
            sum_decode_values<1>(output + d, previous + d, stride, current + d, scores, valid, inv_sum);
        }
    }
}
#endif

void require_packed_self_attention_config(const AttentionConfig & config) {
    if (!config.use_packed_qkv) {
        throw std::runtime_error("SelfAttentionModule packed QKV path requires use_packed_qkv");
    }
}

LinearWeights require_packed_qkv_weights(const AttentionWeights & weights, bool use_bias) {
    if (!weights.qkv_weight.has_value()) {
        throw std::runtime_error("SelfAttentionModule packed QKV path requires qkv_weight");
    }
    if (use_bias && !weights.qkv_bias.has_value()) {
        throw std::runtime_error("SelfAttentionModule packed QKV path requires qkv_bias when bias is enabled");
    }
    return {*weights.qkv_weight, weights.qkv_bias};
}

struct PackedQkvHeads {
    core::TensorValue q;
    core::TensorValue k;
    core::TensorValue v;
};

PackedQkvHeads build_packed_qkv_heads(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    const AttentionConfig & config,
    const AttentionWeights & weights) {
    const int64_t head_dim = config.hidden_size / config.num_heads;
    auto qkv = LinearModule({
        config.hidden_size,
        3 * config.hidden_size,
        config.use_bias,
        config.projection_precision,
    }).build(ctx, input, require_packed_qkv_weights(weights, config.use_bias));

    auto q = SliceModule({2, 0, config.hidden_size}).build(ctx, qkv);
    q = reshape_heads(ctx, ensure_contiguous_layout(ctx, q), config.num_heads, head_dim);
    auto k = SliceModule({2, config.hidden_size, config.hidden_size}).build(ctx, qkv);
    k = reshape_heads(ctx, ensure_contiguous_layout(ctx, k), config.num_heads, head_dim);
    auto v = SliceModule({2, 2 * config.hidden_size, config.hidden_size}).build(ctx, qkv);
    v = reshape_heads(ctx, ensure_contiguous_layout(ctx, v), config.num_heads, head_dim);
    return {q, k, v};
}

core::TensorValue project_attention_output(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & context,
    const core::TensorShape & input_shape,
    const AttentionConfig & config,
    const AttentionWeights & weights) {
    auto output = ensure_contiguous_layout(ctx, context);
    output = core::reshape_tensor(
        ctx,
        output,
        core::TensorShape::from_dims({input_shape.dims[0], input_shape.dims[1], config.hidden_size}));
    return LinearModule({
        config.hidden_size,
        config.hidden_size,
        config.use_bias,
        config.projection_precision,
    }).build(ctx, output, make_linear_weights(weights.out_weight, weights.out_bias));
}

}  // namespace

SelfAttentionModule::SelfAttentionModule(AttentionConfig config) : config_(config) {
    validate_attention_config(config_);
}

const AttentionConfig & SelfAttentionModule::config() const noexcept {
    return config_;
}

const core::ModuleSchema & SelfAttentionModule::schema() const noexcept {
    return static_schema();
}

core::TensorValue SelfAttentionModule::build(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    const AttentionWeights & weights) const {
    return build(ctx, input, weights, std::nullopt);
}

core::TensorValue SelfAttentionModule::build(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    const AttentionWeights & weights,
    const std::optional<core::TensorValue> & attention_mask) const {
    if (!config_.use_packed_qkv) {
        if (attention_mask.has_value()) {
            throw std::runtime_error("SelfAttentionModule attention_mask requires packed QKV path");
        }
        return build_attention_impl(ctx, input, input, config_, require_attention_weights(weights, config_.use_bias));
    }
    require_packed_self_attention_config(config_);
    validate_sequence_input(input, config_.hidden_size, "input");
    const int64_t head_dim = config_.hidden_size / config_.num_heads;
    const auto qkv = build_packed_qkv_heads(ctx, input, config_, weights);
    auto q_heads = permute_tensor(ctx, qkv.q, {0, 2, 1, 3});
    q_heads = ensure_contiguous_layout(ctx, q_heads);
    auto k_heads = permute_tensor(ctx, qkv.k, {0, 2, 1, 3});
    auto v_heads = permute_tensor(ctx, qkv.v, {0, 2, 1, 3});
    core::TensorValue context;
    if (attention_mask.has_value()) {
        context = GroupedQueryAttentionModule({
            head_dim,
            GroupedQueryAttentionLowering::FlashGroupedViewKV,
            config_.attention_precision,
            config_.causal ? AttentionCausality::Causal : AttentionCausality::NonCausal,
        }).build(ctx, q_heads, k_heads, v_heads, attention_mask);
    } else if (config_.use_flash_attention && !config_.causal) {
        context = GroupedQueryAttentionModule({
            head_dim,
            GroupedQueryAttentionLowering::FlashGroupedViewKV,
            config_.attention_precision,
            AttentionCausality::NonCausal,
        }).build(ctx, q_heads, k_heads, v_heads);
    } else {
        auto kt = permute_tensor(ctx, k_heads, {0, 1, 3, 2});
        auto scores = MatMulModule().build(ctx, q_heads, kt);
        if (config_.causal) {
            scores = core::wrap_tensor(ggml_diag_mask_inf(ctx.ggml, scores.tensor, 0), scores.shape, GGML_TYPE_F32);
        }
        scores = core::wrap_tensor(ggml_scale(ctx.ggml, scores.tensor, 1.0F / std::sqrt(static_cast<float>(head_dim))), scores.shape, GGML_TYPE_F32);
        auto probs = SoftmaxModule().build(ctx, scores);
        context = MatMulModule().build(ctx, probs, v_heads);
        context = permute_tensor(ctx, context, {0, 2, 1, 3});
    }
    return project_attention_output(ctx, context, input.shape, config_, weights);
}

StreamingAttentionOutputs SelfAttentionModule::build_cached_tail(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    const AttentionWeights & weights,
    const core::TensorValue & cache_key,
    const core::TensorValue & cache_value,
    const core::TensorValue & cache_slot,
    const core::TensorValue & attention_mask,
    FastKVSetRowsMode set_rows_mode) const {
    require_packed_self_attention_config(config_);
    if (!config_.causal) {
        throw std::runtime_error("SelfAttentionModule cached packed tail requires causal attention");
    }
    validate_sequence_input(input, config_.hidden_size, "input");
    const int64_t head_dim = config_.hidden_size / config_.num_heads;
    auto qkv = build_packed_qkv_heads(ctx, input, config_, weights);
    qkv.k = ensure_contiguous_layout(ctx, qkv.k);
    qkv.v = ensure_contiguous_layout(ctx, qkv.v);
    const FastKVSetRowsModule set_rows({set_rows_mode});
    auto updated_key = set_rows.build(ctx, cache_key, qkv.k, cache_slot);
    auto updated_value = set_rows.build(ctx, cache_value, qkv.v, cache_slot);
    auto q_heads = permute_tensor(ctx, qkv.q, {0, 2, 1, 3});
    q_heads = ensure_contiguous_layout(ctx, q_heads);
    auto k_heads = permute_tensor(ctx, updated_key, {0, 2, 1, 3});
    auto v_heads = permute_tensor(ctx, updated_value, {0, 2, 1, 3});
    auto context = GroupedQueryAttentionModule({
        head_dim,
        GroupedQueryAttentionLowering::FlashGroupedViewKV,
        config_.attention_precision,
        AttentionCausality::Causal,
    }).build(ctx, q_heads, k_heads, v_heads, attention_mask);
    return {
        project_attention_output(ctx, context, input.shape, config_, weights),
        updated_key,
        updated_value,
    };
}

const core::ModuleSchema & SelfAttentionModule::static_schema() noexcept {
    return kSelfAttentionSchema;
}

StreamingSelfAttentionModule::StreamingSelfAttentionModule(AttentionConfig config) : config_(config) {
    validate_attention_config(config_);
}

const AttentionConfig & StreamingSelfAttentionModule::config() const noexcept {
    return config_;
}

StreamingAttentionOutputs StreamingSelfAttentionModule::build(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    const core::TensorValue & positions,
    const AttentionWeights & weights,
    const std::optional<core::TensorValue> & prefix_key,
    const std::optional<core::TensorValue> & prefix_value,
    const std::optional<core::TensorValue> & attention_mask) const {
    validate_sequence_input(input, config_.hidden_size, "input");
    if (prefix_key.has_value() != prefix_value.has_value()) {
        throw std::runtime_error("Streaming self-attention requires both prefix_key and prefix_value or neither");
    }
    if (prefix_key.has_value()) {
        core::validate_rank_between(*prefix_key, 4, 4, "prefix_key");
        core::validate_rank_between(*prefix_value, 4, 4, "prefix_value");
        if (prefix_key->shape.dims[0] != input.shape.dims[0] || prefix_value->shape.dims[0] != input.shape.dims[0]) {
            throw std::runtime_error("Streaming self-attention prefix batch size must match input");
        }
        if (config_.prefix_cache_layout == AttentionPrefixCacheLayout::HeadsSequence) {
            if (prefix_key->shape.dims[1] != config_.num_heads || prefix_value->shape.dims[1] != config_.num_heads) {
                throw std::runtime_error("Streaming self-attention BHTD prefix head count mismatch");
            }
        } else if (prefix_key->shape.dims[2] != config_.num_heads || prefix_value->shape.dims[2] != config_.num_heads) {
            throw std::runtime_error("Streaming self-attention BTHD prefix head count mismatch");
        }
    }

    const int64_t head_dim = config_.hidden_size / config_.num_heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    const LinearModule q_proj({config_.hidden_size, config_.hidden_size, config_.use_bias, config_.projection_precision});
    const LinearModule k_proj({config_.hidden_size, config_.hidden_size, config_.use_bias, config_.projection_precision});
    const LinearModule v_proj({config_.hidden_size, config_.hidden_size, config_.use_bias, config_.projection_precision});
    const LinearModule out_proj({config_.hidden_size, config_.hidden_size, config_.use_bias, config_.projection_precision});
    const MatMulModule matmul;

    auto [q, k, v] = config_.use_packed_qkv ? build_packed_qkv_heads(ctx, input, config_, weights) : PackedQkvHeads{
        reshape_heads(ctx, q_proj.build(ctx, input, make_linear_weights(weights.q_weight, weights.q_bias)), config_.num_heads, head_dim),
        reshape_heads(ctx, k_proj.build(ctx, input, make_linear_weights(weights.k_weight, weights.k_bias)), config_.num_heads, head_dim),
        reshape_heads(ctx, v_proj.build(ctx, input, make_linear_weights(weights.v_weight, weights.v_bias)), config_.num_heads, head_dim),
    };

    q = build_positions_rope(ctx, q, positions, head_dim);
    k = build_positions_rope(ctx, k, positions, head_dim);

#if defined(__ANDROID__) && defined(__aarch64__)
    if (config_.use_cpu_decode_attention && ctx.backend_type == core::BackendType::Cpu &&
        config_.prefix_cache_layout == AttentionPrefixCacheLayout::SequenceHeads &&
        input.shape.dims[0] == 1 && input.shape.dims[1] == 1 && head_dim % 4 == 0 &&
        prefix_key && prefix_value && attention_mask && prefix_key->shape.dims[1] <= kMaxDecodeCacheSteps &&
        ggml_are_same_shape(prefix_key->tensor, prefix_value->tensor) &&
        attention_mask->type == GGML_TYPE_F32 && ggml_is_contiguous(attention_mask->tensor) &&
        ggml_nelements(attention_mask->tensor) == prefix_key->shape.dims[1] + 1 &&
        q.type == GGML_TYPE_F32 && k.type == GGML_TYPE_F32 && v.type == GGML_TYPE_F32 &&
        prefix_key->type == GGML_TYPE_F32 && prefix_value->type == GGML_TYPE_F32 &&
        ggml_is_contiguous_rows(q.tensor) && ggml_is_contiguous_rows(k.tensor) && ggml_is_contiguous_rows(v.tensor) &&
        ggml_is_contiguous_rows(prefix_key->tensor) && ggml_is_contiguous_rows(prefix_value->tensor)) {
        ggml_tensor * args[]{q.tensor, k.tensor, v.tensor, prefix_key->tensor, prefix_value->tensor, attention_mask->tensor};
        auto * result = ggml_custom_4d(ctx.ggml, GGML_TYPE_F32, head_dim, config_.num_heads, 1, 1,
            args, 6, cpu_decode_attention, GGML_N_TASKS_MAX, nullptr);
        const auto context = core::wrap_tensor(result, q.shape, GGML_TYPE_F32);
        return {project_attention_output(ctx, context, input.shape, config_, weights), k, v};
    }
#endif

    auto q_heads = permute_tensor(ctx, q, {0, 2, 1, 3});
    auto k_heads = permute_tensor(ctx, k, {0, 2, 1, 3});
    auto v_heads = permute_tensor(ctx, v, {0, 2, 1, 3});

    core::TensorValue context;
    if (config_.use_flash_attention && !prefix_key && attention_mask) {
        auto * mask = attention_mask->type == GGML_TYPE_F16 ? attention_mask->tensor :
            ggml_cast(ctx.ggml, attention_mask->tensor, GGML_TYPE_F16);
        auto * flash = ggml_flash_attn_ext(ctx.ggml, q_heads.tensor, k_heads.tensor, v_heads.tensor,
            mask, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(flash, config_.attention_precision);
        return {project_attention_output(ctx, core::wrap_tensor(flash, q.shape, GGML_TYPE_F32),
            input.shape, config_, weights), k, v};
    }
    if (prefix_key.has_value()) {
        core::TensorValue all_k_heads;
        core::TensorValue all_v_heads;
        int64_t prefix_steps = 0;
        if (config_.prefix_cache_layout == AttentionPrefixCacheLayout::HeadsSequence) {
            prefix_steps = prefix_key->shape.dims[2];
            all_k_heads = ConcatModule({2}).build(ctx, *prefix_key, k_heads);
            all_v_heads = ConcatModule({2}).build(ctx, *prefix_value, v_heads);
        } else {
            prefix_steps = prefix_key->shape.dims[1];
            auto all_k = concat_sequence_axis(ctx, prefix_key, k);
            auto all_v = concat_sequence_axis(ctx, prefix_value, v);
            all_k_heads = permute_tensor(ctx, all_k, {0, 2, 1, 3});
            all_v_heads = permute_tensor(ctx, all_v, {0, 2, 1, 3});
        }
        auto k_transposed = permute_tensor(ctx, all_k_heads, {0, 1, 3, 2});
        auto scores = matmul.build(ctx, q_heads, k_transposed);
        if (config_.attention_precision != GGML_PREC_DEFAULT) {
            ggml_mul_mat_set_prec(scores.tensor, config_.attention_precision);
        }
        core::TensorValue attn;
        if (attention_mask.has_value()) {
            attn = core::wrap_tensor(
                ggml_soft_max_ext(ctx.ggml, ensure_contiguous_layout(ctx, scores).tensor, attention_mask->tensor, scale, 0.0f),
                scores.shape,
                GGML_TYPE_F32);
        } else {
            scores = core::wrap_tensor(ggml_scale(ctx.ggml, scores.tensor, scale), scores.shape, GGML_TYPE_F32);
            scores = core::wrap_tensor(
                ggml_diag_mask_inf(ctx.ggml, scores.tensor, static_cast<int>(prefix_steps)),
                scores.shape,
                GGML_TYPE_F32);
            attn = core::wrap_tensor(ggml_soft_max(ctx.ggml, ensure_contiguous_layout(ctx, scores).tensor), scores.shape, GGML_TYPE_F32);
        }
        context = matmul.build(ctx, attn, all_v_heads);
        if (config_.attention_precision != GGML_PREC_DEFAULT) {
            ggml_mul_mat_set_prec(context.tensor, config_.attention_precision);
        }
    } else {
        auto k_transposed = permute_tensor(ctx, k_heads, {0, 1, 3, 2});
        auto scores = matmul.build(ctx, q_heads, k_transposed);
        if (config_.attention_precision != GGML_PREC_DEFAULT) {
            ggml_mul_mat_set_prec(scores.tensor, config_.attention_precision);
        }
        core::TensorValue attn;
        if (attention_mask.has_value()) {
            attn = core::wrap_tensor(
                ggml_soft_max_ext(ctx.ggml, ensure_contiguous_layout(ctx, scores).tensor, attention_mask->tensor, scale, 0.0f),
                scores.shape,
                GGML_TYPE_F32);
        } else {
            scores = core::wrap_tensor(ggml_scale(ctx.ggml, scores.tensor, scale), scores.shape, GGML_TYPE_F32);
            scores = core::wrap_tensor(ggml_diag_mask_inf(ctx.ggml, scores.tensor, 0), scores.shape, GGML_TYPE_F32);
            attn = core::wrap_tensor(ggml_soft_max(ctx.ggml, ensure_contiguous_layout(ctx, scores).tensor), scores.shape, GGML_TYPE_F32);
        }
        context = matmul.build(ctx, attn, v_heads);
        if (config_.attention_precision != GGML_PREC_DEFAULT) {
            ggml_mul_mat_set_prec(context.tensor, config_.attention_precision);
        }
    }

    context = permute_tensor(ctx, context, {0, 2, 1, 3});
    context = ensure_contiguous_layout(ctx, context);
    context = core::reshape_tensor(ctx, context, core::TensorShape::from_dims({input.shape.dims[0], input.shape.dims[1], config_.hidden_size}));

    auto output = out_proj.build(ctx, context, make_linear_weights(weights.out_weight, weights.out_bias));
    if (config_.prefix_cache_layout == AttentionPrefixCacheLayout::HeadsSequence) {
        return {
            output,
            ensure_contiguous_layout(ctx, k_heads),
            ensure_contiguous_layout(ctx, v_heads),
        };
    }
    return {output, k, v};
}

}  // namespace engine::modules
