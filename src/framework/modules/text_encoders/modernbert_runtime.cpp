#include "engine/framework/modules/text_encoders/modernbert_runtime.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/lookup_modules.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/positional_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/weight_binding.h"

#include <algorithm>
#include <chrono>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <cmath>

namespace engine::modules {
namespace {
namespace binding = modules::binding;
core::TensorValue reshape_heads(core::ModuleBuildContext &ctx,
                                const core::TensorValue &input, int64_t heads,
                                int64_t head_dim) {
  auto contiguous = core::ensure_backend_addressable_layout(ctx, input);
  return core::reshape_tensor(
      ctx, contiguous,
      core::TensorShape::from_dims(
          {input.shape.dims[0], input.shape.dims[1], heads, head_dim}));
}

core::TensorValue attention_from_heads(
    core::ModuleBuildContext &ctx, const core::TensorValue &q_heads,
    const core::TensorValue &k_heads, const core::TensorValue &v_heads,
    int64_t head_dim, const core::TensorValue &attention_mask) {
  const modules::MatMulModule matmul;
  auto scores =
      matmul.build(ctx, q_heads,
                   modules::TransposeModule({{0, 1, 3, 2}, k_heads.shape.rank})
                       .build(ctx, k_heads));
  scores = core::wrap_tensor(
      ggml_scale(ctx.ggml, scores.tensor,
                 1.0F / std::sqrt(static_cast<float>(head_dim))),
      scores.shape, GGML_TYPE_F32);
  scores = modules::AddModule{}.build(ctx, scores, attention_mask);
  scores = core::ensure_backend_addressable_layout(ctx, scores);
  auto attn = core::wrap_tensor(ggml_soft_max(ctx.ggml, scores.tensor),
                                scores.shape, GGML_TYPE_F32);
  return matmul.build(ctx, attn, v_heads);
}

ModernBertEncoderLayerWeights load_modernbert_layer(
    core::BackendWeightStore &store, const assets::TensorSource &source,
    const std::string &prefix, assets::TensorStorageType storage_type,
    const ModernBertEncoderConfig &config, int64_t layer) {
  ModernBertEncoderLayerWeights weights;
  if (layer > 0) {
    weights.attention_norm = binding::norm_weight_from_source(store, source, prefix + ".attn_norm", config.hidden_size).weight;
  }
  weights.qkv =
      binding::linear_from_source(store, source, prefix + ".attn.Wqkv", storage_type,
                  3 * config.hidden_size, config.hidden_size,
                  false);
  weights.out_proj =
      binding::linear_from_source(store, source, prefix + ".attn.Wo", storage_type,
                  config.hidden_size, config.hidden_size,
                  false);
  weights.mlp_norm = binding::norm_weight_from_source(store, source, prefix + ".mlp_norm", config.hidden_size).weight.value();
  weights.mlp_in =
      binding::linear_from_source(store, source, prefix + ".mlp.Wi", storage_type,
                  2 * config.intermediate_size,
                  config.hidden_size, false);
  weights.mlp_out =
      binding::linear_from_source(store, source, prefix + ".mlp.Wo", storage_type,
                  config.hidden_size,
                  config.intermediate_size, false);
  return weights;
}

core::TensorValue build_modernbert_attention(
    core::ModuleBuildContext &ctx, const core::TensorValue &input,
    const core::TensorValue &attention_mask, const core::TensorValue &positions,
    const ModernBertEncoderLayerWeights &weights,
    const ModernBertEncoderConfig &config, float rope_theta) {
  const int64_t head_dim =
      config.hidden_size / config.attention_heads;
  auto qkv =
      modules::LinearModule(binding::linear_config(
                                config.hidden_size,
                                3 * config.hidden_size, false))
          .build(ctx, input, weights.qkv);
  auto q = modules::SliceModule({2, 0, config.hidden_size}).build(ctx, qkv);
  auto k = modules::SliceModule(
               {2, config.hidden_size, config.hidden_size})
               .build(ctx, qkv);
  auto v = modules::SliceModule(
               {2, 2 * config.hidden_size, config.hidden_size})
               .build(ctx, qkv);

  q = reshape_heads(ctx, q, config.attention_heads, head_dim);
  k = reshape_heads(ctx, k, config.attention_heads, head_dim);
  v = reshape_heads(ctx, v, config.attention_heads, head_dim);
  q = modules::RoPEModule({head_dim, GGML_ROPE_TYPE_NEOX, rope_theta})
          .build(ctx, q, positions);
  k = modules::RoPEModule({head_dim, GGML_ROPE_TYPE_NEOX, rope_theta})
          .build(ctx, k, positions);

  auto q_heads =
      modules::TransposeModule({{0, 2, 1, 3}, q.shape.rank}).build(ctx, q);
  auto k_heads =
      modules::TransposeModule({{0, 2, 1, 3}, k.shape.rank}).build(ctx, k);
  auto v_heads =
      modules::TransposeModule({{0, 2, 1, 3}, v.shape.rank}).build(ctx, v);
  auto context = attention_from_heads(ctx, q_heads, k_heads, v_heads, head_dim,
                                      attention_mask);
  context = modules::TransposeModule({{0, 2, 1, 3}, context.shape.rank})
                .build(ctx, context);
  context = core::ensure_backend_addressable_layout(ctx, context);
  context = core::reshape_tensor(
      ctx, context,
      core::TensorShape::from_dims(
          {input.shape.dims[0], input.shape.dims[1],
           config.hidden_size}));
  return modules::LinearModule(binding::linear_config(
                                   config.hidden_size,
                                   config.hidden_size, false))
      .build(ctx, context, weights.out_proj);
}

core::TensorValue build_modernbert_mlp(
    core::ModuleBuildContext &ctx, const core::TensorValue &input,
    const ModernBertEncoderLayerWeights &weights,
    const ModernBertEncoderConfig &config) {
  auto projected =
      modules::LinearModule(binding::linear_config(
                                config.hidden_size,
                                2 * config.intermediate_size,
                                false))
          .build(ctx, input, weights.mlp_in);
  auto value = modules::SliceModule(
                   {2, 0, config.intermediate_size})
                   .build(ctx, projected);
  auto gate = modules::SliceModule(
                  {2, config.intermediate_size,
                   config.intermediate_size})
                  .build(ctx, projected);
  auto hidden = modules::MulModule{}.build(
      ctx, modules::GeluModule({modules::GeluApproximation::ExactErf}).build(ctx, value), gate);
  return modules::LinearModule(binding::linear_config(
                                   config.intermediate_size,
                                   config.hidden_size, false))
      .build(ctx, hidden, weights.mlp_out);
}

} // namespace

core::TensorValue ModernBertEncoderModule::build(
    core::ModuleBuildContext &ctx, const core::TensorValue &input_ids,
    const core::TensorValue &mask, const core::TensorValue &full_attention_mask,
    const core::TensorValue &sliding_attention_mask,
    const core::TensorValue &positions,
    const ModernBertEncoderWeights &weights) const {
  const auto &config = config_;
  if (weights.layers.size() != static_cast<size_t>(config.layers))
    throw std::invalid_argument("ModernBERT layer weight count mismatch");
  auto hidden =
      modules::EmbeddingModule({config.vocab_size, config.hidden_size})
          .build(ctx, input_ids, weights.embedding);
  hidden = modules::LayerNormModule(
               {config.hidden_size, config.norm_eps, true, false})
               .build(ctx, hidden,
                      {weights.embedding_norm, std::nullopt});
  for (int64_t layer = 0; layer < config.layers; ++layer) {
    const auto &layer_weights =
        weights.layers[static_cast<size_t>(layer)];
    auto attn_input = hidden;
    if (layer_weights.attention_norm.has_value()) {
      attn_input =
          modules::LayerNormModule(
              {config.hidden_size, config.norm_eps, true, false})
              .build(ctx, hidden, {*layer_weights.attention_norm, std::nullopt});
    }
    const bool sliding =
        config.layer_attention[static_cast<size_t>(layer)] ==
        ModernBertAttentionKind::Sliding;
    auto attn = build_modernbert_attention(
        ctx, attn_input, sliding ? sliding_attention_mask : full_attention_mask,
        positions, layer_weights, config,
        sliding ? config.sliding_rope_theta
                : config.full_rope_theta);
    hidden = modules::AddModule{}.build(ctx, hidden, attn);
    auto mlp_input =
        modules::LayerNormModule(
            {config.hidden_size, config.norm_eps, true, false})
            .build(ctx, hidden, {layer_weights.mlp_norm, std::nullopt});
    hidden = modules::AddModule{}.build(
        ctx, hidden, build_modernbert_mlp(ctx, mlp_input, layer_weights, config));
  }
  hidden = modules::LayerNormModule(
               {config.hidden_size, config.norm_eps, true, false})
               .build(ctx, hidden,
                      {weights.final_norm, std::nullopt});
  return modules::MaskingModule{}.build(ctx, hidden, mask);
}


ModernBertEncoderModule::ModernBertEncoderModule(ModernBertEncoderConfig config) : config_(std::move(config)) {
    if (config_.hidden_size <= 0 || config_.layers <= 0 || config_.attention_heads <= 0 ||
        config_.intermediate_size <= 0 || config_.vocab_size <= 0 ||
        config_.hidden_size % config_.attention_heads != 0 ||
        (config_.hidden_size / config_.attention_heads) % 2 != 0 ||
        config_.layer_attention.size() != static_cast<size_t>(config_.layers) ||
        config_.sliding_window < 0 || !(config_.norm_eps > 0) ||
        !(config_.full_rope_theta > 0) || !(config_.sliding_rope_theta > 0))
        throw std::invalid_argument("invalid ModernBERT encoder configuration");
}

ModernBertEncoderWeights load_modernbert_encoder_weights(core::BackendWeightStore &store,
    const assets::TensorSource &source, const std::string &prefix,
    const ModernBertEncoderConfig &config, assets::TensorStorageType storage) {
    ModernBertEncoderModule validated(config);
    ModernBertEncoderWeights weights;
    weights.embedding = store.load_tensor(source, prefix + ".embeddings.tok_embeddings.weight",
        storage, {config.vocab_size, config.hidden_size});
    weights.embedding_norm = binding::norm_weight_from_source(store, source, prefix + ".embeddings.norm", config.hidden_size).weight.value();
    weights.final_norm = binding::norm_weight_from_source(store, source, prefix + ".final_norm", config.hidden_size).weight.value();
    for (int64_t layer = 0; layer < config.layers; ++layer)
        weights.layers.push_back(load_modernbert_layer(store, source, prefix + ".layers." + std::to_string(layer),
            storage, config, layer));
    return weights;
}



class ModernBertEncoderRuntime::Impl {
public:
    Impl(core::ExecutionContext &execution, ModernBertEncoderConfig config,
        ModernBertEncoderRuntimeWeights weights, ModernBertEncoderRuntimeOptions options)
        : execution(execution), config(std::move(config)), weights(std::move(weights)),
          options(std::move(options)), module(this->config) {
        if (!this->weights.storage) throw std::invalid_argument("ModernBERT requires owned weight storage");
    }

    struct Graph {
        Graph(Impl &owner, int64_t length)
            : length(length), prepared(owner.execution,
                {owner.options.label, owner.options.graph_metadata_bytes, owner.options.graph_nodes}) {
            auto &ctx = prepared.build_context();
            ids = core::make_tensor(ctx, GGML_TYPE_I32, core::TensorShape::from_dims({1, length}));
            mask = core::make_tensor(ctx, GGML_TYPE_I32, ids.shape);
            positions = core::make_tensor(ctx, GGML_TYPE_I32, core::TensorShape::from_dims({length}));
            const auto attention_shape = core::TensorShape::from_dims({1, owner.config.attention_heads, length, length});
            has_full = std::find(owner.config.layer_attention.begin(), owner.config.layer_attention.end(),
                ModernBertAttentionKind::Full) != owner.config.layer_attention.end();
            has_local = std::find(owner.config.layer_attention.begin(), owner.config.layer_attention.end(),
                ModernBertAttentionKind::Sliding) != owner.config.layer_attention.end();
            if (has_full) { full_mask = core::make_tensor(ctx, GGML_TYPE_F32, attention_shape); ggml_set_input(full_mask.tensor); }
            if (has_local) { local_mask = core::make_tensor(ctx, GGML_TYPE_F32, attention_shape); ggml_set_input(local_mask.tensor); }
            for (auto tensor : {ids.tensor, mask.tensor, positions.tensor}) ggml_set_input(tensor);
            output = core::ensure_backend_addressable_layout(ctx,
                owner.module.build(ctx, ids, mask, full_mask, local_mask, positions, owner.weights.encoder));
            ggml_set_output(output.tensor);
            ggml_build_forward_expand(prepared.graph(), output.tensor);
            prepared.allocate();
            debug::timing_log_scalar(owner.options.label + ".graph.buffer_mb",
                prepared.workspace_bytes() / (1024.0 * 1024.0));
        }

        int64_t length;
        bool has_full = false, has_local = false;
        core::PreparedGraph prepared;
        core::TensorValue ids, mask, positions, full_mask, local_mask, output;
    };

    std::vector<float> encode(const std::vector<int32_t> &ids, const std::vector<uint8_t> &mask) {
        const auto started = std::chrono::steady_clock::now();
        if (ids.empty() || ids.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max()))
            throw std::invalid_argument("ModernBERT requires a nonempty int32-length sequence");
        if (!mask.empty() && (mask.size() != ids.size() ||
            std::any_of(mask.begin(), mask.end(), [](uint8_t value) { return value > 1; })))
            throw std::invalid_argument("ModernBERT token mask must contain one 0/1 per token");
        for (const auto id : ids)
            if (id < 0 || id >= config.vocab_size) throw std::invalid_argument("ModernBERT token ID is outside the vocabulary");
        const auto length = static_cast<int64_t>(ids.size());
        const bool rebuild = !graph || graph->length != length;
        if (rebuild) {
            graph.reset();
            graph = std::make_unique<Graph>(*this, length);
        }
        debug::timing_log_scalar(options.label + ".graph_rebuild", rebuild);
        std::vector<int32_t> token_mask(ids.size(), 1), positions(ids.size());
        if (!mask.empty()) std::copy(mask.begin(), mask.end(), token_mask.begin());
        std::iota(positions.begin(), positions.end(), 0);
        core::write_tensor_i32(graph->ids, ids);
        core::write_tensor_i32(graph->mask, token_mask);
        // Refresh positions too: gallocr may recycle their storage during a run.
        core::write_tensor_i32(graph->positions, positions);
        const auto mask_size = static_cast<size_t>(config.attention_heads * length * length);
        std::vector<float> full(graph->has_full ? mask_size : 0, -1.e9F);
        std::vector<float> local(graph->has_local ? mask_size : 0, -1.e9F);
        for (int64_t head = 0; head < config.attention_heads; ++head)
            for (int64_t query = 0; query < length; ++query)
                for (int64_t key = 0; key < length; ++key) {
                    const size_t index = static_cast<size_t>((head * length + query) * length + key);
                    if (!token_mask[static_cast<size_t>(key)]) continue;
                    if (graph->has_full) full[index] = 0;
                    const auto distance = query > key ? query - key : key - query;
                    if (graph->has_local && (config.sliding_window == 0 || distance <= config.sliding_window)) local[index] = 0;
                }
        if (graph->has_full) core::write_tensor_f32(graph->full_mask, full);
        if (graph->has_local) core::write_tensor_f32(graph->local_mask, local);
        core::set_backend_threads(execution.backend(), execution.config().threads);
        graph->prepared.compute();
        auto result = core::read_tensor_f32(graph->output.tensor);
        debug::timing_log_scalar(options.label + ".wall_ms", debug::elapsed_ms(started));
        return result;
    }

    core::ExecutionContext &execution;
    ModernBertEncoderConfig config;
    ModernBertEncoderRuntimeWeights weights;
    ModernBertEncoderRuntimeOptions options;
    ModernBertEncoderModule module;
    std::unique_ptr<Graph> graph;
};

ModernBertEncoderRuntime::ModernBertEncoderRuntime(core::ExecutionContext &execution, ModernBertEncoderConfig config,
    ModernBertEncoderRuntimeWeights weights, ModernBertEncoderRuntimeOptions options)
    : impl_(std::make_unique<Impl>(execution, std::move(config), std::move(weights), std::move(options))) {}
ModernBertEncoderRuntime::~ModernBertEncoderRuntime() = default;
std::vector<float> ModernBertEncoderRuntime::encode(const std::vector<int32_t> &ids, const std::vector<uint8_t> &mask) {
    return impl_->encode(ids, mask);
}
void ModernBertEncoderRuntime::release_graphs() { impl_->graph.reset(); }

} // namespace engine::modules
