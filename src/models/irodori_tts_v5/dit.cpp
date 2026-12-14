#include "engine/models/irodori_tts_v5/dit.h"

#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/attention/scaled_dot_product_attention.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/optimizations/fast_projection_modules.h"
#include "engine/framework/modules/positional_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/weight_binding.h"
#include "engine/framework/sampling/flow_sampler_runtime.h"
#include "engine/models/irodori_tts_v5/schedule.h"
#include "graph.h"

#include <ggml-alloc.h>
#include <ggml.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace engine::models::irodori_tts_v5 {
namespace {

namespace binding = modules::binding;
using Clock = std::chrono::steady_clock;

constexpr size_t kWeightContextBytes = 32ull * 1024ull * 1024ull;
constexpr size_t kIoContextBytes = 64ull * 1024ull * 1024ull;

// The condition streams of the joint attention, in the order Python
// concatenates their keys after the target's own.
enum Stream { kText = 0, kSpeaker, kVoice, kStyle, kPrefix, kStreamCount };
constexpr const char *kStreamNames[kStreamCount] = {"text", "speaker", "voice", "style", "latent"};

struct LowRankAdaLNWeights {
  modules::LinearWeights shift_down, shift_up, scale_down, scale_up, gate_down, gate_up;
};

struct AttentionWeights {
  modules::LinearWeights wq, wk, wv, gate, qkvg, wo;
  std::array<modules::LinearWeights, kStreamCount> wk_context;
  std::array<modules::LinearWeights, kStreamCount> wv_context;
  core::TensorValue q_norm, k_norm;
};

struct BlockWeights {
  AttentionWeights attention;
  LowRankAdaLNWeights attention_adaln;
  LowRankAdaLNWeights mlp_adaln;
  modules::LinearWeights mlp_w1, mlp_w2, mlp_w3;
};

struct DiTWeights {
  std::shared_ptr<core::BackendWeightStore> store;
  core::TensorValue timestep_freqs;
  modules::LinearWeights cond_fc0, cond_fc1, cond_fc2;
  std::optional<std::array<modules::LinearWeights, 3>> delta_cond;
  modules::LinearWeights in_proj;
  std::vector<BlockWeights> blocks;
  core::TensorValue out_norm;
  modules::LinearWeights out_proj;
};

struct LayerContextKV {
  core::TensorValue k;
  core::TensorValue v;
};

struct AdaLNModulation {
  core::TensorValue shift, scale, gate;
};

struct LayerModulation {
  AdaLNModulation attention;
  AdaLNModulation mlp;
};

int64_t head_dim(const IrodoriV5Config &config) { return config.model_dim / config.num_heads; }

int64_t ffn_dim(const IrodoriV5Config &config) {
  return static_cast<int64_t>(static_cast<double>(config.model_dim) * static_cast<double>(config.mlp_ratio));
}

int64_t stream_dim(const IrodoriV5Config &config, int stream) {
  switch (stream) {
  case kText: return config.text_dim;
  case kSpeaker: return config.speaker_dim;
  case kVoice:
  case kStyle: return config.caption_dim;
  default: return config.prefix_dim;
  }
}

std::vector<float> make_timestep_freqs(int64_t dim) {
  const int64_t half = dim / 2;
  std::vector<float> freqs(static_cast<size_t>(half));
  for (int64_t i = 0; i < half; ++i) {
    freqs[static_cast<size_t>(i)] =
        1000.0F * std::exp(-std::log(10000.0F) * static_cast<float>(i) / static_cast<float>(half));
  }
  return freqs;
}

assets::TensorStorageType derived_storage_type(const assets::TensorSource &source, const std::string &name,
                                               assets::TensorStorageType requested) {
  if (requested != assets::TensorStorageType::Native) {
    return requested;
  }
  return assets::tensor_storage_type_for_dtype(source.require_metadata(name).dtype);
}

// q, k, v and gate in one weight, for the packed projection on CUDA.
modules::LinearWeights load_packed_qkvg(core::BackendWeightStore &store, const assets::TensorSource &source,
                                        const std::string &prefix, assets::TensorStorageType storage_type,
                                        int64_t dim) {
  const auto shape = std::vector<int64_t>{dim, dim};
  std::vector<float> packed(static_cast<size_t>(4 * dim * dim));
  size_t offset = 0;
  for (const char *name : {".wq.weight", ".wk.weight", ".wv.weight", ".gate.weight"}) {
    const auto values = source.require_f32(prefix + name, shape);
    std::copy(values.begin(), values.end(), packed.begin() + static_cast<std::ptrdiff_t>(offset));
    offset += values.size();
  }
  modules::LinearWeights weights;
  weights.weight = store.make_from_f32(core::TensorShape::from_dims({4 * dim, dim}),
                                       derived_storage_type(source, prefix + ".wq.weight", storage_type),
                                       std::move(packed));
  return weights;
}

LowRankAdaLNWeights load_adaln(core::BackendWeightStore &store, const assets::TensorSource &source,
                               const std::string &prefix, assets::TensorStorageType storage_type,
                               const IrodoriV5Config &config) {
  const int64_t dim = config.model_dim;
  const int64_t rank = config.adaln_rank;
  LowRankAdaLNWeights w;
  w.shift_down = binding::linear_from_source(store, source, prefix + ".shift_down", storage_type, rank, dim, false);
  w.shift_up = binding::linear_from_source(store, source, prefix + ".shift_up", storage_type, dim, rank, true);
  w.scale_down = binding::linear_from_source(store, source, prefix + ".scale_down", storage_type, rank, dim, false);
  w.scale_up = binding::linear_from_source(store, source, prefix + ".scale_up", storage_type, dim, rank, true);
  w.gate_down = binding::linear_from_source(store, source, prefix + ".gate_down", storage_type, rank, dim, false);
  w.gate_up = binding::linear_from_source(store, source, prefix + ".gate_up", storage_type, dim, rank, true);
  return w;
}

DiTWeights load_weights(const IrodoriV5Assets &assets, ggml_backend_t backend, core::BackendType backend_type,
                        size_t weight_context_bytes, assets::TensorStorageType storage_type) {
  const auto &config = assets.config;
  const auto &source = *assets.model_weights;
  const int64_t dim = config.model_dim;
  DiTWeights w;
  w.store = std::make_shared<core::BackendWeightStore>(
      backend, backend_type, "irodori_tts_v5.dit.weights",
      weight_context_bytes == 0 ? kWeightContextBytes : weight_context_bytes);
  auto &store = *w.store;
  w.timestep_freqs = store.make_f32(core::TensorShape::from_dims({config.timestep_embed_dim / 2}),
                                    make_timestep_freqs(config.timestep_embed_dim));
  w.cond_fc0 = binding::linear_from_source(store, source, "cond_module.0", storage_type, dim,
                                           config.timestep_embed_dim, false);
  w.cond_fc1 = binding::linear_from_source(store, source, "cond_module.2", storage_type, dim, dim, false);
  w.cond_fc2 = binding::linear_from_source(store, source, "cond_module.4", storage_type, 3 * dim, dim, false);
  if (config.meanflow) {
    w.delta_cond = std::array<modules::LinearWeights, 3>{
        binding::linear_from_source(store, source, "delta_cond_module.0", storage_type, dim,
                                    config.timestep_embed_dim, false),
        binding::linear_from_source(store, source, "delta_cond_module.2", storage_type, dim, dim, false),
        binding::linear_from_source(store, source, "delta_cond_module.4", storage_type, 3 * dim, dim, false)};
  }
  w.in_proj = binding::linear_from_source(store, source, "in_proj", storage_type, dim, config.latent_dim, true);
  for (int64_t layer = 0; layer < config.num_layers; ++layer) {
    const std::string prefix = "blocks." + std::to_string(layer);
    const std::string attn = prefix + ".attention";
    BlockWeights block;
    if (backend_type == core::BackendType::Cuda) {
      block.attention.qkvg = load_packed_qkvg(store, source, attn, storage_type, dim);
    } else {
      block.attention.wq = binding::linear_from_source(store, source, attn + ".wq", storage_type, dim, dim, false);
      block.attention.wk = binding::linear_from_source(store, source, attn + ".wk", storage_type, dim, dim, false);
      block.attention.wv = binding::linear_from_source(store, source, attn + ".wv", storage_type, dim, dim, false);
      block.attention.gate =
          binding::linear_from_source(store, source, attn + ".gate", storage_type, dim, dim, false);
    }
    for (int stream = 0; stream < kStreamCount; ++stream) {
      const int64_t in_dim = stream_dim(config, stream);
      block.attention.wk_context[static_cast<size_t>(stream)] = binding::linear_from_source(
          store, source, attn + ".wk_" + kStreamNames[stream], storage_type, dim, in_dim, false);
      block.attention.wv_context[static_cast<size_t>(stream)] = binding::linear_from_source(
          store, source, attn + ".wv_" + kStreamNames[stream], storage_type, dim, in_dim, false);
    }
    block.attention.wo = binding::linear_from_source(store, source, attn + ".wo", storage_type, dim, dim, false);
    block.attention.q_norm = store.load_f32_tensor(source, attn + ".q_norm.weight", {config.num_heads, head_dim(config)});
    block.attention.k_norm = store.load_f32_tensor(source, attn + ".k_norm.weight", {config.num_heads, head_dim(config)});
    block.attention_adaln = load_adaln(store, source, prefix + ".attention_adaln", storage_type, config);
    block.mlp_adaln = load_adaln(store, source, prefix + ".mlp_adaln", storage_type, config);
    block.mlp_w1 = binding::linear_from_source(store, source, prefix + ".mlp.w1", storage_type, ffn_dim(config), dim, false);
    block.mlp_w2 = binding::linear_from_source(store, source, prefix + ".mlp.w2", storage_type, dim, ffn_dim(config), false);
    block.mlp_w3 = binding::linear_from_source(store, source, prefix + ".mlp.w3", storage_type, ffn_dim(config), dim, false);
    w.blocks.push_back(std::move(block));
  }
  w.out_norm = store.load_f32_tensor(source, "out_norm.weight", {dim});
  w.out_proj = binding::linear_from_source(store, source, "out_proj", storage_type, config.latent_dim, dim, true);
  store.upload();
  return w;
}

core::TensorValue linear(core::ModuleBuildContext &ctx, const core::TensorValue &input,
                         const modules::LinearWeights &weights, int64_t in_features, int64_t out_features,
                         bool bias) {
  return modules::LinearModule(binding::linear_config(in_features, out_features, bias)).build(ctx, input, weights);
}

core::TensorValue reshape_heads(core::ModuleBuildContext &ctx, const core::TensorValue &input, int64_t heads,
                                int64_t dim) {
  return core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, input),
                              core::TensorShape::from_dims({input.shape.dims[0], input.shape.dims[1], heads, dim}));
}

// RMSNorm over the head dimension with a scale per (head, channel).
core::TensorValue head_rms_norm(core::ModuleBuildContext &ctx, const core::TensorValue &input,
                                const core::TensorValue &weight, float eps) {
  auto normalized = core::wrap_tensor(
      ggml_rms_norm(ctx.ggml, core::ensure_backend_addressable_layout(ctx, input).tensor, eps), input.shape,
      GGML_TYPE_F32);
  auto weight_view = core::reshape_tensor(
      ctx, weight, core::TensorShape::from_dims({1, 1, input.shape.dims[2], input.shape.dims[3]}));
  return core::wrap_tensor(
      ggml_mul(ctx.ggml, normalized.tensor, modules::RepeatModule({normalized.shape}).build(ctx, weight_view).tensor),
      input.shape, GGML_TYPE_F32);
}

// Python's half_rotary: interleaved-pair rotary embedding on the first half of
// the heads at `positions`; the other half carries no position.
core::TensorValue half_rotary(core::ModuleBuildContext &ctx, const core::TensorValue &input,
                              const core::TensorValue &positions, int64_t dim) {
  const int64_t half_heads = input.shape.dims[2] / 2;
  auto rot = modules::SliceModule({2, 0, half_heads}).build(ctx, input);
  auto passthrough = modules::SliceModule({2, half_heads, input.shape.dims[2] - half_heads}).build(ctx, input);
  rot = modules::RoPEModule({dim, GGML_ROPE_TYPE_NORMAL, 10000.0F}).build(ctx, rot, positions);
  return modules::ConcatModule({2}).build(ctx, rot, passthrough);
}

core::TensorValue timestep_embedding(core::ModuleBuildContext &ctx, const core::TensorValue &t,
                                     const DiTWeights &weights, const IrodoriV5Config &config) {
  const int64_t batch = t.shape.dims[0];
  const int64_t half = config.timestep_embed_dim / 2;
  auto freqs = core::reshape_tensor(ctx, weights.timestep_freqs, core::TensorShape::from_dims({1, half}));
  freqs = modules::RepeatModule({core::TensorShape::from_dims({batch, half})}).build(ctx, freqs);
  auto t_expanded = core::reshape_tensor(ctx, t, core::TensorShape::from_dims({batch, 1}));
  t_expanded = modules::RepeatModule({core::TensorShape::from_dims({batch, half})}).build(ctx, t_expanded);
  auto args = modules::MulModule{}.build(ctx, t_expanded, freqs);
  auto cos_part = core::wrap_tensor(ggml_cos(ctx.ggml, args.tensor), args.shape, GGML_TYPE_F32);
  auto sin_part = core::wrap_tensor(ggml_sin(ctx.ggml, args.tensor), args.shape, GGML_TYPE_F32);
  return modules::ConcatModule({1}).build(ctx, cos_part, sin_part);
}

// MeanFlow interval conditioning: the embedded interval length through
// delta_cond_module, added to the time condition.
core::TensorValue meanflow_conditioning(core::ModuleBuildContext &ctx, const core::TensorValue &interval_embedding,
                                        const core::TensorValue &time_condition,
                                        const std::array<modules::LinearWeights, 3> &weights,
                                        const IrodoriV5Config &config) {
  auto delta = linear(ctx, interval_embedding, weights[0], config.timestep_embed_dim, config.model_dim, false);
  delta = modules::SiluModule{}.build(ctx, delta);
  delta = linear(ctx, delta, weights[1], config.model_dim, config.model_dim, false);
  delta = modules::SiluModule{}.build(ctx, delta);
  delta = linear(ctx, delta, weights[2], config.model_dim, 3 * config.model_dim, false);
  delta = core::reshape_tensor(ctx, delta, time_condition.shape);
  return modules::AddModule{}.build(ctx, time_condition, delta);
}

core::TensorValue adaln_part(core::ModuleBuildContext &ctx, const core::TensorValue &input,
                             const modules::LinearWeights &down, const modules::LinearWeights &up,
                             const IrodoriV5Config &config) {
  auto hidden = modules::SiluModule{}.build(ctx, input);
  hidden = linear(ctx, hidden, down, config.model_dim, config.adaln_rank, false);
  hidden = linear(ctx, hidden, up, config.adaln_rank, config.model_dim, true);
  return modules::AddModule{}.build(ctx, hidden, input);
}

AdaLNModulation adaln_modulation(core::ModuleBuildContext &ctx, const core::TensorValue &cond_embed,
                                 const LowRankAdaLNWeights &w, const IrodoriV5Config &config) {
  const int64_t dim = config.model_dim;
  auto shift = modules::SliceModule({2, 0, dim}).build(ctx, cond_embed);
  auto scale = modules::SliceModule({2, dim, dim}).build(ctx, cond_embed);
  auto gate = modules::SliceModule({2, 2 * dim, dim}).build(ctx, cond_embed);
  return {adaln_part(ctx, shift, w.shift_down, w.shift_up, config),
          adaln_part(ctx, scale, w.scale_down, w.scale_up, config),
          modules::TanhModule{}.build(ctx, adaln_part(ctx, gate, w.gate_down, w.gate_up, config))};
}

// Every block's AdaLN shift, scale and gate for each of the `steps` times
// (and interval lengths of a MeanFlow model), (steps, 1, model_dim) each.
std::vector<LayerModulation> modulation_cache(core::ModuleBuildContext &ctx, const core::TensorValue &t,
                                              const std::optional<core::TensorValue> &interval,
                                              const DiTWeights &weights, const IrodoriV5Config &config) {
  const int64_t dim = config.model_dim;
  auto hidden = timestep_embedding(ctx, t, weights, config);
  hidden = linear(ctx, hidden, weights.cond_fc0, config.timestep_embed_dim, dim, false);
  hidden = modules::SiluModule{}.build(ctx, hidden);
  hidden = linear(ctx, hidden, weights.cond_fc1, dim, dim, false);
  hidden = modules::SiluModule{}.build(ctx, hidden);
  hidden = linear(ctx, hidden, weights.cond_fc2, dim, 3 * dim, false);
  auto cond_embed =
      core::reshape_tensor(ctx, hidden, core::TensorShape::from_dims({hidden.shape.dims[0], 1, hidden.shape.dims[1]}));
  if (interval) {
    cond_embed = meanflow_conditioning(ctx, timestep_embedding(ctx, *interval, weights, config),
                                                     cond_embed, weights.delta_cond.value(), config);
  }
  std::vector<LayerModulation> out;
  for (const auto &block : weights.blocks) {
    out.push_back({adaln_modulation(ctx, cond_embed, block.attention_adaln, config),
                   adaln_modulation(ctx, cond_embed, block.mlp_adaln, config)});
  }
  return out;
}

core::TensorValue select_step(core::ModuleBuildContext &ctx, const core::TensorValue &cache,
                              const core::TensorValue &step_index, int64_t dim) {
  auto flat = core::reshape_tensor(ctx, cache, core::TensorShape::from_dims({cache.shape.dims[0], dim}));
  auto selected = core::wrap_tensor(
      ggml_get_rows(ctx.ggml, core::ensure_backend_addressable_layout(ctx, flat).tensor, step_index.tensor),
      core::TensorShape::from_dims({1, dim}), GGML_TYPE_F32);
  return core::reshape_tensor(ctx, selected, core::TensorShape::from_dims({1, 1, dim}));
}

struct AdaLNOutput {
  core::TensorValue hidden;
  core::TensorValue gate;
};

AdaLNOutput apply_adaln(core::ModuleBuildContext &ctx, const core::TensorValue &x, const AdaLNModulation &m,
                        const IrodoriV5Config &config) {
  auto hidden = modules::RMSNormModule({config.model_dim, config.norm_eps, false, false})
                    .build(ctx, x, {std::nullopt, std::nullopt});
  auto one_plus_scale =
      core::wrap_tensor(ggml_scale_bias(ctx.ggml, m.scale.tensor, 1.0F, 1.0F), m.scale.shape, GGML_TYPE_F32);
  auto scaled = core::wrap_tensor(ggml_mul(ctx.ggml, hidden.tensor, one_plus_scale.tensor), hidden.shape,
                                  GGML_TYPE_F32);
  hidden = core::wrap_tensor(ggml_add(ctx.ggml, scaled.tensor, m.shift.tensor), hidden.shape, GGML_TYPE_F32);
  return {hidden, m.gate};
}

// Projected keys and values of one block's condition streams, concatenated
// in stream order. `states` holds (batch, tokens, dim) per stream, or an
// empty value for an absent stream; the preceding audio's keys are rotated to
// `prefix_positions`.
LayerContextKV layer_context_kv(core::ModuleBuildContext &ctx,
                                const std::array<core::TensorValue, kStreamCount> &states,
                                const core::TensorValue &prefix_positions, const AttentionWeights &w,
                                const IrodoriV5Config &config) {
  const int64_t dim = head_dim(config);
  LayerContextKV out;
  for (int stream = 0; stream < kStreamCount; ++stream) {
    const auto &state = states[static_cast<size_t>(stream)];
    if (state.tensor == nullptr) {
      continue;
    }
    const int64_t in_dim = stream_dim(config, stream);
    auto k = linear(ctx, state, w.wk_context[static_cast<size_t>(stream)], in_dim, config.model_dim, false);
    auto v = linear(ctx, state, w.wv_context[static_cast<size_t>(stream)], in_dim, config.model_dim, false);
    k = head_rms_norm(ctx, reshape_heads(ctx, k, config.num_heads, dim), w.k_norm, config.norm_eps);
    if (stream == kPrefix) {
      k = half_rotary(ctx, k, prefix_positions, dim);
    }
    k = core::ensure_backend_addressable_layout(ctx, k);
    v = core::ensure_backend_addressable_layout(ctx, reshape_heads(ctx, v, config.num_heads, dim));
    if (out.k.tensor == nullptr) {
      out.k = k;
      out.v = v;
    } else {
      out.k = modules::ConcatModule({1}).build(ctx, out.k, k);
      out.v = modules::ConcatModule({1}).build(ctx, out.v, v);
    }
  }
  out.k = core::ensure_backend_addressable_layout(ctx, out.k);
  out.v = core::ensure_backend_addressable_layout(ctx, out.v);
  return out;
}

core::TensorValue joint_attention(core::ModuleBuildContext &ctx, const core::TensorValue &x,
                                  const core::TensorValue &attention_mask, const core::TensorValue &positions,
                                  const AttentionWeights &w, const IrodoriV5Config &config,
                                  const LayerContextKV &context) {
  const int64_t dim = head_dim(config);
  const int64_t model_dim = config.model_dim;
  core::TensorValue q, k, v, gate;
  if (ctx.backend_type == core::BackendType::Cuda) {
    auto packed = modules::FastPackedProjection4Module({model_dim, 4 * model_dim}).build(ctx, x, w.qkvg);
    q = core::ensure_backend_addressable_layout(ctx, modules::SliceModule({2, 0, model_dim}).build(ctx, packed));
    k = core::ensure_backend_addressable_layout(ctx, modules::SliceModule({2, model_dim, model_dim}).build(ctx, packed));
    v = core::ensure_backend_addressable_layout(ctx,
                                                modules::SliceModule({2, 2 * model_dim, model_dim}).build(ctx, packed));
    gate = modules::SigmoidModule{}.build(
        ctx, core::ensure_backend_addressable_layout(
                 ctx, modules::SliceModule({2, 3 * model_dim, model_dim}).build(ctx, packed)));
  } else {
    q = linear(ctx, x, w.wq, model_dim, model_dim, false);
    k = linear(ctx, x, w.wk, model_dim, model_dim, false);
    v = linear(ctx, x, w.wv, model_dim, model_dim, false);
    gate = modules::SigmoidModule{}.build(ctx, linear(ctx, x, w.gate, model_dim, model_dim, false));
  }
  q = half_rotary(ctx, head_rms_norm(ctx, reshape_heads(ctx, q, config.num_heads, dim), w.q_norm, config.norm_eps),
                  positions, dim);
  k = half_rotary(ctx, head_rms_norm(ctx, reshape_heads(ctx, k, config.num_heads, dim), w.k_norm, config.norm_eps),
                  positions, dim);
  v = reshape_heads(ctx, v, config.num_heads, dim);
  k = core::ensure_backend_addressable_layout(ctx, modules::ConcatModule({1}).build(ctx, k, context.k));
  v = core::ensure_backend_addressable_layout(ctx, modules::ConcatModule({1}).build(ctx, v, context.v));
  auto q_heads = modules::TransposeModule({{0, 2, 1, 3}, q.shape.rank}).build(ctx, q);
  auto k_heads = modules::TransposeModule({{0, 2, 1, 3}, k.shape.rank}).build(ctx, k);
  auto v_heads = modules::TransposeModule({{0, 2, 1, 3}, v.shape.rank}).build(ctx, v);
  auto out = modules::ScaledDotProductAttentionModule(
                 {dim, modules::ScaledDotProductAttentionLowering::FlashPreserveViews, GGML_PREC_F32,
                  modules::AttentionCausality::NonCausal})
                 .build(ctx, core::ensure_backend_addressable_layout(ctx, q_heads), k_heads, v_heads, attention_mask);
  out = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, out),
                             core::TensorShape::from_dims({x.shape.dims[0], x.shape.dims[1], model_dim}));
  out = modules::MulModule{}.build(ctx, out, gate);
  return linear(ctx, out, w.wo, model_dim, model_dim, false);
}

core::TensorValue dit(core::ModuleBuildContext &ctx, const core::TensorValue &x_t,
                      const core::TensorValue &attention_mask, const core::TensorValue &positions,
                      const DiTWeights &weights, const IrodoriV5Config &config,
                      const std::vector<LayerContextKV> &context, const std::vector<LayerModulation> &modulation) {
  const int64_t dim = config.model_dim;
  auto hidden = linear(ctx, x_t, weights.in_proj, config.latent_dim, dim, true);
  for (size_t layer = 0; layer < weights.blocks.size(); ++layer) {
    const auto &block = weights.blocks[layer];
    auto attn_in = apply_adaln(ctx, hidden, modulation[layer].attention, config);
    auto attn = joint_attention(ctx, attn_in.hidden, attention_mask, positions, block.attention, config,
                                context[layer]);
    hidden = core::wrap_tensor(
        ggml_add(ctx.ggml, hidden.tensor, ggml_mul(ctx.ggml, attn.tensor, attn_in.gate.tensor)), hidden.shape,
        GGML_TYPE_F32);
    auto mlp_in = apply_adaln(ctx, hidden, modulation[layer].mlp, config);
    auto gate = modules::SiluModule{}.build(ctx, linear(ctx, mlp_in.hidden, block.mlp_w1, dim, ffn_dim(config), false));
    auto up = linear(ctx, mlp_in.hidden, block.mlp_w3, dim, ffn_dim(config), false);
    auto mlp = linear(ctx, modules::MulModule{}.build(ctx, gate, up), block.mlp_w2, ffn_dim(config), dim, false);
    hidden = core::wrap_tensor(
        ggml_add(ctx.ggml, hidden.tensor, ggml_mul(ctx.ggml, mlp.tensor, mlp_in.gate.tensor)), hidden.shape,
        GGML_TYPE_F32);
  }
  hidden = modules::RMSNormModule({dim, config.norm_eps, true, false}).build(ctx, hidden, {weights.out_norm, std::nullopt});
  return linear(ctx, hidden, weights.out_proj, dim, config.latent_dim, true);
}

core::TensorValue sub_tensor(core::ModuleBuildContext &ctx, const core::TensorValue &lhs,
                             const core::TensorValue &rhs) {
  return core::wrap_tensor(ggml_sub(ctx.ggml, core::ensure_backend_addressable_layout(ctx, lhs).tensor,
                                    core::ensure_backend_addressable_layout(ctx, rhs).tensor),
                           lhs.shape, GGML_TYPE_F32);
}

// The conditional velocity (row 0) plus coefficient * (row 0 - row i) for
// each guidance term, added in term order as Python does.
core::TensorValue guided_velocity(core::ModuleBuildContext &ctx, const core::TensorValue &raw,
                                  const std::vector<core::TensorValue> &coefficients) {
  const auto cond = modules::SliceModule({0, 0, 1}).build(ctx, raw);
  auto velocity = cond;
  for (size_t i = 0; i < coefficients.size(); ++i) {
    auto branch = modules::SliceModule({0, static_cast<int64_t>(i + 1), 1}).build(ctx, raw);
    auto diff = sub_tensor(ctx, cond, branch);
    auto coefficient = modules::RepeatModule({diff.shape})
                           .build(ctx, core::reshape_tensor(ctx, coefficients[i],
                                                            core::TensorShape::from_dims({1, 1, 1})));
    velocity = modules::AddModule{}.build(ctx, velocity, modules::MulModule{}.build(ctx, diff, coefficient));
  }
  return velocity;
}

const char *branch_name(IrodoriV5Branch branch) {
  switch (branch) {
  case IrodoriV5Branch::Text: return "text";
  case IrodoriV5Branch::Speaker: return "speaker";
  case IrodoriV5Branch::Voice: return "voice";
  case IrodoriV5Branch::Style: return "style";
  default: return "tag";
  }
}

std::string pack_key(const std::vector<IrodoriV5Branch> &rows) {
  std::string key = "cond";
  for (const auto branch : rows) {
    key += std::string("+") + branch_name(branch);
  }
  return key;
}

}  // namespace

bool IrodoriV5Guidance::needs_tag_branch() const noexcept {
  const double text = std::max(0.0, text_scale);
  const bool later = text > 0.0 && min_t_tag > min_t;
  return tag_scale != text || later;
}

class IrodoriV5Sampler::Impl {
public:
  // Projected condition keys and values of one set of rows: the conditional
  // row followed by one row per dropped branch.
  class ContextPack {
  public:
    ContextPack(Impl &owner, const IrodoriV5Conditions &conditions, std::vector<IrodoriV5Branch> branches)
        : branches_(std::move(branches)), graph_(owner.backend_, owner.backend_type_, owner.threads_,
                                                 owner.graph_arena_bytes_, "irodori_tts_v5.dit.context") {
      const auto &config = owner.assets_->config;
      batch_ = 1 + static_cast<int64_t>(branches_.size());
      const bool has_tag =
          std::find(branches_.begin(), branches_.end(), IrodoriV5Branch::Tag) != branches_.end();
      const std::array<const IrodoriV5States *, kStreamCount> sources = {
          &conditions.text, &conditions.speaker, &conditions.voice, &conditions.style, &conditions.prefix};
      for (int stream = 0; stream < kStreamCount; ++stream) {
        tokens_[static_cast<size_t>(stream)] = sources[static_cast<size_t>(stream)]->tokens;
      }
      if (has_tag) {
        tokens_[kText] = std::max(tokens_[kText], conditions.untagged_text.tokens);
      }
      context_tokens_ = 0;
      for (const auto tokens : tokens_) {
        context_tokens_ += tokens;
      }
      // Row values and key masks.
      std::array<std::vector<float>, kStreamCount> values;
      key_mask_.assign(static_cast<size_t>(batch_ * context_tokens_), 0);
      for (int64_t row = 0; row < batch_; ++row) {
        const std::optional<IrodoriV5Branch> branch =
            row == 0 ? std::nullopt : std::optional<IrodoriV5Branch>(branches_[static_cast<size_t>(row - 1)]);
        int64_t key_offset = 0;
        for (int stream = 0; stream < kStreamCount; ++stream) {
          const int64_t tokens = tokens_[static_cast<size_t>(stream)];
          if (tokens == 0) {
            continue;
          }
          const int64_t dim = stream_dim(config, stream);
          auto &stream_values = values[static_cast<size_t>(stream)];
          stream_values.resize(static_cast<size_t>(batch_ * tokens * dim), 0.0F);
          const IrodoriV5States *source = sources[static_cast<size_t>(stream)];
          bool present = true;
          if (branch) {
            switch (*branch) {
            case IrodoriV5Branch::Text: present = stream != kText; break;
            case IrodoriV5Branch::Speaker: present = stream != kSpeaker; break;
            case IrodoriV5Branch::Voice: present = stream != kVoice; break;
            case IrodoriV5Branch::Style: present = stream != kStyle; break;
            case IrodoriV5Branch::Tag:
              if (stream == kText) {
                source = &conditions.untagged_text;
              }
              break;
            }
          }
          if (present) {
            std::copy(source->values.begin(), source->values.end(),
                      stream_values.begin() + static_cast<std::ptrdiff_t>(row * tokens * dim));
            std::fill_n(key_mask_.begin() + static_cast<std::ptrdiff_t>(row * context_tokens_ + key_offset),
                        source->tokens, uint8_t{1});
          }
          key_offset += tokens;
        }
      }

      std::array<core::TensorValue, kStreamCount> inputs;
      for (int stream = 0; stream < kStreamCount; ++stream) {
        const int64_t tokens = tokens_[static_cast<size_t>(stream)];
        if (tokens > 0) {
          inputs[static_cast<size_t>(stream)] = graph_.input(
              GGML_TYPE_F32, core::TensorShape::from_dims({batch_, tokens, stream_dim(config, stream)}));
        }
      }
      core::TensorValue prefix_positions;
      if (tokens_[kPrefix] > 0) {
        prefix_positions = graph_.input(GGML_TYPE_I32, core::TensorShape::from_dims({tokens_[kPrefix]}));
      }
      auto ctx = graph_.context();
      std::vector<core::TensorValue *> outputs;
      for (const auto &block : owner.weights_.blocks) {
        layers_.push_back(layer_context_kv(ctx, inputs, prefix_positions, block.attention, config));
      }
      for (auto &layer : layers_) {
        outputs.push_back(&layer.k);
        outputs.push_back(&layer.v);
      }
      graph_.finalize(outputs);
      for (int stream = 0; stream < kStreamCount; ++stream) {
        if (tokens_[static_cast<size_t>(stream)] > 0) {
          core::write_tensor_f32(inputs[static_cast<size_t>(stream)], values[static_cast<size_t>(stream)]);
        }
      }
      if (tokens_[kPrefix] > 0) {
        // The first frame of each patch, counted from the start of the preceding audio.
        std::vector<int32_t> positions(static_cast<size_t>(tokens_[kPrefix]));
        for (int64_t i = 0; i < tokens_[kPrefix]; ++i) {
          positions[static_cast<size_t>(i)] = static_cast<int32_t>(i * config.prefix_patch_size);
        }
        core::write_tensor_i32(prefix_positions, positions);
      }
      graph_.compute();
    }

    const std::vector<IrodoriV5Branch> &branches() const noexcept { return branches_; }
    int64_t batch() const noexcept { return batch_; }
    int64_t context_tokens() const noexcept { return context_tokens_; }
    const std::vector<uint8_t> &key_mask() const noexcept { return key_mask_; }
    const std::vector<LayerContextKV> &layers() const noexcept { return layers_; }

  private:
    std::vector<IrodoriV5Branch> branches_;
    StaticGraph graph_;
    int64_t batch_ = 1;
    std::array<int64_t, kStreamCount> tokens_{};
    int64_t context_tokens_ = 0;
    std::vector<uint8_t> key_mask_;
    std::vector<LayerContextKV> layers_;
  };

  // Every block's AdaLN modulation for each step of a schedule.
  class ModulationGraph {
  public:
    ModulationGraph(Impl &owner, const std::vector<float> &times, const std::vector<float> &intervals)
        : graph_(owner.backend_, owner.backend_type_, owner.threads_, owner.graph_arena_bytes_,
                 "irodori_tts_v5.dit.modulation"),
          steps_(static_cast<int64_t>(times.size())) {
      const auto &config = owner.assets_->config;
      auto t = graph_.input(GGML_TYPE_F32, core::TensorShape::from_dims({steps_}));
      std::optional<core::TensorValue> interval;
      if (config.meanflow) {
        interval = graph_.input(GGML_TYPE_F32, core::TensorShape::from_dims({steps_}));
      }
      auto ctx = graph_.context();
      layers_ = modulation_cache(ctx, t, interval, owner.weights_, config);
      std::vector<core::TensorValue *> outputs;
      for (auto &layer : layers_) {
        for (auto *m : {&layer.attention, &layer.mlp}) {
          outputs.push_back(&m->shift);
          outputs.push_back(&m->scale);
          outputs.push_back(&m->gate);
        }
      }
      graph_.finalize(outputs);
      core::write_tensor_f32(t, times);
      if (interval) {
        core::write_tensor_f32(*interval, intervals);
      }
      graph_.compute();
    }

    int64_t steps() const noexcept { return steps_; }
    const std::vector<LayerModulation> &layers() const noexcept { return layers_; }

  private:
    StaticGraph graph_;
    int64_t steps_ = 0;
    std::vector<LayerModulation> layers_;
  };

  // One velocity evaluation of `batch` rows of a context pack (its leading
  // rows), guided in graph when batch > 1.
  class StepGraph {
  public:
    StepGraph(Impl &owner, const ContextPack &pack, int64_t batch, const ModulationGraph &modulation,
              int64_t frames, int64_t target_start)
        : owner_(&owner), pack_(&pack), batch_(batch), frames_(frames) {
      const auto &config = owner.assets_->config;
      ggml_init_params params{owner.graph_arena_bytes_, nullptr, true};
      ctx_.reset(ggml_init(params));
      ggml_init_params io_params{kIoContextBytes, nullptr, true};
      io_ctx_.reset(ggml_init(io_params));
      if (ctx_ == nullptr || io_ctx_ == nullptr) {
        throw std::runtime_error("failed to initialize the Irodori-TTS v5 step graph context");
      }
      core::ModuleBuildContext ctx{ctx_.get(), "irodori_tts_v5.dit", owner.backend_type_};
      core::ModuleBuildContext io{io_ctx_.get(), "irodori_tts_v5.dit.io", owner.backend_type_};
      const int64_t dim = head_dim(config);
      x_t_ = core::make_tensor(io, GGML_TYPE_F32, core::TensorShape::from_dims({batch_, frames_, config.latent_dim}));
      step_index_ = core::make_tensor(io, GGML_TYPE_I32, core::TensorShape::from_dims({1}));
      attention_mask_ = core::make_tensor(
          io, GGML_TYPE_F16, core::TensorShape::from_dims({batch_, 1, frames_, frames_ + pack.context_tokens()}));
      positions_ = core::make_tensor(io, GGML_TYPE_I32, core::TensorShape::from_dims({frames_}));
      for (auto *tensor : {&x_t_, &step_index_, &attention_mask_, &positions_}) {
        ggml_set_input(tensor->tensor);
      }
      for (int64_t i = 1; i < batch_; ++i) {
        coefficients_.push_back(core::make_tensor(io, GGML_TYPE_F32, core::TensorShape::from_dims({1})));
        ggml_set_input(coefficients_.back().tensor);
      }
      // The context pack's K/V are read where they live, through leaf tensors
      // at the same addresses; a graph of fewer rows reads the leading ones.
      const auto context_shape =
          core::TensorShape::from_dims({batch_, pack.context_tokens(), config.num_heads, dim});
      auto alias = [&](const core::TensorValue &source) {
        if (source.tensor->buffer == nullptr || source.tensor->data == nullptr ||
            !ggml_is_contiguous(source.tensor)) {
          throw std::runtime_error("Irodori-TTS v5 context K/V is not allocated");
        }
        ggml_tensor *tensor = ggml_new_tensor_4d(ctx_.get(), GGML_TYPE_F32, source.tensor->ne[0],
                                                 source.tensor->ne[1], source.tensor->ne[2], batch_);
        if (ggml_backend_tensor_alloc(source.tensor->buffer, tensor, source.tensor->data) != GGML_STATUS_SUCCESS) {
          throw std::runtime_error("Irodori-TTS v5 context K/V alias allocation failed");
        }
        return core::wrap_tensor(tensor, context_shape, GGML_TYPE_F32);
      };
      std::vector<LayerContextKV> context;
      for (const auto &layer : pack.layers()) {
        context.push_back({alias(layer.k), alias(layer.v)});
      }
      for (const auto &layer : modulation.layers()) {
        LayerModulation inputs;
        LayerModulation selected;
        for (auto [source, input, out] :
             {std::tuple{&layer.attention.shift, &inputs.attention.shift, &selected.attention.shift},
              {&layer.attention.scale, &inputs.attention.scale, &selected.attention.scale},
              {&layer.attention.gate, &inputs.attention.gate, &selected.attention.gate},
              {&layer.mlp.shift, &inputs.mlp.shift, &selected.mlp.shift},
              {&layer.mlp.scale, &inputs.mlp.scale, &selected.mlp.scale},
              {&layer.mlp.gate, &inputs.mlp.gate, &selected.mlp.gate}}) {
          *input = core::make_tensor(io, GGML_TYPE_F32, source->shape);
          ggml_set_input(input->tensor);
          modulation_sources_.push_back({source, *input});
          *out = select_step(ctx, *input, step_index_, config.model_dim);
        }
        modulation_.push_back(selected);
      }
      auto output = dit(ctx, x_t_, attention_mask_, positions_, owner.weights_, config, context, modulation_);
      if (batch_ > 1) {
        output = guided_velocity(ctx, output, coefficients_);
      }
      output_ = core::ensure_backend_addressable_layout(ctx, output);
      ggml_set_output(output_.tensor);
      graph_ = ggml_new_graph_custom(ctx_.get(), 262144, false);
      ggml_build_forward_expand(graph_, output_.tensor);
      io_buffer_ = ggml_backend_alloc_ctx_tensors(io_ctx_.get(), owner.backend_);
      if (io_buffer_ == nullptr) {
        throw std::runtime_error("failed to allocate the Irodori-TTS v5 step graph inputs");
      }
      gallocr_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(owner.backend_));
      if (gallocr_ == nullptr || !ggml_gallocr_reserve(gallocr_, graph_) ||
          !ggml_gallocr_alloc_graph(gallocr_, graph_)) {
        throw std::runtime_error("failed to allocate the Irodori-TTS v5 step graph");
      }
      for (const auto &[source, input] : modulation_sources_) {
        ggml_backend_tensor_copy(source->tensor, input.tensor);
      }
      std::vector<int32_t> positions(static_cast<size_t>(frames_));
      for (int64_t i = 0; i < frames_; ++i) {
        positions[static_cast<size_t>(i)] = static_cast<int32_t>(target_start + i);
      }
      core::write_tensor_i32(positions_, positions);
      // The target's own keys are always valid; a condition key where its row has it.
      const int64_t keys = frames_ + pack.context_tokens();
      std::vector<float> mask(static_cast<size_t>(batch_ * frames_ * keys), -INFINITY);
      for (int64_t b = 0; b < batch_; ++b) {
        for (int64_t q = 0; q < frames_; ++q) {
          float *row = mask.data() + (b * frames_ + q) * keys;
          std::fill_n(row, frames_, 0.0F);
          for (int64_t k = 0; k < pack.context_tokens(); ++k) {
            if (pack.key_mask()[static_cast<size_t>(b * pack.context_tokens() + k)] != 0) {
              row[frames_ + k] = 0.0F;
            }
          }
        }
      }
      core::write_tensor_f16(attention_mask_, mask);
    }

    ~StepGraph() {
      core::release_backend_graph_resources(owner_->backend_, graph_);
      if (gallocr_ != nullptr) {
        ggml_gallocr_free(gallocr_);
      }
      if (io_buffer_ != nullptr) {
        ggml_backend_buffer_free(io_buffer_);
      }
    }

    const ContextPack *pack() const noexcept { return pack_; }
    int64_t batch() const noexcept { return batch_; }

    std::vector<float> run(const std::vector<float> &x_t, int64_t step, const std::vector<float> &coefficients) {
      const auto &config = owner_->assets_->config;
      const int64_t elems = frames_ * config.latent_dim;
      if (static_cast<int64_t>(x_t.size()) != elems ||
          static_cast<int64_t>(coefficients.size()) != batch_ - 1) {
        throw std::runtime_error("Irodori-TTS v5 step input shape mismatch");
      }
      const int32_t index = static_cast<int32_t>(step);
      core::write_tensor_i32(step_index_, &index, 1);
      for (size_t i = 0; i < coefficients.size(); ++i) {
        core::write_tensor_f32(coefficients_[i], &coefficients[i], 1);
      }
      scratch_.resize(static_cast<size_t>(batch_ * elems));
      for (int64_t b = 0; b < batch_; ++b) {
        std::copy(x_t.begin(), x_t.end(), scratch_.begin() + static_cast<std::ptrdiff_t>(b * elems));
      }
      core::write_tensor_f32(x_t_, scratch_.data(), scratch_.size());
      core::set_backend_threads(owner_->backend_, owner_->threads_);
      const ggml_status status = core::compute_backend_graph(owner_->backend_, graph_, nullptr, "irodori_tts_v5.dit");
      ggml_backend_synchronize(owner_->backend_);
      if (status != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("Irodori-TTS v5 step graph compute failed");
      }
      core::read_tensor_f32_into(output_.tensor, output_scratch_);
      return std::vector<float>(output_scratch_.begin(), output_scratch_.begin() + static_cast<std::ptrdiff_t>(elems));
    }

  private:
    Impl *owner_ = nullptr;
    const ContextPack *pack_ = nullptr;
    int64_t batch_ = 1;
    int64_t frames_ = 0;
    std::unique_ptr<ggml_context, GgmlContextDeleter> io_ctx_;
    std::unique_ptr<ggml_context, GgmlContextDeleter> ctx_;
    core::TensorValue x_t_, step_index_, attention_mask_, positions_, output_;
    std::vector<core::TensorValue> coefficients_;
    std::vector<std::pair<const core::TensorValue *, core::TensorValue>> modulation_sources_;
    std::vector<LayerModulation> modulation_;
    std::vector<float> scratch_;
    std::vector<float> output_scratch_;
    ggml_cgraph *graph_ = nullptr;
    ggml_backend_buffer_t io_buffer_ = nullptr;
    ggml_gallocr_t gallocr_ = nullptr;
  };

  Impl(std::shared_ptr<const IrodoriV5Assets> assets, core::ExecutionContext &execution_context,
       size_t graph_arena_bytes, size_t weight_context_bytes, assets::TensorStorageType storage_type,
       bool mem_saver)
      : assets_(std::move(assets)),
        weights_(load_weights(*assets_, execution_context.backend(), execution_context.backend_type(),
                              weight_context_bytes, storage_type)),
        backend_(execution_context.backend()), backend_type_(execution_context.backend_type()),
        threads_(std::max(1, execution_context.config().threads)), graph_arena_bytes_(graph_arena_bytes),
        mem_saver_(mem_saver) {}

  ContextPack &pack_for(const IrodoriV5Conditions &conditions, const std::vector<IrodoriV5Branch> &branches,
                        IrodoriV5SampleTiming *timing) {
    const auto key = pack_key(branches);
    auto it = packs_.find(key);
    if (it == packs_.end()) {
      const auto start = Clock::now();
      it = packs_.emplace(key, std::make_unique<ContextPack>(*this, conditions, branches)).first;
      if (timing != nullptr) {
        timing->context_ms += debug::elapsed_ms(start);
        ++timing->context_packs;
      }
    }
    return *it->second;
  }

  StepGraph &step_graph(const ContextPack &pack, int64_t batch, const ModulationGraph &modulation, int64_t frames,
                        int64_t target_start, IrodoriV5SampleTiming *timing) {
    if (step_ == nullptr || step_->pack() != &pack || step_->batch() != batch) {
      step_.reset();
      step_ = std::make_unique<StepGraph>(*this, pack, batch, modulation, frames, target_start);
      if (timing != nullptr) {
        ++timing->step_graph_builds;
      }
    }
    return *step_;
  }

  std::vector<float> sample(const IrodoriV5SampleRequest &request, IrodoriV5SampleTiming *timing) {
    if (request.conditions == nullptr || request.frames <= 0) {
      throw std::runtime_error("Irodori-TTS v5 sampling requires conditions and a length");
    }
    // Context packs hold the K/V of one request; none may outlive it, even when
    // a step throws.
    release_graphs();
    const ReleaseOnExit release{*this};
    const auto &config = assets_->config;
    const auto &conditions = *request.conditions;
    const bool meanflow = config.meanflow;
    if (static_cast<int64_t>(request.initial_noise.size()) != request.frames * config.latent_dim) {
      throw std::runtime_error("Irodori-TTS v5 initial noise shape mismatch");
    }
    const auto schedule =
        meanflow ? make_irodori_meanflow_schedule(request.num_steps)
                 : make_irodori_rf_schedule(request.num_steps, request.t_schedule_mode, request.sway_coeff);
    std::vector<float> times;
    std::vector<float> intervals;
    for (const auto &step : schedule) {
      times.push_back(step.t);
      intervals.push_back(step.t - step.t_next);
    }
    // A MeanFlow model has its guidance distilled in.
    const auto plan = meanflow ? std::vector<std::vector<IrodoriV5Term>>(times.size())
                               : plan_irodori_v5_guidance(conditions, request.guidance, times);
    // A context pack per distinct set of branches; unguided steps read the
    // conditional row of any of them.
    std::vector<ContextPack *> step_packs;
    for (const auto &terms : plan) {
      std::vector<IrodoriV5Branch> branches;
      for (const auto &term : terms) {
        branches.push_back(term.first);
      }
      step_packs.push_back(branches.empty() ? nullptr : &pack_for(conditions, branches, timing));
    }
    ContextPack *any_pack = nullptr;
    for (auto *pack : step_packs) {
      any_pack = any_pack != nullptr ? any_pack : pack;
    }
    if (any_pack == nullptr) {
      any_pack = &pack_for(conditions, {}, timing);
    }
    for (auto &pack : step_packs) {
      pack = pack != nullptr ? pack : any_pack;
    }
    auto modulation = std::make_unique<ModulationGraph>(*this, times, intervals);

    modules::FlowSamplerRuntimeConfig flow_config;
    flow_config.label = meanflow ? "Irodori-TTS v5 MeanFlow" : "Irodori-TTS v5 RF";
    flow_config.latent_shape = {request.frames, config.latent_dim};
    flow_config.schedule = schedule;
    flow_config.branches = {{"velocity", 1.0F}};
    flow_config.prediction_type = modules::FlowSamplerPredictionType::Velocity;
    flow_config.update_rule = modules::FlowSamplerUpdateRule::Euler;
    flow_config.release_graph_after_sequence = mem_saver_;
    modules::FlowSamplerSingleBranchDenoiserConfig denoiser;
    denoiser.label = "Irodori-TTS v5 denoiser";
    denoiser.branch_name = "velocity";
    denoiser.begin_sequence = [](const modules::FlowSamplerSequenceState &) {
      return std::vector<modules::FlowSamplerCacheUpdate>{};
    };
    denoiser.modulation_revision = [](const modules::FlowSamplerStepState &) { return int64_t{1}; };
    auto step_batch = [&](int64_t step) { return 1 + static_cast<int64_t>(plan[static_cast<size_t>(step)].size()); };
    denoiser.sampler_mode = [&](const modules::FlowSamplerStepState &state) {
      const auto *pack = step_packs[static_cast<size_t>(state.sequence_index)];
      return "irodori_v5:" + pack_key(pack->branches()) + ":rows=" + std::to_string(step_batch(state.sequence_index));
    };
    denoiser.rebuild_graph = [&](const modules::FlowSamplerGraphKey &, const modules::FlowSamplerStepState &state) {
      step_graph(*step_packs[static_cast<size_t>(state.sequence_index)], step_batch(state.sequence_index),
                 *modulation, request.frames, conditions.target_start, timing);
    };
    denoiser.predict = [&](const modules::FlowSamplerDenoiserInput &input) {
      const int64_t step = input.state.sequence_index;
      auto &graph = step_graph(*step_packs[static_cast<size_t>(step)], step_batch(step), *modulation,
                               request.frames, conditions.target_start, timing);
      std::vector<float> coefficients;
      for (const auto &term : plan[static_cast<size_t>(step)]) {
        coefficients.push_back(term.second);
      }
      const auto start = Clock::now();
      auto velocity = graph.run(input.latent, step, coefficients);
      if (timing != nullptr) {
        timing->steps_ms += debug::elapsed_ms(start);
      }
      return velocity;
    };
    denoiser.release_graphs = [&]() { step_.reset(); };
    modules::FlowSamplerRuntime runtime(std::move(flow_config),
                                        modules::make_flow_sampler_single_branch_denoiser(std::move(denoiser)));
    auto latent = request.initial_noise;
    runtime.run_sequence(latent);
    return runtime.latent();
  }

  std::vector<float> velocity(const IrodoriV5Conditions &conditions, const std::vector<float> &x_t, int64_t frames,
                              float t, float interval, const std::vector<IrodoriV5Term> &terms) {
    release_graphs();
    const ReleaseOnExit release{*this};
    std::vector<IrodoriV5Branch> branches;
    std::vector<float> coefficients;
    for (const auto &term : terms) {
      branches.push_back(term.first);
      coefficients.push_back(term.second);
    }
    auto &pack = pack_for(conditions, branches, nullptr);
    ModulationGraph modulation(*this, {t}, {interval});
    auto &graph = step_graph(pack, pack.batch(), modulation, frames, conditions.target_start, nullptr);
    return graph.run(x_t, 0, coefficients);
  }

  void release_graphs() {
    step_.reset();
    packs_.clear();
  }

  struct ReleaseOnExit {
    Impl &impl;
    ~ReleaseOnExit() { impl.release_graphs(); }
  };

private:
  std::shared_ptr<const IrodoriV5Assets> assets_;
  DiTWeights weights_;
  ggml_backend_t backend_ = nullptr;
  core::BackendType backend_type_ = core::BackendType::Cpu;
  int threads_ = 1;
  size_t graph_arena_bytes_ = 0;
  bool mem_saver_ = true;
  std::map<std::string, std::unique_ptr<ContextPack>> packs_;
  std::unique_ptr<StepGraph> step_;
};

std::vector<std::vector<IrodoriV5Term>> plan_irodori_v5_guidance(const IrodoriV5Conditions &conditions,
                                                                 const IrodoriV5Guidance &guidance,
                                                                 const std::vector<float> &times) {
  struct Guided {
    IrodoriV5Branch branch;
    double scale;
    double min_t;
  };
  std::vector<Guided> guided;
  const bool has[] = {conditions.text.tokens > 0, conditions.speaker.tokens > 0, conditions.voice.tokens > 0,
                      conditions.style.tokens > 0};
  const Guided candidates[] = {{IrodoriV5Branch::Text, guidance.text_scale, guidance.min_t},
                               {IrodoriV5Branch::Speaker, guidance.speaker_scale, guidance.min_t},
                               {IrodoriV5Branch::Voice, guidance.voice_scale, guidance.min_t_voice},
                               {IrodoriV5Branch::Style, guidance.style_scale, guidance.min_t_style}};
  for (size_t i = 0; i < 4; ++i) {
    if (candidates[i].scale > 0.0 && has[i]) {
      guided.push_back(candidates[i]);
    }
  }
  const double text_scale = guided.empty() || guided.front().branch != IrodoriV5Branch::Text
                                ? 0.0
                                : guided.front().scale;
  const double tag_start = std::max(guidance.min_t_tag, guidance.min_t);
  std::vector<float> tag_coefficients;
  bool any_tag = false;
  for (const float t : times) {
    const double tv = static_cast<double>(t);
    const double tag = (tag_start <= tv && tv <= guidance.max_t) ? guidance.tag_scale : 0.0;
    const double text = (guidance.min_t <= tv && tv <= guidance.max_t) ? text_scale : 0.0;
    tag_coefficients.push_back(static_cast<float>(tag - text));
    any_tag = any_tag || tag_coefficients.back() != 0.0F;
  }
  const bool tag_guided = conditions.untagged_text.tokens > 0 && any_tag;

  std::vector<std::vector<IrodoriV5Term>> plan;
  for (size_t step = 0; step < times.size(); ++step) {
    const double tv = static_cast<double>(times[step]);
    std::vector<IrodoriV5Term> active;
    for (const auto &g : guided) {
      if (g.min_t <= tv && tv <= guidance.max_t) {
        active.emplace_back(g.branch, static_cast<float>(g.scale));
      }
    }
    const bool tag_active = tag_guided && tag_coefficients[step] != 0.0F;
    if (tag_active) {
      active.emplace_back(IrodoriV5Branch::Tag, tag_coefficients[step]);
    }
    if (!guidance.alternating || active.empty()) {
      plan.push_back(std::move(active));
      continue;
    }
    // Alternating: one guided condition per step, in turn among those active
    // at this step; the tag term rides on the text turn.
    std::vector<IrodoriV5Branch> turns;
    const bool text_guided = std::any_of(guided.begin(), guided.end(),
                                         [](const Guided &g) { return g.branch == IrodoriV5Branch::Text; });
    for (const auto &g : guided) {
      const bool in_active = std::any_of(active.begin(), active.end(),
                                         [&](const IrodoriV5Term &term) { return term.first == g.branch; });
      if (in_active || (g.branch == IrodoriV5Branch::Text && tag_active)) {
        turns.push_back(g.branch);
      }
    }
    if (!text_guided && tag_active) {
      // The text turn exists for the tags alone.
      turns.insert(turns.begin(), IrodoriV5Branch::Text);
    }
    const auto turn = turns[step % turns.size()];
    std::vector<IrodoriV5Term> terms;
    for (const auto &term : active) {
      if (term.first == turn || (turn == IrodoriV5Branch::Text && term.first == IrodoriV5Branch::Tag)) {
        terms.push_back(term);
      }
    }
    plan.push_back(std::move(terms));
  }
  return plan;
}

IrodoriV5Sampler::IrodoriV5Sampler(std::shared_ptr<const IrodoriV5Assets> assets,
                                   core::ExecutionContext &execution_context, size_t graph_arena_bytes,
                                   size_t weight_context_bytes, assets::TensorStorageType weight_storage_type,
                                   bool mem_saver)
    : impl_(std::make_unique<Impl>(std::move(assets), execution_context, graph_arena_bytes, weight_context_bytes,
                                   weight_storage_type, mem_saver)) {}

IrodoriV5Sampler::~IrodoriV5Sampler() = default;

std::vector<float> IrodoriV5Sampler::sample(const IrodoriV5SampleRequest &request, IrodoriV5SampleTiming *timing) {
  return impl_->sample(request, timing);
}

std::vector<float> IrodoriV5Sampler::velocity(const IrodoriV5Conditions &conditions, const std::vector<float> &x_t,
                                              int64_t frames, float t, float interval,
                                              const std::vector<IrodoriV5Term> &terms) {
  return impl_->velocity(conditions, x_t, frames, t, interval, terms);
}

void IrodoriV5Sampler::release_graphs() { impl_->release_graphs(); }

}  // namespace engine::models::irodori_tts_v5
