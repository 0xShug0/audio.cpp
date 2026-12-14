#include "engine/models/irodori_tts_v5/duration.h"

#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/weight_binding.h"
#include "engine/framework/runtime/errors.h"
#include "graph.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace engine::models::irodori_tts_v5 {
namespace {

namespace binding = modules::binding;

constexpr size_t kWeightContextBytes = 16ull * 1024ull * 1024ull;
// Largest |log| rate a scope tag can apply to its tokens.
constexpr float kMaxLogRate = 3.0F;

// Bit flags of a token's bracket characters (Python's BRACKET_*).
constexpr int kBracketOpen = 1;
constexpr int kBracketCloseFirst = 2;
constexpr int kBracketInsideAfter = 4;
constexpr int kBracketSelfClosed = 8;

// torch's softplus (beta 1, threshold 20) in float.
float softplus(float x) { return x > 20.0F ? x : std::log1p(std::exp(x)); }

}  // namespace

std::vector<std::pair<int32_t, int32_t>> irodori_v5_scope_pairs(const std::vector<std::string> &special_tokens,
                                                                 int64_t base_vocab_size) {
  std::vector<std::pair<int32_t, int32_t>> pairs;
  for (size_t i = 0; i < special_tokens.size(); ++i) {
    const auto &token = special_tokens[i];
    if (token.size() < 2 || token.front() != '<' || token.back() != '>' || token.rfind("</", 0) == 0) {
      continue;
    }
    const std::string close = "</" + token.substr(1);
    const auto it = std::find(special_tokens.begin(), special_tokens.end(), close);
    if (it != special_tokens.end()) {
      pairs.emplace_back(static_cast<int32_t>(base_vocab_size + static_cast<int64_t>(i)),
                         static_cast<int32_t>(base_vocab_size + (it - special_tokens.begin())));
    }
  }
  return pairs;
}

IrodoriV5DurationLayout build_irodori_v5_duration_layout(const std::vector<int32_t> &ids,
                                                         const std::vector<int8_t> &bracket_codes,
                                                         const std::vector<std::pair<int32_t, int32_t>> &scope_pairs) {
  const int64_t n = static_cast<int64_t>(ids.size());
  IrodoriV5DurationLayout layout;
  layout.silent.assign(static_cast<size_t>(n), 0);
  layout.unit.assign(static_cast<size_t>(n), -1);
  layout.pairs = static_cast<int64_t>(scope_pairs.size());
  layout.scope_source.assign(static_cast<size_t>(n * layout.pairs), -1);
  if (n == 0) {
    return layout;
  }

  // Bracket units: a run of tokens from one holding '[' to the token whose
  // first bracket character closes it, pooled only if the span is closed.
  if (!bracket_codes.empty()) {
    const int64_t vocab = static_cast<int64_t>(bracket_codes.size());
    std::vector<int> codes(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
      const int64_t id = std::clamp<int64_t>(ids[static_cast<size_t>(i)], 0, vocab - 1);
      codes[static_cast<size_t>(i)] = static_cast<uint8_t>(bracket_codes[static_cast<size_t>(id)]);
    }
    auto has = [&](int64_t i, int flag) { return (codes[static_cast<size_t>(i)] & flag) != 0; };
    std::vector<uint8_t> closed_at_open(static_cast<size_t>(n), 0);
    for (int64_t i = 0; i < n; ++i) {
      if (!has(i, kBracketOpen)) {
        continue;
      }
      if (has(i, kBracketInsideAfter)) {
        // Closed when the next bracket token starts with ']'.
        bool closes = false;
        for (int64_t j = i + 1; j < n; ++j) {
          if (codes[static_cast<size_t>(j)] != 0) {
            closes = has(j, kBracketCloseFirst);
            break;
          }
        }
        closed_at_open[static_cast<size_t>(i)] = closes ? 1 : 0;
      } else {
        closed_at_open[static_cast<size_t>(i)] = has(i, kBracketSelfClosed) ? 1 : 0;
      }
    }
    int64_t last_bracket = -1;
    int64_t last_open = -1;
    int64_t units = 0;
    for (int64_t i = 0; i < n; ++i) {
      // Whether a span was open after the last bracket token before this one.
      const bool inside_before = last_bracket >= 0 && has(last_bracket, kBracketInsideAfter);
      if (codes[static_cast<size_t>(i)] != 0) {
        last_bracket = i;
      }
      const bool opens = has(i, kBracketOpen);
      if (opens) {
        last_open = i;
      }
      const bool unit_closed = last_open >= 0 && closed_at_open[static_cast<size_t>(last_open)] != 0;
      if ((inside_before || opens) && unit_closed) {
        layout.silent[static_cast<size_t>(i)] = 1;
        if (opens) {
          ++units;
        }
        layout.unit[static_cast<size_t>(i)] = units - 1;
      }
    }
  }

  // Scope tags: nesting depth with unmatched closes ignored; a token takes the
  // last opening tag that brought the depth to its level.
  for (int64_t k = 0; k < layout.pairs; ++k) {
    const auto [open_id, close_id] = scope_pairs[static_cast<size_t>(k)];
    int64_t raw = 0;
    int64_t raw_min = 0;
    std::vector<int64_t> last_open_at_level(1, -1);
    for (int64_t i = 0; i < n; ++i) {
      const bool is_open = ids[static_cast<size_t>(i)] == open_id;
      const bool is_close = ids[static_cast<size_t>(i)] == close_id;
      if (is_open || is_close) {
        layout.silent[static_cast<size_t>(i)] = 1;
      }
      raw += (is_open ? 1 : 0) - (is_close ? 1 : 0);
      raw_min = std::min(raw_min, raw);
      const int64_t depth = raw - raw_min;
      if (is_open) {
        if (static_cast<int64_t>(last_open_at_level.size()) <= depth) {
          last_open_at_level.resize(static_cast<size_t>(depth + 1), -1);
        }
        last_open_at_level[static_cast<size_t>(depth)] = i;
      }
      if (depth > 0 && !is_open && !is_close && static_cast<int64_t>(last_open_at_level.size()) > depth &&
          last_open_at_level[static_cast<size_t>(depth)] >= 0) {
        layout.scope_source[static_cast<size_t>(i * layout.pairs + k)] = last_open_at_level[static_cast<size_t>(depth)];
      }
    }
  }
  return layout;
}

float irodori_v5_duration_log_frames(const IrodoriV5DurationLayout &layout, const std::vector<float> &token_logits,
                                     const std::vector<float> &alpha, const std::vector<float> &unit_logits) {
  const size_t n = layout.silent.size();
  if (token_logits.size() != n || alpha.size() != n) {
    throw std::runtime_error("Irodori-TTS v5 duration output shape mismatch");
  }
  std::vector<float> frames(n);
  std::vector<float> count;
  for (size_t i = 0; i < n; ++i) {
    float value = softplus(token_logits[i]);
    if (layout.pairs > 0) {
      float log_rate = 0.0F;
      for (int64_t k = 0; k < layout.pairs; ++k) {
        const int64_t source = layout.scope_source[i * static_cast<size_t>(layout.pairs) + static_cast<size_t>(k)];
        log_rate += source >= 0 ? alpha[static_cast<size_t>(source)] : 0.0F;
      }
      value = value * std::exp(std::clamp(log_rate, -kMaxLogRate, kMaxLogRate));
    }
    frames[i] = layout.silent[i] != 0 ? 0.0F : value;
    const int64_t unit = layout.unit[i];
    if (unit >= 0) {
      if (count.size() <= static_cast<size_t>(unit)) {
        count.resize(static_cast<size_t>(unit) + 1, 0.0F);
      }
      count[static_cast<size_t>(unit)] += 1.0F;
    }
  }
  if (unit_logits.size() < count.size()) {
    throw std::runtime_error("Irodori-TTS v5 duration unit logits missing");
  }
  for (size_t i = 0; i < n; ++i) {
    const int64_t unit = layout.unit[i];
    if (unit >= 0) {
      const float c = std::max(count[static_cast<size_t>(unit)], 1.0F);
      frames[i] = frames[i] + softplus(unit_logits[static_cast<size_t>(unit)]) / c;
    }
  }
  float total = 0.0F;
  for (const float value : frames) {
    total += value;
  }
  return std::log1p(std::max(total, 0.0F));
}

IrodoriV5Length resolve_irodori_v5_length(const IrodoriV5LengthBounds &bounds, double predicted_frames,
                                          int64_t sample_rate, int64_t hop_length) {
  const double sr = static_cast<double>(sample_rate);
  const double hop = static_cast<double>(hop_length);
  std::optional<int64_t> max_samples;
  if (std::isfinite(bounds.max_seconds)) {
    max_samples = static_cast<int64_t>(std::floor(bounds.max_seconds * sr));
    if (*max_samples < 1) {
      throw runtime::InvalidRequestError("Irodori-TTS max_duration_sec must allow at least one audio sample");
    }
  }
  IrodoriV5Length out;
  if (bounds.manual_seconds) {
    const double clamped = std::min(bounds.max_seconds, std::max(bounds.min_seconds, *bounds.manual_seconds));
    out.samples = std::max<int64_t>(1, static_cast<int64_t>(clamped * sr));
    out.frames = (out.samples + hop_length - 1) / hop_length;
    return out;
  }
  const int64_t min_frames = std::max<int64_t>(1, static_cast<int64_t>(std::ceil(bounds.min_seconds * sr / hop)));
  const int64_t max_frames = max_samples ? std::max<int64_t>(1, *max_samples / hop_length)
                                         : std::numeric_limits<int64_t>::max();
  // Python's round(): half to even.
  const int64_t rounded = static_cast<int64_t>(std::nearbyint(predicted_frames * bounds.duration_scale));
  out.frames = std::max(min_frames, std::min(max_frames, rounded));
  out.samples = out.frames * hop_length;
  if (max_samples) {
    // The minimum and maximum can fall inside the same codec frame.
    out.samples = std::min(out.samples, *max_samples);
  }
  return out;
}

class IrodoriV5DurationPredictor::Impl {
public:
  struct Block {
    core::TensorValue norm;
    modules::LinearWeights w1, w2, w3, modulation, voice_modulation, style_modulation;
  };

  Impl(std::shared_ptr<const IrodoriV5Assets> assets, core::ExecutionContext &execution_context,
       size_t graph_arena_bytes, size_t weight_context_bytes, assets::TensorStorageType storage_type)
      : assets_(std::move(assets)), backend_(execution_context.backend()),
        backend_type_(execution_context.backend_type()),
        threads_(std::max(1, execution_context.config().threads)), graph_arena_bytes_(graph_arena_bytes) {
    const auto &config = assets_->config;
    const auto &source = *assets_->model_weights;
    const int64_t hidden = config.duration_hidden_dim;
    const std::string p = "duration_predictor.";
    store_ = std::make_shared<core::BackendWeightStore>(
        backend_, backend_type_, "irodori_tts_v5.duration.weights",
        weight_context_bytes == 0 ? kWeightContextBytes : weight_context_bytes);
    auto &store = *store_;
    input_proj_ = binding::linear_from_source(store, source, p + "token_input_proj", storage_type, hidden,
                                              config.text_dim, true);
    for (int64_t layer = 0; layer < config.duration_layers; ++layer) {
      const std::string b = p + "token_blocks." + std::to_string(layer) + ".";
      Block block;
      block.norm = store.load_f32_tensor(source, b + "norm.weight", {hidden});
      block.w1 = binding::linear_from_source(store, source, b + "mlp.w1", storage_type, hidden, hidden, false);
      block.w2 = binding::linear_from_source(store, source, b + "mlp.w2", storage_type, hidden, hidden, false);
      block.w3 = binding::linear_from_source(store, source, b + "mlp.w3", storage_type, hidden, hidden, false);
      block.modulation = binding::linear_from_source(store, source, b + "modulation", storage_type, 3 * hidden,
                                                     config.speaker_dim, true);
      block.voice_modulation = binding::linear_from_source(store, source, b + "voice_modulation", storage_type,
                                                           3 * hidden, config.caption_dim, false);
      block.style_modulation = binding::linear_from_source(store, source, b + "style_modulation", storage_type,
                                                           3 * hidden, config.caption_dim, false);
      blocks_.push_back(std::move(block));
    }
    token_out_norm_ = store.load_f32_tensor(source, p + "token_out_norm.weight", {hidden});
    token_out_proj_ = binding::linear_from_source(store, source, p + "token_out_proj", storage_type, 1, hidden, true);
    scope_rate_norm_ = store.load_f32_tensor(source, p + "scope_rate_norm.weight", {hidden});
    scope_rate_out_proj_ =
        binding::linear_from_source(store, source, p + "scope_rate_out_proj", storage_type, 1, hidden, true);
    store.upload();
    // The bracket unit head runs on the CPU over the pooled hidden states.
    null_speaker_ = source.require_f32(p + "null_speaker", std::vector<int64_t>{config.speaker_dim});
    unit_out_norm_ = source.require_f32(p + "unit_out_norm.weight", std::vector<int64_t>{hidden});
    unit_out_weight_ = source.require_f32(p + "unit_out_proj.weight", std::vector<int64_t>{1, hidden});
    unit_out_bias_ = source.require_f32(p + "unit_out_proj.bias", std::vector<int64_t>{1}).front();
    const auto codes = source.require_tensor_data(p + "bracket_codes");
    bracket_codes_.resize(codes.bytes.size());
    std::memcpy(bracket_codes_.data(), codes.bytes.data(), codes.bytes.size());
    if (static_cast<int64_t>(bracket_codes_.size()) != config.text_vocab_size_resolved()) {
      throw std::runtime_error("Irodori-TTS v5 duration bracket_codes size mismatch");
    }
    scope_pairs_ = irodori_v5_scope_pairs(config.text_special_tokens, config.text_vocab_size);
  }

  float predict_frames(const std::vector<int32_t> &ids, const IrodoriV5States &text, const IrodoriV5States &speaker,
                       const IrodoriV5States &voice, const IrodoriV5States &style) {
    const auto &config = assets_->config;
    const int64_t n = static_cast<int64_t>(ids.size());
    const int64_t hidden = config.duration_hidden_dim;
    if (n <= 0 || text.tokens != n || text.dim != config.text_dim) {
      throw std::runtime_error("Irodori-TTS v5 duration input shape mismatch");
    }
    // The speaker's summary token, or the learned null speaker.
    std::vector<float> speaker_vec = null_speaker_;
    if (speaker.tokens > 0) {
      speaker_vec.assign(speaker.values.begin(), speaker.values.begin() + static_cast<std::ptrdiff_t>(speaker.dim));
    }
    auto pooled = [&](const IrodoriV5States &states) {
      std::vector<float> out(static_cast<size_t>(config.caption_dim), 0.0F);
      if (states.tokens == 0) {
        return out;
      }
      for (int64_t d = 0; d < states.dim; ++d) {
        double sum = 0.0;
        for (int64_t t = 0; t < states.tokens; ++t) {
          sum += states.values[static_cast<size_t>(t * states.dim + d)];
        }
        out[static_cast<size_t>(d)] = static_cast<float>(sum) / static_cast<float>(states.tokens);
      }
      return out;
    };

    StaticGraph graph(backend_, backend_type_, threads_, graph_arena_bytes_, "irodori_tts_v5.duration");
    auto text_in = graph.input(GGML_TYPE_F32, core::TensorShape::from_dims({1, n, config.text_dim}));
    auto speaker_in = graph.input(GGML_TYPE_F32, core::TensorShape::from_dims({1, config.speaker_dim}));
    auto voice_in = graph.input(GGML_TYPE_F32, core::TensorShape::from_dims({1, config.caption_dim}));
    auto style_in = graph.input(GGML_TYPE_F32, core::TensorShape::from_dims({1, config.caption_dim}));
    auto ctx = graph.context();
    auto lin = [&](const core::TensorValue &x, const modules::LinearWeights &w, int64_t in, int64_t out, bool bias) {
      return modules::LinearModule(binding::linear_config(in, out, bias)).build(ctx, x, w);
    };
    auto silu_speaker = modules::SiluModule{}.build(ctx, speaker_in);
    auto silu_voice = modules::SiluModule{}.build(ctx, voice_in);
    auto silu_style = modules::SiluModule{}.build(ctx, style_in);
    auto h = lin(text_in, input_proj_, config.text_dim, hidden, true);
    const auto row = core::TensorShape::from_dims({1, 1, hidden});
    for (const auto &block : blocks_) {
      auto normed = modules::RMSNormModule({hidden, config.norm_eps, true, false}).build(ctx, h, {block.norm, std::nullopt});
      auto modulation = modules::AddModule{}.build(
          ctx,
          modules::AddModule{}.build(ctx, lin(silu_speaker, block.modulation, config.speaker_dim, 3 * hidden, true),
                                     lin(silu_voice, block.voice_modulation, config.caption_dim, 3 * hidden, false)),
          lin(silu_style, block.style_modulation, config.caption_dim, 3 * hidden, false));
      auto part = [&](int64_t index) {
        return core::reshape_tensor(
            ctx,
            core::ensure_backend_addressable_layout(
                ctx, modules::SliceModule({1, index * hidden, hidden}).build(ctx, modulation)),
            row);
      };
      auto shift = part(0);
      auto scale = part(1);
      auto gate = part(2);
      auto one_plus_scale =
          core::wrap_tensor(ggml_scale_bias(ctx.ggml, scale.tensor, 1.0F, 1.0F), row, GGML_TYPE_F32);
      normed = core::wrap_tensor(
          ggml_add(ctx.ggml, ggml_mul(ctx.ggml, normed.tensor, one_plus_scale.tensor), shift.tensor), normed.shape,
          GGML_TYPE_F32);
      auto mlp_gate = modules::SiluModule{}.build(ctx, lin(normed, block.w1, hidden, hidden, false));
      auto mlp = lin(modules::MulModule{}.build(ctx, mlp_gate, lin(normed, block.w3, hidden, hidden, false)), block.w2,
                     hidden, hidden, false);
      auto tanh_gate = modules::TanhModule{}.build(ctx, gate);
      h = core::wrap_tensor(ggml_add(ctx.ggml, h.tensor, ggml_mul(ctx.ggml, mlp.tensor, tanh_gate.tensor)), h.shape,
                            GGML_TYPE_F32);
    }
    auto token_logits =
        lin(modules::RMSNormModule({hidden, config.norm_eps, true, false}).build(ctx, h, {token_out_norm_, std::nullopt}),
            token_out_proj_, hidden, 1, true);
    auto alpha = lin(
        modules::RMSNormModule({hidden, config.norm_eps, true, false}).build(ctx, h, {scope_rate_norm_, std::nullopt}),
        scope_rate_out_proj_, hidden, 1, true);
    graph.finalize({&h, &token_logits, &alpha});
    core::write_tensor_f32(text_in, text.values);
    core::write_tensor_f32(speaker_in, speaker_vec);
    core::write_tensor_f32(voice_in, pooled(voice));
    core::write_tensor_f32(style_in, pooled(style));
    graph.compute();
    const auto hidden_states = core::read_tensor_f32(h.tensor);
    const auto layout = build_irodori_v5_duration_layout(ids, bracket_codes_, scope_pairs_);

    // Bracket units: the mean hidden state of their tokens (summed in float in
    // token order, as Python's index_add_), through unit_out_norm and unit_out_proj.
    int64_t units = 0;
    for (const auto unit : layout.unit) {
      units = std::max(units, unit + 1);
    }
    std::vector<float> unit_logits(static_cast<size_t>(units), 0.0F);
    for (int64_t u = 0; u < units; ++u) {
      std::vector<float> sum(static_cast<size_t>(hidden), 0.0F);
      float count = 0.0F;
      for (int64_t i = 0; i < n; ++i) {
        if (layout.unit[static_cast<size_t>(i)] != u) {
          continue;
        }
        count += 1.0F;
        for (int64_t d = 0; d < hidden; ++d) {
          sum[static_cast<size_t>(d)] += hidden_states[static_cast<size_t>(i * hidden + d)];
        }
      }
      double square = 0.0;
      for (auto &value : sum) {
        value = value / std::max(count, 1.0F);
        square += static_cast<double>(value) * value;
      }
      const float scale =
          1.0F / std::sqrt(static_cast<float>(square / static_cast<double>(hidden)) + config.norm_eps);
      double logit = 0.0;
      for (int64_t d = 0; d < hidden; ++d) {
        const float normed = sum[static_cast<size_t>(d)] * scale * unit_out_norm_[static_cast<size_t>(d)];
        logit += static_cast<double>(normed) * unit_out_weight_[static_cast<size_t>(d)];
      }
      unit_logits[static_cast<size_t>(u)] = static_cast<float>(logit) + unit_out_bias_;
    }
    const float log_frames = irodori_v5_duration_log_frames(layout, core::read_tensor_f32(token_logits.tensor),
                                                            core::read_tensor_f32(alpha.tensor), unit_logits);
    return std::expm1(log_frames);
  }

private:
  std::shared_ptr<const IrodoriV5Assets> assets_;
  ggml_backend_t backend_ = nullptr;
  core::BackendType backend_type_ = core::BackendType::Cpu;
  int threads_ = 1;
  size_t graph_arena_bytes_ = 0;
  std::shared_ptr<core::BackendWeightStore> store_;
  modules::LinearWeights input_proj_;
  std::vector<Block> blocks_;
  core::TensorValue token_out_norm_;
  modules::LinearWeights token_out_proj_;
  core::TensorValue scope_rate_norm_;
  modules::LinearWeights scope_rate_out_proj_;
  std::vector<float> null_speaker_;
  std::vector<float> unit_out_norm_;
  std::vector<float> unit_out_weight_;
  float unit_out_bias_ = 0.0F;
  std::vector<int8_t> bracket_codes_;
  std::vector<std::pair<int32_t, int32_t>> scope_pairs_;
};

IrodoriV5DurationPredictor::IrodoriV5DurationPredictor(std::shared_ptr<const IrodoriV5Assets> assets,
                                                       core::ExecutionContext &execution_context,
                                                       size_t graph_arena_bytes, size_t weight_context_bytes,
                                                       assets::TensorStorageType weight_storage_type)
    : impl_(std::make_unique<Impl>(std::move(assets), execution_context, graph_arena_bytes, weight_context_bytes,
                                   weight_storage_type)) {}

IrodoriV5DurationPredictor::~IrodoriV5DurationPredictor() = default;

float IrodoriV5DurationPredictor::predict_frames(const std::vector<int32_t> &ids, const IrodoriV5States &text,
                                                 const IrodoriV5States &speaker, const IrodoriV5States &voice,
                                                 const IrodoriV5States &style) {
  return impl_->predict_frames(ids, text, speaker, voice, style);
}

}  // namespace engine::models::irodori_tts_v5
