#include "engine/framework/codecs/semantic_dac_vae_runtime.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/conv_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace engine::codecs {
namespace {
struct ResidualUnitWeights {
  modules::Snake1dWeights snake0;
  modules::Conv1dWeights conv0;
  modules::Snake1dWeights snake1;
  modules::Conv1dWeights conv1;
};

struct DecoderBlockWeights {
  modules::Snake1dWeights up_snake;
  modules::ConvTranspose1dWeights up_conv;
  ResidualUnitWeights residual_0;
  ResidualUnitWeights residual_1;
  ResidualUnitWeights residual_2;
};

struct EncoderBlockWeights {
  ResidualUnitWeights residual_0;
  ResidualUnitWeights residual_1;
  ResidualUnitWeights residual_2;
  modules::Snake1dWeights down_snake;
  modules::Conv1dWeights down_conv;
};

struct OutputBlockWeights {
  modules::Snake1dWeights snake;
  modules::Conv1dWeights conv;
};

struct CodecWeights {
  std::shared_ptr<core::BackendWeightStore> store;
  modules::Conv1dWeights encoder_input;
  std::vector<EncoderBlockWeights> encoder_blocks;
  modules::Snake1dWeights encoder_output_snake;
  modules::Conv1dWeights encoder_output;
  modules::Conv1dWeights quantizer_in_proj;
  modules::Conv1dWeights quantizer_out_proj;
  modules::Conv1dWeights decoder_input;
  std::vector<DecoderBlockWeights> decoder_blocks;
  OutputBlockWeights watermark_passthrough;
};

constexpr size_t kCodecWeightContextBytes = 32ull * 1024ull * 1024ull;

std::vector<float> squeeze_channel_alpha(const assets::TensorSource &source,
                                         const std::string &name,
                                         int64_t channels) {
  const auto values = source.require_f32(name, {1, channels, 1});
  if (static_cast<int64_t>(values.size()) != channels) {
    throw std::runtime_error("Semantic DACVAE Snake alpha shape mismatch: " +
                             name);
  }
  return values;
}

std::vector<float> squeeze_weight_g(const std::vector<float> &values,
                                    int64_t channels,
                                    const std::string &prefix) {
  if (static_cast<int64_t>(values.size()) != channels) {
    throw std::runtime_error("Semantic DACVAE weight_g shape mismatch: " +
                             prefix);
  }
  return values;
}

std::vector<float> fold_weight_norm_dim0(const std::vector<float> &weight_v,
                                         const std::vector<float> &weight_g,
                                         const std::vector<int64_t> &shape,
                                         const std::string &prefix) {
  if (shape.empty()) {
    throw std::runtime_error("Semantic DACVAE weight norm shape is empty: " +
                             prefix);
  }
  int64_t inner = 1;
  for (size_t i = 1; i < shape.size(); ++i) {
    inner *= shape[i];
  }
  if (static_cast<int64_t>(weight_v.size()) != shape[0] * inner ||
      static_cast<int64_t>(weight_g.size()) != shape[0]) {
    throw std::runtime_error(
        "Semantic DACVAE weight norm tensor size mismatch: " + prefix);
  }
  std::vector<float> out(weight_v.size(), 0.0F);
  for (int64_t row = 0; row < shape[0]; ++row) {
    const size_t base = static_cast<size_t>(row * inner);
    double sum = 0.0;
    for (int64_t i = 0; i < inner; ++i) {
      const float value = weight_v[base + static_cast<size_t>(i)];
      sum += static_cast<double>(value) * static_cast<double>(value);
    }
    if (sum == 0.0) {
      throw std::runtime_error("Semantic DACVAE weight norm row has zero norm: " +
                               prefix);
    }
    const float scale = static_cast<float>(
        static_cast<double>(weight_g[static_cast<size_t>(row)]) /
        std::sqrt(sum));
    for (int64_t i = 0; i < inner; ++i) {
      out[base + static_cast<size_t>(i)] =
          weight_v[base + static_cast<size_t>(i)] * scale;
    }
  }
  return out;
}

modules::Conv1dWeights load_weight_norm_conv1d(
    core::BackendWeightStore &store, const assets::TensorSource &source,
    const std::string &prefix, assets::TensorStorageType storage_type,
    int64_t out_channels, int64_t in_channels, int64_t kernel_size,
    bool use_bias = true) {
  modules::Conv1dWeights weights;
  const auto weight_v = source.require_f32(
      prefix + ".weight_v", {out_channels, in_channels, kernel_size});
  const auto weight_g = squeeze_weight_g(
      source.require_f32(prefix + ".weight_g", {out_channels, 1, 1}),
      out_channels, prefix);
  weights.weight = store.make_from_f32(
      core::TensorShape::from_dims({out_channels, in_channels, kernel_size}),
      storage_type,
      fold_weight_norm_dim0(weight_v, weight_g,
                            {out_channels, in_channels, kernel_size}, prefix));
  if (use_bias) {
    weights.bias =
        store.load_f32_tensor(source, prefix + ".bias", {out_channels});
  }
  return weights;
}

modules::ConvTranspose1dWeights load_weight_norm_conv_transpose1d(
    core::BackendWeightStore &store, const assets::TensorSource &source,
    const std::string &prefix, assets::TensorStorageType storage_type,
    int64_t in_channels, int64_t out_channels, int64_t kernel_size,
    bool use_bias = true) {
  modules::ConvTranspose1dWeights weights;
  const auto weight_v = source.require_f32(
      prefix + ".weight_v", {in_channels, out_channels, kernel_size});
  const auto weight_g = squeeze_weight_g(
      source.require_f32(prefix + ".weight_g", {in_channels, 1, 1}),
      in_channels, prefix);
  weights.weight = store.make_from_f32(
      core::TensorShape::from_dims({in_channels, out_channels, kernel_size}),
      storage_type,
      fold_weight_norm_dim0(weight_v, weight_g,
                            {in_channels, out_channels, kernel_size}, prefix));
  if (use_bias) {
    weights.bias =
        store.load_f32_tensor(source, prefix + ".bias", {out_channels});
  }
  return weights;
}

modules::Snake1dWeights load_snake(core::BackendWeightStore &store,
                                   const assets::TensorSource &source,
                                   const std::string &name, int64_t channels) {
  return {store.make_f32(core::TensorShape::from_dims({channels}),
                         squeeze_channel_alpha(source, name, channels))};
}

ResidualUnitWeights load_residual_unit(
    core::BackendWeightStore &store, const assets::TensorSource &source,
    const std::string &prefix, assets::TensorStorageType storage_type,
    int64_t channels, int64_t kernel, int64_t dilation) {
  ResidualUnitWeights weights;
  weights.snake0 =
      load_snake(store, source, prefix + ".block.0.alpha", channels);
  weights.conv0 =
      load_weight_norm_conv1d(store, source, prefix + ".block.1", storage_type,
                              channels, channels, kernel);
  weights.snake1 =
      load_snake(store, source, prefix + ".block.2.alpha", channels);
  weights.conv1 = load_weight_norm_conv1d(store, source, prefix + ".block.3",
                                          storage_type, channels, channels, 1);
  (void)dilation;
  return weights;
}

DecoderBlockWeights load_decoder_block(
    core::BackendWeightStore &store, const assets::TensorSource &source,
    const std::string &prefix, assets::TensorStorageType storage_type,
    int64_t input_dim, int64_t output_dim, int64_t stride) {
  DecoderBlockWeights weights;
  weights.up_snake =
      load_snake(store, source, prefix + ".block.0.alpha", input_dim);
  weights.up_conv = load_weight_norm_conv_transpose1d(
      store, source, prefix + ".block.1", storage_type, input_dim, output_dim,
      2 * stride);
  weights.residual_0 = load_residual_unit(store, source, prefix + ".block.4",
                                          storage_type, output_dim, 7, 1);
  weights.residual_1 = load_residual_unit(store, source, prefix + ".block.5",
                                          storage_type, output_dim, 7, 3);
  weights.residual_2 = load_residual_unit(store, source, prefix + ".block.8",
                                          storage_type, output_dim, 7, 9);
  return weights;
}

EncoderBlockWeights load_encoder_block(
    core::BackendWeightStore &store, const assets::TensorSource &source,
    const std::string &prefix, assets::TensorStorageType storage_type,
    int64_t input_dim, int64_t output_dim, int64_t stride) {
  EncoderBlockWeights weights;
  weights.residual_0 = load_residual_unit(store, source, prefix + ".block.0",
                                          storage_type, input_dim, 7, 1);
  weights.residual_1 = load_residual_unit(store, source, prefix + ".block.1",
                                          storage_type, input_dim, 7, 3);
  weights.residual_2 = load_residual_unit(store, source, prefix + ".block.2",
                                          storage_type, input_dim, 7, 9);
  weights.down_snake =
      load_snake(store, source, prefix + ".block.3.alpha", input_dim);
  weights.down_conv =
      load_weight_norm_conv1d(store, source, prefix + ".block.4", storage_type,
                              output_dim, input_dim, 2 * stride);
  return weights;
}

core::TensorValue residual_unit(core::ModuleBuildContext &ctx,
                                const core::TensorValue &input,
                                const ResidualUnitWeights &weights,
                                int64_t channels, int64_t dilation) {
  auto hidden =
      modules::Snake1dModule({channels}).build(ctx, input, weights.snake0);
  hidden = modules::Conv1dModule({
                                     channels,
                                     channels,
                                     7,
                                     1,
                                     static_cast<int>((7 - 1) * dilation / 2),
                                     static_cast<int>(dilation),
                                     weights.conv0.bias.has_value(),
                                 })
               .build(ctx, hidden, weights.conv0);
  hidden =
      modules::Snake1dModule({channels}).build(ctx, hidden, weights.snake1);
  hidden = modules::Conv1dModule({
                                     channels,
                                     channels,
                                     1,
                                     1,
                                     0,
                                     1,
                                     weights.conv1.bias.has_value(),
                                 })
               .build(ctx, hidden, weights.conv1);
  return modules::AddModule{}.build(ctx, hidden, input);
}

core::TensorValue decoder_block(core::ModuleBuildContext &ctx,
                                const core::TensorValue &input,
                                const DecoderBlockWeights &weights,
                                int64_t in_channels, int64_t out_channels,
                                int64_t stride) {
  auto hidden =
      modules::Snake1dModule({in_channels}).build(ctx, input, weights.up_snake);
  const int64_t padding = (stride + 1) / 2;
  const bool crop_backend_output =
      ctx.backend_type == core::BackendType::Cpu ||
      ctx.backend_type == core::BackendType::Vulkan ||
      ctx.backend_type == core::BackendType::WebGPU ||
      ctx.backend_type == core::BackendType::Metal;
  hidden = modules::ConvTranspose1dModule({
                                              in_channels,
                                              out_channels,
                                              2 * stride,
                                              static_cast<int>(stride),
                                              crop_backend_output
                                                  ? 0
                                                  : static_cast<int>(padding),
                                              1,
                                              weights.up_conv.bias.has_value(),
                                          })
               .build(ctx, hidden, weights.up_conv);
  if (crop_backend_output) {
    hidden = modules::SliceModule({2, padding,
                                   hidden.shape.dims[2] - 2 * padding})
                 .build(ctx, hidden);
  }
  hidden = residual_unit(ctx, hidden, weights.residual_0, out_channels, 1);
  hidden = residual_unit(ctx, hidden, weights.residual_1, out_channels, 3);
  hidden = residual_unit(ctx, hidden, weights.residual_2, out_channels, 9);
  return hidden;
}

core::TensorValue encoder_block(core::ModuleBuildContext &ctx,
                                const core::TensorValue &input,
                                const EncoderBlockWeights &weights,
                                int64_t in_channels, int64_t out_channels,
                                int64_t stride) {
  auto hidden = residual_unit(ctx, input, weights.residual_0, in_channels, 1);
  hidden = residual_unit(ctx, hidden, weights.residual_1, in_channels, 3);
  hidden = residual_unit(ctx, hidden, weights.residual_2, in_channels, 9);
  hidden = modules::Snake1dModule({in_channels})
               .build(ctx, hidden, weights.down_snake);
  return modules::Conv1dModule({
                                   in_channels,
                                   out_channels,
                                   2 * stride,
                                   static_cast<int>(stride),
                                   static_cast<int>((2 * stride - stride) / 2),
                                   1,
                                   weights.down_conv.bias.has_value(),
                               })
      .build(ctx, hidden, weights.down_conv);
}

CodecWeights
load_semantic_dac_vae_weights(const assets::TensorSource &source, const SemanticDacVaeConfig &config, ggml_backend_t backend,
                           core::BackendType backend_type,
                           size_t weight_context_bytes,
                           assets::TensorStorageType conv_storage_type) {
  CodecWeights weights;
  weights.store = std::make_shared<core::BackendWeightStore>(
      backend, backend_type, "semantic_dacvae.weights",
      weight_context_bytes == 0 ? kCodecWeightContextBytes
                                : weight_context_bytes);
  weights.encoder_input = load_weight_norm_conv1d(
      *weights.store, source, "encoder.block.0", conv_storage_type,
      config.encoder_dim, 1, 7);
  const int64_t encoder_rates[] = {2, 8, 10, 12};
  int64_t encoder_in_channels = config.encoder_dim;
  for (int64_t block = 0; block < 4; ++block) {
    const int64_t encoder_out_channels = encoder_in_channels * 2;
    weights.encoder_blocks.push_back(load_encoder_block(
        *weights.store, source, "encoder.block." + std::to_string(block + 1),
        conv_storage_type, encoder_in_channels, encoder_out_channels,
        encoder_rates[block]));
    encoder_in_channels = encoder_out_channels;
  }
  weights.encoder_output_snake = load_snake(
      *weights.store, source, "encoder.block.5.alpha", encoder_in_channels);
  weights.encoder_output = load_weight_norm_conv1d(
      *weights.store, source, "encoder.block.6", conv_storage_type,
      config.latent_dim, encoder_in_channels, 3);
  weights.quantizer_in_proj = load_weight_norm_conv1d(
      *weights.store, source, "quantizer.in_proj", conv_storage_type,
      2 * config.codebook_dim, config.latent_dim, 1);
  weights.quantizer_out_proj = load_weight_norm_conv1d(
      *weights.store, source, "quantizer.out_proj", conv_storage_type,
      config.latent_dim, config.codebook_dim, 1);
  weights.decoder_input = load_weight_norm_conv1d(
      *weights.store, source, "decoder.model.0", conv_storage_type,
      config.decoder_dim, config.latent_dim, 7);
  const int64_t rates[] = {12, 10, 8, 2};
  int64_t in_channels = config.decoder_dim;
  for (int64_t block = 0; block < 4; ++block) {
    const int64_t out_channels = in_channels / 2;
    weights.decoder_blocks.push_back(load_decoder_block(
        *weights.store, source, "decoder.model." + std::to_string(block + 1),
        conv_storage_type, in_channels, out_channels, rates[block]));
    in_channels = out_channels;
  }
  weights.watermark_passthrough.snake =
      load_snake(*weights.store, source,
                 "decoder.wm_model.encoder_block.pre.0.alpha", in_channels);
  weights.watermark_passthrough.conv = load_weight_norm_conv1d(
      *weights.store, source, "decoder.wm_model.encoder_block.pre.1",
      conv_storage_type, 1, in_channels, 7);
  weights.store->upload();
  return weights;
}

core::TensorValue build_semantic_dac_vae_decode(
    core::ModuleBuildContext &ctx, const core::TensorValue &latent_btd,
    const CodecWeights &weights, const SemanticDacVaeConfig &config) {
  auto hidden = modules::TransposeModule({{0, 2, 1}, 3}).build(ctx, latent_btd);
  // im2col requires an element stride on its time axis even when there is only
  // one frame. GGML's generic contiguous predicate ignores singleton strides.
  hidden = core::wrap_tensor(ggml_cont(ctx.ggml, hidden.tensor), hidden.shape, hidden.type);
  hidden = modules::Conv1dModule(
               {config.codebook_dim, config.latent_dim, 1, 1, 0, 1, true})
               .build(ctx, hidden, weights.quantizer_out_proj);
  hidden = modules::Conv1dModule({
                                     config.latent_dim,
                                     config.decoder_dim,
                                     7,
                                     1,
                                     3,
                                     1,
                                     weights.decoder_input.bias.has_value(),
                                 })
               .build(ctx, hidden, weights.decoder_input);
  const int64_t rates[] = {12, 10, 8, 2};
  int64_t in_channels = config.decoder_dim;
  for (size_t i = 0; i < weights.decoder_blocks.size(); ++i) {
    const int64_t out_channels = in_channels / 2;
    hidden = decoder_block(ctx, hidden, weights.decoder_blocks[i], in_channels,
                           out_channels, rates[i]);
    in_channels = out_channels;
  }
  hidden = modules::Snake1dModule({in_channels})
               .build(ctx, hidden, weights.watermark_passthrough.snake);
  hidden = modules::Conv1dModule(
               {
                   in_channels,
                   1,
                   7,
                   1,
                   3,
                   1,
                   weights.watermark_passthrough.conv.bias.has_value(),
               })
               .build(ctx, hidden, weights.watermark_passthrough.conv);
  return modules::TanhModule{}.build(ctx, hidden);
}

core::TensorValue build_semantic_dac_vae_encode(
    core::ModuleBuildContext &ctx, const core::TensorValue &waveform_bct,
    const CodecWeights &weights, const SemanticDacVaeConfig &config) {
  auto hidden =
      modules::Conv1dModule({
                                1,
                                config.encoder_dim,
                                7,
                                1,
                                3,
                                1,
                                weights.encoder_input.bias.has_value(),
                            })
          .build(ctx, waveform_bct, weights.encoder_input);
  const int64_t rates[] = {2, 8, 10, 12};
  int64_t in_channels = config.encoder_dim;
  for (size_t i = 0; i < weights.encoder_blocks.size(); ++i) {
    const int64_t out_channels = in_channels * 2;
    hidden = encoder_block(ctx, hidden, weights.encoder_blocks[i], in_channels,
                           out_channels, rates[i]);
    in_channels = out_channels;
  }
  hidden = modules::Snake1dModule({in_channels})
               .build(ctx, hidden, weights.encoder_output_snake);
  hidden = modules::Conv1dModule({
                                     in_channels,
                                     config.latent_dim,
                                     3,
                                     1,
                                     1,
                                     1,
                                     weights.encoder_output.bias.has_value(),
                                 })
               .build(ctx, hidden, weights.encoder_output);
  hidden = modules::Conv1dModule(
               {config.latent_dim, 2 * config.codebook_dim, 1, 1, 0, 1, true})
               .build(ctx, hidden, weights.quantizer_in_proj);
  hidden = modules::SliceModule({1, 0, config.codebook_dim}).build(ctx, hidden);
  return modules::TransposeModule({{0, 2, 1}, 3}).build(ctx, hidden);
}

std::vector<float> reflect_pad_right_to_multiple(std::vector<float> samples,
                                                 int64_t multiple) {
  if (samples.empty() || multiple <= 0) {
    throw std::runtime_error("Semantic DACVAE reference audio is invalid");
  }
  const int64_t length = static_cast<int64_t>(samples.size());
  const int64_t pad = (multiple - (length % multiple)) % multiple;
  if (pad == 0) {
    return samples;
  }
  if (pad >= length) {
    throw std::runtime_error(
        "Semantic DACVAE reference audio is too short for DACVAE reflect padding");
  }
  samples.reserve(static_cast<size_t>(length + pad));
  for (int64_t i = 0; i < pad; ++i) {
    samples.push_back(samples[static_cast<size_t>(length - 2 - i)]);
  }
  return samples;
}

} // namespace

class SemanticDacVaeRuntime::Impl {
public:
  Impl(std::shared_ptr<const assets::TensorSource> source,
       core::ExecutionContext &execution, SemanticDacVaeConfig config,
       SemanticDacVaeRuntimeOptions options)
      : config_(config), execution_(execution),
        weights_(load_semantic_dac_vae_weights(*source, config, execution.backend(),
            execution.backend_type(), options.weight_context_bytes, options.weight_storage_type)),
        graph_arena_bytes_(options.graph_arena_bytes) {}

  void set_decode_chunking(int64_t chunk_steps, int64_t overlap_steps) {
    if (chunk_steps < 0 || overlap_steps < 0) {
      throw std::runtime_error(
          "Semantic DACVAE codec decode chunking must be non-negative");
    }
    decode_chunk_steps_ = chunk_steps;
    decode_overlap_steps_ = overlap_steps;
  }

  void set_encode_chunking(int64_t chunk_steps, int64_t overlap_steps) {
    if (chunk_steps < 0 || overlap_steps < 0) {
      throw std::runtime_error(
          "Semantic DACVAE codec encode chunking must be non-negative");
    }
    encode_chunk_steps_ = chunk_steps;
    encode_overlap_steps_ = overlap_steps;
  }

  runtime::AudioBuffer decode(const std::vector<float> &latent,
                              int64_t latent_steps, int64_t target_samples,
                              const std::function<void(const runtime::AudioBuffer &)> &on_audio,
                              int64_t stream_frames) {
    if (latent_steps <= 0 || target_samples < 0 || stream_frames < 0 ||
        latent.size() != static_cast<size_t>(latent_steps) * static_cast<size_t>(config_.codebook_dim)) {
      throw std::invalid_argument("Semantic DACVAE decode requires positive frames, matching latents and non-negative trim/stream sizes");
    }
    const int64_t chunk_steps = stream_frames > 0 ? stream_frames : decode_chunk_steps_;
    const int64_t window = std::min(latent_steps, chunk_steps + 2 * decode_overlap_steps_);
    if (chunk_steps > 0 && (stream_frames > 0 || latent_steps > window)) {
      return decode_chunked(latent, latent_steps, target_samples, window, chunk_steps, on_audio);
    }
    const bool graph_rebuild =
        graph_ == nullptr || graph_->latent_steps() != latent_steps;
    if (graph_rebuild) {
      graph_.reset();
      graph_ = std::make_unique<Graph>(*this, latent_steps, graph_arena_bytes_);
    }
    debug::trace_log_scalar("semantic_dacvae.decode.graph_rebuild",
                             graph_rebuild);
    auto audio = graph_->run(latent, target_samples);
    if (on_audio && !audio.samples.empty()) on_audio(audio);
    return audio;
  }

  std::vector<float> encode(std::vector<float> mono,
                            int64_t &latent_steps_out) {
    mono = reflect_pad_right_to_multiple(std::move(mono), config_.hop_length);
    const int64_t padded_samples = static_cast<int64_t>(mono.size());
    const int64_t hop = config_.hop_length;
    const int64_t latent_steps = padded_samples / hop;
    const int64_t window = encode_chunk_steps_ + 2 * encode_overlap_steps_;
    if (encode_chunk_steps_ > 0 && latent_steps > window) {
      return encode_chunked(mono, latent_steps, window, latent_steps_out);
    }
    const bool graph_rebuild =
        encode_graph_ == nullptr ||
        encode_graph_->padded_samples() != padded_samples;
    if (graph_rebuild) {
      encode_graph_.reset();
      encode_graph_ = std::make_unique<EncodeGraph>(*this, padded_samples,
                                                    graph_arena_bytes_);
    }
    debug::trace_log_scalar("semantic_dacvae.encode.graph_rebuild",
                             graph_rebuild);
    return encode_graph_->run(mono, latent_steps_out);
  }

  void release_graphs() {
    graph_.reset();
    encode_graph_.reset();
  }

private:
  // The encoder and decoder are convolutions, Snake and tanh only, so a latent
  // frame and the audio around it depend on each other only within a few
  // frames. A window of `window` frames keeps `overlap` frames of real context
  // on both sides of the frames it contributes; windows at the ends are
  // shifted inward so that one graph of a fixed size is reused for every
  // window, and the true sequence edges keep the same zero padding as a
  // whole-sequence pass.
  static int64_t chunk_window_start(int64_t start, int64_t overlap,
                                    int64_t total, int64_t window) {
    return std::min(std::max<int64_t>(0, start - overlap), total - window);
  }

  std::vector<float> encode_chunked(const std::vector<float> &mono,
                                    int64_t latent_steps, int64_t window,
                                    int64_t &latent_steps_out) {
    const int64_t hop = config_.hop_length;
    const bool graph_rebuild = encode_graph_ == nullptr ||
                               encode_graph_->padded_samples() != window * hop;
    if (graph_rebuild) {
      encode_graph_.reset();
      encode_graph_ =
          std::make_unique<EncodeGraph>(*this, window * hop, graph_arena_bytes_);
    }
    debug::trace_log_scalar("semantic_dacvae.encode.graph_rebuild",
                             graph_rebuild);
    std::vector<float> latent;
    std::vector<float> window_audio(static_cast<size_t>(window * hop));
    int64_t dim = 0;
    for (int64_t start = 0; start < latent_steps;
         start += encode_chunk_steps_) {
      const int64_t end = std::min(start + encode_chunk_steps_, latent_steps);
      const int64_t window_start =
          chunk_window_start(start, encode_overlap_steps_, latent_steps, window);
      std::copy(mono.begin() + window_start * hop,
                mono.begin() + (window_start + window) * hop,
                window_audio.begin());
      int64_t window_steps = 0;
      auto encoded = encode_graph_->run(window_audio, window_steps);
      if (window_steps != window ||
          encoded.size() % static_cast<size_t>(window) != 0) {
        throw std::runtime_error(
            "Semantic DACVAE codec chunked encode: unexpected window output size");
      }
      if (dim == 0) {
        dim = static_cast<int64_t>(encoded.size()) / window;
        latent.reserve(static_cast<size_t>(latent_steps * dim));
      }
      latent.insert(latent.end(), encoded.begin() + (start - window_start) * dim,
                    encoded.begin() + (end - window_start) * dim);
    }
    latent_steps_out = latent_steps;
    return latent;
  }

  runtime::AudioBuffer decode_chunked(const std::vector<float> &latent,
                                      int64_t latent_steps,
                                      int64_t target_samples, int64_t window,
                                      int64_t chunk_steps,
                                      const std::function<void(const runtime::AudioBuffer &)> &on_audio) {
    const int64_t latent_dim = config_.codebook_dim;
    if (static_cast<int64_t>(latent.size()) != latent_steps * latent_dim) {
      throw std::runtime_error("Semantic DACVAE codec latent size mismatch");
    }
    const bool graph_rebuild =
        graph_ == nullptr || graph_->latent_steps() != window;
    if (graph_rebuild) {
      graph_.reset();
      graph_ = std::make_unique<Graph>(*this, window, graph_arena_bytes_);
    }
    debug::trace_log_scalar("semantic_dacvae.decode.graph_rebuild",
                             graph_rebuild);
    std::vector<float> samples;
    std::vector<float> window_latent(static_cast<size_t>(window * latent_dim));
    int64_t hop = 0;
    for (int64_t start = 0; start < latent_steps;
         start += chunk_steps) {
      const int64_t end = std::min(start + chunk_steps, latent_steps);
      const int64_t window_start =
          chunk_window_start(start, decode_overlap_steps_, latent_steps, window);
      std::copy(latent.begin() + window_start * latent_dim,
                latent.begin() + (window_start + window) * latent_dim,
                window_latent.begin());
      auto decoded = graph_->run(window_latent, 0);
      if (hop == 0) {
        if (decoded.samples.size() % static_cast<size_t>(window) != 0) {
          throw std::runtime_error(
              "Semantic DACVAE codec chunked decode: output is not a whole "
              "number of samples per latent frame");
        }
        hop = static_cast<int64_t>(decoded.samples.size()) / window;
        samples.reserve(static_cast<size_t>(latent_steps * hop));
      }
      // Crop context and the duration/trim-tail limit BEFORE publishing: sent
      // PCM cannot be retracted when the final result is assembled.
      const int64_t limit = target_samples > 0 ? target_samples : latent_steps * hop;
      const int64_t count = std::min(end * hop, limit) - start * hop;
      if (count <= 0) break;
      const auto first = decoded.samples.begin() + (start - window_start) * hop;
      samples.insert(samples.end(), first, first + count);
      if (on_audio) {
        runtime::AudioBuffer chunk{config_.sample_rate, 1,
                                    std::vector<float>(first, first + count)};
        on_audio(chunk);
      }
      if (end * hop >= limit) break;
    }
    if (target_samples > 0 &&
        static_cast<int64_t>(samples.size()) > target_samples) {
      samples.resize(static_cast<size_t>(target_samples));
    }
    return runtime::AudioBuffer{config_.sample_rate, 1,
                                std::move(samples)};
  }

  int64_t decode_chunk_steps_ = 0;
  int64_t decode_overlap_steps_ = 16;
  int64_t encode_chunk_steps_ = 0;
  int64_t encode_overlap_steps_ = 16;

  class EncodeGraph {
  public:
    EncodeGraph(SemanticDacVaeRuntime::Impl &owner, int64_t padded_samples,
                size_t graph_arena_bytes)
        : padded_samples_(padded_samples), graph_owner_(owner.execution_, {"semantic_dacvae.encode", graph_arena_bytes, 131072, 0}) {
      const auto &config = owner.config_;
      auto &build_ctx = graph_owner_.build_context();
      waveform_ = core::make_tensor(
          build_ctx, GGML_TYPE_F32,
          core::TensorShape::from_dims({1, 1, padded_samples_}));
      ggml_set_input(waveform_.tensor);
      auto output = build_semantic_dac_vae_encode(build_ctx, waveform_,
                                               owner.weights_, config);
      output_ = core::ensure_backend_addressable_layout(build_ctx, output);
      ggml_set_output(output_.tensor);
      ggml_build_forward_expand(graph_owner_.graph(), output_.tensor);
      graph_owner_.allocate();
    }

    int64_t padded_samples() const noexcept { return padded_samples_; }

    std::vector<float> run(const std::vector<float> &mono,
                           int64_t &latent_steps_out) {
      if (static_cast<int64_t>(mono.size()) != padded_samples_) {
        throw std::runtime_error(
            "Semantic DACVAE codec encode audio size mismatch");
      }
      core::write_tensor_f32(waveform_, mono);
      graph_owner_.compute();
      latent_steps_out = output_.shape.dims[1];
      return core::read_tensor_f32(output_.tensor);
    }

  private:
    int64_t padded_samples_ = 0;
    core::PreparedGraph graph_owner_;
    core::TensorValue waveform_;
    core::TensorValue output_;
  };

  class Graph {
  public:
    Graph(SemanticDacVaeRuntime::Impl &owner, int64_t latent_steps,
          size_t graph_arena_bytes)
        : owner_(&owner), latent_steps_(latent_steps), graph_owner_(owner.execution_, {"semantic_dacvae.decode", graph_arena_bytes, 131072, 0}) {
      const auto &config = owner.config_;
      auto &build_ctx = graph_owner_.build_context();
      latent_ = core::make_tensor(
          build_ctx, GGML_TYPE_F32,
          core::TensorShape::from_dims({1, latent_steps_, config.codebook_dim}));
      ggml_set_input(latent_.tensor);
      auto output = build_semantic_dac_vae_decode(
          build_ctx, latent_, owner.weights_, owner.config_);
      output_ = core::ensure_backend_addressable_layout(build_ctx, output);
      ggml_set_output(output_.tensor);
      ggml_build_forward_expand(graph_owner_.graph(), output_.tensor);
      graph_owner_.allocate();
    }

    int64_t latent_steps() const noexcept { return latent_steps_; }

    runtime::AudioBuffer run(const std::vector<float> &latent,
                             int64_t target_samples) {
      const auto &config = owner_->config_;
      if (static_cast<int64_t>(latent.size()) !=
          latent_steps_ * config.codebook_dim) {
        throw std::runtime_error("Semantic DACVAE codec latent size mismatch");
      }
      core::write_tensor_f32(latent_, latent);
      graph_owner_.compute();
      auto samples = core::read_tensor_f32(output_.tensor);
      if (target_samples > 0 &&
          static_cast<int64_t>(samples.size()) > target_samples) {
        samples.resize(static_cast<size_t>(target_samples));
      }
      return runtime::AudioBuffer{
          owner_->config_.sample_rate,
          1,
          std::move(samples),
      };
    }

  private:
    SemanticDacVaeRuntime::Impl *owner_ = nullptr;
    int64_t latent_steps_ = 0;
    core::PreparedGraph graph_owner_;
    core::TensorValue latent_;
    core::TensorValue output_;
  };

  SemanticDacVaeConfig config_;
  core::ExecutionContext &execution_;
  CodecWeights weights_;
  size_t graph_arena_bytes_ = 0;
  std::unique_ptr<Graph> graph_;
  std::unique_ptr<EncodeGraph> encode_graph_;
};

SemanticDacVaeRuntime::SemanticDacVaeRuntime(std::shared_ptr<const assets::TensorSource> source,
    core::ExecutionContext &execution, SemanticDacVaeConfig config, SemanticDacVaeRuntimeOptions options)
{
    if (!source) throw std::invalid_argument("Semantic DACVAE requires a tensor source");
    if (config.encoder_dim <= 0 || config.latent_dim <= 0 || config.decoder_dim <= 0 ||
        config.codebook_dim <= 0 || config.sample_rate <= 0 || config.hop_length != 1920)
        throw std::invalid_argument("Invalid Semantic DACVAE dimensions, sample rate or hop length (expected 1920)");
    impl_ = std::make_unique<Impl>(std::move(source), execution, config, options);
}
SemanticDacVaeRuntime::~SemanticDacVaeRuntime() = default;

std::vector<float> SemanticDacVaeRuntime::encode(std::vector<float> mono, int64_t &frames) {
    return impl_->encode(std::move(mono), frames);
}
runtime::AudioBuffer SemanticDacVaeRuntime::decode(const std::vector<float> &latent, int64_t frames,
    int64_t target_samples, const std::function<void(const runtime::AudioBuffer &)> &on_audio, int64_t stream_frames) {
    return impl_->decode(latent, frames, target_samples, on_audio, stream_frames);
}
void SemanticDacVaeRuntime::set_decode_chunking(int64_t frames, int64_t overlap) { impl_->set_decode_chunking(frames, overlap); }
void SemanticDacVaeRuntime::set_encode_chunking(int64_t frames, int64_t overlap) { impl_->set_encode_chunking(frames, overlap); }
void SemanticDacVaeRuntime::release_runtime_graphs() { impl_->release_graphs(); }

} // namespace engine::codecs
