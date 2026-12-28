#include "engine/community_models/outetts/dac.h"

#include "engine/framework/audio/conversion.h"
#include "engine/framework/audio/resampling.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/codecs/dac_autoencoder_runtime.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/modules/weight_binding.h"
#include "engine/framework/modules/conv_modules.h"
#include "engine/framework/modules/lookup_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"

#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace engine::models::outetts {
namespace {

namespace binding = modules::binding;

struct HostQuantizerWeights {
  std::vector<float> codebook;
  std::vector<float> in_weight;
  std::vector<float> in_bias;
  std::vector<float> out_weight;
  std::vector<float> out_bias;
};
struct QuantizerWeights {
  core::TensorValue codebook;
  modules::Conv1dWeights out_proj;
};
struct DacWeights {
  std::shared_ptr<core::BackendWeightStore> store;
  std::vector<QuantizerWeights> quantizers;
  std::vector<HostQuantizerWeights> host_quantizers;
};

DacWeights load_weights(const OuteTTSAssets &assets,
                        core::ExecutionContext &execution,
                        assets::TensorStorageType storage_type) {
  const auto &source = *assets.dac_weights;
  DacWeights out;
  out.store = std::make_shared<core::BackendWeightStore>(
      execution.backend(), execution.backend_type(), "outetts.quantizer.weights", 1ull << 20);
  for (int i = 0; i < 2; ++i) {
    const std::string p = "quantizer.quantizers." + std::to_string(i);
    HostQuantizerWeights host;
    host.codebook = source.require_f32(p + ".codebook.weight", {1024, 8});
    host.in_weight = binding::fold_weight_norm_from_source(
        source, p + ".in_proj", core::TensorShape::from_dims({8, 1024, 1}), {});
    host.in_bias = source.require_f32(p + ".in_proj.bias", {8});
    host.out_weight = binding::fold_weight_norm_from_source(
        source, p + ".out_proj", core::TensorShape::from_dims({1024, 8, 1}), {});
    host.out_bias = source.require_f32(p + ".out_proj.bias", {1024});
    // The encoder needs the same quantizer tables on the host for residual search.
    QuantizerWeights q;
    q.codebook = out.store->make_f32(core::TensorShape::from_dims({1024, 8}), host.codebook);
    q.out_proj.weight = out.store->make_from_f32(
        core::TensorShape::from_dims({1024, 8, 1}), storage_type, host.out_weight);
    q.out_proj.bias = out.store->make_f32(core::TensorShape::from_dims({1024}), host.out_bias);
    out.quantizers.push_back(std::move(q));
    out.host_quantizers.push_back(std::move(host));
  }
  out.store->upload();
  return out;
}

std::vector<float> load_reference_audio(const runtime::AudioBuffer &input) {
  if (input.sample_rate <= 0 || input.channels <= 0 || input.samples.empty()) {
    throw std::runtime_error(
        "OuteTTS voice cloning requires non-empty reference audio");
  }
  auto samples = audio::mixdown_interleaved_to_mono_average(
      input.samples, input.channels, audio::MonoMixAccumulation::Float64);
  if (input.sample_rate != 24000) {
    audio::SoxrResampleOptions options;
    options.output_length_policy = audio::SoxrOutputLengthPolicy::ActualOutput;
    options.reject_empty_output = true;
    options.warning_context = "OuteTTS reference audio";
    options.fallback_description = "linear reference-audio resampling";
    samples = audio::resample_mono_soxr_or_linear(samples, input.sample_rate,
                                                  24000, options);
  }
  constexpr size_t max_samples = 20u * 24000u;
  if (samples.size() > max_samples) {
    throw std::runtime_error(
        "OuteTTS reference audio is longer than the supported 20 seconds");
  }
  return samples;
}

std::vector<float> prepare_reference_audio(const std::vector<float> &input) {
  auto samples = input;
  double sum_sq = 0.0;
  for (const float sample : samples)
    sum_sq += static_cast<double>(sample) * sample;
  const float rms = static_cast<float>(
      std::sqrt(sum_sq / static_cast<double>(samples.size())));
  if (rms > 1.0e-6F) {
    const float scale = std::pow(10.0F, -18.0F / 20.0F) / rms;
    for (float &sample : samples)
      sample *= scale;
  }
  float peak = 0.0F;
  for (const float sample : samples)
    peak = std::max(peak, std::fabs(sample));
  const float peak_limit = std::pow(10.0F, -1.0F / 20.0F);
  if (peak > peak_limit) {
    const float scale = peak_limit / peak;
    for (float &sample : samples)
      sample *= scale;
  }
  samples.resize(((samples.size() + 319u) / 320u) * 320u, 0.0F);
  return samples;
}

std::pair<std::vector<int32_t>, std::vector<int32_t>>
quantize_reference(const std::vector<float> &frame_major,
                   const std::vector<HostQuantizerWeights> &quantizers) {
  constexpr int hidden_size = 1024;
  constexpr int codebook_size = 1024;
  constexpr int codebook_dim = 8;
  if (frame_major.empty() || frame_major.size() % hidden_size != 0 ||
      quantizers.size() != 2) {
    throw std::runtime_error(
        "OuteTTS DAC encoder produced invalid acoustic latents");
  }
  const size_t frames = frame_major.size() / hidden_size;
  std::vector<float> residual_values = frame_major;
  std::vector<int32_t> outputs[2] = {
      std::vector<int32_t>(frames),
      std::vector<int32_t>(frames),
  };
  for (size_t q_index = 0; q_index < quantizers.size(); ++q_index) {
    const auto &q = quantizers[q_index];
#ifdef _OPENMP
#pragma omp parallel for
#endif
    for (int64_t frame = 0; frame < static_cast<int64_t>(frames); ++frame) {
      float projected[codebook_dim];
      float projected_norm_sq = 0.0F;
      const size_t frame_offset = static_cast<size_t>(frame) * hidden_size;
      for (int d = 0; d < codebook_dim; ++d) {
        float value = q.in_bias[static_cast<size_t>(d)];
        const size_t weight_offset = static_cast<size_t>(d) * hidden_size;
        for (int h = 0; h < hidden_size; ++h) {
          value += q.in_weight[weight_offset + static_cast<size_t>(h)] *
                   residual_values[frame_offset + static_cast<size_t>(h)];
        }
        projected[d] = value;
        projected_norm_sq += value * value;
      }
      const float projected_norm = std::sqrt(projected_norm_sq) + 1.0e-12F;
      int best_code = 0;
      float best_distance = std::numeric_limits<float>::infinity();
      for (int code = 0; code < codebook_size; ++code) {
        const size_t code_offset = static_cast<size_t>(code) * codebook_dim;
        float embedding_norm_sq = 0.0F;
        for (int d = 0; d < codebook_dim; ++d) {
          const float value = q.codebook[code_offset + static_cast<size_t>(d)];
          embedding_norm_sq += value * value;
        }
        const float embedding_norm = std::sqrt(embedding_norm_sq) + 1.0e-12F;
        float distance = 0.0F;
        for (int d = 0; d < codebook_dim; ++d) {
          const float difference =
              projected[d] / projected_norm -
              q.codebook[code_offset + static_cast<size_t>(d)] / embedding_norm;
          distance += difference * difference;
        }
        if (distance < best_distance) {
          best_distance = distance;
          best_code = code;
        }
      }
      outputs[q_index][static_cast<size_t>(frame)] = best_code;
    }
#ifdef _OPENMP
#pragma omp parallel for
#endif
    for (int64_t frame = 0; frame < static_cast<int64_t>(frames); ++frame) {
      const int code = outputs[q_index][static_cast<size_t>(frame)];
      const size_t code_offset = static_cast<size_t>(code) * codebook_dim;
      const size_t frame_offset = static_cast<size_t>(frame) * hidden_size;
      for (int out = 0; out < hidden_size; ++out) {
        float value = q.out_bias[static_cast<size_t>(out)];
        const size_t weight_offset = static_cast<size_t>(out) * codebook_dim;
        for (int d = 0; d < codebook_dim; ++d) {
          value += q.out_weight[weight_offset + static_cast<size_t>(d)] *
                   q.codebook[code_offset + static_cast<size_t>(d)];
        }
        residual_values[frame_offset + static_cast<size_t>(out)] -= value;
      }
    }
  }
  return {std::move(outputs[0]), std::move(outputs[1])};
}

void normalize_decoded_audio(std::vector<float> &audio) {
  if (audio.empty()) {
    return;
  }
  double sum_sq = 0.0;
  for (const float sample : audio) {
    sum_sq += static_cast<double>(sample) * static_cast<double>(sample);
  }
  const float rms =
      static_cast<float>(std::sqrt(sum_sq / static_cast<double>(audio.size())));
  if (rms > 1.0e-6F) {
    const float target_rms = std::pow(10.0F, -18.0F / 20.0F);
    const float scale = target_rms / rms;
    for (float &sample : audio) {
      sample *= scale;
    }
  }
  float peak = 0.0F;
  for (const float sample : audio) {
    peak = std::max(peak, std::fabs(sample));
  }
  const float peak_limit = std::pow(10.0F, -1.0F / 20.0F);
  if (peak > peak_limit && peak > 1.0e-6F) {
    const float scale = peak_limit / peak;
    for (float &sample : audio) {
      sample *= scale;
    }
  }
}

} // namespace

struct OuteTTSDacDecoder::Impl {
  Impl(std::shared_ptr<const OuteTTSAssets> assets_in,
       core::ExecutionContext &execution_in, size_t weight_context_bytes,
       size_t graph_context_bytes_in, assets::TensorStorageType storage_type)
      : assets(std::move(assets_in)), execution(execution_in),
        graph_context_bytes(graph_context_bytes_in),
        weights(load_weights(*assets, execution, storage_type)) {
    codecs::DacAutoencoderConfig config;
    config.latent_dim = 1024;
    config.encoder_dim = 64;
    config.encoder_rates = {2, 4, 5, 8};
    config.decoder_dim = 1536;
    config.decoder_rates = {8, 5, 4, 2};
    config.sample_rate = config.output_sample_rate = 24000;
    config.encoder_final_snake = true;
    config.precompute_inverse_alpha = true;
    config.padding = codecs::DacPadding::SymmetricCrop;
    codecs::DacAutoencoderOptions options;
    options.trace_name = "outetts.dac";
    options.encoder_sample_capacity = 20 * config.sample_rate;
    options.encoder_graph_context_bytes = graph_context_bytes;
    options.weight_context_bytes = weight_context_bytes;
    options.weight_storage_type = storage_type;
    dac = std::make_unique<codecs::DacAutoencoderRuntime>(*assets->dac_weights, execution, config, options);
  }

  OuteTTSDacDecoder::EncodedReference
  encode_reference(const runtime::AudioBuffer &input_audio) {
    auto feature_samples = load_reference_audio(input_audio);
    auto samples = prepare_reference_audio(feature_samples);
    auto frame_major = dac->encode(samples, false);
    dac->release_encoder_graph();
    auto codes = quantize_reference(frame_major, weights.host_quantizers);
    OuteTTSDacDecoder::EncodedReference result;
    // OuteTTS derives conditioning features from the resampled source audio,
    // while the DAC encoder receives a separately loudness-normalized copy.
    result.samples = std::move(feature_samples);
    result.codebook1 = std::move(codes.first);
    result.codebook2 = std::move(codes.second);
    return result;
  }

  runtime::AudioBuffer decode(const std::vector<int32_t> &c1,
                              const std::vector<int32_t> &c2) {
    const int64_t frames = static_cast<int64_t>(std::min(c1.size(), c2.size()));
    if (frames <= 0) {
      throw std::runtime_error(
          "OuteTTS DAC requires at least one complete code pair");
    }
    if (!graph || frames != cached_frames) {
      graph.reset();
      auto plan = std::make_unique<core::PreparedGraph>(
          execution, core::PreparedGraphConfig{"outetts.dac.decode", graph_context_bytes, 65536});
      auto &ctx = plan->build_context();
      modules::Conv1dModule project({8, 1024, 1, 1, 0, 1, true});
      core::TensorValue latents;
      for (size_t i = 0; i < ids.size(); ++i) {
        auto input = core::make_tensor(ctx, GGML_TYPE_I32, core::TensorShape::from_dims({1, frames}));
        ids[i] = input.tensor;
        ggml_set_input(ids[i]);
        const auto &q = weights.quantizers[i];
        auto x = modules::EmbeddingModule({1024, 8}).build(ctx, input, q.codebook);
        x = modules::TransposeModule({{0, 2, 1}, 3}).build(ctx, x);
        x = project.build(ctx, core::ensure_backend_addressable_layout(ctx, x), q.out_proj);
        latents = i == 0 ? x : modules::AddModule{}.build(ctx, latents, x);
      }
      output = dac->build_decoder(ctx, latents).tensor;
      ggml_set_output(output);
      ggml_build_forward_expand(plan->graph(), output);
      graph = std::move(plan);
      cached_frames = frames;
    }
    // Keep the graph shape for repeats without retaining scratch during language generation.
    if (!graph->allocated()) graph->allocate_releasable();
    ggml_backend_tensor_set(ids[0], c1.data(), 0, frames * sizeof(int32_t));
    ggml_backend_tensor_set(ids[1], c2.data(), 0, frames * sizeof(int32_t));
    runtime::AudioBuffer audio{24000, 1, {}};
    try {
      graph->compute();
      audio.samples = core::read_tensor_f32(output);
    } catch (...) {
      graph.reset();
      throw;
    }
    graph->release_buffers();
    normalize_decoded_audio(audio.samples);
    return audio;
  }

  std::shared_ptr<const OuteTTSAssets> assets;
  core::ExecutionContext &execution;
  size_t graph_context_bytes;
  DacWeights weights;
  std::unique_ptr<codecs::DacAutoencoderRuntime> dac;
  std::unique_ptr<core::PreparedGraph> graph;
  int64_t cached_frames = 0;
  std::array<ggml_tensor *, 2> ids{};
  ggml_tensor *output = nullptr;
};

OuteTTSDacDecoder::OuteTTSDacDecoder(
    std::shared_ptr<const OuteTTSAssets> assets,
    core::ExecutionContext &execution_context, size_t weight_context_bytes,
    size_t graph_context_bytes, assets::TensorStorageType weight_storage_type)
    : impl_(std::make_unique<Impl>(std::move(assets), execution_context,
                                   weight_context_bytes, graph_context_bytes,
                                   weight_storage_type)) {}

OuteTTSDacDecoder::~OuteTTSDacDecoder() = default;

runtime::AudioBuffer
OuteTTSDacDecoder::decode(const std::vector<int32_t> &codebook1,
                          const std::vector<int32_t> &codebook2) {
  return impl_->decode(codebook1, codebook2);
}

OuteTTSDacDecoder::EncodedReference
OuteTTSDacDecoder::encode_reference(const runtime::AudioBuffer &audio) {
  return impl_->encode_reference(audio);
}

} // namespace engine::models::outetts
