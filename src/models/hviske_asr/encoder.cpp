#include "engine/models/hviske_asr/encoder.h"
#include "engine/framework/modules/speech_encoders/conformer_encoder_runtime.h"

#include "engine/framework/core/backend.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/asr_helpers.h"
#include "engine/framework/modules/conformer_modules.h"
#include "engine/framework/modules/conv_modules.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace engine::models::hviske_asr {
namespace {

using Clock = std::chrono::steady_clock;

int64_t conv_output_dim(int64_t input, int64_t kernel, int64_t stride, int64_t padding) {
    return (input + 2 * padding - kernel) / stride + 1;
}

int64_t conv_valid_length(int64_t valid, int64_t kernel, int64_t stride, int64_t padding) {
    if (valid <= 0) {
        return 0;
    }
    const int64_t numerator = valid + 2 * padding - kernel;
    if (numerator < 0) {
        return 0;
    }
    return numerator / stride + 1;
}

}  // namespace

struct HviskeConformerEncoderRuntime::Graph {
    int64_t input_frames = 0;
    int64_t input_features = 0;
    int64_t encoded_frames = 0;
    int64_t decoder_hidden = 0;
    ggml_backend_t backend = nullptr;
    std::unique_ptr<engine::modules::ConformerEncoderRuntime> encoder;
    engine::core::TensorValue input;
    engine::core::TensorValue mask1;
    engine::core::TensorValue mask2;
    engine::core::TensorValue mask3;
    engine::core::TensorValue attention_mask;
    engine::core::TensorValue keep_mask;
    engine::core::TensorValue output;
};

HviskeConformerEncoderRuntime::HviskeConformerEncoderRuntime(
    std::shared_ptr<const HviskeASRAssets> assets,
    std::shared_ptr<const HviskeWeights> weights,
    engine::core::ExecutionContext & execution_context,
    size_t graph_arena_bytes)
    : assets_(std::move(assets)),
      weights_(std::move(weights)),
      execution_context_(&execution_context),
      graph_arena_bytes_(graph_arena_bytes) {
    if (assets_ == nullptr || weights_ == nullptr) {
        throw std::runtime_error("Hviske encoder requires assets and weights");
    }
    if (graph_arena_bytes_ == 0) {
        throw std::runtime_error("Hviske encoder graph arena must be non-zero");
    }
}

HviskeConformerEncoderRuntime::~HviskeConformerEncoderRuntime() = default;
HviskeConformerEncoderRuntime::HviskeConformerEncoderRuntime(HviskeConformerEncoderRuntime &&) noexcept = default;
HviskeConformerEncoderRuntime & HviskeConformerEncoderRuntime::operator=(HviskeConformerEncoderRuntime &&) noexcept = default;

void HviskeConformerEncoderRuntime::ensure_graph(int64_t input_frames, int64_t input_features) {
    if (input_frames <= 0 || input_features <= 0) {
        throw std::runtime_error("Hviske encoder graph requires positive input shape");
    }
    if (graph_ != nullptr &&
        graph_->backend == execution_context_->backend() &&
        engine::modules::asr_graph_capacity_usable(graph_->input_frames, input_frames) &&
        graph_->input_features == input_features) {
        debug::timing_log_scalar("hviske_asr.encoder.graph_rebuild_ms", 0.0);
        debug::trace_log_scalar("hviske_asr.encoder.graph_cache_hit", true);
        return;
    }

    const auto build_start = Clock::now();
    const auto & config = assets_->config.encoder;
    const auto & encoder_weights = weights_->encoder;
    const int64_t kernel = 3;
    const int64_t stride = 2;
    const int64_t padding = 1;
    const int64_t channels = config.subsampling_conv_channels;
    const int64_t stage1_frames = conv_output_dim(input_frames, kernel, stride, padding);
    const int64_t stage1_features = conv_output_dim(input_features, kernel, stride, padding);
    const int64_t stage2_frames = conv_output_dim(stage1_frames, kernel, stride, padding);
    const int64_t stage2_features = conv_output_dim(stage1_features, kernel, stride, padding);
    const int64_t stage3_frames = conv_output_dim(stage2_frames, kernel, stride, padding);
    const int64_t stage3_features = conv_output_dim(stage2_features, kernel, stride, padding);
    if (stage3_features * channels != config.subsampling_conv_channels * (config.feat_in / config.subsampling_factor)) {
        throw std::runtime_error("Hviske encoder subsampling linear shape mismatch");
    }

    auto graph = std::make_unique<Graph>();
    graph->input_frames = input_frames;
    graph->input_features = input_features;
    graph->encoded_frames = stage3_frames;
    graph->decoder_hidden = assets_->config.decoder.hidden_size;
    graph->backend = execution_context_->backend();

    graph->encoder = std::make_unique<engine::modules::ConformerEncoderRuntime>(
        *execution_context_, engine::core::PreparedGraphConfig{"hviske_asr.encoder", graph_arena_bytes_, 1024 + 256 * encoder_weights.layers.size()});
    auto & encoder = *graph->encoder;
    auto & ctx = encoder.context();
    graph->input = engine::core::make_tensor(
        ctx,
        GGML_TYPE_F32,
        engine::core::TensorShape::from_dims({1, input_frames, input_features}));
    ggml_set_input(graph->input.tensor);
    ggml_set_output(graph->input.tensor);
    graph->mask1 = engine::core::make_tensor(ctx, GGML_TYPE_I32, engine::core::TensorShape::from_dims({1, stage1_frames}));
    ggml_set_input(graph->mask1.tensor);
    ggml_set_output(graph->mask1.tensor);
    graph->mask2 = engine::core::make_tensor(ctx, GGML_TYPE_I32, engine::core::TensorShape::from_dims({1, stage2_frames}));
    ggml_set_input(graph->mask2.tensor);
    ggml_set_output(graph->mask2.tensor);
    graph->mask3 = engine::core::make_tensor(ctx, GGML_TYPE_I32, engine::core::TensorShape::from_dims({1, stage3_frames}));
    ggml_set_input(graph->mask3.tensor);
    ggml_set_output(graph->mask3.tensor);
    graph->attention_mask = engine::core::make_tensor(
        ctx,
        GGML_TYPE_F32,
        engine::core::TensorShape::from_dims({stage3_frames, stage3_frames}));
    ggml_set_input(graph->attention_mask.tensor);
    ggml_set_output(graph->attention_mask.tensor);
    graph->keep_mask = engine::core::make_tensor(
        ctx,
        GGML_TYPE_I32,
        engine::core::TensorShape::from_dims({1, stage3_frames}));
    ggml_set_input(graph->keep_mask.tensor);
    ggml_set_output(graph->keep_mask.tensor);

    auto x = modules::DepthwiseConvSubsamplingModule({input_features, config.hidden_size, channels})
        .build(ctx, graph->input, encoder_weights.subsampling, {graph->mask1, graph->mask2, graph->mask3});
    x = encoder.build_relative(x, {config.hidden_size, config.heads, config.intermediate_size, config.conv_kernel},
        encoder_weights.layers, {std::nullopt, graph->attention_mask, graph->keep_mask});
    graph->output = engine::modules::LinearModule({config.hidden_size, assets_->config.decoder.hidden_size, true}).build(
        ctx,
        x,
        encoder_weights.encoder_projector);
    encoder.prepare(graph->output);
    encoder.initialize_positions(engine::modules::conformer_relative_positions(
        config.hidden_size, stage3_frames, config.pos_emb_max_len));
    graph_ = std::move(graph);
    const double build_ms = engine::debug::elapsed_ms(build_start, Clock::now());
    debug::timing_log_scalar("hviske_asr.encoder.graph_build_ms", build_ms);
    debug::timing_log_scalar("hviske_asr.encoder.graph_rebuild_ms", build_ms);
    debug::trace_log_scalar("hviske_asr.encoder.graph_cache_hit", false);
    debug::trace_log_scalar("hviske_asr.encoder.graph_frames", input_frames);
    debug::trace_log_scalar("hviske_asr.encoder.encoded_frames", stage3_frames);
}

void HviskeConformerEncoderRuntime::prepare_capacity(int64_t input_frames, int64_t input_features) {
    ensure_graph(input_frames, input_features);
}

HviskeEncodedAudio HviskeConformerEncoderRuntime::encode(const HviskeFrontendFeatures & features) {
    if (execution_context_ == nullptr) {
        throw std::runtime_error("Hviske encoder execution context is null");
    }
    if (features.feature_dim <= 0 || features.frames <= 0) {
        throw std::runtime_error("Hviske encoder requires positive frontend feature shape");
    }
    if (static_cast<int64_t>(features.values.size()) != features.feature_dim * features.frames) {
        throw std::runtime_error("Hviske encoder frontend value count mismatch");
    }

    const auto encode_start = Clock::now();
    ensure_graph(features.frames, features.feature_dim);
    auto & graph = *graph_;

    const auto input_prepare_start = Clock::now();
    time_major_input_.assign(static_cast<size_t>(graph.input_frames * graph.input_features), 0.0f);
    for (int64_t t = 0; t < features.frames; ++t) {
        for (int64_t f = 0; f < features.feature_dim; ++f) {
            time_major_input_[static_cast<size_t>(t * graph.input_features + f)] =
                features.values[static_cast<size_t>(f * features.frames + t)];
        }
    }
    engine::core::write_tensor_f32(graph.input, time_major_input_);
    debug::timing_log_scalar("hviske_asr.encoder.input_prepare_upload_ms", engine::debug::elapsed_ms(input_prepare_start, Clock::now()));

    const auto mask_upload_start = Clock::now();
    int64_t valid1 = std::min<int64_t>(graph.mask1.shape.dims[1], conv_valid_length(features.valid_frames, 3, 2, 1));
    int64_t valid2 = std::min<int64_t>(graph.mask2.shape.dims[1], conv_valid_length(valid1, 3, 2, 1));
    int64_t valid3 = std::min<int64_t>(graph.encoded_frames, conv_valid_length(valid2, 3, 2, 1));

    std::vector<int32_t> mask;
    engine::modules::fill_asr_keep_mask(mask, graph.mask1.shape.dims[1], valid1);
    engine::core::write_tensor_i32(graph.mask1, mask);
    engine::modules::fill_asr_keep_mask(mask, graph.mask2.shape.dims[1], valid2);
    engine::core::write_tensor_i32(graph.mask2, mask);
    engine::modules::fill_asr_keep_mask(mask, graph.mask3.shape.dims[1], valid3);
    engine::core::write_tensor_i32(graph.mask3, mask);
    engine::core::write_tensor_i32(graph.keep_mask, engine::modules::make_asr_keep_mask(graph.encoded_frames, valid3));
    engine::core::write_tensor_f32(graph.attention_mask, engine::modules::make_asr_full_attention_bias(graph.encoded_frames, valid3));
    debug::timing_log_scalar("hviske_asr.encoder.mask_upload_ms", engine::debug::elapsed_ms(mask_upload_start, Clock::now()));

    engine::core::set_backend_threads(execution_context_->backend(), execution_context_->config().threads);
    const auto compute_start = Clock::now();
    graph.encoder->compute();
    ggml_backend_synchronize(execution_context_->backend());
    debug::timing_log_scalar("hviske_asr.encoder.graph.compute_ms", engine::debug::elapsed_ms(compute_start, Clock::now()));

    const auto output_read_start = Clock::now();
    engine::core::read_tensor_f32_into(graph.output.tensor, output_scratch_);
    if (valid3 < graph.encoded_frames) {
        for (int64_t row = std::max<int64_t>(valid3, 0); row < graph.encoded_frames; ++row) {
            std::fill_n(
                output_scratch_.begin() + static_cast<std::ptrdiff_t>(row * graph.decoder_hidden),
                static_cast<std::ptrdiff_t>(graph.decoder_hidden),
                0.0f);
        }
    }
    debug::timing_log_scalar("hviske_asr.encoder.output_read_ms", engine::debug::elapsed_ms(output_read_start, Clock::now()));

    HviskeEncodedAudio out;
    out.values = output_scratch_;
    out.frames = graph.encoded_frames;
    out.valid_frames = valid3;
    out.hidden_size = graph.decoder_hidden;
    debug::timing_log_scalar("hviske_asr.encoder_ms", engine::debug::elapsed_ms(encode_start, Clock::now()));
    debug::trace_log_scalar("hviske_asr.encoder_valid_frames", out.valid_frames);
    return out;
}

}  // namespace engine::models::hviske_asr
