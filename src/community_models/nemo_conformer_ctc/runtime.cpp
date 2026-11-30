#include "engine/community_models/nemo_conformer_ctc/runtime.h"

#include "engine/framework/core/backend.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/module.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/decoders/ctc_host_decoder.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/conformer_modules.h"
#include "engine/framework/modules/conv_modules.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/weight_binding.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace engine::community_models::nemo_conformer_ctc {
namespace {

using Clock = std::chrono::steady_clock;
namespace binding = engine::modules::binding;

struct GgmlContextDeleter {
    void operator()(ggml_context * ctx) const noexcept {
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
    }
};

engine::modules::LinearWeights load_conv1x1_as_linear(
    engine::core::BackendWeightStore & store,
    const engine::assets::TensorSource & source,
    const std::string & prefix,
    int64_t out_features,
    int64_t in_features,
    bool use_bias) {
    const std::string weight_name = prefix + ".weight";
    const auto meta = source.require_metadata(weight_name);
    engine::modules::LinearWeights weights;
    if (meta.shape == std::vector<int64_t>{out_features, in_features, 1}) {
        weights.weight = store.load_tensor_as_shape(
            source,
            weight_name,
            engine::assets::TensorStorageType::F32,
            {out_features, in_features, 1},
            engine::core::TensorShape::from_dims({out_features, in_features}));
    } else {
        weights.weight = store.load_tensor(
            source,
            weight_name,
            engine::assets::TensorStorageType::F32,
            {out_features, in_features});
    }
    if (use_bias) {
        weights.bias = store.load_f32_tensor(source, prefix + ".bias", {out_features});
    }
    return weights;
}

}  // namespace

struct NemoConformerCtcRuntime::BackendWeights {
    std::shared_ptr<engine::core::BackendWeightStore> store;
    engine::modules::Conv2dWeights subsampling_conv0;
    engine::modules::Conv2dWeights subsampling_conv1;
    engine::modules::LinearWeights subsampling_out;
    std::vector<engine::modules::RelativeConformerBlockWeights> layers;
    engine::modules::LinearWeights ctc_head;
};

class NemoConformerCtcRuntime::Graph {
public:
    Graph(
        std::shared_ptr<const NemoConformerCtcAssets> assets,
        std::shared_ptr<const BackendWeights> weights,
        int64_t input_frames,
        engine::core::ExecutionContext & execution_context)
        : assets_(std::move(assets)),
          weights_(std::move(weights)),
          input_frames_(input_frames),
          output_frames_(compute_subsampled_length(
              input_frames,
              assets_->config.subsampling_kernel,
              assets_->config.subsampling_stride,
              assets_->config.subsampling_padding)),
          execution_context_(execution_context),
          backend_(execution_context.backend()),
          backend_type_(execution_context.backend_type()),
          compute_threads_(std::max(1, execution_context.config().threads)) {
        const auto build_start = Clock::now();
        const auto & cfg = assets_->config;
        if (input_frames_ <= 0 || output_frames_ <= 0) {
            throw std::runtime_error("NeMo Conformer-CTC input frames too short after 4x subsampling");
        }
        if (output_frames_ > cfg.max_position_embeddings) {
            throw std::runtime_error("NeMo Conformer-CTC output frames exceed max_position_embeddings");
        }
        if (backend_ == nullptr) {
            throw std::runtime_error("NeMo Conformer-CTC execution backend is not initialized");
        }

        pos_encoding_ = make_relative_positional_encoding(
            cfg.hidden_size, output_frames_, cfg.max_position_embeddings);

        constexpr size_t kGraphContextBytes = 64ull * 1024ull * 1024ull;
        ggml_init_params params{kGraphContextBytes, nullptr, true};
        ctx_.reset(ggml_init(params));
        if (ctx_ == nullptr) {
            throw std::runtime_error("Failed to initialize NeMo Conformer-CTC ggml context");
        }

        engine::core::ModuleBuildContext build_ctx{
            ctx_.get(),
            "nemo_conformer_ctc",
            backend_type_,
        };

        input_val_ = engine::core::make_tensor(
            build_ctx,
            GGML_TYPE_F32,
            engine::core::TensorShape::from_dims({1, 1, input_frames_, cfg.n_mels}));
        ggml_set_input(input_val_.tensor);

        pos_val_ = engine::core::make_tensor(
            build_ctx,
            GGML_TYPE_F32,
            engine::core::TensorShape::from_dims({1, 2 * output_frames_ - 1, cfg.hidden_size}));
        ggml_set_input(pos_val_.tensor);

        const int64_t sub_ch = cfg.subsampling_channels;
        const int64_t k = cfg.subsampling_kernel;
        const int s = static_cast<int>(cfg.subsampling_stride);
        const int p = static_cast<int>(cfg.subsampling_padding);

        auto x = engine::modules::Conv2dModule({1, sub_ch, k, k, s, s, p, p, 1, 1, true})
                     .build(build_ctx, input_val_, weights_->subsampling_conv0);
        x = engine::modules::ReluModule().build(build_ctx, x);
        x = engine::modules::Conv2dModule({sub_ch, sub_ch, k, k, s, s, p, p, 1, 1, true})
                .build(build_ctx, x, weights_->subsampling_conv1);
        x = engine::modules::ReluModule().build(build_ctx, x);

        x = engine::modules::TransposeModule({{0, 2, 1, 3}, 4}).build(build_ctx, x);
        x = engine::core::wrap_tensor(ggml_cont(build_ctx.ggml, x.tensor), x.shape, x.type);
        const int64_t flat_features = x.shape.dims[2] * x.shape.dims[3];
        x = engine::core::reshape_tensor(
            build_ctx,
            x,
            engine::core::TensorShape::from_dims({1, x.shape.dims[1], flat_features}));
        x = engine::modules::LinearModule({flat_features, cfg.hidden_size, true})
                .build(build_ctx, x, weights_->subsampling_out);
        x = engine::core::wrap_tensor(
            ggml_scale(build_ctx.ggml, x.tensor, cfg.xscale),
            x.shape,
            GGML_TYPE_F32);

        engine::modules::ConformerBlockConfig block_cfg;
        block_cfg.hidden_size = cfg.hidden_size;
        block_cfg.num_heads = cfg.num_heads;
        block_cfg.intermediate_size = cfg.intermediate_size;
        block_cfg.kernel_size = cfg.conv_kernel_size;
        block_cfg.eps = cfg.layer_norm_eps;
        block_cfg.use_bias = true;
        block_cfg.left_context = -1;
        block_cfg.right_context = -1;
        block_cfg.cache_drop_size = 0;
        block_cfg.contiguous_glu_gate = true;
        block_cfg.ffn_activation = engine::modules::FeedForwardActivation::Silu;
        block_cfg.legacy_position_layout = false;

        const engine::modules::RelativeConformerBlockModule block_module(block_cfg);
        for (const auto & layer_weights : weights_->layers) {
            x = block_module.build(build_ctx, x, pos_val_, layer_weights);
        }

        output_val_ = engine::modules::LinearModule({cfg.hidden_size, cfg.vocab_size, true})
                          .build(build_ctx, x, weights_->ctc_head);
        ggml_set_output(output_val_.tensor);

        graph_ = ggml_new_graph_custom(ctx_.get(), 16384, false);
        ggml_build_forward_expand(graph_, output_val_.tensor);
        engine::core::validate_backend_graph_supported(backend_, graph_, "nemo_conformer_ctc");

        gallocr_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
        if (gallocr_ == nullptr || !ggml_gallocr_alloc_graph(gallocr_, graph_)) {
            throw std::runtime_error("Failed to allocate NeMo Conformer-CTC ggml graph");
        }
        engine::core::prepare_host_graph_plan(execution_context_, graph_, plan_);

        engine::debug::timing_log_scalar(
            "nemo_conformer_ctc.graph.build_ms",
            engine::debug::elapsed_ms(build_start, Clock::now()));
    }

    ~Graph() {
        plan_.reset();
        if (graph_ != nullptr && backend_ != nullptr) {
            engine::core::release_backend_graph_resources(backend_type_, backend_, graph_);
        }
        if (gallocr_ != nullptr) {
            ggml_gallocr_free(gallocr_);
        }
    }

    Graph(const Graph &) = delete;
    Graph & operator=(const Graph &) = delete;

    bool matches(int64_t input_frames, ggml_backend_t backend, int threads) const noexcept {
        return input_frames_ == input_frames &&
               backend_ == backend &&
               compute_threads_ == std::max(1, threads);
    }

    NemoConformerCtcInferenceResult run(const std::vector<float> & features) {
        const auto run_start = Clock::now();
        const auto & cfg = assets_->config;
        if (features.size() != static_cast<size_t>(input_frames_ * cfg.n_mels)) {
            throw std::runtime_error("NeMo Conformer-CTC feature buffer size mismatch");
        }

        engine::core::write_tensor_f32(input_val_, features);
        engine::core::write_tensor_f32(pos_val_, pos_encoding_);
        engine::core::set_backend_threads(backend_, compute_threads_);

        const auto compute_start = Clock::now();
        const ggml_status status = engine::core::compute_graph(
            execution_context_, graph_, plan_, "nemo_conformer_ctc");
        ggml_backend_synchronize(backend_);
        if (status != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("NeMo Conformer-CTC graph execution failed");
        }

        NemoConformerCtcInferenceResult result;
        result.input_frames = input_frames_;
        result.output_frames = output_frames_;
        result.vocab_size = cfg.vocab_size;
        engine::core::read_tensor_f32_into(output_val_.tensor, result.logits);

        engine::debug::timing_log_scalar(
            "nemo_conformer_ctc.graph.compute_ms",
            engine::debug::elapsed_ms(compute_start, Clock::now()));
        engine::debug::timing_log_scalar(
            "nemo_conformer_ctc.infer_features_ms",
            engine::debug::elapsed_ms(run_start, Clock::now()));
        return result;
    }

private:
    std::shared_ptr<const NemoConformerCtcAssets> assets_;
    std::shared_ptr<const BackendWeights> weights_;
    int64_t input_frames_ = 0;
    int64_t output_frames_ = 0;
    engine::core::ExecutionContext & execution_context_;
    ggml_backend_t backend_ = nullptr;
    engine::core::BackendType backend_type_ = engine::core::BackendType::Cpu;
    int compute_threads_ = 1;
    std::vector<float> pos_encoding_;
    std::unique_ptr<ggml_context, GgmlContextDeleter> ctx_;
    engine::core::TensorValue input_val_;
    engine::core::TensorValue pos_val_;
    engine::core::TensorValue output_val_;
    ggml_cgraph * graph_ = nullptr;
    ggml_gallocr_t gallocr_ = nullptr;
    engine::core::HostGraphPlan plan_;
};

std::vector<float> make_relative_positional_encoding(
    int64_t hidden_size,
    int64_t frames,
    int64_t max_frames) {
    if (hidden_size <= 0 || hidden_size % 2 != 0) {
        throw std::invalid_argument("Relative positional encoding requires positive even hidden_size");
    }
    if (frames <= 0 || frames > max_frames) {
        throw std::invalid_argument("Relative positional encoding frames out of range");
    }

    const int64_t pos_frames = 2 * frames - 1;
    std::vector<float> values(static_cast<size_t>(pos_frames * hidden_size), 0.0f);
    // double gives the same float values; long double is emulated in software on AArch64 and slow.
    constexpr double kBase = 10000.0;
    const int64_t half_hidden = hidden_size / 2;

    std::vector<double> inv_freq(static_cast<size_t>(half_hidden), 0.0);
    for (int64_t i = 0; i < half_hidden; ++i) {
        const double exponent =
            static_cast<double>(2 * i) / static_cast<double>(hidden_size);
        inv_freq[static_cast<size_t>(i)] = 1.0 / std::pow(kBase, exponent);
    }

    for (int64_t p = 0; p < pos_frames; ++p) {
        const double pos = static_cast<double>((frames - 1) - p);
        for (int64_t i = 0; i < half_hidden; ++i) {
            const double angle = pos * inv_freq[static_cast<size_t>(i)];
            const size_t dst = static_cast<size_t>(p * hidden_size + 2 * i);
            values[dst] = static_cast<float>(std::sin(angle));
            values[dst + 1] = static_cast<float>(std::cos(angle));
        }
    }
    return values;
}

NemoConformerCtcRuntime::NemoConformerCtcRuntime(
    std::shared_ptr<const NemoConformerCtcAssets> assets,
    engine::core::ExecutionContext & execution_context)
    : assets_(std::move(assets)),
      execution_context_(execution_context),
      frontend_(assets_ ? assets_->config
                        : throw std::invalid_argument("NeMo Conformer-CTC runtime requires assets")) {
    if (!assets_->weights) {
        throw std::invalid_argument("NeMo Conformer-CTC runtime requires a weight source");
    }

    const auto upload_start = Clock::now();
    const auto & cfg = assets_->config;
    const auto & source = *assets_->weights;
    constexpr auto kStorage = engine::assets::TensorStorageType::F32;

    auto loaded = std::make_shared<BackendWeights>();
    constexpr size_t kWeightContextBytes = 16ull * 1024ull * 1024ull;
    loaded->store = std::make_shared<engine::core::BackendWeightStore>(
        execution_context_.backend(),
        execution_context_.backend_type(),
        "nemo_conformer_ctc.weights",
        kWeightContextBytes);
    auto & store = *loaded->store;

    const int64_t sub_ch = cfg.subsampling_channels;
    const int64_t sub_k = cfg.subsampling_kernel;
    const int64_t sub_mels = compute_subsampled_length(
        cfg.n_mels, cfg.subsampling_kernel, cfg.subsampling_stride, cfg.subsampling_padding);
    loaded->subsampling_conv0 = binding::conv2d_from_source(
        store, source, "encoder.pre_encode.conv.0", kStorage, sub_ch, 1, sub_k, sub_k, true);
    loaded->subsampling_conv1 = binding::conv2d_from_source(
        store, source, "encoder.pre_encode.conv.2", kStorage, sub_ch, sub_ch, sub_k, sub_k, true);
    loaded->subsampling_out = binding::linear_from_source(
        store, source, "encoder.pre_encode.out", kStorage, cfg.hidden_size, sub_ch * sub_mels, true);

    const int64_t h = cfg.hidden_size;
    const int64_t d_ff = cfg.intermediate_size;
    const int64_t heads = cfg.num_heads;
    const int64_t head_dim = h / heads;
    const int64_t conv_k = cfg.conv_kernel_size;

    loaded->layers.reserve(static_cast<size_t>(cfg.num_layers));
    for (int64_t i = 0; i < cfg.num_layers; ++i) {
        const std::string p = "encoder.layers." + std::to_string(i);
        engine::modules::RelativeConformerBlockWeights layer;

        layer.ffn1_norm = binding::norm_from_source(store, source, p + ".norm_feed_forward1", h);
        layer.ffn1_fc1 = binding::linear_from_source(
            store, source, p + ".feed_forward1.linear1", kStorage, d_ff, h, true);
        layer.ffn1_fc2 = binding::linear_from_source(
            store, source, p + ".feed_forward1.linear2", kStorage, h, d_ff, true);

        layer.norm1 = binding::norm_from_source(store, source, p + ".norm_self_att", h);
        layer.self_attention.attention.q_weight =
            store.load_tensor(source, p + ".self_attn.linear_q.weight", kStorage, {h, h});
        layer.self_attention.attention.q_bias =
            store.load_f32_tensor(source, p + ".self_attn.linear_q.bias", {h});
        layer.self_attention.attention.k_weight =
            store.load_tensor(source, p + ".self_attn.linear_k.weight", kStorage, {h, h});
        layer.self_attention.attention.k_bias =
            store.load_f32_tensor(source, p + ".self_attn.linear_k.bias", {h});
        layer.self_attention.attention.v_weight =
            store.load_tensor(source, p + ".self_attn.linear_v.weight", kStorage, {h, h});
        layer.self_attention.attention.v_bias =
            store.load_f32_tensor(source, p + ".self_attn.linear_v.bias", {h});
        layer.self_attention.attention.out_weight =
            store.load_tensor(source, p + ".self_attn.linear_out.weight", kStorage, {h, h});
        layer.self_attention.attention.out_bias =
            store.load_f32_tensor(source, p + ".self_attn.linear_out.bias", {h});
        layer.self_attention.pos_weight =
            store.load_tensor(source, p + ".self_attn.linear_pos.weight", kStorage, {h, h});
        layer.self_attention.pos_bias_u =
            store.load_f32_tensor(source, p + ".self_attn.pos_bias_u", {heads, head_dim});
        layer.self_attention.pos_bias_v =
            store.load_f32_tensor(source, p + ".self_attn.pos_bias_v", {heads, head_dim});

        layer.conv.norm = binding::norm_from_source(store, source, p + ".norm_conv", h);
        layer.conv.pointwise_in = load_conv1x1_as_linear(
            store, source, p + ".conv.pointwise_conv1", 2 * h, h, true);
        layer.conv.depthwise = binding::depthwise_conv1d_from_source(
            store, source, p + ".conv.depthwise_conv", kStorage, h, conv_k, true);
        layer.conv.depthwise_norm = binding::batch_norm_eval_from_source(
            store, source, p + ".conv.batch_norm", h, cfg.batch_norm_eps, kStorage);
        layer.conv.pointwise_out = load_conv1x1_as_linear(
            store, source, p + ".conv.pointwise_conv2", h, h, true);

        layer.norm2 = binding::norm_from_source(store, source, p + ".norm_feed_forward2", h);
        layer.ffn2_fc1 = binding::linear_from_source(
            store, source, p + ".feed_forward2.linear1", kStorage, d_ff, h, true);
        layer.ffn2_fc2 = binding::linear_from_source(
            store, source, p + ".feed_forward2.linear2", kStorage, h, d_ff, true);

        layer.final_norm = binding::norm_from_source(store, source, p + ".norm_out", h);
        loaded->layers.push_back(std::move(layer));
    }

    loaded->ctc_head = load_conv1x1_as_linear(
        store, source, "decoder.decoder_layers.0", cfg.vocab_size, h, true);

    store.upload();
    backend_weights_ = std::move(loaded);

    engine::debug::timing_log_scalar(
        "nemo_conformer_ctc.weights.upload_ms",
        engine::debug::elapsed_ms(upload_start, Clock::now()));
}

NemoConformerCtcRuntime::~NemoConformerCtcRuntime() = default;

NemoConformerCtcInferenceResult NemoConformerCtcRuntime::infer_features(
    const std::vector<float> & features,
    int64_t frames) {
    if (frames <= 0) {
        throw std::invalid_argument("NeMo Conformer-CTC requires positive frame count");
    }
    const int threads = std::max(1, execution_context_.config().threads);
    if (!cached_graph_ || !cached_graph_->matches(frames, execution_context_.backend(), threads)) {
        cached_graph_ = std::make_unique<Graph>(
            assets_, backend_weights_, frames, execution_context_);
    }
    return cached_graph_->run(features);
}

NemoConformerCtcTranscription NemoConformerCtcRuntime::transcribe_features(
    const std::vector<float> & features,
    int64_t frames) {
    const auto inference = infer_features(features, frames);
    const auto frame_ids = engine::decoders::CtcHostDecoder::frame_ids(
        inference.logits.data(), inference.output_frames, inference.vocab_size);
    const engine::decoders::CtcHostDecoder decoder(assets_->config.blank_id);
    const auto spans = decoder.decode(frame_ids);

    NemoConformerCtcTranscription result;
    result.input_frames = inference.input_frames;
    result.output_frames = inference.output_frames;
    result.language = assets_->config.language;
    result.token_ids.reserve(spans.size());
    for (const auto & span : spans) {
        result.token_ids.push_back(span.id);
    }
    result.text = decode_nemo_tokens(
        assets_->tokens, result.token_ids, assets_->config.blank_id, assets_->config.unk_id);
    return result;
}

NemoConformerCtcTranscription NemoConformerCtcRuntime::transcribe_audio(
    const engine::runtime::AudioBuffer & audio) {
    const auto features = frontend_.extract(audio);
    return transcribe_features(features.values, features.frames);
}

const NemoConformerCtcAssets & NemoConformerCtcRuntime::assets() const noexcept {
    return *assets_;
}

}  // namespace engine::community_models::nemo_conformer_ctc
