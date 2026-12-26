#include "engine/models/gigaam_asr/model.h"

#include "engine/framework/debug/profiler.h"
#include "engine/framework/decoders/ctc_host_decoder.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/lookup_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/runtime/graph_optimizer.h"
#include "engine/framework/runtime/cache_slots.h"

#include <ggml-alloc.h>

#include <numeric>
#include <stdexcept>

namespace engine::models::gigaam_asr {
namespace {

using core::TensorShape;
using core::TensorValue;

struct Graph {
    core::ExecutionContext & execution;
    std::string name;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> context{nullptr, ggml_free};
    ggml_cgraph * graph = nullptr;
    ggml_gallocr_t allocator = nullptr;
    core::HostGraphPlan host_plan;

    Graph(core::ExecutionContext & execution, size_t nodes, std::string name)
        : execution(execution), name(std::move(name)) {
        const size_t bytes = ggml_graph_overhead_custom(nodes, false) + nodes * ggml_tensor_overhead();
        context.reset(ggml_init({bytes, nullptr, true}));
        if (!context) {
            throw std::runtime_error("GigaAM graph descriptor allocation failed");
        }
        graph = ggml_new_graph_custom(context.get(), nodes, false);
        allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(execution.backend()));
    }
    ~Graph() {
        host_plan.reset();
        core::release_backend_graph_resources(execution.backend(), graph, true);
        ggml_gallocr_free(allocator);
    }
    core::ModuleBuildContext build_context() {
        return {context.get(), "gigaam_asr", execution.backend_type()};
    }
    void output(const TensorValue & value) {
        ggml_set_output(value.tensor);
        ggml_build_forward_expand(graph, value.tensor);
    }
    static std::optional<runtime::GraphOptimizationOptions> optimization(const core::ExecutionContext & execution) {
        if (execution.backend_type() == core::BackendType::Cuda)
            return runtime::graph_optimization_options_for_backend(runtime::GraphOptimizationBackend::Gpu);
        if (execution.backend_type() == core::BackendType::Cpu) {
            auto options = runtime::graph_optimization_options_for_backend(runtime::GraphOptimizationBackend::Cpu);
            // Keep views in the allocation graph so their buffer lifetimes remain visible.
            options.elide_metadata_only_ops = false;
            return options;
        }
        return std::nullopt;
    }
    void allocate() {
        if (auto options = optimization(execution)) runtime::optimize_graph(*graph, *options);
        core::validate_backend_graph_supported(execution.backend(), graph, "GigaAM");
        if (!ggml_gallocr_alloc_graph(allocator, graph)) {
            throw std::runtime_error("GigaAM graph buffer allocation failed");
        }
        core::prepare_host_graph_plan(execution, graph, host_plan);
        debug::timing_log_context_reservation(name, context.get());
        debug::timing_log_scalar(name + ".buffer_bytes", ggml_gallocr_get_buffer_size(allocator, 0));
    }
    void compute() {
        if (core::compute_graph(execution, graph, host_plan, "GigaAM") != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("GigaAM graph execution failed");
        }
    }
};

}  // namespace

struct GigaAMRuntime::Impl {
    const GigaAMAssets & assets;
    const GigaAMWeights & weights;
    const GigaAMHead & head;
    core::ExecutionContext & execution;
    struct EncoderGraph {
        std::unique_ptr<Graph> graph;
        std::unique_ptr<modules::ConformerEncoderRuntime> conformer;
        TensorValue features, positions, encoded;
        std::vector<ZapformerInputs> inputs;
        int64_t steps = 0;
    };
    runtime::CacheSlots<std::vector<int64_t>, std::unique_ptr<EncoderGraph>> encoders{2};
    std::unique_ptr<Graph> predictor, joint;
    TensorValue label, has_label, hidden, cell, next_hidden, next_cell, prediction;
    TensorValue joint_frame, joint_prediction, next_label;

    Impl(const GigaAMAssets & assets, const GigaAMWeights & weights, core::ExecutionContext & execution)
        : assets(assets), weights(weights), head(assets.heads.at(weights.head)), execution(execution) {
        if (assets.rnnt) {
            build_decoder();
        }
    }

    EncoderGraph & build_encoder(const std::vector<int64_t> & lengths) {
        const auto frames = lengths.at(0);
        if (auto * cached = encoders.find(lengths)) {
            return **cached;
        }
        // Evict before allocation so a shape change never holds three graph buffers.
        encoders.set_capacity(1);
        encoders.set_capacity(2);
        auto state = std::make_unique<EncoderGraph>();
        auto & features = state->features;
        auto & positions = state->positions;
        auto & encoded = state->encoded;
        size_t layers = weights.encoder.layers.size();
        for (const auto & stack : weights.zapformer.stacks) layers += stack.layers.size();
        if (assets.zapformer) {
            state->graph = std::make_unique<Graph>(execution, lengths.size() * (512 + 256 * layers), "gigaam_asr.encoder");
            return build_zapformer(lengths, std::move(state));
        }
        const size_t nodes = 512 + 256 * layers;
        state->conformer = std::make_unique<modules::ConformerEncoderRuntime>(execution, core::PreparedGraphConfig{
            "gigaam_asr.encoder", ggml_graph_overhead_custom(nodes, false) + nodes * ggml_tensor_overhead(), nodes});
        auto & encoder = *state->conformer;
        auto & ctx = encoder.context();
        const int64_t mel_bins = assets.encoder.features;
        features = core::make_tensor(ctx, GGML_TYPE_F32, TensorShape::from_dims({1, mel_bins, frames}));
        ggml_set_input(features.tensor);
        const int64_t steps = (frames + 3) / 4;
        state->steps = steps;
        positions = core::make_tensor(ctx, GGML_TYPE_I32, TensorShape::from_dims({steps}));
        ggml_set_input(positions.tensor);
        ggml_set_output(positions.tensor);
        auto config = assets.encoder;
        const auto width = config.hidden_size / config.heads;
        if ((width == 32 || width == 48) && execution.backend_type() != core::BackendType::Cpu &&
            config.attention == modules::ScaledDotProductAttentionLowering::Flash)
            config.padded_head_dim = 64;
        auto x = modules::ConformerEncoderModule::build(ctx, features, positions, config, weights.encoder);
        if (assets.rnnt) {
            encoded = modules::LinearModule({config.hidden_size, head.joint_hidden, true})
                .build(ctx, x, weights.joint_encoder);
        } else if (assets.vad) {
            x = modules::LinearModule({config.hidden_size, 1, true}).build(ctx, x, weights.ctc);
            encoded = core::reshape_tensor(ctx, x, TensorShape::from_dims({steps}));
        } else {
            x = modules::LinearModule({config.hidden_size, head.classes, true}).build(ctx, x, weights.ctc);
            x = core::reshape_tensor(ctx, x, TensorShape::from_dims({steps, head.classes}));
            encoded = core::wrap_tensor(ggml_argmax(ctx.ggml, x.tensor), TensorShape::from_dims({steps}), GGML_TYPE_I32);
        }
        encoder.prepare(encoded, Graph::optimization(execution));
        std::vector<int32_t> pos(static_cast<size_t>(steps));
        std::iota(pos.begin(), pos.end(), 0);
        core::write_tensor_i32(positions, pos);
        auto & result = *state;
        encoders.put(lengths, std::move(state));
        return result;
    }

    EncoderGraph & build_zapformer(const std::vector<int64_t> & lengths, std::unique_ptr<EncoderGraph> state) {
        auto & encoder = state->graph;
        auto ctx = encoder->build_context();
        const auto & config = assets.zapformer_encoder;
        for (auto frames : lengths) {
            const int64_t padded = zapformer_padded_frames(config, frames);
            auto & inputs = state->inputs.emplace_back();
            inputs.features = core::make_tensor(ctx, GGML_TYPE_F32, TensorShape::from_dims({1, config.features, frames}));
            ggml_set_input(inputs.features.tensor);
            inputs.positions = core::make_tensor(ctx, GGML_TYPE_I32, TensorShape::from_dims({padded}));
            inputs.valid = core::make_tensor(ctx, GGML_TYPE_F32, TensorShape::from_dims({1, padded, 1}));
            for (auto t : {inputs.positions, inputs.valid}) {
                ggml_set_input(t.tensor);
                ggml_set_output(t.tensor);  // Preserve constant inputs across repeated executions.
            }
            if (config.language_dim > 0) {
                inputs.language = core::make_tensor(ctx, GGML_TYPE_F32, TensorShape::from_dims({config.language_dim}));
                ggml_set_input(inputs.language.tensor);
            }
        }
        auto x = build_zapformer_encoder(ctx, state->inputs, config, weights.zapformer);
        state->encoded = modules::LinearModule({config.embed_dim, head.joint_hidden, true})
            .build(ctx, x, weights.joint_encoder);
        encoder->output(state->encoded);
        encoder->allocate();
        for (const auto & inputs : state->inputs) {
            const auto padded = inputs.valid.shape.at(1);
            std::vector<int32_t> pos(static_cast<size_t>(padded));
            std::iota(pos.begin(), pos.end(), 0);
            core::write_tensor_i32(inputs.positions, pos);
            if (inputs.valid.tensor->buffer != nullptr) {
                std::vector<float> valid(static_cast<size_t>(padded), 0.0f);
                std::fill_n(valid.begin(), zapformer_encoder_frames(inputs.features.shape.at(2)), 1.0f);
                core::write_tensor_f32(inputs.valid, valid);
            }
        }
        auto & result = *state;
        encoders.put(lengths, std::move(state));
        return result;
    }

    std::vector<GigaAMDecodedTokens> infer_batch(const std::vector<GigaAMBatchRow> & rows) {
        if (!assets.zapformer || rows.empty() || rows.size() > 8) {
            throw std::runtime_error("GigaAM batching requires 1 to 8 Zapformer inputs");
        }
        const auto start = std::chrono::steady_clock::now();
        std::vector<int64_t> lengths;
        for (const auto & row : rows) lengths.push_back(row.features.shape.at(2));
        auto & encoder = build_encoder(lengths);
        for (size_t i = 0; i < rows.size(); ++i) {
            const auto & inputs = encoder.inputs[i];
            core::write_tensor_f32(inputs.features, rows[i].features.values);
            if (inputs.language.tensor && inputs.language.tensor->buffer) {
                core::write_tensor_f32(inputs.language, rows[i].language);
            }
        }
        const auto encoder_start = std::chrono::steady_clock::now();
        encoder.graph->compute();
        const double encoder_ms = debug::elapsed_ms(encoder_start);
        const auto projected = core::read_tensor_f32(encoder.encoded.tensor);
        std::vector<GigaAMDecodedTokens> results(rows.size());
        int64_t offset = 0;
        for (size_t i = 0; i < rows.size(); ++i) {
            auto & result = results[i];
            result.encoder_frames = zapformer_encoder_frames(lengths[i]);
            result.encoder_ms = encoder_ms;
            reset_decoder();
            decode_frames(projected.data() + offset, result.encoder_frames, 0, rows[i].timestamps, result);
            offset += zapformer_padded_frames(assets.zapformer_encoder, lengths[i]) * head.joint_hidden;
            result.inference_ms = debug::elapsed_ms(start);
        }
        return results;
    }

    void build_decoder() {
        const auto hidden_size = head.predictor_hidden;
        predictor = std::make_unique<Graph>(execution, 512, "gigaam_asr.predictor");
        auto ctx = predictor->build_context();
        label = core::make_tensor(ctx, GGML_TYPE_I32, TensorShape::from_dims({1}));
        has_label = core::make_tensor(ctx, GGML_TYPE_F32, TensorShape::from_dims({1, 1}));
        hidden = core::make_tensor(ctx, GGML_TYPE_F32, TensorShape::from_dims({1, hidden_size}));
        cell = core::make_tensor(ctx, GGML_TYPE_F32, hidden.shape);
        for (auto t : {label, has_label, hidden, cell}) {
            ggml_set_input(t.tensor);
        }
        ggml_set_output(has_label.tensor);
        auto x = modules::EmbeddingModule({head.classes, hidden_size}).build(ctx, label, weights.embedding);
        x = modules::MulModule().build(ctx, x, modules::RepeatModule({x.shape}).build(ctx, has_label));
        const auto state = modules::LSTMCellModule({hidden_size, hidden_size}).build(ctx, x, hidden, cell, weights.predictor);
        next_hidden = state.hidden;
        next_cell = state.cell;
        prediction = modules::LinearModule({hidden_size, head.joint_hidden, true})
            .build(ctx, state.hidden, weights.joint_predictor);
        predictor->output(prediction);
        predictor->output(next_hidden);
        predictor->output(next_cell);
        predictor->allocate();

        joint = std::make_unique<Graph>(execution, 128, "gigaam_asr.joint");
        ctx = joint->build_context();
        joint_frame = core::make_tensor(ctx, GGML_TYPE_F32, TensorShape::from_dims({1, head.joint_hidden}));
        joint_prediction = core::make_tensor(ctx, GGML_TYPE_F32, joint_frame.shape);
        ggml_set_input(joint_frame.tensor);
        ggml_set_input(joint_prediction.tensor);
        // Both inputs survive multiple joint evaluations between updates.
        ggml_set_output(joint_frame.tensor);
        ggml_set_output(joint_prediction.tensor);
        x = modules::AddModule().build(ctx, joint_frame, joint_prediction);
        x = modules::ReluModule().build(ctx, x);
        x = modules::LinearModule({head.joint_hidden, head.classes, true}).build(ctx, x, weights.joint_output);
        next_label = core::wrap_tensor(ggml_argmax(ctx.ggml, x.tensor), TensorShape::from_dims({1}), GGML_TYPE_I32);
        joint->output(next_label);
        joint->allocate();
    }

    // RNN-T greedy decoding state: the predictor output for the last emitted label (blank at the start).
    void reset_decoder() {
        const int32_t blank = static_cast<int32_t>(head.classes - 1);
        const std::vector<float> zeros(static_cast<size_t>(head.predictor_hidden), 0.0f);
        core::write_tensor_f32(hidden, zeros);
        core::write_tensor_f32(cell, zeros);
        core::write_tensor_i32(label, &blank, 1);
        const float zero = 0.0f;
        core::write_tensor_f32(has_label, &zero, 1);
        predictor->compute();
        ggml_backend_tensor_copy(prediction.tensor, joint_prediction.tensor);
        const float one = 1.0f;
        core::write_tensor_f32(has_label, &one, 1);
    }

    // Greedy RNN-T over `steps` projected encoder frames, continuing the decoder state; frames are reported
    // from `frame_offset`.
    void decode_frames(const float * projected, int64_t steps, int64_t frame_offset, bool timestamps,
        GigaAMDecodedTokens & result) {
        const int32_t blank = static_cast<int32_t>(head.classes - 1);
        auto & ids = result.ids;
        for (int64_t t = 0; t < steps; ++t) {
            core::write_tensor_f32(joint_frame, projected + t * head.joint_hidden,
                static_cast<size_t>(head.joint_hidden));
            for (int64_t symbol = 0; symbol < head.max_symbols_per_step; ++symbol) {
                joint->compute();
                int32_t token;
                ggml_backend_tensor_get(next_label.tensor, &token, 0, sizeof(token));
                if (token == blank) {
                    break;
                }
                ids.push_back(token);
                if (timestamps) result.frames.push_back(frame_offset + t);
                // Blank transitions leave the predictor state untouched.
                ggml_backend_tensor_copy(next_hidden.tensor, hidden.tensor);
                ggml_backend_tensor_copy(next_cell.tensor, cell.tensor);
                core::write_tensor_i32(label, &token, 1);
                predictor->compute();
                ggml_backend_tensor_copy(prediction.tensor, joint_prediction.tensor);
            }
        }
    }

    // Streaming uses one graph per chunk size. Its caches carry the stream between computes.
    struct StreamGraph {
        std::unique_ptr<Graph> graph;
        ZapformerStreamConfig config;
        ZapformerStreamGraph encoder;
        TensorValue projected;
    };
    std::unique_ptr<StreamGraph> stream;
    int64_t stream_position = 0;
    std::vector<float> stream_features;

    void stream_begin(const ZapformerStreamConfig & config, const std::vector<float> & language) {
        if (!assets.zapformer) {
            throw std::runtime_error("GigaAM streaming requires a Zapformer checkpoint");
        }
        const auto & c = stream ? stream->config : config;
        if (!stream || c.chunk != config.chunk || c.left_context != config.left_context ||
            c.window_left != config.window_left || c.window_right != config.window_right) {
            stream.reset();
            auto state = std::make_unique<StreamGraph>();
            state->config = config;
            size_t layers = 0;
            for (const auto & s : weights.zapformer.stacks) layers += s.layers.size();
            state->graph = std::make_unique<Graph>(execution, 1024 + 384 * layers, "gigaam_asr.stream_encoder");
            auto ctx = state->graph->build_context();
            state->encoder = build_zapformer_stream_encoder(ctx, assets.zapformer_encoder, config, weights.zapformer);
            state->projected = modules::LinearModule({assets.zapformer_encoder.embed_dim, head.joint_hidden, true})
                .build(ctx, state->encoder.encoded, weights.joint_encoder);
            state->graph->output(state->projected);
            for (auto * update : state->encoder.updates) {
                ggml_build_forward_expand(state->graph->graph, update);
            }
            state->graph->allocate();
            stream = std::move(state);
        }
        reset_zapformer_stream(stream->encoder);
        if (stream->encoder.language.tensor != nullptr && stream->encoder.language.tensor->buffer != nullptr) {
            core::write_tensor_f32(stream->encoder.language, language);
        }
        stream_position = 0;
        reset_decoder();
    }

    // `mel` holds `mel_frames` (at most 4 * chunk) time-major frames; fewer only for the last chunk of a stream.
    GigaAMDecodedTokens stream_chunk(const float * mel, int64_t mel_frames, bool timestamps) {
        if (!stream) {
            throw std::runtime_error("GigaAM stream_chunk called before stream_begin");
        }
        const auto started = std::chrono::steady_clock::now();
        const auto & config = stream->config;
        const int64_t mels = assets.zapformer_encoder.features;
        const int64_t capacity = 4 * config.chunk;
        if (mel_frames <= 0 || mel_frames > capacity) {
            throw std::runtime_error("GigaAM stream chunk has an invalid number of mel frames");
        }
        stream_features.assign(static_cast<size_t>(capacity * mels), 0.0f);
        std::copy(mel, mel + mel_frames * mels, stream_features.begin());
        core::write_tensor_f32(stream->encoder.features, stream_features);
        write_zapformer_stream_inputs(stream->encoder, assets.zapformer_encoder, config, stream_position, mel_frames);
        stream->graph->compute();
        GigaAMDecodedTokens result;
        result.encoder_ms = debug::elapsed_ms(started);
        const int64_t frames = std::min(config.chunk, ((mel_frames + 1) / 2 + 1) / 2);
        result.encoder_frames = frames;
        const auto projected = core::read_tensor_f32(stream->projected.tensor);
        decode_frames(projected.data(), frames, stream_position, timestamps, result);
        stream_position += frames;
        result.inference_ms = debug::elapsed_ms(started);
        return result;
    }

    GigaAMDecodedTokens infer(const audio::AudioTensor & mel, bool timestamps, const std::vector<float> & language) {
        const auto started = std::chrono::steady_clock::now();
        const int64_t frames = mel.shape.at(2);
        if (assets.zapformer) return std::move(infer_batch({{mel, timestamps, language}}).front());
        auto & encoder = build_encoder({frames});
        const auto & encoded = encoder.encoded;
        core::write_tensor_f32(encoder.features, mel.values);
        const auto encoder_start = std::chrono::steady_clock::now();
        encoder.conformer->compute();
        const int32_t blank = static_cast<int32_t>(head.classes - 1);
        GigaAMDecodedTokens result;
        result.encoder_ms = debug::elapsed_ms(encoder_start);
        result.encoder_frames = encoder.steps;
        auto & ids = result.ids;
        if (!assets.rnnt) {
            const auto labels = core::read_tensor_i32(encoded.tensor);
            for (const auto & span : decoders::CtcHostDecoder(blank).decode(labels)) {
                ids.push_back(span.id);
                if (timestamps) result.frames.push_back(span.start_frame);
            }
        } else {
            const auto projected = core::read_tensor_f32(encoded.tensor);
            reset_decoder();
            decode_frames(projected.data(), encoder.steps, 0, timestamps, result);
        }
        result.inference_ms = debug::elapsed_ms(started);
        return result;
    }

};

GigaAMRuntime::GigaAMRuntime(
    const GigaAMAssets & assets, const GigaAMWeights & weights, core::ExecutionContext & execution)
    : impl_(std::make_unique<Impl>(assets, weights, execution)) {}

GigaAMRuntime::~GigaAMRuntime() = default;

GigaAMDecodedTokens GigaAMRuntime::transcribe(const audio::AudioTensor & features, bool timestamps,
    const std::vector<float> & language) {
    return impl_->infer(features, timestamps, language);
}

std::vector<GigaAMDecodedTokens> GigaAMRuntime::transcribe_batch(const std::vector<GigaAMBatchRow> & rows) {
    return impl_->infer_batch(rows);
}

std::vector<float> GigaAMRuntime::speech_logits(const audio::AudioTensor & features) {
    if (!impl_->assets.vad) {
        throw std::runtime_error("GigaAM speech_logits needs a VAD checkpoint");
    }
    auto & encoder = impl_->build_encoder({features.shape.at(2)});
    core::write_tensor_f32(encoder.features, features.values);
    encoder.conformer->compute();
    return core::read_tensor_f32(encoder.encoded.tensor);
}

void GigaAMRuntime::stream_begin(const ZapformerStreamConfig & config, const std::vector<float> & language) {
    impl_->stream_begin(config, language);
}

GigaAMDecodedTokens GigaAMRuntime::stream_chunk(const float * mel, int64_t mel_frames, bool timestamps) {
    return impl_->stream_chunk(mel, mel_frames, timestamps);
}

}  // namespace engine::models::gigaam_asr
