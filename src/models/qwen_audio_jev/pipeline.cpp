#include "engine/models/qwen_audio_jev/pipeline.h"

#include "engine/framework/core/backend.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/debug/trace.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/weight_binding.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace engine::models::qwen_audio_jev {
namespace json = io::json;

ModelConfig parse_config(const json::Value & config) {
    if (json::require_string(config, "model_type") != "qwen_audio_jev" ||
        json::require_string(config, "variant") != "tiny") {
        throw std::runtime_error("Expected a Qwen-Audio-Jev Tiny checkpoint");
    }
    ModelConfig out;
    const auto & a = config.require("audio_config");
    const auto & t = config.require("text_config");
    out.audio.mel_bins = json::require_i64(a, "input_size");
    out.audio.conv_channels = json::require_i64(a, "conv_dim");
    out.audio.layers = json::require_i64(a, "num_blocks");
    out.audio.block_size = json::require_i64(a, "block_causal_size");
    out.audio.downsample = json::require_i64(a, "adaptor_downsample_rate");
    out.audio.adaptor_hidden_size = json::require_i64(a, "adaptor_ffn_dim");
    out.audio.output_size = json::require_i64(t, "hidden_size");
    out.window_frames = json::require_i64(a, "window_size");
    if (json::require_i64(a, "adaptor_num_layers") != 0) {
        throw std::runtime_error("Jev Tiny expects a projection-only audio adaptor");
    }
    auto & enc = out.audio.transformer;
    enc.hidden_size = json::require_i64(a, "encoder_dim");
    enc.num_attention_heads = json::require_i64(a, "attention_heads");
    enc.num_key_value_heads = json::require_i64(a, "kv_heads");
    enc.head_dim = json::require_i64(a, "head_dim");
    enc.intermediate_size = json::require_i64(a, "intermediate_size");
    enc.rms_norm_eps = json::require_f32(a, "rms_norm_eps");
    enc.rope_theta = json::require_f32(a, "rope_theta");
    enc.runtime.attention.prefill_mode = modules::DecoderAttentionMode::FlashGrouped;
    enc.projection_precision = GGML_PREC_F32;
    auto & dec = out.text;
    dec.vocab_size = json::require_i64(t, "vocab_size");
    dec.hidden_size = json::require_i64(t, "hidden_size");
    dec.intermediate_size = json::require_i64(t, "intermediate_size");
    dec.layers = json::require_i64(t, "num_hidden_layers");
    dec.heads = json::require_i64(t, "num_attention_heads");
    dec.kv_heads = json::require_i64(t, "num_key_value_heads");
    dec.head_dim = json::require_i64(t, "head_dim");
    dec.rms_norm_eps = json::require_f32(t, "rms_norm_eps");
    dec.full_attention_interval = json::require_i64(t, "full_attention_interval");
    dec.linear_conv_kernel_dim = json::require_i64(t, "linear_conv_kernel_dim");
    dec.linear_key_head_dim = json::require_i64(t, "linear_key_head_dim");
    dec.linear_value_head_dim = json::require_i64(t, "linear_value_head_dim");
    dec.linear_num_key_heads = json::require_i64(t, "linear_num_key_heads");
    dec.linear_num_value_heads = json::require_i64(t, "linear_num_value_heads");
    const auto & rope = t.require("rope_parameters");
    dec.rope_theta = json::require_f32(rope, "rope_theta");
    dec.partial_rotary_factor = json::require_f32(rope, "partial_rotary_factor");
    dec.weight_prefix = "language_model";
    dec.lm_head_prefix.clear();
    dec.lazy_decode_cache = true;
    dec.projection_precision = GGML_PREC_F32;
    out.choice_count = json::require_i64(config, "max_choice_options");
    out.score_count = json::require_i64(config, "max_score_levels");
    return out;
}

class Pipeline::Impl {
public:
    Impl(std::shared_ptr<const assets::TensorSource> source, const ModelConfig & config,
        core::ExecutionContext & execution, assets::TensorStorageType storage)
        : config_(config), encoder_(*source, config.audio, execution, storage),
          backbone_(source, config.text, execution, 128U << 20, 8U << 20, storage),
          heads_store_(execution.backend(), execution.backend_type(), "qwen_audio_jev.heads.weights", 1U << 20),
          heads_(execution, {"qwen_audio_jev.heads", 1U << 20, 128, 0}) {
        const auto load = [&](const std::string & name, int64_t width) {
            return modules::binding::linear_from_source(heads_store_, *source,
                "jev_decision_head." + name, storage, width, config.text.hidden_size, true);
        };
        const auto choice = load("choice", config.choice_count);
        const auto noul = load("noul", 1);
        const auto score = load("score", config.score_count);
        heads_store_.upload();
        auto & ctx = heads_.build_context();
        state_ = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({1, config.text.hidden_size}));
        ggml_set_input(state_.tensor);
        choice_ = modules::LinearModule({config.text.hidden_size, config.choice_count, true, GGML_PREC_F32}).build(ctx, state_, choice);
        noul_ = modules::LinearModule({config.text.hidden_size, 1, true, GGML_PREC_F32}).build(ctx, state_, noul);
        score_ = modules::LinearModule({config.text.hidden_size, config.score_count, true, GGML_PREC_F32}).build(ctx, state_, score);
        for (const auto & output : {choice_, noul_, score_}) {
            ggml_set_output(output.tensor);
            ggml_build_forward_expand(heads_.graph(), output.tensor);
        }
        heads_.allocate();
    }

    DecisionLogits decide(const std::vector<int32_t> & tokens, const std::vector<AudioSpan> & audio) {
        const auto started = std::chrono::steady_clock::now();
        auto embeddings = backbone_.token_embedding(tokens);
        for (const auto & span : audio) {
            if (span.features.empty() || span.features.size() % static_cast<size_t>(config_.audio.mel_bins) != 0) {
                throw std::runtime_error("Jev audio features must contain complete mel frames");
            }
            const int64_t frames = static_cast<int64_t>(span.features.size()) / config_.audio.mel_bins;
            int64_t output_offset = span.begin;
            for (int64_t offset = 0; offset < frames; offset += config_.window_frames) {
                const int64_t count = std::min(config_.window_frames, frames - offset);
                const auto begin = span.features.begin() + offset * config_.audio.mel_bins;
                const std::vector<float> window(begin, begin + count * config_.audio.mel_bins);
                const auto encoded = encoder_.encode(window, count);
                const int64_t output_count = static_cast<int64_t>(encoded.size()) / config_.text.hidden_size;
                if (output_offset < 0 || output_offset + output_count > static_cast<int64_t>(tokens.size())) {
                    throw std::runtime_error("Jev audio span exceeds the packed token sequence");
                }
                std::copy(encoded.begin(), encoded.end(), embeddings.begin() + output_offset * config_.text.hidden_size);
                output_offset += output_count;
            }
        }
        const auto hidden = backbone_.forward_embeddings(embeddings, static_cast<int64_t>(tokens.size()));
        const auto * last = hidden.hidden.data() + (tokens.size() - 1) * config_.text.hidden_size;
        auto result = project_decision(last);
        debug::timing_log_scalar("qwen_audio_jev.pipeline_ms", debug::elapsed_ms(started));
        return result;
    }

    void start_stream(const std::vector<int32_t> & prefix, int32_t marker) {
        const auto embeddings = backbone_.token_embedding(prefix);
        marker_embedding_ = backbone_.token_embedding({marker});
        decode_ = backbone_.create_decode_session(config_.text.decode_cache_steps);
        decode_->prefill_embeddings(embeddings, static_cast<int64_t>(prefix.size()));
    }

    DecisionLogits stream_chunk(const std::vector<float> & features) {
        if (!decode_) throw std::runtime_error("Jev stream has not been started");
        if (decode_->valid_steps() + 2 > config_.text.decode_cache_steps) {
            throw std::runtime_error("Jev streaming context is full; start a new stream or increase context_size");
        }
        const auto embedding = encoder_.encode(features, 16);
        decode_->run_embedding_step(embedding);
        const auto hidden = decode_->run_embedding_step(marker_embedding_);
        return project_decision(hidden.data());
    }

    void reset_stream() {
        if (decode_) decode_->reset();
        decode_.reset();
        marker_embedding_.clear();
    }

private:
    DecisionLogits project_decision(const float * hidden) {
        core::write_tensor_f32(state_, hidden, static_cast<size_t>(config_.text.hidden_size));
        heads_.compute();
        DecisionLogits result;
        result.choice = core::read_tensor_f32(choice_.tensor);
        result.noul = core::read_tensor_f32(noul_.tensor).front();
        result.score = core::read_tensor_f32(score_.tensor);
        return result;
    }

    ModelConfig config_;
    AudioEncoder encoder_;
    modules::Qwen35DecoderRuntime backbone_;
    core::BackendWeightStore heads_store_;
    core::PreparedGraph heads_;
    core::TensorValue state_, choice_, noul_, score_;
    std::unique_ptr<modules::Qwen35DecoderRuntime::DecodeSession> decode_;
    std::vector<float> marker_embedding_;
};

Pipeline::Pipeline(std::shared_ptr<const assets::TensorSource> source, const ModelConfig & config,
    core::ExecutionContext & execution, assets::TensorStorageType storage)
    : impl_(std::make_unique<Impl>(std::move(source), config, execution, storage)) {}
Pipeline::~Pipeline() = default;
DecisionLogits Pipeline::decide(const std::vector<int32_t> & tokens, const std::vector<AudioSpan> & audio) {
    return impl_->decide(tokens, audio);
}
void Pipeline::start_stream(const std::vector<int32_t> & prefix, int32_t decision_marker) {
    impl_->start_stream(prefix, decision_marker);
}
DecisionLogits Pipeline::stream_chunk(const std::vector<float> & features) {
    return impl_->stream_chunk(features);
}
void Pipeline::reset_stream() { impl_->reset_stream(); }

}  // namespace engine::models::qwen_audio_jev
