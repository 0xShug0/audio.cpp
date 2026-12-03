#include "engine/models/qwen_audio_jev/audio_encoder.h"

#include "engine/framework/core/backend.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/conv_modules.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/weight_binding.h"

#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

namespace engine::models::qwen_audio_jev {
namespace binding = modules::binding;

class AudioEncoder::Impl {
public:
    Impl(const assets::TensorSource & source, const AudioEncoderConfig & config,
        core::ExecutionContext & execution, assets::TensorStorageType storage)
        : config_(config), execution_(execution),
          store_(execution.backend(), execution.backend_type(), "qwen_audio_jev.encoder.weights", 8U << 20) {
        const auto & t = config_.transformer;
        conv1_ = binding::conv1d_from_source(store_, source, "audio_encoder.conv1.conv", storage,
            config_.conv_channels, config_.mel_bins, 3, true);
        conv2_ = binding::conv1d_from_source(store_, source, "audio_encoder.conv2.conv", storage,
            t.hidden_size, config_.conv_channels, 3, true);
        for (int64_t i = 0; i < config_.layers; ++i) {
            const auto prefix = "audio_encoder.layers." + std::to_string(i);
            modules::DecoderLayerWeights layer;
            layer.input_norm = binding::norm_weight_from_source(store_, source,
                prefix + ".input_layernorm", t.hidden_size);
            layer.post_norm = binding::norm_weight_from_source(store_, source,
                prefix + ".post_attention_layernorm", t.hidden_size);
            auto & a = layer.self_attention;
            a.q_weight = store_.load_tensor(source, prefix + ".self_attn.q_proj.weight", storage,
                {t.num_attention_heads * t.head_dim, t.hidden_size});
            a.k_weight = store_.load_tensor(source, prefix + ".self_attn.k_proj.weight", storage,
                {t.num_key_value_heads * t.head_dim, t.hidden_size});
            a.v_weight = store_.load_tensor(source, prefix + ".self_attn.v_proj.weight", storage,
                {t.num_key_value_heads * t.head_dim, t.hidden_size});
            a.out_weight = store_.load_tensor(source, prefix + ".self_attn.o_proj.weight", storage,
                {t.hidden_size, t.num_attention_heads * t.head_dim});
            layer.q_norm = binding::norm_weight_from_source(store_, source, prefix + ".self_attn.q_norm", t.head_dim);
            layer.k_norm = binding::norm_weight_from_source(store_, source, prefix + ".self_attn.k_norm", t.head_dim);
            layer.mlp.gate_proj = binding::linear_from_source(store_, source, prefix + ".mlp.gate_proj", storage,
                t.intermediate_size, t.hidden_size, false);
            layer.mlp.up_proj = binding::linear_from_source(store_, source, prefix + ".mlp.up_proj", storage,
                t.intermediate_size, t.hidden_size, false);
            layer.mlp.down_proj = binding::linear_from_source(store_, source, prefix + ".mlp.down_proj", storage,
                t.hidden_size, t.intermediate_size, false);
            layers_.push_back(std::move(layer));
        }
        norm_ = binding::norm_weight_from_source(store_, source, "audio_encoder.norm", t.hidden_size);
        linear1_ = binding::linear_from_source(store_, source, "audio_adaptor.linear1", storage,
            config_.adaptor_hidden_size, t.hidden_size * config_.downsample, true);
        linear2_ = binding::linear_from_source(store_, source, "audio_adaptor.linear2", storage,
            config_.output_size, config_.adaptor_hidden_size, true);
        store_.upload();
    }

    std::vector<float> encode(const std::vector<float> & features, int64_t frames) {
        debug::ScopeTimer timer(debug::LogLevel::Info, "qwen_audio_jev", "audio_encoder");
        if (frames <= 0 || features.size() != static_cast<size_t>(frames * config_.mel_bins)) {
            throw std::runtime_error("Jev encoder expects frame-major mel features");
        }
        if (!current_ || current_->frames != frames) {
            if (previous_ && previous_->frames == frames) {
                current_.swap(previous_);
            } else {
                previous_ = std::move(current_);
                current_ = std::make_unique<Graph>(execution_);
                prepare(*current_, frames);
            }
        }
        core::write_tensor_f32(current_->input, features);
        core::write_tensor_i32(current_->positions, current_->position_values);
        core::write_tensor_f16(current_->mask, current_->mask_values);
        current_->graph.compute();
        return core::read_tensor_f32(current_->output.tensor);
    }

private:
    struct Graph {
        explicit Graph(core::ExecutionContext & execution)
            : graph(execution, {"qwen_audio_jev.encoder", 16U << 20, 8192, 0}) {}
        core::PreparedGraph graph;
        core::TensorValue input, positions, mask, output;
        std::vector<int32_t> position_values;
        std::vector<float> mask_values;
        int64_t frames = 0;
    };

    void prepare(Graph & state, int64_t frames) {
        auto & ctx = state.graph.build_context();
        const auto & t = config_.transformer;
        state.input = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({1, frames, config_.mel_bins}));
        ggml_set_input(state.input.tensor);
        auto x = modules::TransposeModule({{0, 2, 1, 3}, 3}).build(ctx, state.input);
        x = modules::Conv1dModule({config_.mel_bins, config_.conv_channels, 3, 2, 1}).build(ctx, x, conv1_);
        x = modules::GeluModule({modules::GeluApproximation::ExactErf}).build(ctx, x);
        x = modules::Conv1dModule({config_.conv_channels, t.hidden_size, 3, 2, 1}).build(ctx, x, conv2_);
        x = modules::GeluModule({modules::GeluApproximation::ExactErf}).build(ctx, x);
        x = modules::TransposeModule({{0, 2, 1, 3}, 3}).build(ctx, x);
        const int64_t steps = ((frames + 1) / 2 + 1) / 2;
        state.positions = core::make_tensor(ctx, GGML_TYPE_I32, core::TensorShape::from_dims({steps}));
        state.mask = core::make_tensor(ctx, GGML_TYPE_F16, core::TensorShape::from_dims({steps, steps}));
        ggml_set_input(state.positions.tensor);
        ggml_set_input(state.mask.tensor);
        state.position_values.resize(static_cast<size_t>(steps));
        std::iota(state.position_values.begin(), state.position_values.end(), 0);
        state.mask_values.resize(static_cast<size_t>(steps * steps));
        for (int64_t q = 0; q < steps; ++q) {
            for (int64_t k = 0; k < steps; ++k) {
                state.mask_values[static_cast<size_t>(q * steps + k)] =
                    k / config_.block_size <= q / config_.block_size
                    ? 0.0F : -std::numeric_limits<float>::infinity();
            }
        }
        const modules::DecoderLayerModule decoder(t);
        for (const auto & layer : layers_) x = decoder.build(ctx, x, state.positions, layer,
            std::nullopt, std::nullopt, state.mask).output;
        x = modules::RMSNormModule({t.hidden_size, t.rms_norm_eps, true, false}).build(ctx, x, norm_);
        const int64_t tokens = (steps + config_.downsample - 1) / config_.downsample;
        // Pad the sequence axis before grouping consecutive frame vectors.
        auto * padded = ggml_pad(ctx.ggml, x.tensor, 0, tokens * config_.downsample - steps, 0, 0);
        x = core::wrap_tensor(ggml_reshape_2d(ctx.ggml, ggml_cont(ctx.ggml, padded),
            t.hidden_size * config_.downsample, tokens),
            core::TensorShape::from_dims({tokens, t.hidden_size * config_.downsample}));
        x = modules::LinearModule({t.hidden_size * config_.downsample, config_.adaptor_hidden_size, true, t.projection_precision}).build(ctx, x, linear1_);
        x = modules::ReluModule().build(ctx, x);
        state.output = modules::LinearModule({config_.adaptor_hidden_size, config_.output_size, true, t.projection_precision}).build(ctx, x, linear2_);
        ggml_set_output(state.output.tensor);
        ggml_build_forward_expand(state.graph.graph(), state.output.tensor);
        state.graph.allocate();
        state.frames = frames;
    }

    AudioEncoderConfig config_;
    core::ExecutionContext & execution_;
    core::BackendWeightStore store_;
    modules::Conv1dWeights conv1_, conv2_;
    std::vector<modules::DecoderLayerWeights> layers_;
    modules::NormWeights norm_;
    modules::LinearWeights linear1_, linear2_;
    // Bound shape retention while allowing fixed windows and a variable tail
    // to alternate without rebuilding the fixed-window graph.
    std::unique_ptr<Graph> current_, previous_;
};

AudioEncoder::AudioEncoder(const assets::TensorSource & source, const AudioEncoderConfig & config,
    core::ExecutionContext & execution, assets::TensorStorageType storage)
    : impl_(std::make_unique<Impl>(source, config, execution, storage)) {}
AudioEncoder::~AudioEncoder() = default;
std::vector<float> AudioEncoder::encode(const std::vector<float> & features, int64_t frames) {
    return impl_->encode(features, frames);
}

}  // namespace engine::models::qwen_audio_jev
