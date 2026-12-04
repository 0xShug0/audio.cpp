#include "engine/models/yingmusic_singer_plus/conditioning.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/modules/convnext_modules.h"
#include "engine/framework/modules/lookup_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/weight_binding.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace engine::models::yingmusic_singer_plus {
class ConditioningEncoder::Impl {
public:
    Impl(core::ExecutionContext & execution, const assets::TensorSource & source, assets::TensorStorageType storage)
        : execution_(execution), store_(execution.backend(), execution.backend_type(), "yingmusic_singer_plus.conditioning.weights", 4 * 1024 * 1024) {
        const std::string root = "model.transformer.";
        embedding_ = store_.load_tensor(source, root + "text_embed_p.text_embed.weight", storage, {374, 512});
        midi_ = modules::binding::linear_from_source(store_, source, root + "input_embed_with_midi.midi_proj", storage, 128, 128, true);
        for (int i = 0; i < 4; ++i) {
            const auto p = root + "text_embed_p.text_blocks." + std::to_string(i);
            modules::ConvNeXt1dWeights w;
            w.depthwise = modules::binding::depthwise_conv1d_from_source(store_, source, p + ".dwconv", storage, 512, 7, true);
            w.norm = modules::binding::norm_from_source(store_, source, p + ".norm", 512);
            w.expansion = modules::binding::linear_from_source(store_, source, p + ".pwconv1", storage, 1024, 512, true);
            w.projection = modules::binding::linear_from_source(store_, source, p + ".pwconv2", storage, 512, 1024, true);
            w.response_gamma = store_.load_f32_tensor(source, p + ".grn.gamma", {1, 1, 1024});
            w.response_beta = store_.load_f32_tensor(source, p + ".grn.beta", {1, 1, 1024});
            blocks_.push_back(w);
        }
        store_.upload();
    }
    std::vector<float> encode(const std::vector<int32_t> & tokens, const std::vector<float> & reference,
        const std::vector<float> & melody, int64_t frames, int64_t reference_frames, bool classifier_free) {
        if (frames <= 0 || reference_frames < 0 || reference_frames > frames ||
            reference.size() != size_t(frames * 64) || melody.empty() || melody.size() % 128 != 0)
            throw std::invalid_argument("YingMusic conditioning requires T,64 reference and teacher rows of width 128");
        for (auto token : tokens)
            if (token < 0 || token >= 373) throw std::invalid_argument("YingMusic text token is outside vocabulary");
        const int branches = classifier_free ? 2 : 1;
        if (!graph_ || frames_ != frames || branches_ != branches) {
            frames_ = frames; branches_ = branches;
            graph_ = std::make_unique<core::PreparedGraph>(execution_, core::PreparedGraphConfig{
                "yingmusic_singer_plus.conditioning", 8 * 1024 * 1024, 8192});
            auto & ctx = graph_->build_context();
            const auto input = [&](ggml_type type, core::TensorShape shape) {
                auto value = core::make_tensor(ctx, type, shape); ggml_set_input(value.tensor); return value;
            };
            tokens_ = input(GGML_TYPE_I32, core::TensorShape::from_dims({branches * frames}));
            positions_ = input(GGML_TYPE_F32, core::TensorShape::from_dims({branches, frames, 512}));
            ggml_set_output(positions_.tensor);
            melody_ = input(GGML_TYPE_F32, core::TensorShape::from_dims({1, frames, 128}));
            auto text = modules::EmbeddingModule({374, 512}).build(ctx, tokens_, embedding_);
            text = core::reshape_tensor(ctx, text, positions_.shape);
            text = modules::AddModule().build(ctx, text, positions_);
            for (const auto & block : blocks_) text = modules::build_convnext1d(ctx, text, block);
            text_output_ = text;
            midi_output_ = modules::LinearModule({128, 128, true}).build(ctx, melody_, midi_);
            ggml_set_output(text_output_.tensor); ggml_set_output(midi_output_.tensor);
            ggml_build_forward_expand(graph_->graph(), text_output_.tensor);
            ggml_build_forward_expand(graph_->graph(), midi_output_.tensor);
            graph_->allocate();
            std::vector<float> positions(size_t(branches * frames * 512));
            for (int b = 0; b < branches; ++b) for (int64_t t = 0; t < frames; ++t)
                for (int i = 0; i < 256; ++i) {
                    const float angle = float(std::min<int64_t>(t, 4095)) * std::pow(10000.0f, -float(2 * i) / 512);
                    positions[size_t((b * frames + t) * 512 + i)] = std::cos(angle);
                    positions[size_t((b * frames + t) * 512 + i + 256)] = std::sin(angle);
                }
            core::write_tensor_f32(positions_, positions);
        }
        std::vector<int32_t> ids(size_t(branches * frames), 0);
        std::fill_n(ids.begin(), size_t(frames), 1);
        for (size_t i = 0; i < std::min(tokens.size(), size_t(frames)); ++i) ids[i] = tokens[i] + 1;
        core::write_tensor_i32(tokens_, ids);
        const int64_t source_frames = static_cast<int64_t>(melody.size() / 128);
        std::vector<float> projected_input(static_cast<size_t>(frames * 128), 0);
        for (int64_t t = reference_frames; t < frames; ++t) {
            // Checkpoint policy: drop one frame, retain nine, even in eval mode.
            if (t % 10 == 0) continue;
            const float position = std::max(0.0f, (float(t) + 0.5f) * float(source_frames) / float(frames) - 0.5f);
            const int64_t left = std::min<int64_t>(static_cast<int64_t>(position), source_frames - 1);
            const int64_t right = std::min(left + 1, source_frames - 1);
            const float fraction = position - float(left);
            for (int64_t i = 0; i < 128; ++i) {
                const float value = melody[size_t(left * 128 + i)] * (1 - fraction) +
                                    melody[size_t(right * 128 + i)] * fraction;
                projected_input[size_t(t * 128 + i)] = 1 / (1 + std::exp(-value));
            }
        }
        core::write_tensor_f32(melody_, projected_input);
        graph_->compute();
        const auto text = core::read_tensor_f32(text_output_.tensor);
        const auto midi = core::read_tensor_f32(midi_output_.tensor);
        std::vector<float> result(size_t(branches * frames * 704), 0);
        for (int b = 0; b < branches; ++b) for (int64_t t = 0; t < frames; ++t) {
            auto out = result.begin() + (b * frames + t) * 704;
            if (b == 0) std::copy_n(reference.begin() + t * 64, 64, out);
            std::copy_n(text.begin() + (b * frames + t) * 512, 512, out + 64);
            if (b == 0) std::copy_n(midi.begin() + t * 128, 128, out + 576);
        }
        return result;
    }
private:
    core::ExecutionContext & execution_;
    core::BackendWeightStore store_;
    core::TensorValue embedding_, tokens_, positions_, melody_, text_output_, midi_output_;
    modules::LinearWeights midi_;
    std::vector<modules::ConvNeXt1dWeights> blocks_;
    std::unique_ptr<core::PreparedGraph> graph_;
    int64_t frames_ = 0;
    int branches_ = 0;
};
ConditioningEncoder::ConditioningEncoder(core::ExecutionContext & e, const assets::TensorSource & s, assets::TensorStorageType t)
    : impl_(std::make_unique<Impl>(e, s, t)) {}
ConditioningEncoder::~ConditioningEncoder() = default;
std::vector<float> ConditioningEncoder::encode(const std::vector<int32_t> & t, const std::vector<float> & r,
    const std::vector<float> & m, int64_t f, int64_t ref, bool cfg) { return impl_->encode(t, r, m, f, ref, cfg); }
}
