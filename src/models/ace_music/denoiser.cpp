#include "engine/models/ace_music/denoiser.h"
#include "engine/models/ace_music/hybrid_stack.h"

#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/modules/conditioning_modules.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/lookup_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/weight_binding.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace engine::models::ace_music {
namespace {
using core::TensorShape;
using core::TensorValue;
} // namespace

class Denoiser::Impl {
public:
    core::ExecutionContext & execution;
    std::shared_ptr<const Assets> assets;
    bool stage_release;
    HybridStack stack;
    core::BackendWeightStore store;
    modules::LinearWeights target, source, input_projection, output_projection;
    modules::LinearWeights prompt_projection, lyric_projection, flow, music_projection;
    modules::TimestepEmbeddingWeights time_embedding;
    TensorValue mask_embedding, time_marks, music_embedding, null_vocal;
    std::unique_ptr<core::PreparedGraph> graph;
    TensorValue value_input, source_input, mask_input, music_input, mark_input, time_input;
    TensorValue prompt_input, lyric_input, positions, reversed, prediction;
    int64_t frames = 0, prompt_tokens = 0, lyric_tokens = 0;

    Impl(core::ExecutionContext & e, std::shared_ptr<const Assets> a, assets::TensorStorageType storage, bool staged)
        : execution(e), assets(std::move(a)), stage_release(staged),
          stack(e, *assets->dit, assets->diffusion, "model.transformer", "model.final_norm",
                StackKind::Diffusion, storage, false, staged),
          store(e.backend(), e.backend_type(), "ace_music.dit.conditioning.weights", 4 * 1024 * 1024, nullptr,
                staged ? core::BackendWeightStore::UploadRetention::Retain : core::BackendWeightStore::UploadRetention::Discard) {
        const auto & weights = *assets->dit;
        const auto linear = [&](const std::string & name, bool bias = true) {
            const auto shape = weights.require_metadata(name + ".weight").shape;
            return modules::binding::linear_from_source(store, weights, name, storage, shape[0], shape[1], bias);
        };
        target = linear("model.target_proj");
        source = linear("model.src_proj");
        input_projection = linear("model.proj_in");
        output_projection = linear("model.proj_out");
        prompt_projection = linear("model.prompt_proj");
        lyric_projection = linear("model.lyric_proj");
        flow = linear("model.flow_head");
        music_projection = linear("model.embeddings.ace_music_token_proj", false);
        const auto tensor = [&](const std::string & name) {
            return store.load_tensor(weights, name, storage, weights.require_metadata(name).shape);
        };
        mask_embedding = tensor("model.embeddings.mask_embed.weight");
        time_marks = tensor("model.embeddings.time_embed.weight");
        music_embedding = tensor("model.embeddings.ace_music_token_embed.weight");
        null_vocal = store.load_f32_tensor(weights, "model.vocal_ref_encoder.null_token", {1, 1, assets->diffusion.hidden_size});
        time_embedding.fc1 = linear("model.t_embed.mlp.0");
        time_embedding.fc2 = linear("model.t_embed.mlp.2");
        std::vector<float> frequencies(128);
        for (size_t i = 0; i < frequencies.size(); ++i)
            frequencies[i] = std::exp(-std::log(10000.0F) * static_cast<float>(i) / 128.0F);
        time_embedding.freqs = store.make_f32(TensorShape::from_dims({128}), frequencies);
        store.upload();
    }

    TensorValue project(core::ModuleBuildContext & ctx, const TensorValue & x, const modules::LinearWeights & weights) {
        return modules::LinearModule({weights.weight.shape.dims[1], weights.weight.shape.dims[0], weights.bias.has_value()})
            .build(ctx, x, weights);
    }

    void build(int64_t count, int64_t prompts, int64_t lyrics) {
        if (graph && frames == count && prompt_tokens == prompts && lyric_tokens == lyrics) {
            if (!graph->allocated()) {
                graph->allocate_persistent();
                graph->allocate_releasable();
                initialize_positions();
            }
            return;
        }
        graph.reset();
        frames = count;
        prompt_tokens = prompts;
        lyric_tokens = lyrics;
        graph = std::make_unique<core::PreparedGraph>(execution,
            core::PreparedGraphConfig{"ace_music.dit", 64 * 1024 * 1024, 65536, 1024 * 1024});
        auto & ctx = graph->build_context();
        auto & persistent = graph->persistent_build_context();
        const auto input = [&](ggml_type type, const TensorShape & shape) {
            auto x = core::make_tensor(persistent, type, shape);
            ggml_set_input(x.tensor);
            return x;
        };
        const auto hidden = assets->diffusion.hidden_size;
        value_input = input(GGML_TYPE_F32, TensorShape::from_dims({1, frames, assets->latent_channels}));
        source_input = input(GGML_TYPE_F32, value_input.shape);
        mask_input = input(GGML_TYPE_I32, TensorShape::from_dims({frames}));
        music_input = input(GGML_TYPE_I32, mask_input.shape);
        mark_input = input(GGML_TYPE_I32, mask_input.shape);
        time_input = input(GGML_TYPE_F32, TensorShape::from_dims({1}));
        prompt_input = input(GGML_TYPE_F32, TensorShape::from_dims({1, prompts, assets->text_encoder.hidden_size}));
        lyric_input = input(GGML_TYPE_F32, TensorShape::from_dims({1, lyrics, assets->text_encoder.hidden_size}));
        const auto total = prompts + lyrics + 2 + frames;
        positions = input(GGML_TYPE_I32, TensorShape::from_dims({total}));
        reversed = input(GGML_TYPE_I32, positions.shape);
        graph->allocate_persistent();
        const auto lookup = [&](const TensorValue & ids, const TensorValue & weight) {
            auto x = modules::EmbeddingModule({weight.shape.dims[0], weight.shape.dims[1]}).build(ctx, ids, weight);
            return core::reshape_tensor(ctx, x, TensorShape::from_dims({1, frames, weight.shape.dims[1]}));
        };
        auto audio = modules::ConcatModule({2}).build(ctx, project(ctx, value_input, target),
                                                     project(ctx, source_input, source));
        audio = modules::ConcatModule({2}).build(ctx, audio, lookup(mask_input, mask_embedding));
        audio = modules::ConcatModule({2}).build(ctx, audio, lookup(mark_input, time_marks));
        audio = project(ctx, audio, input_projection);
        const auto music = project(ctx, lookup(music_input, music_embedding), music_projection);
        audio = modules::AddModule().build(ctx, audio, music);
        auto prefix = modules::ConcatModule({1}).build(ctx, project(ctx, prompt_input, prompt_projection),
                                                      project(ctx, lyric_input, lyric_projection));
        prefix = modules::ConcatModule({1}).build(ctx, prefix, null_vocal);
        auto time = modules::TimestepEmbeddingModule({256, hidden, 1e-5F, modules::TimestepEmbeddingNorm::None})
            .build(ctx, time_input, time_embedding);
        time = core::reshape_tensor(ctx, time, TensorShape::from_dims({1, 1, hidden}));
        prefix = modules::ConcatModule({1}).build(ctx, prefix, time);
        auto x = modules::ConcatModule({1}).build(ctx, prefix, audio);
        for (int64_t i = 0; i < assets->diffusion.layers; ++i)
            x = stack.layer(ctx, i, x, positions, {}, {}, {}, reversed, prompts + lyrics + 2).hidden;
        x = stack.normalize(ctx, x);
        x = modules::SliceModule({1, prompts + lyrics + 2, frames}).build(ctx, x);
        prediction = project(ctx, project(ctx, x, output_projection), flow);
        ggml_set_output(prediction.tensor);
        ggml_build_forward_expand(graph->graph(), prediction.tensor);
        if (stage_release) graph->allocate_releasable();
        else graph->allocate();
        initialize_positions();
    }

    void initialize_positions() {
        const auto total = prompt_tokens + lyric_tokens + 2 + frames;
        std::vector<int32_t> ids(static_cast<size_t>(total));
        std::iota(ids.begin(), ids.end(), 0);
        core::write_tensor_i32(positions, ids);
        std::reverse(ids.begin(), ids.end());
        core::write_tensor_i32(reversed, ids);
        ids.resize(static_cast<size_t>(frames));
        for (int64_t i = 0; i < frames; ++i)
            ids[static_cast<size_t>(i)] = i % 5 == 0 ? static_cast<int32_t>(std::min<int64_t>(i / 5 + 1, 4095)) : 0;
        core::write_tensor_i32(mark_input, ids);
    }
};

Denoiser::Denoiser(core::ExecutionContext & execution, std::shared_ptr<const Assets> assets,
                   assets::TensorStorageType storage, bool stage_release)
    : impl_(std::make_unique<Impl>(execution, std::move(assets), storage, stage_release)) {}
Denoiser::~Denoiser() = default;
void Denoiser::release_buffers() {
    if (!impl_->stage_release) throw std::logic_error("ACE Music stage release was not enabled");
    if (impl_->graph && impl_->graph->allocated()) {
        impl_->graph->release_buffers();
        // Weight views live in graph metadata; invalidate their old addresses too.
        auto * ctx = impl_->graph->build_context().ggml;
        for (auto * tensor = ggml_get_first_tensor(ctx); tensor; tensor = ggml_get_next_tensor(ctx, tensor)) {
            if (tensor->view_src) {
                tensor->data = nullptr;
                tensor->buffer = nullptr;
                tensor->extra = nullptr;
            }
        }
    }
    impl_->stack.release_weights();
    impl_->store.release_buffer();
}
void Denoiser::restore_weights() {
    impl_->stack.restore_weights();
    if (!impl_->store.uploaded()) impl_->store.upload();
}
void Denoiser::prepare(const TextConditioning & text, const std::vector<int32_t> & music,
                       const std::vector<float> & source, const std::vector<int32_t> & mask) {
    if (music.empty() || source.size() != music.size() * static_cast<size_t>(impl_->assets->latent_channels) ||
        mask.size() != music.size() || text.prompt.size() != static_cast<size_t>(text.prompt_tokens * impl_->assets->text_encoder.hidden_size) ||
        text.lyrics.size() != static_cast<size_t>(text.lyric_tokens * impl_->assets->text_encoder.hidden_size))
        throw std::invalid_argument("ACE Music DiT conditioning dimensions do not match");
    impl_->build(static_cast<int64_t>(music.size()), text.prompt_tokens, text.lyric_tokens);
    core::write_tensor_f32(impl_->source_input, source);
    core::write_tensor_i32(impl_->music_input, music);
    core::write_tensor_i32(impl_->mask_input, mask);
    core::write_tensor_f32(impl_->prompt_input, text.prompt);
    core::write_tensor_f32(impl_->lyric_input, text.lyrics);
}
std::vector<float> Denoiser::predict(const std::vector<float> & value, float time) {
    if (!impl_->graph || value.size() != static_cast<size_t>(impl_->frames * impl_->assets->latent_channels))
        throw std::invalid_argument("ACE Music DiT predict requires prepared, frame-aligned input");
    core::write_tensor_f32(impl_->value_input, value);
    core::write_tensor_f32(impl_->time_input, {time});
    impl_->graph->compute();
    return core::read_tensor_f32(impl_->prediction.tensor);
}

} // namespace engine::models::ace_music
