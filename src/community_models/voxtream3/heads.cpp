#include "engine/community_models/voxtream3/heads.h"

#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/modules/lookup_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/weight_binding.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace engine::community_models::voxtream3 {

MogHead::MogHead(MogConfig config) : config_(config) {}

core::TensorValue MogHead::build(core::ModuleBuildContext & ctx,
                                const core::TensorValue & input,
                                const MogWeights & weights,
                                const core::TensorValue & guidance_scale, bool cfg) const {
    const auto & c = config_;
    if (input.shape.last_dim() != c.hidden_size || input.shape.num_elements() !=
        c.hidden_size * (cfg ? 2 : 1)) {
        throw std::runtime_error("VoXtream3 MoG expects one frame, optionally CFG-batched");
    }
    modules::GemmaRMSNormModule norm({c.hidden_size, c.norm_eps, true, false});
    modules::GatedFeedForwardConfig ffn;
    ffn.hidden_size = c.hidden_size;
    ffn.intermediate_size = c.intermediate_size;
    ffn.activation = modules::GatedFeedForwardActivation::Gelu;
    ffn.gelu_approximation = modules::GeluApproximation::Tanh;
    auto hidden = input;
    for (const auto & layer : weights.layers) {
        auto y = norm.build(ctx, hidden, layer.pre_norm);
        y = modules::GatedFeedForwardModule(ffn).build(ctx, y, layer.mlp);
        y = norm.build(ctx, y, layer.post_norm);
        hidden = modules::AddModule().build(ctx, hidden, y);
    }
    hidden = norm.build(ctx, hidden, weights.final_norm);
    if (cfg) {
        // Upstream applies guidance after the nonlinear MLP, not to its input.
        auto * conditional = ggml_view_2d(ctx.ggml, hidden.tensor, c.hidden_size, 1,
                                         hidden.tensor->nb[1], 0);
        auto * unconditional = ggml_view_2d(ctx.ggml, hidden.tensor, c.hidden_size, 1,
                                           hidden.tensor->nb[1], hidden.tensor->nb[1]);
        hidden = core::wrap_tensor(ggml_add(ctx.ggml, unconditional,
            ggml_mul(ctx.ggml, ggml_sub(ctx.ggml, conditional, unconditional), guidance_scale.tensor)),
            core::TensorShape::from_dims({1, c.hidden_size}));
    }
    auto logits = modules::LinearModule({c.hidden_size, c.components, false}).build(ctx, hidden, weights.logits);
    auto residual = modules::LinearModule({c.hidden_size, c.latent_size, false}).build(ctx, hidden, weights.residual);
    auto log_std = modules::LinearModule({c.hidden_size, 1, false}).build(ctx, hidden, weights.log_std);
    auto * selected = ggml_reshape_2d(ctx.ggml, ggml_argmax(ctx.ggml, logits.tensor), 1, 1);
    // Select before projection: evaluating all component coordinates would multiply
    // this head's projection work by the number of mixture components.
    auto * selected_coordinates = ggml_get_rows(ctx.ggml,
        ggml_reshape_2d(ctx.ggml, weights.coordinates.tensor, c.hidden_size * c.rank, c.components), selected);
    auto * coordinates = ggml_mul_mat(ctx.ggml,
        ggml_reshape_2d(ctx.ggml, selected_coordinates, c.hidden_size, c.rank), hidden.tensor);
    auto * selected_basis = ggml_get_rows(ctx.ggml,
        ggml_reshape_2d(ctx.ggml, weights.bases.tensor, c.rank * c.latent_size, c.components), selected);
    auto * mean = ggml_mul_mat(ctx.ggml,
        ggml_reshape_2d(ctx.ggml, selected_basis, c.rank, c.latent_size), coordinates);
    auto * scale = ggml_exp(ctx.ggml, ggml_clamp(ctx.ggml, log_std.tensor,
        c.min_log_std, std::numeric_limits<float>::infinity()));
    mean = ggml_reshape_2d(ctx.ggml, mean, c.latent_size, 1);
    return core::wrap_tensor(ggml_add(ctx.ggml, ggml_mul(ctx.ggml, mean, scale), residual.tensor),
                            core::TensorShape::from_dims({1, c.latent_size}));
}

using core::TensorValue;
using core::TensorShape;

struct HeadRuntime::Impl {
    core::BackendWeightStore store;
    core::PreparedGraph graphs;
    TensorValue phone_ids, attribute_ids, language_ids, phone_emb;
    TensorValue code_ids, code_emb, latent_input, special_ids, special_mask, audio_emb;
    TensorValue speaker_input, speaker_output;
    TensorValue hidden_input, speaker_condition, semantic_logits, depth_condition;
    TensorValue depth_hidden;
    std::array<TensorValue, 3> depth_outputs;
    TensorValue mog_hidden, mog_condition, mog_prefix, mog_guidance, mog_residual, mog_latent;
    std::array<core::PreparedGraph::GraphId, 9> ids{};
    std::vector<float> codebooks;

    Impl(core::ExecutionContext & execution, const assets::TensorSource & source, assets::TensorStorageType storage)
        : store(execution.backend(), execution.backend_type(), "voxtream3.heads.weights", 8 << 20),
          graphs(execution, {"voxtream3.heads", 24 << 20, 8192}) {
        namespace binding = modules::binding;
        const auto root = store.load_tensor(source, "phone_embeddings.weight", storage, {162, 1024});
        const auto attributes = store.load_tensor(source, "phone_attr_embeddings.weight", storage, {48, 1024});
        const auto language = store.load_tensor(source, "lang_embeddings.weight", storage, {81, 1024});
        const auto audio = store.load_tensor(source, "audio_embeddings.weight", storage, {8200, 1024});
        const auto special = store.load_tensor(source, "mog_input_special.weight", storage, {2, 1024});
        const auto latent_projection = binding::linear_from_source(store, source, "mog_input_proj", storage, 1024, 256, true);
        const auto speaker_projection = binding::linear_from_source(store, source, "spk_emb_proj", storage, 1024, 192, false);
        const auto semantic_projection = binding::linear_from_source(store, source, "sem_head", storage, 12300, 1024, false);
        const auto mog_temp_projection = binding::linear_from_source(store, source, "mog_temp_proj", storage, 1024, 1024, false);
        const auto mog_prefix_projection = binding::linear_from_source(store, source, "mog_prefix_proj", storage, 1024, 256, false);
        const auto mog_step = store.load_tensor(source, "mog_step_embedding", assets::TensorStorageType::F32, {1024});
        MogWeights mog;
        for (int i = 0; i < 3; ++i) {
            const auto p = "mog_head.mlp." + std::to_string(i);
            MogLayerWeights layer;
            layer.pre_norm = binding::norm_weight_from_source(store, source, p + ".pre_norm", 1024);
            layer.post_norm = binding::norm_weight_from_source(store, source, p + ".post_norm", 1024);
            layer.mlp = binding::gated_feed_forward_from_source(store, source, p, storage, 1024, 4096, false);
            mog.layers.push_back(std::move(layer));
        }
        mog.final_norm = binding::norm_weight_from_source(store, source, "mog_head.mlp.3", 1024);
        mog.logits = binding::linear_from_source(store, source, "mog_head.proj_logits", storage, 1024, 1024, false);
        mog.residual = binding::linear_from_source(store, source, "mog_head.proj_mu_res", storage, 256, 1024, false);
        mog.log_std = binding::linear_from_source(store, source, "mog_head.proj_log_std", storage, 1, 1024, false);
        mog.coordinates = store.load_tensor_as_shape(source, "mog_head.proj_mus.weight", storage,
            {65536, 1024}, TensorShape::from_dims({1024, 64, 1024}));
        mog.bases = store.load_tensor(source, "mog_head.low_mat", storage, {1024, 256, 64});
        const auto original = source.require_f32("mog_ar_head", {3, 1024, 2050});
        std::array<TensorValue, 3> depth_weights;
        for (size_t level = 0; level < 3; ++level) {
            std::vector<float> transpose(2050 * 1024);
            for (size_t in = 0; in < 1024; ++in) for (size_t out = 0; out < 2050; ++out)
                transpose[out * 1024 + in] = original[(level * 1024 + in) * 2050 + out];
            depth_weights[level] = store.make_from_f32(TensorShape::from_dims({2050, 1024}),
                assets::resolve_tensor_storage_type(source, "mog_ar_head", storage), std::move(transpose));
        }
        codebooks = source.require_f32("mog_codebooks", {31, 2048, 256});
        store.upload();
        auto & ctx = graphs.build_context();
        const auto input = [&](ggml_type type, TensorShape shape) {
            auto value = core::make_tensor(ctx, type, shape); ggml_set_input(value.tensor); return value;
        };
        const auto finish = [&](size_t index, TensorValue value) {
            ggml_set_output(value.tensor);
            ggml_build_forward_expand(graphs.graph(), value.tensor);
            ggml_build_forward_expand(graphs.graph(ids[index]), value.tensor);
        };
        for (size_t i = 0; i < ids.size(); ++i) ids[i] = graphs.add_entry_point(std::to_string(i), 0);
        phone_ids = input(GGML_TYPE_I32, TensorShape::from_dims({2, 64}));
        attribute_ids = input(GGML_TYPE_I32, TensorShape::from_dims({2, 64, 6}));
        language_ids = input(GGML_TYPE_I32, TensorShape::from_dims({2, 64}));
        phone_emb = modules::EmbeddingModule({162, 1024}).build(ctx, phone_ids, root);
        auto attrs = modules::EmbeddingModule({48, 1024}).build(ctx, attribute_ids, attributes);
        attrs = modules::ReduceSumModule({2}).build(ctx, attrs);
        attrs = core::reshape_tensor(ctx, attrs, phone_emb.shape);
        phone_emb = modules::AddModule().build(ctx, phone_emb, attrs);
        phone_emb = modules::AddModule().build(ctx, phone_emb,
            modules::EmbeddingModule({81, 1024}).build(ctx, language_ids, language));
        finish(0, phone_emb);
        code_ids = input(GGML_TYPE_I32, TensorShape::from_dims({2, 4}));
        code_emb = modules::EmbeddingModule({8200, 1024}).build(ctx, code_ids, audio);
        finish(1, code_emb);
        latent_input = input(GGML_TYPE_F32, TensorShape::from_dims({2, 256}));
        special_ids = input(GGML_TYPE_I32, TensorShape::from_dims({2}));
        special_mask = input(GGML_TYPE_F32, TensorShape::from_dims({2, 1}));
        auto tail = modules::LinearModule({256, 1024, true}).build(ctx, latent_input, latent_projection);
        auto special_emb = modules::EmbeddingModule({2, 1024}).build(ctx, special_ids, special);
        auto * selected_tail = ggml_add(ctx.ggml, ggml_mul(ctx.ggml, tail.tensor,
            ggml_scale_bias(ctx.ggml, special_mask.tensor, -1, 1)),
            ggml_mul(ctx.ggml, special_emb.tensor, special_mask.tensor));
        // Give each execution entry a distinct first compute node. Sharing the
        // lookup output with the standalone embedding entry would alias GGML's
        // CUDA capture key and recapture both graphs on every generated frame.
        auto audio_codes = modules::EmbeddingModule({8200, 1024}).build(ctx, code_ids, audio);
        auto embedded_sum = modules::ReduceSumModule({1}).build(ctx, audio_codes);
        embedded_sum = core::reshape_tensor(ctx, embedded_sum, TensorShape::from_dims({2, 1024}));
        audio_emb = core::wrap_tensor(ggml_add(ctx.ggml, embedded_sum.tensor, selected_tail), embedded_sum.shape);
        finish(2, audio_emb);
        speaker_input = input(GGML_TYPE_F32, TensorShape::from_dims({2, 192}));
        speaker_output = modules::LinearModule({192, 1024, false}).build(ctx, speaker_input, speaker_projection);
        finish(3, speaker_output);
        hidden_input = input(GGML_TYPE_F32, TensorShape::from_dims({2, 1024}));
        speaker_condition = input(GGML_TYPE_F32, TensorShape::from_dims({2, 1024}));
        semantic_logits = modules::LinearModule({1024, 12300, false}).build(ctx, hidden_input, semantic_projection);
        depth_condition = modules::AddModule().build(ctx, hidden_input, speaker_condition);
        finish(4, semantic_logits); finish(4, depth_condition);
        depth_hidden = input(GGML_TYPE_F32, TensorShape::from_dims({2, 1024}));
        for (size_t i = 0; i < 3; ++i) {
            depth_outputs[i] = modules::LinearModule({1024, 2050, false}).build(ctx, depth_hidden, {depth_weights[i], std::nullopt});
            finish(5 + i, depth_outputs[i]);
        }
        mog_hidden = input(GGML_TYPE_F32, TensorShape::from_dims({2, 1024}));
        mog_condition = input(GGML_TYPE_F32, TensorShape::from_dims({2, 1024}));
        mog_prefix = input(GGML_TYPE_F32, TensorShape::from_dims({1, 256}));
        mog_guidance = input(GGML_TYPE_F32, TensorShape::from_dims({1}));
        auto h = modules::AddModule(false, true).build(ctx, mog_hidden, mog_step);
        h = modules::AddModule().build(ctx, h,
            modules::LinearModule({1024, 1024, false}).build(ctx, mog_condition, mog_temp_projection));
        h = modules::AddModule(false, true).build(ctx, h,
            modules::LinearModule({256, 1024, false}).build(ctx, mog_prefix, mog_prefix_projection));
        mog_residual = MogHead({}).build(ctx, h, mog, mog_guidance, true);
        mog_latent = modules::AddModule().build(ctx, mog_residual, mog_prefix);
        finish(8, mog_residual); finish(8, mog_latent);
        graphs.allocate();
    }

    std::array<int32_t, 8> code_indices(const std::vector<int32_t> & codes) {
        if (codes.size() != 8) throw std::runtime_error("VoXtream3 needs four codes per CFG row");
        std::array<int32_t, 8> indices;
        for (size_t i = 0; i < indices.size(); ++i) {
            if (codes[i] < 0 || codes[i] >= 2050) throw std::runtime_error("VoXtream3 audio code is out of range");
            indices[i] = codes[i] + static_cast<int32_t>(i % 4) * 2050;
        }
        return indices;
    }
};

HeadRuntime::HeadRuntime(core::ExecutionContext & e, const assets::TensorSource & s, assets::TensorStorageType t)
    : impl_(std::make_unique<Impl>(e, s, t)) {}
HeadRuntime::~HeadRuntime() = default;

std::vector<float> HeadRuntime::embed_phones(const std::vector<PhoneRow> & rows, const std::vector<int32_t> & languages) {
    if (rows.size() != 64 || languages.size() != 64) throw std::runtime_error("VoXtream3 phone embeddings require 64 rows");
    std::vector<int32_t> roots(128), attrs(128 * 6), lang(128);
    constexpr int32_t offsets[] = {0, 4, 6, 11, 13, 31};
    for (size_t b = 0; b < 2; ++b) for (size_t i = 0; i < 64; ++i) {
        // Upstream CFG keeps BOS (1) and prompt (4), replacing target phones and EOS with UNK (3).
        const bool mask = b == 1 && rows[i][0] != 1 && rows[i][0] != 4;
        roots[b * 64 + i] = mask ? 3 : rows[i][0];
        lang[b * 64 + i] = b == 0 ? languages[i] : 0;
        for (size_t j = 0; j < 6; ++j) attrs[(b * 64 + i) * 6 + j] = (mask ? 0 : rows[i][j + 1]) + offsets[j];
    }
    auto & p = *impl_;
    ggml_backend_tensor_set(p.phone_ids.tensor, roots.data(), 0, roots.size() * sizeof(int32_t));
    ggml_backend_tensor_set(p.attribute_ids.tensor, attrs.data(), 0, attrs.size() * sizeof(int32_t));
    ggml_backend_tensor_set(p.language_ids.tensor, lang.data(), 0, lang.size() * sizeof(int32_t));
    p.graphs.compute(p.ids[0]); return core::read_tensor_f32(p.phone_emb.tensor);
}

std::vector<float> HeadRuntime::embed_codes(const std::vector<int32_t> & codes) {
    auto & p = *impl_; const auto ids = p.code_indices(codes);
    ggml_backend_tensor_set(p.code_ids.tensor, ids.data(), 0, sizeof(ids));
    p.graphs.compute(p.ids[1]); return core::read_tensor_f32(p.code_emb.tensor);
}

std::vector<float> HeadRuntime::audio_input(const std::vector<int32_t> & codes, const std::vector<float> & residual,
                                          const std::array<int32_t, 2> & special) {
    auto & p = *impl_; const auto ids = p.code_indices(codes);
    std::array<int32_t, 2> special_ids{}; std::array<float, 2> mask{};
    for (size_t i = 0; i < 2; ++i) { special_ids[i] = std::max(special[i], 0); mask[i] = special[i] >= 0 ? 1 : 0; }
    ggml_backend_tensor_set(p.code_ids.tensor, ids.data(), 0, sizeof(ids)); core::write_tensor_f32(p.latent_input, residual);
    ggml_backend_tensor_set(p.special_ids.tensor, special_ids.data(), 0, sizeof(special_ids));
    ggml_backend_tensor_set(p.special_mask.tensor, mask.data(), 0, sizeof(mask));
    p.graphs.compute(p.ids[2]); return core::read_tensor_f32(p.audio_emb.tensor);
}

std::vector<float> HeadRuntime::project_speaker(const std::vector<float> & embedding) {
    auto & p = *impl_; if (embedding.size() != 192) throw std::runtime_error("VoXtream3 speaker embedding must have 192 values");
    std::vector<float> batch(384, 0); std::copy(embedding.begin(), embedding.end(), batch.begin());
    core::write_tensor_f32(p.speaker_input, batch); p.graphs.compute(p.ids[3]); return core::read_tensor_f32(p.speaker_output.tensor);
}

SemanticOutput HeadRuntime::semantic(const std::vector<float> & hidden, const std::vector<float> & speaker) {
    auto & p = *impl_; core::write_tensor_f32(p.hidden_input, hidden); core::write_tensor_f32(p.speaker_condition, speaker);
    p.graphs.compute(p.ids[4]); return {core::read_tensor_f32(p.semantic_logits.tensor), core::read_tensor_f32(p.depth_condition.tensor)};
}

std::vector<float> HeadRuntime::depth_logits(const std::vector<float> & hidden, int level) {
    auto & p = *impl_; if (level < 0 || level >= 3) throw std::runtime_error("VoXtream3 depth level is out of range");
    core::write_tensor_f32(p.depth_hidden, hidden); p.graphs.compute(p.ids[5 + level]); return core::read_tensor_f32(p.depth_outputs[level].tensor);
}

AcousticOutput HeadRuntime::acoustic(const std::vector<float> & hidden, const std::vector<float> & condition,
                                     const std::vector<float> & prefix, float guidance) {
    auto & p = *impl_; core::write_tensor_f32(p.mog_hidden, hidden); core::write_tensor_f32(p.mog_condition, condition); core::write_tensor_f32(p.mog_prefix, prefix);
    ggml_backend_tensor_set(p.mog_guidance.tensor, &guidance, 0, sizeof(guidance));
    p.graphs.compute(p.ids[8]); return {core::read_tensor_f32(p.mog_residual.tensor), core::read_tensor_f32(p.mog_latent.tensor)};
}

std::vector<float> HeadRuntime::acoustic_codes_latent(const std::vector<int32_t> & codes, size_t first_level) const {
    if (first_level + codes.size() > 31) throw std::runtime_error("VoXtream3 acoustic prefix is too long");
    std::vector<float> latent(256, 0);
    for (size_t level = 0; level < codes.size(); ++level) {
        if (codes[level] < 0 || codes[level] >= 2048) throw std::runtime_error("VoXtream3 acoustic prefix code is out of range");
        const auto offset = ((first_level + level) * 2048 + static_cast<size_t>(codes[level])) * 256;
        for (size_t d = 0; d < 256; ++d) latent[d] += impl_->codebooks[offset + d];
    }
    return latent;
}

}  // namespace engine::community_models::voxtream3
