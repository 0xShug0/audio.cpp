#include "talker.h"

#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/modules/lookup_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/transformers/causal_decoder_runtime.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace engine::community_models::libra_tts {
namespace {

using core::TensorShape;
using core::TensorValue;
using modules::LinearModule;
using modules::LinearWeights;
using GraphId = core::PreparedGraph::GraphId;

struct Projection {
    int64_t input = 0;
    int64_t output = 0;
    LinearWeights weights;

    TensorValue build(core::ModuleBuildContext & ctx, const TensorValue & x) const {
        return LinearModule({input, output, weights.bias.has_value()}).build(ctx, x, weights);
    }
};

struct Embedding {
    TensorValue table;
    std::optional<Projection> projection;

    int64_t width() const { return projection ? projection->output : table.shape.at(1); }
    TensorValue build(core::ModuleBuildContext & ctx, const TensorValue & ids) const {
        const auto addressable_ids = core::ensure_backend_addressable_layout(ctx, ids);
        const auto values = modules::EmbeddingModule({table.shape.at(0), table.shape.at(1)})
            .build(ctx, addressable_ids, table);
        return projection ? projection->build(ctx, values) : values;
    }
};

modules::CausalDecoderRuntimeConfig runtime_config(
    const std::string & name, modules::DecoderStackConfig stack, int64_t logits, bool flash, bool bias = false) {
    modules::CausalDecoderRuntimeConfig config;
    config.trace_name = name;
    config.decoder.stack = stack;
    config.decoder.stack.runtime.attention.allow_flash_attention = flash;
    config.decoder.stack.runtime.static_cache.update_mode = modules::DecoderStaticCacheUpdateMode::DirectSetRows;
    config.output_mode = logits ? modules::CausalDecoderOutputMode::Logits : modules::CausalDecoderOutputMode::Hidden;
    config.decoder.logits_size = logits;
    config.decoder.use_lm_head_bias = bias;
    config.return_hidden = true;
    config.decoder.static_cache_type = GGML_TYPE_F32;
    config.prefill_graph_arena_bytes = 16 * 1024 * 1024;
    config.decode_graph_arena_bytes = 16 * 1024 * 1024;
    return config;
}

TensorValue input(core::ModuleBuildContext & ctx, ggml_type type, const TensorShape & shape) {
    auto value = core::make_tensor(ctx, type, shape);
    ggml_set_input(value.tensor);
    return value;
}

void output(core::PreparedGraph & graphs, GraphId id, const TensorValue & value) {
    ggml_set_output(value.tensor);
    ggml_build_forward_expand(graphs.graph(id), value.tensor);
}

uint32_t mix(uint32_t h) {
    h = (h ^ (h >> 16)) * 0x85EBCA6Bu;
    h = (h ^ (h >> 13)) * 0xC2B2AE35u;
    return h ^ (h >> 16);
}

int32_t sample(const std::vector<float> & scores, int64_t k, float temperature,
               uint32_t seed, uint32_t frame, uint32_t group, std::vector<float> & scratch) {
    float threshold = -std::numeric_limits<float>::infinity();
    if (k > 0 && static_cast<size_t>(k) < scores.size()) {
        scratch = scores;
        auto kth = scratch.end() - k;
        std::nth_element(scratch.begin(), kth, scratch.end());
        threshold = *kth;
    }
    const auto hash = mix(seed * 0x9E3779B1u + frame * 0x85EBCA77u + group * 0xC2B2AE3Du);
    const float upper_uniform = std::nextafter(1.0F, 0.0F);
    float maximum = -std::numeric_limits<float>::infinity();
    int32_t result = -1;
    for (size_t i = 0; i < scores.size(); ++i) {
        if (!std::isfinite(scores[i]) || scores[i] < threshold) continue;
        const auto h = mix(mix(hash ^ (static_cast<uint32_t>(i) * 0x27D4EB2Fu)) + 0x6A09E667u);
        // Keep both endpoints open after conversion to float.
        const float u = std::min((static_cast<float>(h >> 8) + 0.5F) / 16777216.0F, upper_uniform);
        const float score = scores[i] / temperature - std::log(-std::log(u));
        if (score > maximum) {
            maximum = score;
            result = static_cast<int32_t>(i);
        }
    }
    if (result < 0) throw std::runtime_error("Libra-TTS has no finite codec logits");
    return result;
}

}  // namespace

class Talker::Impl {
public:
    Impl(core::ExecutionContext & execution, const assets::TensorSource & source, TalkerConfig config,
         assets::TensorStorageType storage, core::AttentionPreference attention)
        : execution_(execution), config_(config), store_(execution.backend(), execution.backend_type(),
              "libra_tts.weights", 2 * 1024 * 1024) {
        const auto hidden = config_.talker.hidden_size;
        const auto local = config_.predictor.hidden_size;
        auto talker_weights = stack(source, storage, "talker", config_.talker);
        auto predictor_weights = stack(source, storage, "predictor", config_.predictor);
        talker_weights.lm_head = projection(source, storage, "codec_head", hidden, config_.vocabulary).weights;
        text_ = embedding(source, storage, "text_emb");
        codec_ = embedding(source, storage, "codec_emb", config_.vocabulary, hidden);
        text_in_ = projection(source, storage, "fc1", text_.width());
        text_out_ = projection(source, storage, "fc2", text_in_.output, hidden);
        if (source.has_tensor("pred_proj.W") || source.has_tensor("pred_proj.U")) {
            predictor_in_ = projection(source, storage, "pred_proj", hidden, local);
        } else if (hidden != local) {
            throw std::runtime_error("Libra-TTS predictor input projection is missing");
        }
        for (int64_t g = 0; g < config_.groups - 1; ++g) {
            residual_embeddings_.push_back(embedding(source, storage, "pred_emb." + std::to_string(g), config_.codebook_size, hidden));
            residual_heads_.push_back(projection(source, storage, "pred_head." + std::to_string(g), local, config_.codebook_size));
        }
        if (config_.pad < 0 || config_.pad >= text_.table.shape.at(0)) {
            throw std::runtime_error("Libra-TTS text pad ID is outside the vocabulary");
        }
        store_.upload();
        const auto flash = core::resolve_flash_attention(execution.backend(), config_.talker.head_dim, attention);
        predictor_flash_ = core::resolve_flash_attention(execution.backend(), config_.predictor.head_dim, attention);
        auto talker_config = runtime_config("libra_tts.talker", config_.talker, config_.vocabulary, flash,
            talker_weights.lm_head->bias.has_value());
        talker_ = std::make_unique<modules::CausalDecoderRuntime>(execution_, talker_config, std::move(talker_weights));
        predictor_ = std::make_unique<modules::CausalDecoderRuntime>(execution_,
            runtime_config("libra_tts.predictor", config_.predictor, 0, predictor_flash_), std::move(predictor_weights));
        prepare_auxiliary();
    }

    void generate(const Prompt & prompt, int64_t frames, uint32_t seed, const Sampling & sampling,
                  const FrameSink & sink) {
        const auto steps = static_cast<int64_t>(prompt.text.size());
        const int64_t capacity = ((steps + frames + 255) / 256) * 256;
        auto prefill = talker_->prefill_embeddings_into_decode_cache(embed_prompt(prompt), steps, capacity);
        auto hidden = std::move(prefill.hidden);
        auto logits = std::move(prefill.logits);
        std::vector<bool> seen(config_.vocabulary, false);
        std::vector<float> scratch;
        std::vector<int32_t> codes(config_.groups);
        for (int64_t f = 0; f < frames; ++f) {
            for (int64_t i = 0; i < config_.vocabulary; ++i) {
                if (i == config_.eos ? f < sampling.min_frames :
                        (i >= config_.suppressed_begin && i < config_.suppressed_end)) {
                    logits[i] = -std::numeric_limits<float>::infinity();
                } else if (seen[i]) {
                    logits[i] = logits[i] < 0 ? logits[i] * sampling.repetition_penalty : logits[i] / sampling.repetition_penalty;
                }
            }
            codes[0] = sample(logits, sampling.top_k, sampling.temperature, seed, f, 0, scratch);
            if (codes[0] == config_.eos) break;
            seen[codes[0]] = true;
            core::write_tensor_f32(talker_hidden_, hidden);
            set_id(codes[0]);
            auxiliary_.compute(start_graph_);
            auto state = predictor_->prefill_embeddings_into_decode_cache(
                core::read_tensor_f32(initial_.tensor), 2, predictor_flash_ ? 256 : config_.groups).hidden;
            for (int64_t group = 1; group < config_.groups; ++group) {
                core::write_tensor_f32(predictor_hidden_, state);
                auxiliary_.compute(head_graphs_[group - 1]);
                codes[group] = sample(core::read_tensor_f32(head_outputs_[group - 1].tensor), sampling.sub_top_k,
                                      sampling.sub_temperature, seed, f, group, scratch);
                if (group + 1 < config_.groups) {
                    set_id(codes[group]);
                    auxiliary_.compute(project_graphs_[group - 1]);
                    state = predictor_->decode_embedding(core::read_tensor_f32(projected_[group - 1].tensor)).hidden;
                }
            }
            sink(codes);
            if (f + 1 < frames) {
                ggml_backend_tensor_set(frame_ids_.tensor, codes.data(), 0, codes.size() * sizeof(codes[0]));
                auxiliary_.compute();
                auto result = talker_->decode_embedding(core::read_tensor_f32(frame_.tensor));
                hidden = std::move(result.hidden);
                logits = std::move(result.logits);
            }
        }
    }

private:
    Projection projection(const assets::TensorSource & source, assets::TensorStorageType storage,
                          const std::string & name, int64_t in, int64_t width = 0) {
        const bool dense = source.has_tensor(name + ".W");
        const auto last = name + (dense ? ".W" : ".U");
        const auto shape = source.require_metadata(last).shape;
        if (shape.size() != 2 || (width && shape[0] != width)) {
            throw std::runtime_error("Libra-TTS projection shape mismatch for " + name);
        }
        const auto rank = dense ? in : shape[1];
        Projection result{in, shape[0], {store_.load_tensor(source, last, storage, {shape[0], rank}), std::nullopt}};
        if (!dense) result.weights.input_factor = store_.load_tensor(source, name + ".V", storage, {rank, in});
        if (source.has_tensor(name + ".b")) result.weights.bias = store_.load_f32_tensor(source, name + ".b", {shape[0]});
        return result;
    }

    Embedding embedding(const assets::TensorSource & source, assets::TensorStorageType storage,
                        const std::string & name, int64_t vocabulary = 0, int64_t width = 0) {
        const bool dense = source.has_tensor(name + ".W");
        const auto key = name + (dense ? ".W" : ".A");
        const auto shape = source.require_metadata(key).shape;
        if (shape.size() != 2 || (vocabulary && shape[0] != vocabulary)) {
            throw std::runtime_error("Libra-TTS embedding shape mismatch for " + name);
        }
        Embedding result{store_.load_tensor(source, key, storage, {shape[0], shape[1]}), std::nullopt};
        if (!dense) {
            const auto b = source.require_metadata(name + ".B").shape;
            if (b.size() != 2 || b[0] != shape[1]) {
                throw std::runtime_error("Libra-TTS embedding factor shape mismatch for " + name);
            }
            // B is [rank, hidden]. GGML's matmul expects [hidden, rank].
            auto values = source.require_f32(name + ".B", {b[0], b[1]});
            std::vector<float> transposed(values.size());
            for (int64_t r = 0; r < b[0]; ++r)
                for (int64_t h = 0; h < b[1]; ++h) transposed[h * b[0] + r] = values[r * b[1] + h];
            const auto weight = store_.make_f32(TensorShape::from_dims({b[1], b[0]}), std::move(transposed));
            result.projection = Projection{b[0], b[1], {weight, std::nullopt}};
        }
        if (width && result.width() != width) throw std::runtime_error("Libra-TTS embedding width mismatch for " + name);
        return result;
    }

    modules::NormWeights norm(const assets::TensorSource & source, const std::string & name, int64_t width) {
        return {store_.load_f32_tensor(source, name, {width}), std::nullopt};
    }

    modules::CausalDecoderRuntimeWeights stack(const assets::TensorSource & source, assets::TensorStorageType storage,
                                                const std::string & prefix, const modules::DecoderStackConfig & c) {
        modules::CausalDecoderRuntimeWeights weights;
        for (int64_t i = 0; i < c.layers; ++i) {
            const auto name = prefix + "." + std::to_string(i) + ".";
            modules::DecoderLayerWeights layer;
            layer.input_norm = norm(source, name + "ln1", c.hidden_size);
            layer.post_norm = norm(source, name + "ln2", c.hidden_size);
            layer.q_norm = norm(source, name + "qn", c.head_dim);
            layer.k_norm = norm(source, name + "kn", c.head_dim);
            const auto query = c.num_attention_heads * c.head_dim;
            const auto kv = c.num_key_value_heads * c.head_dim;
            const auto q = projection(source, storage, name + "q", c.hidden_size, query).weights;
            const auto k = projection(source, storage, name + "k", c.hidden_size, kv).weights;
            const auto v = projection(source, storage, name + "v", c.hidden_size, kv).weights;
            const auto o = projection(source, storage, name + "o", query, c.hidden_size).weights;
            layer.self_attention.q_weight = q.weight;
            layer.self_attention.q_bias = q.bias;
            layer.self_attention.k_weight = k.weight;
            layer.self_attention.k_bias = k.bias;
            layer.self_attention.v_weight = v.weight;
            layer.self_attention.v_bias = v.bias;
            layer.self_attention.out_weight = o.weight;
            layer.self_attention.out_bias = o.bias;
            layer.attention_input_factors = {q.input_factor, k.input_factor, v.input_factor, o.input_factor};
            layer.mlp.gate_proj = projection(source, storage, name + "gate", c.hidden_size, c.intermediate_size).weights;
            layer.mlp.up_proj = projection(source, storage, name + "up", c.hidden_size, c.intermediate_size).weights;
            layer.mlp.down_proj = projection(source, storage, name + "down", c.intermediate_size, c.hidden_size).weights;
            weights.stack.layers.push_back(std::move(layer));
        }
        weights.final_norm = norm(source, prefix + ".norm", c.hidden_size);
        return weights;
    }

    TensorValue text_embedding(core::ModuleBuildContext & ctx, const TensorValue & ids) const {
        auto expanded = text_in_.build(ctx, text_.build(ctx, ids));
        auto activated = core::wrap_tensor(ggml_silu(ctx.ggml, expanded.tensor), expanded.shape, GGML_TYPE_F32);
        return text_out_.build(ctx, activated);
    }

    TensorValue predictor_projection(core::ModuleBuildContext & ctx, const TensorValue & x) const {
        return predictor_in_ ? predictor_in_->build(ctx, x) : x;
    }

    void prepare_auxiliary() {
        const auto hidden = config_.talker.hidden_size;
        auto & persistent = auxiliary_.persistent_build_context();
        frame_ids_ = input(persistent, GGML_TYPE_I32, TensorShape::from_dims({config_.groups}));
        token_id_ = input(persistent, GGML_TYPE_I32, TensorShape::from_dims({1}));
        pad_id_ = input(persistent, GGML_TYPE_I32, TensorShape::from_dims({1}));
        talker_hidden_ = input(persistent, GGML_TYPE_F32, TensorShape::from_dims({1, hidden}));
        predictor_hidden_ = input(persistent, GGML_TYPE_F32, TensorShape::from_dims({1, config_.predictor.hidden_size}));
        auxiliary_.allocate_persistent();
        ggml_backend_tensor_set(pad_id_.tensor, &config_.pad, 0, sizeof(config_.pad));
        auto & ctx = auxiliary_.build_context();
        auto frame = codec_.build(ctx, modules::SliceModule({0, 0, 1}).build(ctx, frame_ids_));
        for (int64_t g = 1; g < config_.groups; ++g) {
            const auto emb = residual_embeddings_[g - 1].build(ctx, modules::SliceModule({0, g, 1}).build(ctx, frame_ids_));
            frame = core::wrap_tensor(ggml_add(ctx.ggml, frame.tensor, emb.tensor), frame.shape, GGML_TYPE_F32);
        }
        auto pad = text_embedding(ctx, pad_id_);
        frame_ = core::wrap_tensor(ggml_add(ctx.ggml, frame.tensor, pad.tensor), frame.shape, GGML_TYPE_F32);
        output(auxiliary_, 0, frame_);

        start_graph_ = auxiliary_.add_graph("predictor_start");
        const auto first = codec_.build(ctx, token_id_);
        const auto prefix = core::wrap_tensor(ggml_concat(ctx.ggml, talker_hidden_.tensor, first.tensor, 1),
            TensorShape::from_dims({2, hidden}), GGML_TYPE_F32);
        initial_ = predictor_projection(ctx, prefix);
        output(auxiliary_, start_graph_, initial_);
        for (size_t i = 0; i < residual_heads_.size(); ++i) {
            head_graphs_.push_back(auxiliary_.add_graph("predictor_head_" + std::to_string(i)));
            head_outputs_.push_back(residual_heads_[i].build(ctx, predictor_hidden_));
            output(auxiliary_, head_graphs_.back(), head_outputs_.back());
            if (i + 1 == residual_heads_.size()) break;
            project_graphs_.push_back(auxiliary_.add_graph("predictor_input_" + std::to_string(i)));
            projected_.push_back(predictor_projection(ctx, residual_embeddings_[i].build(ctx, token_id_)));
            output(auxiliary_, project_graphs_.back(), projected_.back());
        }
        auxiliary_.allocate();
    }

    std::vector<float> embed_prompt(const Prompt & prompt) {
        const auto length = prompt.text.size();
        if (length == 0 || prompt.codec.size() != length ||
            std::any_of(prompt.text.begin(), prompt.text.end(), [&](auto token) { return token < 0 || token >= text_.table.shape.at(0); })) {
            throw std::runtime_error("Invalid Libra-TTS prompt token IDs");
        }
        int64_t capacity = 32;
        while (static_cast<size_t>(capacity) < length) capacity *= 2;
        if (prompt_capacity_ != capacity) {
            prompt_graph_ = std::make_unique<core::PreparedGraph>(execution_,
                core::PreparedGraphConfig{"libra_tts.prompt", 256 * 1024, 128});
            auto & ctx = prompt_graph_->build_context();
            prompt_text_ = input(ctx, GGML_TYPE_I32, TensorShape::from_dims({capacity}));
            prompt_codec_ = input(ctx, GGML_TYPE_I32, TensorShape::from_dims({capacity}));
            prompt_mask_ = input(ctx, GGML_TYPE_F32, TensorShape::from_dims({capacity, 1}));
            const auto text = text_embedding(ctx, prompt_text_);
            const auto codec = codec_.build(ctx, prompt_codec_);
            auto masked = ggml_mul(ctx.ggml, codec.tensor, prompt_mask_.tensor);
            prompt_output_ = core::wrap_tensor(ggml_add(ctx.ggml, text.tensor, masked), text.shape, GGML_TYPE_F32);
            output(*prompt_graph_, 0, prompt_output_);
            prompt_graph_->allocate();
            prompt_capacity_ = capacity;
        }
        std::vector<int32_t> text(capacity, config_.pad), codec(capacity, 0);
        std::vector<float> mask(capacity, 0.0F);
        std::copy(prompt.text.begin(), prompt.text.end(), text.begin());
        for (size_t i = 0; i < length; ++i) {
            if (prompt.codec[i] < 0) continue;
            if (prompt.codec[i] >= config_.vocabulary) throw std::runtime_error("Invalid Libra-TTS codec control ID");
            codec[i] = prompt.codec[i];
            mask[i] = 1.0F;
        }
        ggml_backend_tensor_set(prompt_text_.tensor, text.data(), 0, text.size() * sizeof(text[0]));
        ggml_backend_tensor_set(prompt_codec_.tensor, codec.data(), 0, codec.size() * sizeof(codec[0]));
        core::write_tensor_f32(prompt_mask_, mask);
        prompt_graph_->compute();
        auto result = core::read_tensor_f32(prompt_output_.tensor);
        result.resize(length * config_.talker.hidden_size);
        return result;
    }

    void set_id(int32_t token) {
        ggml_backend_tensor_set(token_id_.tensor, &token, 0, sizeof(token));
    }

    core::ExecutionContext & execution_;
    TalkerConfig config_;
    core::BackendWeightStore store_;
    bool predictor_flash_ = false;
    Embedding text_, codec_;
    Projection text_in_, text_out_;
    std::optional<Projection> predictor_in_;
    std::vector<Embedding> residual_embeddings_;
    std::vector<Projection> residual_heads_;
    std::unique_ptr<modules::CausalDecoderRuntime> talker_, predictor_;
    core::PreparedGraph auxiliary_{execution_, {"libra_tts.conditioning", 4 * 1024 * 1024, 512, 128 * 1024}};
    TensorValue frame_ids_, token_id_, pad_id_, talker_hidden_, predictor_hidden_, frame_, initial_;
    GraphId start_graph_ = 0;
    std::vector<GraphId> head_graphs_, project_graphs_;
    std::vector<TensorValue> head_outputs_, projected_;
    std::unique_ptr<core::PreparedGraph> prompt_graph_;
    int64_t prompt_capacity_ = 0;
    TensorValue prompt_text_, prompt_codec_, prompt_mask_, prompt_output_;
};

Talker::Talker(core::ExecutionContext & execution, const assets::TensorSource & source, TalkerConfig config,
               assets::TensorStorageType storage, core::AttentionPreference attention)
    : impl_(std::make_unique<Impl>(execution, source, config, storage, attention)) {}

Talker::~Talker() = default;

void Talker::generate(const Prompt & prompt, int64_t frames, uint32_t seed, const Sampling & sampling,
                      const FrameSink & sink) {
    impl_->generate(prompt, frames, seed, sampling, sink);
}

}  // namespace engine::community_models::libra_tts
