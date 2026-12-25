#include "engine/models/ace_music/language_model.h"
#include "engine/models/ace_music/hybrid_stack.h"

#include "engine/framework/core/backend.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/debug/trace.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/lookup_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/weight_binding.h"

#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>

namespace engine::models::ace_music {
namespace {
using core::TensorShape;
using core::TensorValue;

struct Inputs {
    TensorValue tokens, positions, indices, mask, logits;
};

// embed_tokens is both the lookup table and the tied output head, so probe
// get_rows and mul_mat at the real shape: a backend can reject the native
// tensor on size alone (e.g. Vulkan's maxStorageBufferRange on integrated
// GPUs) even though it supports both ops for smaller tensors. Probe both
// the single-token step shape and a multi-token prefill shape, as the
// graph uses both.
bool backend_runs_embedding(ggml_backend_t backend, assets::TensorStorageType storage_type,
                            int64_t width, int64_t vocab_size) {
    const auto type = assets::ggml_type_for_tensor_storage(storage_type);
    for (const int64_t steps : {int64_t{1}, int64_t{32}}) {
        if (!core::supports_embedding(backend, type,
                {width, vocab_size, steps, core::EmbeddingUsage::TiedOutput}))
            return false;
    }
    return true;
}
} // namespace

class LanguageModel::Impl {
public:
    core::ExecutionContext & execution;
    std::shared_ptr<const Assets> assets;
    bool stage_release;
    HybridStack stack;
    core::BackendWeightStore store;
    TensorValue embedding, initial, scale, decay;
    modules::LinearWeights projection;
    std::unique_ptr<core::PreparedGraph> graph;
    std::vector<int64_t> physical;
    std::vector<LayerState> states;
    Inputs prefill_inputs, step_inputs;
    int64_t batch = 1, depth = 0, capacity = 0, prompt_steps = 0, valid = 0, logits_offset = 0, logits_count = 0;

    Impl(core::ExecutionContext & e, std::shared_ptr<const Assets> a, assets::TensorStorageType storage, bool packed_projections, bool staged)
        : execution(e), assets(std::move(a)), stage_release(staged),
          stack(e, *assets->lm, assets->language_model, "model.language_model", "model.language_model.norm",
                StackKind::Causal, storage, packed_projections, staged),
          store(e.backend(), e.backend_type(), "ace_music.lm.embedding.weights", 2 * 1024 * 1024, nullptr,
                staged ? core::BackendWeightStore::UploadRetention::Retain : core::BackendWeightStore::UploadRetention::Discard) {
        const auto width = assets->language_model.hidden_size;
        const auto vocab_size = assets->language_model.vocab_size;
        constexpr std::string_view embedding_name = "model.language_model.embed_tokens.weight";
        auto embedding_storage = storage;
        // Vulkan's supports_op rejects tensors larger than the device's
        // maxStorageBufferRange before checking the op, which the native
        // F16 embedding exceeds on integrated GPUs without 64-bit indexing.
        // Scope the storage fallback to Vulkan, where that rejection is
        // size-driven; other backends keep their previous behavior.
        if (storage == assets::TensorStorageType::Native &&
            e.backend_type() == core::BackendType::Vulkan) {
            const auto native_storage =
                store.backend_safe_loaded_storage_type(*assets->lm, embedding_name, storage);
            if (!backend_runs_embedding(e.backend(), native_storage, width, vocab_size)) {
                bool found = false;
                for (const auto candidate :
                     {assets::TensorStorageType::Q8_0, assets::TensorStorageType::Q4_0}) {
                    if (backend_runs_embedding(e.backend(), candidate, width, vocab_size)) {
                        embedding_storage = candidate;
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    throw std::runtime_error(
                        "ACE Music LM embedding '" + std::string(embedding_name) + "' (" +
                        std::to_string(vocab_size) + "x" + std::to_string(width) + ", " +
                        ggml_type_name(assets::ggml_type_for_tensor_storage(native_storage)) +
                        ") is not supported by backend '" + ggml_backend_name(e.backend()) +
                        "' as native, Q8_0 or Q4_0 storage; set ace_music.llm_weight_type explicitly");
                }
            }
        }
        debug::trace_log_scalar(
            "ace_music.lm.embedding.storage",
            std::string_view(ggml_type_name(assets::ggml_type_for_tensor_storage(
                store.backend_safe_loaded_storage_type(*assets->lm, embedding_name, embedding_storage)))));
        embedding = store.load_tensor(*assets->lm, embedding_name, embedding_storage,
                                      {vocab_size, width});
        projection = modules::binding::linear_from_source(store, *assets->loop, "projection",
            assets::TensorStorageType::Native, width, width, false);
        scale = store.load_f32_tensor(*assets->loop, "scale", {width});
        decay = store.load_f32_tensor(*assets->loop, "decay", {width});
        initial = store.load_tensor(*assets->loop, "initial_state", assets::TensorStorageType::Native, {24576, width});
        store.upload();
    }

    void prepare(int64_t steps, int64_t visits, int64_t limit, int64_t offset, int64_t count, int64_t lanes) {
        if (graph && batch == lanes && steps == prompt_steps && visits == depth && limit == capacity && offset == logits_offset && count == logits_count) {
            if (!graph->allocated()) {
                graph->allocate_persistent();
                graph->allocate_releasable();
            }
            return;
        }
        graph.reset();
        states.clear();
        physical.clear();
        batch = lanes;
        prompt_steps = steps;
        depth = visits;
        capacity = limit;
        logits_offset = offset;
        logits_count = count;
        for (int64_t i = 0; i < assets->prelude_layers; ++i)
            physical.push_back(i);
        for (int64_t visit = 0; visit < visits; ++visit)
            for (int64_t i = 0; i < assets->core_layers; ++i)
                physical.push_back(assets->prelude_layers + i);
        for (int64_t i = 0; i < assets->coda_layers; ++i)
            physical.push_back(assets->prelude_layers + assets->core_layers + i);
        graph = std::make_unique<core::PreparedGraph>(execution,
            core::PreparedGraphConfig{"ace_music.lm", 64 * 1024 * 1024, 65536, 4 * 1024 * 1024});
        auto & persistent = graph->persistent_build_context();
        const auto & config = assets->language_model;
        const auto channels = 2 * config.linear_num_key_heads * config.linear_key_head_dim +
                              config.linear_num_value_heads * config.linear_value_head_dim;
        const auto state_size = config.linear_num_value_heads * config.linear_key_head_dim * config.linear_value_head_dim;
        for (const auto index : physical) {
            LayerState state;
            if ((index + 1) % config.full_attention_interval == 0) {
                const auto shape = TensorShape::from_dims({batch, capacity, config.kv_heads, config.head_dim});
                state.key = core::make_tensor(persistent, GGML_TYPE_F16, shape);
                state.value = core::make_tensor(persistent, GGML_TYPE_F16, shape);
            } else {
                state.recurrent = core::make_tensor(persistent, GGML_TYPE_F32, TensorShape::from_dims({batch, 1, state_size}));
                state.convolution = core::make_tensor(persistent, GGML_TYPE_F32,
                    TensorShape::from_dims({batch, channels, config.linear_conv_kernel_dim - 1}));
            }
            states.push_back(state);
        }
        graph->allocate_persistent();
        prefill_inputs = build(0, steps);
        const auto step_graph = graph->add_graph("ace_music.lm.step", 65536);
        step_inputs = build(step_graph, 1);
        if (stage_release) graph->allocate_releasable();
        else graph->allocate();
    }

    Inputs build(core::PreparedGraph::GraphId id, int64_t steps) {
        auto & ctx = graph->build_context();
        const auto width = assets->language_model.hidden_size;
        Inputs inputs;
        inputs.tokens = core::make_tensor(ctx, GGML_TYPE_I32, TensorShape::from_dims({batch * steps}));
        inputs.positions = core::make_tensor(ctx, GGML_TYPE_I32, TensorShape::from_dims({steps}));
        inputs.indices = inputs.positions;
        if (batch > 1) {
            inputs.indices = core::make_tensor(ctx, GGML_TYPE_I32, inputs.tokens.shape);
            ggml_set_input(inputs.indices.tensor);
        }
        inputs.mask = core::make_tensor(ctx, GGML_TYPE_F16, TensorShape::from_dims({1, 1, steps, capacity}));
        for (const auto & input : {inputs.tokens, inputs.positions, inputs.mask})
            ggml_set_input(input.tensor);
        auto hidden = modules::EmbeddingModule({assets->language_model.vocab_size, width})
            .build(ctx, inputs.tokens, embedding);
        hidden = core::reshape_tensor(ctx, hidden, TensorShape::from_dims({batch, steps, width}));
        // CUDA Flash Attention scans each sequence using the mask batch stride.
        // Vulkan broadcasts one mask across lanes and cannot repeat F16 tensors.
        auto mask = inputs.mask;
        if (batch > 1 && execution.backend_type() != core::BackendType::Vulkan)
            mask = modules::RepeatModule({TensorShape::from_dims({batch, 1, steps, capacity})}).build(ctx, mask);
        TensorValue write;
        for (size_t slot = 0; slot < physical.size(); ++slot) {
            const auto index = physical[slot];
            if (index == assets->prelude_layers) {
                TensorValue state = hidden;
                if (!write.valid()) {
                    write = modules::LinearModule({width, width, false}).build(ctx, hidden, projection);
                    write = core::wrap_tensor(ggml_mul(ctx.ggml, write.tensor, scale.tensor), write.shape);
                    state = modules::EmbeddingModule({24576, width}).build(ctx, inputs.positions, initial);
                    state = core::reshape_tensor(ctx, state, TensorShape::from_dims({1, steps, width}));
                    if (batch > 1)
                        state = modules::RepeatModule({hidden.shape}).build(ctx, state);
                }
                auto * retained = ggml_mul(ctx.ggml, state.tensor, decay.tensor);
                auto * numerator = ggml_sum_rows(ctx.ggml, ggml_mul(ctx.ggml, retained, write.tensor));
                auto * denominator = ggml_sum_rows(ctx.ggml, ggml_sqr(ctx.ggml, write.tensor));
                denominator = ggml_scale_bias(ctx.ggml, denominator, 1, assets->orthogonal_epsilon);
                auto * coefficient = ggml_div(ctx.ggml, numerator, denominator);
                retained = ggml_sub(ctx.ggml, retained, ggml_mul(ctx.ggml, write.tensor, coefficient));
                hidden = core::wrap_tensor(ggml_add(ctx.ggml, retained, write.tensor), hidden.shape);
            }
            const auto output = stack.layer(ctx, index, hidden, inputs.positions, mask,
                                             states[slot], inputs.indices);
            if (states[slot].recurrent.valid()) {
                ggml_build_forward_expand(graph->graph(id),
                    ggml_cpy(ctx.ggml, output.state.recurrent.tensor, states[slot].recurrent.tensor));
                ggml_build_forward_expand(graph->graph(id),
                    ggml_cpy(ctx.ggml, output.state.convolution.tensor, states[slot].convolution.tensor));
            }
            hidden = output.hidden;
        }
        hidden = stack.normalize(ctx, hidden);
        hidden = modules::SliceModule({1, steps - 1, 1}).build(ctx, hidden);
        auto output_weights = embedding;
        if (logits_offset != 0 || logits_count != assets->language_model.vocab_size)
            output_weights = modules::SliceModule({0, logits_offset, logits_count}).build(ctx, embedding);
        inputs.logits = modules::LinearModule({width, logits_count, false})
            .build(ctx, hidden, {output_weights, std::nullopt});
        ggml_set_output(inputs.logits.tensor);
        ggml_build_forward_expand(graph->graph(id), inputs.logits.tensor);
        return inputs;
    }

    std::vector<float> run(const Inputs & inputs, const std::vector<int32_t> & tokens,
                           int64_t start, core::PreparedGraph::GraphId id) {
        const auto steps = tokens.size() / batch;
        std::vector<int32_t> positions(steps);
        std::iota(positions.begin(), positions.end(), static_cast<int32_t>(start));
        std::vector<float> mask(steps * static_cast<size_t>(capacity),
                                 -std::numeric_limits<float>::infinity());
        for (size_t i = 0; i < steps; ++i)
            std::fill_n(mask.begin() + i * static_cast<size_t>(capacity), start + i + 1, 0.0F);
        core::write_tensor_i32(inputs.tokens, tokens);
        core::write_tensor_i32(inputs.positions, positions);
        if (batch > 1) {
            std::vector<int32_t> indices(tokens.size());
            for (int64_t lane = 0; lane < batch; ++lane)
                std::iota(indices.begin() + lane * steps, indices.begin() + (lane + 1) * steps,
                          static_cast<int32_t>(lane * capacity + start));
            core::write_tensor_i32(inputs.indices, indices);
        }
        core::write_tensor_float(inputs.mask, mask);
        graph->compute(id);
        valid = start + static_cast<int64_t>(steps);
        return core::read_tensor_f32(inputs.logits.tensor);
    }
};

LanguageModel::LanguageModel(core::ExecutionContext & execution, std::shared_ptr<const Assets> assets,
                             assets::TensorStorageType storage, bool packed_projections, bool stage_release)
    : impl_(std::make_unique<Impl>(execution, std::move(assets), storage, packed_projections, stage_release)) {}
LanguageModel::~LanguageModel() = default;
void LanguageModel::release_buffers() {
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
void LanguageModel::restore_weights() {
    impl_->stack.restore_weights();
    if (!impl_->store.uploaded()) impl_->store.upload();
}
std::vector<float> LanguageModel::prefill(const std::vector<int32_t> & tokens, int64_t depth, int64_t capacity,
                                          int64_t logits_offset, int64_t logits_count, int64_t batch) {
    if (batch <= 0 || batch > max_batch_size || tokens.empty() || tokens.size() % batch ||
        depth < 1 || depth > 3 || capacity < static_cast<int64_t>(tokens.size()) / batch || capacity > 24576)
        throw std::invalid_argument("ACE Music LM requires nonempty tokens, loop_depth 1–3 and a sufficient context up to 24576");
    const auto vocabulary = impl_->assets->language_model.vocab_size;
    if (logits_count == 0)
        logits_count = vocabulary;
    if (logits_offset < 0 || logits_count <= 0 || logits_offset > vocabulary || logits_count > vocabulary - logits_offset)
        throw std::invalid_argument("ACE Music LM logit span is outside the vocabulary");
    const auto length = static_cast<int64_t>(tokens.size()) / batch;
    // Bound total projection rows. Larger CUDA quantized prefills showed
    // lane-dependent rounding when the same prompts were reordered.
    const auto tile = batch == 1 ? length : std::min<int64_t>(128 / batch, length);
    impl_->prepare(tile, depth, capacity, logits_offset, logits_count, batch);
    impl_->graph->clear_persistent();
    impl_->valid = 0;
    if (tile == length)
        return impl_->run(impl_->prefill_inputs, tokens, 0, 0);
    std::vector<int32_t> block;
    std::vector<float> scores;
    for (int64_t pos = 0; pos < length;) {
        const auto size = pos + tile <= length ? tile : 1;
        block.clear();
        for (int64_t lane = 0; lane < batch; ++lane) {
            const auto begin = tokens.begin() + lane * length + pos;
            block.insert(block.end(), begin, begin + size);
        }
        scores = size == 1 ? step(block) : impl_->run(impl_->prefill_inputs, block, pos, 0);
        pos += size;
    }
    return scores;
}
std::vector<float> LanguageModel::step(int32_t token) {
    return step(std::vector<int32_t>{token});
}
std::vector<float> LanguageModel::step(const std::vector<int32_t> & tokens) {
    if (static_cast<int64_t>(tokens.size()) != impl_->batch || !impl_->graph || impl_->valid == 0 || impl_->valid >= impl_->capacity)
        throw std::runtime_error("ACE Music LM step requires prefill and remaining context");
    return impl_->run(impl_->step_inputs, tokens, impl_->valid, 1);
}
int64_t LanguageModel::valid_steps() const { return impl_->valid; }

} // namespace engine::models::ace_music
