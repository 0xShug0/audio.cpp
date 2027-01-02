#include "engine/models/higgs_audio_tts/ar.h"

#include "engine/framework/core/backend.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/transformers/causal_decoder.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/lookup_modules.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/optimizations/fast_projection_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace engine::models::higgs_audio_tts {
namespace {

namespace modules = engine::modules;
using Clock = std::chrono::steady_clock;
constexpr int64_t kLayerwisePrefillMinSteps = 2048;

struct GgmlContextDeleter {
    void operator()(ggml_context * ctx) const noexcept {
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
    }
};

modules::DecoderStackConfig make_higgs_qwen3_stack_config(
    const HiggsTextConfig & config,
    bool allow_flash_attention = true,
    bool exact_reference_prefill = false) {
    modules::DecoderStackConfig out;
    out.hidden_size = config.hidden_size;
    out.num_attention_heads = config.num_attention_heads;
    out.num_key_value_heads = config.num_key_value_heads;
    out.head_dim = config.head_dim;
    out.intermediate_size = config.intermediate_size;
    out.layers = config.num_hidden_layers;
    out.rms_norm_eps = config.rms_norm_eps;
    out.rope_theta = config.rope_theta;
    out.attention_precision = GGML_PREC_F32;
    out.projection_precision = GGML_PREC_DEFAULT;
    out.qkv_layout = modules::DecoderQKVLayout::Separate;
    out.use_qk_norm = true;
    // Eager graph for GPUs without a flash kernel (e.g. sm70).
    out.runtime.attention.allow_flash_attention = allow_flash_attention;
    if (allow_flash_attention) {
        out.runtime.attention.prefill_mode = modules::DecoderAttentionMode::FlashGroupedViewKV;
        out.runtime.attention.static_mode = modules::DecoderAttentionMode::FlashGroupedViewKV;
        // The session override affects only prefill over a retained reference prefix.
        out.runtime.attention.prefix_mode = exact_reference_prefill
            ? modules::DecoderPrefixAttentionMode::Exact
            : modules::DecoderPrefixAttentionMode::FlashWithPrefix;
    } else {
        out.runtime.attention.prefill_mode = modules::DecoderAttentionMode::ManualRepeat;
        out.runtime.attention.static_mode = modules::DecoderAttentionMode::ManualRepeat;
        out.runtime.attention.prefix_mode = modules::DecoderPrefixAttentionMode::Exact;
    }
    out.runtime.static_cache.update_mode = modules::DecoderStaticCacheUpdateMode::DirectSetRows;
    out.runtime.static_cache.set_rows_mode = modules::DecoderStaticCacheSetRowsMode::BackendViewOptimized;
    out.runtime.static_cache.batched_rope_single_op = true;
    out.runtime.mlp.mode = modules::DecoderMLPMode::PackedGateUp;
    return out;
}

class HiggsQwen3DecoderComponent {
public:
    HiggsQwen3DecoderComponent(const HiggsTextConfig & config, bool packed_qkv,
                             bool allow_flash_attention = true, bool exact_reference_prefill = false)
        : stack_config_(make_higgs_qwen3_stack_config(config, allow_flash_attention, exact_reference_prefill)),
          layer_config_(modules::decoder_layer_config_from_stack(stack_config_)),
          layer_module_([&] {
              layer_config_.qkv_layout = packed_qkv
                  ? modules::DecoderQKVLayout::PackedQKV
                  : modules::DecoderQKVLayout::Separate;
              return layer_config_;
          }()) {}

    modules::DecoderLayerOutputs build_prefill_layer(
        core::ModuleBuildContext & ctx,
        const core::TensorValue & input,
        const core::TensorValue & positions,
        const modules::DecoderLayerWeights & weights,
        const core::TensorValue & attention_mask,
        const std::optional<core::TensorValue> & prefix_key = std::nullopt,
        const std::optional<core::TensorValue> & prefix_value = std::nullopt) const {
        return layer_module_.build(ctx, input, positions, weights, prefix_key, prefix_value, attention_mask);
    }

    modules::DecoderLayerOutputs build_decode_layer(
        core::ModuleBuildContext & ctx,
        ggml_cgraph * graph,
        const core::TensorValue & input,
        const core::TensorValue & positions,
        const modules::DecoderLayerWeights & weights,
        const core::TensorValue & cache_key,
        const core::TensorValue & cache_value,
        const core::TensorValue & cache_slot,
        const core::TensorValue & attention_mask) const {
        return layer_module_.build_with_static_cache_tail(
            ctx,
            graph,
            input,
            positions,
            weights,
            cache_key,
            cache_value,
            cache_slot,
            attention_mask);
    }

    modules::DecoderLayerOutputs build_batched_decode_layer(
        core::ModuleBuildContext & ctx,
        ggml_cgraph * graph,
        const core::TensorValue & input,
        const core::TensorValue & positions,
        const modules::DecoderLayerWeights & weights,
        const core::TensorValue & cache_key,
        const core::TensorValue & cache_value,
        const core::TensorValue & cache_slots,
        const core::TensorValue & attention_mask) const {
        return layer_module_.build_with_static_cache_tail_batched(
            ctx, graph, input, positions, weights, cache_key, cache_value, cache_slots, attention_mask);
    }

private:
    modules::DecoderStackConfig stack_config_;
    modules::DecoderLayerConfig layer_config_;
    modules::DecoderLayerModule layer_module_;
};

core::TensorValue higgs_cache_view(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & cache,
    int64_t start,
    int64_t steps,
    int64_t heads,
    int64_t head_dim) {
    if (start < 0 || steps <= 0 || start + steps > cache.shape.dims[1]) {
        throw std::runtime_error("Higgs TTS AR cache view range is invalid");
    }
    return core::wrap_tensor(
        ggml_view_4d(
            ctx.ggml,
            cache.tensor,
            head_dim,
            heads,
            steps,
            1,
            cache.tensor->nb[1],
            cache.tensor->nb[2],
            cache.tensor->nb[3],
            static_cast<size_t>(start) * cache.tensor->nb[2]),
        core::TensorShape::from_dims({1, steps, heads, head_dim}),
        cache.type);
}

modules::DecoderLayerWeights load_layer_weights(
    core::BackendWeightStore & store,
    const assets::TensorSource & source,
    const HiggsTextConfig & config,
    int64_t layer_index,
    assets::TensorStorageType storage_type) {
    const std::string prefix = "body.layers." + std::to_string(layer_index);
    const int64_t q_out = config.num_attention_heads * config.head_dim;
    const int64_t kv_out = config.num_key_value_heads * config.head_dim;
    modules::DecoderLayerWeights weights;
    weights.input_norm = {
        store.load_f32_tensor(source, prefix + ".input_layernorm.weight", {config.hidden_size}),
        std::nullopt,
    };
    {
        const auto q = source.require_tensor(
            prefix + ".self_attn.q_proj.weight",
            storage_type,
            {q_out, config.hidden_size});
        const auto k = source.require_tensor(
            prefix + ".self_attn.k_proj.weight",
            storage_type,
            {kv_out, config.hidden_size});
        const auto v = source.require_tensor(
            prefix + ".self_attn.v_proj.weight",
            storage_type,
            {kv_out, config.hidden_size});
        if (q.type != k.type || q.type != v.type) {
            throw std::runtime_error("Higgs TTS packed QKV weights require matching storage types");
        }
        std::vector<std::byte> packed;
        packed.reserve(q.bytes.size() + k.bytes.size() + v.bytes.size());
        packed.insert(packed.end(), q.bytes.begin(), q.bytes.end());
        packed.insert(packed.end(), k.bytes.begin(), k.bytes.end());
        packed.insert(packed.end(), v.bytes.begin(), v.bytes.end());
        weights.self_attention.qkv_weight = store.make_tensor(
            core::TensorShape::from_dims({q_out + 2 * kv_out, config.hidden_size}),
            q.type,
            packed.data(),
            packed.size());
    }
    weights.self_attention.out_weight = store.load_tensor(
        source,
        prefix + ".self_attn.o_proj.weight",
        storage_type,
        {config.hidden_size, q_out});
    weights.q_norm = {
        store.load_f32_tensor(source, prefix + ".self_attn.q_norm.weight", {config.head_dim}),
        std::nullopt,
    };
    weights.k_norm = {
        store.load_f32_tensor(source, prefix + ".self_attn.k_norm.weight", {config.head_dim}),
        std::nullopt,
    };
    weights.post_norm = {
        store.load_f32_tensor(source, prefix + ".post_attention_layernorm.weight", {config.hidden_size}),
        std::nullopt,
    };
    {
        const auto gate = source.require_tensor(
            prefix + ".mlp.gate_proj.weight",
            storage_type,
            {config.intermediate_size, config.hidden_size});
        const auto up = source.require_tensor(
            prefix + ".mlp.up_proj.weight",
            storage_type,
            {config.intermediate_size, config.hidden_size});
        if (gate.type != up.type) {
            throw std::runtime_error("Higgs TTS packed gate/up weights require matching storage types");
        }
        std::vector<std::byte> packed;
        packed.reserve(gate.bytes.size() + up.bytes.size());
        packed.insert(packed.end(), gate.bytes.begin(), gate.bytes.end());
        packed.insert(packed.end(), up.bytes.begin(), up.bytes.end());
        weights.mlp.gate_up_proj = modules::LinearWeights{
            store.make_tensor(
                core::TensorShape::from_dims({config.intermediate_size * 2, config.hidden_size}),
                gate.type,
                packed.data(),
                packed.size()),
            std::nullopt,
        };
    }
    weights.mlp.down_proj = {
        store.load_tensor(
            source,
            prefix + ".mlp.down_proj.weight",
            storage_type,
            {config.hidden_size, config.intermediate_size}),
        std::nullopt,
    };
    return weights;
}

HiggsQwen3DecoderStackWeights load_decoder_weights(
    core::BackendWeightStore & store,
    const assets::TensorSource & source,
    const HiggsTextConfig & config,
    assets::TensorStorageType storage_type) {
    HiggsQwen3DecoderStackWeights weights;
    weights.layers.reserve(static_cast<size_t>(config.num_hidden_layers));
    for (int64_t layer = 0; layer < config.num_hidden_layers; ++layer) {
        weights.layers.push_back(load_layer_weights(store, source, config, layer, storage_type));
    }
    return weights;
}

core::TensorValue build_higgs_decode_code_embedding(
    core::ModuleBuildContext & ctx,
    const HiggsQwen3ARWeights & weights,
    const HiggsConfig & config,
    ggml_tensor * fused_code_ids) {
    auto code_ids = core::wrap_tensor(
        fused_code_ids,
        core::TensorShape::from_dims({config.audio.num_codebooks}),
        GGML_TYPE_I32);
    auto code = modules::EmbeddingModule(
                    {config.audio.num_codebooks * config.audio.vocab_size, config.text.hidden_size})
                    .build(ctx, code_ids, weights.modality_embedding);
    code = modules::ReduceSumModule({0}).build(ctx, code);
    return core::reshape_tensor(ctx, code, core::TensorShape::from_dims({1, 1, config.text.hidden_size}));
}

core::TensorValue build_higgs_prefill_input_embedding(
    core::ModuleBuildContext & ctx,
    const HiggsQwen3ARWeights & weights,
    const HiggsConfig & config,
    ggml_tensor * text_tokens,
    ggml_tensor * fused_code_ids,
    ggml_tensor * text_gate,
    ggml_tensor * code_gate,
    int64_t steps) {
    auto text_ids = core::wrap_tensor(text_tokens, core::TensorShape::from_dims({steps}), GGML_TYPE_I32);
    auto text = modules::EmbeddingModule({config.text.vocab_size, config.text.hidden_size})
                    .build(ctx, text_ids, weights.text_embedding);
    text = core::reshape_tensor(ctx, text, core::TensorShape::from_dims({1, steps, config.text.hidden_size}));

    auto code_ids = core::wrap_tensor(
        fused_code_ids,
        core::TensorShape::from_dims({steps, config.audio.num_codebooks}),
        GGML_TYPE_I32);
    auto code = modules::EmbeddingModule(
                    {config.audio.num_codebooks * config.audio.vocab_size, config.text.hidden_size})
                    .build(ctx, code_ids, weights.modality_embedding);
    code = modules::ReduceSumModule({1}).build(ctx, code);
    code = core::reshape_tensor(ctx, code, core::TensorShape::from_dims({1, steps, config.text.hidden_size}));

    auto text_gate_value = core::wrap_tensor(
        text_gate,
        core::TensorShape::from_dims({1, steps, 1}),
        GGML_TYPE_F32);
    auto code_gate_value = core::wrap_tensor(
        code_gate,
        core::TensorShape::from_dims({1, steps, 1}),
        GGML_TYPE_F32);
    text_gate_value = core::wrap_tensor(
        ggml_repeat(ctx.ggml, text_gate_value.tensor, text.tensor), text.shape, GGML_TYPE_F32);
    code_gate_value = core::wrap_tensor(
        ggml_repeat(ctx.ggml, code_gate_value.tensor, code.tensor), code.shape, GGML_TYPE_F32);
    return modules::AddModule{}.build(
        ctx,
        modules::MulModule{}.build(ctx, text, text_gate_value),
        modules::MulModule{}.build(ctx, code, code_gate_value));
}

core::TensorValue build_modality_logits(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & hidden,
    const HiggsQwen3ARWeights & weights,
    const HiggsConfig & config) {
    const int64_t out_features = config.audio.num_codebooks * config.audio.vocab_size;
    const bool use_fast_projection =
        ctx.backend_type == core::BackendType::Cuda && hidden.shape.rank == 3 &&
        hidden.shape.dims[1] == 1 && out_features % 4 == 0;
    auto logits =
        use_fast_projection
            ? modules::FastPackedProjection4Module({config.text.hidden_size, out_features, GGML_PREC_DEFAULT})
                  .build(ctx, hidden, {weights.modality_embedding, std::nullopt})
            : modules::LinearModule({config.text.hidden_size, out_features, false})
                  .build(ctx, hidden, {weights.modality_embedding, std::nullopt});
    return core::reshape_tensor(
        ctx,
        logits,
        core::TensorShape::from_dims({config.audio.num_codebooks, config.audio.vocab_size}));
}

}  // namespace

HiggsQwen3ARWeights load_higgs_ar_weights(
    const HiggsAssets & assets,
    ggml_backend_t backend,
    core::BackendType backend_type,
    size_t weight_context_bytes,
    assets::TensorStorageType weight_storage_type) {
    if (assets.weights == nullptr) {
        throw std::runtime_error("Higgs TTS AR weights require tensor source");
    }
    if (backend == nullptr) {
        throw std::runtime_error("Higgs TTS AR backend is not initialized");
    }
    const auto & config = assets.config;
    const auto & source = *assets.weights;
    HiggsQwen3ARWeights weights;
    weights.store = std::make_shared<core::BackendWeightStore>(
        backend,
        backend_type,
        "higgs_audio_tts.ar.weights",
        weight_context_bytes);
    weights.text_embedding = weights.store->load_tensor(
        source,
        "tied.embedding.text_embedding.weight",
        weight_storage_type,
        {config.text.vocab_size, config.text.hidden_size});
    weights.modality_embedding = weights.store->load_tensor(
        source,
        "tied.embedding.modality_embeddings.0.embedding.weight",
        weight_storage_type,
        {config.audio.num_codebooks * config.audio.vocab_size, config.text.hidden_size});
    weights.decoder = load_decoder_weights(*weights.store, source, config.text, weight_storage_type);
    weights.norm = weights.store->load_f32_tensor(source, "body.norm.weight", {config.text.hidden_size});
    weights.packed_qkv = true;
    weights.store->upload();
    return weights;
}

void HiggsARDecodeTiming::add(const HiggsARDecodeTiming & other) noexcept {
    input_upload_ms += other.input_upload_ms;
    mask_upload_ms += other.mask_upload_ms;
    graph_compute_ms += other.graph_compute_ms;
    output_read_ms += other.output_read_ms;
    steps += other.steps;
}

HiggsQwen3ARRuntime::HiggsQwen3ARRuntime(
    std::shared_ptr<const HiggsAssets> assets,
    core::ExecutionContext & execution,
    size_t weight_context_bytes,
    assets::TensorStorageType weight_storage_type,
    core::AttentionPreference attention_preference,
    bool exact_reference_prefill)
    : assets_(std::move(assets)),
      backend_(execution.backend()),
      backend_type_(execution.backend_type()),
      device_(execution.config().device),
      threads_(std::max(1, execution.config().threads)),
      allow_flash_attention_(core::resolve_flash_attention(
          execution.backend(),
          this->assets_->config.text.head_dim,
          attention_preference)),
      exact_reference_prefill_(exact_reference_prefill) {
    engine::debug::trace_log_scalar("higgs_audio_tts.attention.allow_flash", allow_flash_attention_);
    if (assets_ == nullptr) {
        throw std::runtime_error("Higgs TTS AR runtime requires assets");
    }
    if (assets_->weights == nullptr) {
        throw std::runtime_error("Higgs TTS AR runtime requires tensor source");
    }
    weights_ = std::make_shared<HiggsQwen3ARWeights>(
        load_higgs_ar_weights(*assets_, backend_, backend_type_, weight_context_bytes, weight_storage_type));
}

const HiggsAssets & HiggsQwen3ARRuntime::assets() const noexcept {
    return *assets_;
}

const HiggsQwen3ARWeights & HiggsQwen3ARRuntime::weights() const noexcept {
    return *weights_;
}

ggml_backend_t HiggsQwen3ARRuntime::backend() const noexcept {
    return backend_;
}

bool HiggsQwen3ARRuntime::allow_flash_attention() const noexcept {
    return allow_flash_attention_;
}

core::BackendType HiggsQwen3ARRuntime::backend_type() const noexcept {
    return backend_type_;
}

int HiggsQwen3ARRuntime::device() const noexcept {
    return device_;
}

int HiggsQwen3ARRuntime::threads() const noexcept {
    return threads_;
}

struct HiggsQwen3KVCache::Impl {
    Impl(std::shared_ptr<HiggsQwen3ARRuntime> input_runtime, int64_t input_cache_steps)
        : runtime(std::move(input_runtime)),
          cache_steps(input_cache_steps) {
        if (runtime == nullptr) {
            throw std::runtime_error("Higgs TTS AR KV cache requires runtime");
        }
        if (cache_steps <= 0) {
            throw std::runtime_error("Higgs TTS AR KV cache requires positive capacity");
        }
        const auto & config = runtime->assets().config;
        const auto & tensor_weights = runtime->weights();
        const int64_t dim = config.text.head_dim;
        cache_layer_count = tensor_weights.decoder.layers.size();
        ggml_init_params params{4 * 1024 * 1024, nullptr, true};
        ctx.reset(ggml_init(params));
        if (ctx == nullptr) {
            throw std::runtime_error("failed to initialize Higgs TTS AR KV cache context");
        }
        core::ModuleBuildContext build_ctx{ctx.get(), "higgs_audio_tts.ar.kv_cache", runtime->backend_type()};
        std::vector<core::TensorValue> key_tensors;
        std::vector<core::TensorValue> value_tensors;
        key_tensors.reserve(tensor_weights.decoder.layers.size());
        value_tensors.reserve(tensor_weights.decoder.layers.size());
        for (size_t layer = 0; layer < tensor_weights.decoder.layers.size(); ++layer) {
            key_tensors.push_back(core::make_tensor(
                build_ctx,
                GGML_TYPE_F16,
                core::TensorShape::from_dims({1, cache_steps, config.text.num_key_value_heads, dim})));
            value_tensors.push_back(core::make_tensor(
                build_ctx,
                GGML_TYPE_F16,
                core::TensorShape::from_dims({1, cache_steps, config.text.num_key_value_heads, dim})));
        }
        runtime::TransformerKVCacheOptions cache_options;
        cache_options.allow_f16_storage = true;
        cache_options.lazy_import_scratch = runtime->backend_type() == core::BackendType::Cuda;
        cache = runtime::TransformerKVCache(
            cache_steps,
            config.text.num_key_value_heads * dim,
            std::move(key_tensors),
            std::move(value_tensors),
            cache_options);
        buffer = ggml_backend_alloc_ctx_tensors(ctx.get(), runtime->backend());
        if (buffer == nullptr) {
            throw std::runtime_error("failed to allocate Higgs TTS AR KV cache");
        }
    }

    ~Impl() {
        if (buffer != nullptr) {
            ggml_backend_buffer_free(buffer);
        }
    }

    bool can_run(const HiggsQwen3ARRuntime & candidate_runtime, int64_t required_steps) const {
        return runtime.get() == &candidate_runtime && cache_steps >= required_steps;
    }

    void reset() {
        if (runtime->backend_type() == core::BackendType::Cuda) {
            // All KV tensors are F16: a device clear has exactly the same
            // values as importing zero-filled F32 scratch through the host.
            ggml_backend_buffer_clear(buffer, 0);
            cache.retain_prefix(0);
            return;
        }
        runtime::TransformerKVState state;
        state.current_end = 0;
        state.layers.resize(cache_layer_count);
        cache.import_state(state);
    }

    void retain_prefix(int64_t prefix_steps) {
        cache.retain_prefix(prefix_steps);
    }

    void import_state(const runtime::TransformerKVState & state) {
        cache.import_state(state);
    }

    runtime::TransformerKVState export_state() const {
        return cache.export_state();
    }

    void advance_after_direct_append(int64_t steps) {
        cache.advance_after_direct_append(steps);
    }

    std::shared_ptr<HiggsQwen3ARRuntime> runtime;
    int64_t cache_steps = 0;
    size_t cache_layer_count = 0;
    std::unique_ptr<ggml_context, GgmlContextDeleter> ctx;
    runtime::TransformerKVCache cache;
    ggml_backend_buffer_t buffer = nullptr;
};

HiggsQwen3KVCache::HiggsQwen3KVCache(std::shared_ptr<HiggsQwen3ARRuntime> runtime, int64_t cache_steps)
    : impl_(std::make_unique<Impl>(std::move(runtime), cache_steps)) {}

HiggsQwen3KVCache::~HiggsQwen3KVCache() = default;

bool HiggsQwen3KVCache::can_run(const HiggsQwen3ARRuntime & runtime, int64_t required_steps) const {
    return impl_->can_run(runtime, required_steps);
}

int64_t HiggsQwen3KVCache::cache_steps() const {
    return impl_->cache.cache_steps();
}

int64_t HiggsQwen3KVCache::valid_steps() const {
    return impl_->cache.valid_steps();
}

int64_t HiggsQwen3KVCache::current_end() const {
    return impl_->cache.current_end();
}

void HiggsQwen3KVCache::reset() {
    impl_->reset();
}

void HiggsQwen3KVCache::retain_prefix(int64_t prefix_steps) {
    impl_->retain_prefix(prefix_steps);
}

void HiggsQwen3KVCache::import_state(const runtime::TransformerKVState & state) {
    impl_->import_state(state);
}

void HiggsQwen3KVCache::copy_from(const HiggsQwen3KVCache & source) {
    if (impl_->runtime.get() != source.impl_->runtime.get() || valid_steps() != 0 ||
        source.current_end() != source.valid_steps() || cache_steps() < source.valid_steps()) {
        throw std::runtime_error("Higgs TTS AR cache copy requires an empty, compatible destination");
    }
    if (impl_->runtime->backend_type() != core::BackendType::Cuda) {
        import_state(source.export_state());
        return;
    }
    // Match import_state's zero-filled unused tail, including masked lanes.
    ggml_backend_buffer_clear(impl_->buffer, 0);
    const int64_t steps = source.valid_steps();
    if (steps == 0) {
        return;
    }
    // Growth keeps the same F16 KV values. Copy only the populated prefix on
    // the device instead of expanding it to F32 on the host and uploading it.
    ggml_init_params params{4 * impl_->cache_layer_count * ggml_tensor_overhead(), nullptr, true};
    std::unique_ptr<ggml_context, GgmlContextDeleter> ctx(ggml_init(params));
    if (ctx == nullptr) {
        throw std::runtime_error("failed to initialize Higgs TTS AR cache copy views");
    }
    const auto copy_prefix = [&](const core::TensorValue & from, const core::TensorValue & to) {
        const int64_t elements = steps * from.tensor->ne[0] * from.tensor->ne[1];
        auto * src = ggml_view_1d(ctx.get(), from.tensor, elements, 0);
        auto * dst = ggml_view_1d(ctx.get(), to.tensor, elements, 0);
        if (ggml_backend_view_init(src) != GGML_STATUS_SUCCESS ||
            ggml_backend_view_init(dst) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("failed to initialize Higgs TTS AR cache copy buffers");
        }
        ggml_backend_tensor_copy(src, dst);
    };
    for (size_t layer = 0; layer < impl_->cache_layer_count; ++layer) {
        copy_prefix(source.key_tensor(layer), key_tensor(layer));
        copy_prefix(source.value_tensor(layer), value_tensor(layer));
    }
    advance_after_direct_append(steps);
}

runtime::TransformerKVState HiggsQwen3KVCache::export_state() const {
    return impl_->export_state();
}

void HiggsQwen3KVCache::advance_after_direct_append(int64_t steps) {
    impl_->advance_after_direct_append(steps);
}

const core::TensorValue & HiggsQwen3KVCache::key_tensor(size_t layer) const {
    return impl_->cache.key_tensor(layer);
}

const core::TensorValue & HiggsQwen3KVCache::value_tensor(size_t layer) const {
    return impl_->cache.value_tensor(layer);
}

struct HiggsQwen3DecodeGraph::Impl {
    Impl(
        std::shared_ptr<HiggsQwen3ARRuntime> input_runtime,
        int64_t input_cache_steps,
        HiggsQwen3KVCache & input_cache,
        size_t graph_arena_bytes)
        : runtime(std::move(input_runtime)),
          cache(&input_cache),
          cache_steps(input_cache_steps) {
        if (runtime == nullptr) {
            throw std::runtime_error("Higgs TTS AR decode graph requires runtime");
        }
        if (cache == nullptr || !cache->can_run(*runtime, cache_steps)) {
            throw std::runtime_error("Higgs TTS AR decode graph requires matching KV cache");
        }
        if (cache_steps <= 0) {
            throw std::runtime_error("Higgs TTS AR decode graph requires positive cache capacity");
        }
        const auto build_start = Clock::now();
        ggml_init_params params{graph_arena_bytes, nullptr, true};
        ctx.reset(ggml_init(params));
        if (ctx == nullptr) {
            throw std::runtime_error("failed to initialize Higgs TTS AR decode graph context");
        }
        const auto & config = runtime->assets().config;
        const auto & tensor_weights = runtime->weights();
        core::ModuleBuildContext build_ctx{ctx.get(), "higgs_audio_tts.ar.decode", runtime->backend_type()};

        fused_code_ids = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, config.audio.num_codebooks);
        auto x = build_higgs_decode_code_embedding(
            build_ctx,
            tensor_weights,
            config,
            fused_code_ids);

        positions = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 1);
        auto positions_value = core::wrap_tensor(positions, core::TensorShape::from_dims({1}), GGML_TYPE_I32);
        cache_slot = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I64, 1);
        auto cache_slot_value = core::wrap_tensor(cache_slot, core::TensorShape::from_dims({1}), GGML_TYPE_I64);
        attention_mask = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, cache_steps, 1, 1, 1);
        auto attention_mask_value = core::wrap_tensor(
            attention_mask,
            core::TensorShape::from_dims({1, 1, 1, cache_steps}),
            GGML_TYPE_F16);

        graph = ggml_new_graph_custom(ctx.get(), 65536, false);
        const HiggsQwen3DecoderComponent decoder(
            config.text, tensor_weights.packed_qkv, runtime->allow_flash_attention());
        for (size_t layer_index = 0; layer_index < tensor_weights.decoder.layers.size(); ++layer_index) {
            auto out = decoder.build_decode_layer(
                build_ctx,
                graph,
                x,
                positions_value,
                tensor_weights.decoder.layers[layer_index],
                cache->key_tensor(layer_index),
                cache->value_tensor(layer_index),
                cache_slot_value,
                attention_mask_value);
            x = out.output;
        }

        x = modules::RMSNormModule({config.text.hidden_size, config.text.rms_norm_eps, true, false})
                .build(build_ctx, x, {tensor_weights.norm, std::nullopt});
        auto logits = build_modality_logits(build_ctx, x, tensor_weights, config);
        logits_output = logits.tensor;
        ggml_set_output(logits_output);
        ggml_build_forward_expand(graph, logits_output);

        buffer = ggml_backend_alloc_ctx_tensors(ctx.get(), runtime->backend());
        if (buffer == nullptr) {
            throw std::runtime_error("failed to allocate Higgs TTS AR decode graph");
        }
        core::set_backend_threads(runtime->backend(), runtime->threads());
        fused_code_ids_values.assign(static_cast<size_t>(config.audio.num_codebooks), 0);
        attention_mask_values.assign(static_cast<size_t>(cache_steps), ggml_fp32_to_fp16(-INFINITY));
        engine::debug::timing_log_scalar(
            "higgs_audio_tts.ar.decode.graph.build_ms",
            engine::debug::elapsed_ms(build_start, Clock::now()));
    }

    ~Impl() {
        engine::core::release_backend_graph_resources(runtime->backend(), graph);
        if (buffer != nullptr) {
            ggml_backend_buffer_free(buffer);
        }
    }

    bool can_run(const HiggsQwen3ARRuntime & candidate_runtime, int64_t required_steps) const {
        return runtime.get() == &candidate_runtime && cache != nullptr && cache->can_run(candidate_runtime, required_steps);
    }

    int64_t cache_steps_value() const {
        return cache_steps;
    }

    void import_prefill_state(const runtime::TransformerKVState & state) {
        cache->import_state(state);
    }

    void reset_timing() noexcept {
        input_upload_ms = 0.0;
        mask_upload_ms = 0.0;
        graph_compute_ms = 0.0;
        output_read_ms = 0.0;
        steps = 0;
    }

    void begin_decode_run() {
        reset_timing();
        std::fill(attention_mask_values.begin(), attention_mask_values.end(), ggml_fp32_to_fp16(-INFINITY));
        const int64_t visible_steps = std::min(cache->valid_steps(), cache_steps);
        std::fill(
            attention_mask_values.begin(),
            attention_mask_values.begin() + static_cast<std::ptrdiff_t>(visible_steps),
            ggml_fp32_to_fp16(0.0F));
        ggml_backend_tensor_set(
            attention_mask,
            attention_mask_values.data(),
            0,
            attention_mask_values.size() * sizeof(ggml_fp16_t));
    }

    HiggsARDecodeTiming timing() const {
        return {input_upload_ms, mask_upload_ms, graph_compute_ms, output_read_ms, steps};
    }

    void run_step_into(const HiggsARDecodeInput & input, HiggsARDecodeOutput & output, bool log_timing) {
        const auto & config = runtime->assets().config;
        if (cache->valid_steps() >= cache_steps) {
            throw std::runtime_error("Higgs TTS AR decode cache exhausted");
        }
        if (!input.use_last_codes) {
            throw std::runtime_error("Higgs TTS AR decode graph expects code-token steps after prefill");
        }
        if (static_cast<int64_t>(input.last_codes.size()) != config.audio.num_codebooks) {
            throw std::runtime_error("Higgs TTS AR decode last codebook row shape mismatch");
        }

        auto timing_start = Clock::now();
        for (int64_t codebook = 0; codebook < config.audio.num_codebooks; ++codebook) {
            const int32_t code = input.last_codes[static_cast<size_t>(codebook)];
            if (code < 0 || code >= config.audio.vocab_size) {
                throw std::runtime_error("Higgs TTS AR decode codebook token is outside vocabulary");
            }
            fused_code_ids_values[static_cast<size_t>(codebook)] =
                static_cast<int32_t>(code + codebook * config.audio.vocab_size);
        }
        ggml_backend_tensor_set(
            fused_code_ids,
            fused_code_ids_values.data(),
            0,
            fused_code_ids_values.size() * sizeof(int32_t));

        const int32_t position = static_cast<int32_t>(cache->current_end());
        ggml_backend_tensor_set(positions, &position, 0, sizeof(int32_t));
        const int64_t cache_slot_value = cache->valid_steps();
        ggml_backend_tensor_set(cache_slot, &cache_slot_value, 0, sizeof(int64_t));
        const double input_upload_delta_ms = engine::debug::elapsed_ms(timing_start, Clock::now());
        input_upload_ms += input_upload_delta_ms;
        if (log_timing) {
            engine::debug::timing_log_scalar("higgs_audio_tts.ar.decode.step0.input_upload_ms", input_upload_delta_ms);
        }
        timing_start = Clock::now();
        attention_mask_values[static_cast<size_t>(cache_slot_value)] = ggml_fp32_to_fp16(0.0F);
        ggml_backend_tensor_set(
            attention_mask,
            attention_mask_values.data() + cache_slot_value,
            static_cast<size_t>(cache_slot_value) * sizeof(ggml_fp16_t),
            sizeof(ggml_fp16_t));
        const double mask_upload_delta_ms = engine::debug::elapsed_ms(timing_start, Clock::now());
        mask_upload_ms += mask_upload_delta_ms;
        if (log_timing) {
            engine::debug::timing_log_scalar("higgs_audio_tts.ar.decode.step0.mask_upload_ms", mask_upload_delta_ms);
        }

        timing_start = Clock::now();
        const ggml_status status = engine::core::compute_backend_graph(runtime->backend(), graph);
        const double graph_compute_delta_ms = engine::debug::elapsed_ms(timing_start, Clock::now());
        graph_compute_ms += graph_compute_delta_ms;
        if (log_timing) {
            engine::debug::timing_log_scalar("higgs_audio_tts.ar.decode.step0.graph.compute_ms", graph_compute_delta_ms);
        }
        if (status != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("Higgs TTS AR decode graph compute failed");
        }

        output.codebook_logits.resize(static_cast<size_t>(config.audio.num_codebooks * config.audio.vocab_size));
        timing_start = Clock::now();
        ggml_backend_tensor_get(
            logits_output,
            output.codebook_logits.data(),
            0,
            output.codebook_logits.size() * sizeof(float));
        const double output_read_delta_ms = engine::debug::elapsed_ms(timing_start, Clock::now());
        output_read_ms += output_read_delta_ms;
        if (log_timing) {
            engine::debug::timing_log_scalar("higgs_audio_tts.ar.decode.step0.output_read_ms", output_read_delta_ms);
        }

        cache->advance_after_direct_append(1);
        ++steps;
    }

    std::shared_ptr<HiggsQwen3ARRuntime> runtime;
    HiggsQwen3KVCache * cache = nullptr;
    int64_t cache_steps = 0;
    std::unique_ptr<ggml_context, GgmlContextDeleter> ctx;
    ggml_tensor * fused_code_ids = nullptr;
    ggml_tensor * positions = nullptr;
    ggml_tensor * cache_slot = nullptr;
    ggml_tensor * attention_mask = nullptr;
    ggml_tensor * logits_output = nullptr;
    std::vector<int32_t> fused_code_ids_values;
    std::vector<ggml_fp16_t> attention_mask_values;
    ggml_cgraph * graph = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    double input_upload_ms = 0.0;
    double mask_upload_ms = 0.0;
    double graph_compute_ms = 0.0;
    double output_read_ms = 0.0;
    int64_t steps = 0;
};

struct HiggsQwen3PrefillGraph::Impl {
    Impl(
        std::shared_ptr<HiggsQwen3ARRuntime> input_runtime,
        int64_t input_prompt_steps,
        int64_t input_start_step,
        HiggsQwen3KVCache * input_cache,
        size_t graph_arena_bytes)
        : runtime(std::move(input_runtime)),
          target_cache(input_cache),
          prompt_steps(input_prompt_steps),
          start_step(input_start_step),
          run_steps(input_prompt_steps - input_start_step),
          prefill_cache_steps(input_prompt_steps),
          layerwise(input_prompt_steps >= kLayerwisePrefillMinSteps && input_start_step == 0),
          graph_arena_bytes(graph_arena_bytes) {
        if (runtime == nullptr) {
            throw std::runtime_error("Higgs TTS AR prefill graph requires runtime");
        }
        if (prompt_steps <= 0) {
            throw std::runtime_error("Higgs TTS AR prefill graph requires positive prompt length");
        }
        if (start_step < 0 || start_step >= prompt_steps) {
            throw std::runtime_error("Higgs TTS AR prefill graph start step is outside the prompt");
        }
        if (start_step > 0 && target_cache == nullptr) {
            throw std::runtime_error("Higgs TTS AR suffix prefill requires a target KV cache");
        }
        if (layerwise) {
            engine::debug::timing_log_scalar("higgs_audio_tts.ar.prefill.graph.build_ms", 0.0);
            return;
        }
        const auto build_start = Clock::now();
        ggml_init_params params{graph_arena_bytes, nullptr, true};
        ctx.reset(ggml_init(params));
        if (ctx == nullptr) {
            throw std::runtime_error("failed to initialize Higgs TTS AR prefill graph context");
        }
        const auto & config = runtime->assets().config;
        const auto & tensor_weights = runtime->weights();
        core::ModuleBuildContext build_ctx{ctx.get(), "higgs_audio_tts.ar.prefill", runtime->backend_type()};

        text_tokens = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, run_steps);
        fused_code_ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, config.audio.num_codebooks, run_steps);
        text_gate = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 1, run_steps, 1);
        code_gate = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 1, run_steps, 1);
        auto x = build_higgs_prefill_input_embedding(
            build_ctx,
            tensor_weights,
            config,
            text_tokens,
            fused_code_ids,
            text_gate,
            code_gate,
            run_steps);
        positions = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, run_steps);
        auto positions_value =
            core::wrap_tensor(positions, core::TensorShape::from_dims({run_steps}), GGML_TYPE_I32);
        attention_mask = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, prefill_cache_steps, run_steps, 1, 1);
        auto attention_mask_value = core::wrap_tensor(
            attention_mask,
            core::TensorShape::from_dims({1, 1, run_steps, prefill_cache_steps}),
            GGML_TYPE_F16);
        graph = ggml_new_graph_custom(ctx.get(), 262144, false);
        keys.reserve(tensor_weights.decoder.layers.size());
        values.reserve(tensor_weights.decoder.layers.size());
        const HiggsQwen3DecoderComponent decoder(
            config.text, tensor_weights.packed_qkv, runtime->allow_flash_attention(), runtime->exact_reference_prefill());
        for (size_t layer_index = 0; layer_index < tensor_weights.decoder.layers.size(); ++layer_index) {
            std::optional<core::TensorValue> prefix_key;
            std::optional<core::TensorValue> prefix_value;
            if (start_step > 0) {
                prefix_key = higgs_cache_view(
                    build_ctx,
                    target_cache->key_tensor(layer_index),
                    0,
                    start_step,
                    config.text.num_key_value_heads,
                    config.text.head_dim);
                prefix_value = higgs_cache_view(
                    build_ctx,
                    target_cache->value_tensor(layer_index),
                    0,
                    start_step,
                    config.text.num_key_value_heads,
                    config.text.head_dim);
            }
            auto out = decoder.build_prefill_layer(
                build_ctx,
                x,
                positions_value,
                tensor_weights.decoder.layers[layer_index],
                attention_mask_value,
                prefix_key,
                prefix_value);
            x = out.output;
            if (target_cache != nullptr) {
                auto key_dest = higgs_cache_view(
                    build_ctx,
                    target_cache->key_tensor(layer_index),
                    start_step,
                    run_steps,
                    config.text.num_key_value_heads,
                    config.text.head_dim);
                auto value_dest = higgs_cache_view(
                    build_ctx,
                    target_cache->value_tensor(layer_index),
                    start_step,
                    run_steps,
                    config.text.num_key_value_heads,
                    config.text.head_dim);
                ggml_build_forward_expand(graph, ggml_cpy(ctx.get(), out.key.tensor, key_dest.tensor));
                ggml_build_forward_expand(graph, ggml_cpy(ctx.get(), out.value.tensor, value_dest.tensor));
            } else {
                keys.push_back(out.key.tensor);
                values.push_back(out.value.tensor);
            }
        }
        x = modules::SliceModule({1, run_steps - 1, 1}).build(build_ctx, x);
        x = modules::RMSNormModule({config.text.hidden_size, config.text.rms_norm_eps, true, false})
                .build(build_ctx, x, {tensor_weights.norm, std::nullopt});
        auto logits = build_modality_logits(build_ctx, x, tensor_weights, config);
        logits_output = logits.tensor;
        ggml_set_output(logits_output);
        ggml_build_forward_expand(graph, logits_output);

        if ((core::uses_ggml_cuda_or_hip_backend(runtime->backend_type()) ||
             runtime->backend_type() == core::BackendType::Vulkan) &&
            target_cache != nullptr) {
            // Prefill intermediates are needed only until their last consumer.
            // Reuse their storage across layers instead of reserving the sum
            // of every tensor in the prompt graph. The externally owned KV
            // cache remains live independently of this graph allocator.
            for (auto * input : {text_tokens, fused_code_ids, text_gate, code_gate,
                                 positions, attention_mask}) {
                ggml_set_input(input);
            }
            graph_allocator.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(runtime->backend())));
            if (graph_allocator == nullptr ||
                !ggml_gallocr_alloc_graph(graph_allocator.get(), graph)) {
                throw std::runtime_error("failed to allocate Higgs TTS AR prefill graph");
            }
        } else {
            buffer = ggml_backend_alloc_ctx_tensors(ctx.get(), runtime->backend());
            if (buffer == nullptr) {
                throw std::runtime_error("failed to allocate Higgs TTS AR prefill graph");
            }
        }
        text_token_values.assign(static_cast<size_t>(run_steps), 0);
        fused_code_id_values.assign(static_cast<size_t>(run_steps * config.audio.num_codebooks), 0);
        text_gate_values.assign(static_cast<size_t>(run_steps), 0.0F);
        code_gate_values.assign(static_cast<size_t>(run_steps), 0.0F);
        positions_values = modules::decoder_position_ids(run_steps, start_step);
        attention_mask_values = modules::causal_suffix_mask_values(1, run_steps, start_step);
        engine::debug::timing_log_scalar(
            "higgs_audio_tts.ar.prefill.graph.build_ms",
            engine::debug::elapsed_ms(build_start, Clock::now()));
    }

    ~Impl() {
        engine::core::release_backend_graph_resources(runtime->backend(), graph);
        if (buffer != nullptr) {
            ggml_backend_buffer_free(buffer);
        }
    }

    bool matches(
        const HiggsQwen3ARRuntime & candidate_runtime,
        int64_t candidate_prompt_steps,
        int64_t candidate_start_step) const {
        return runtime.get() == &candidate_runtime &&
            prompt_steps == candidate_prompt_steps &&
            start_step == candidate_start_step;
    }

    struct EmbeddingGraph {
        EmbeddingGraph(const HiggsQwen3ARRuntime & runtime, int64_t steps, size_t arena_bytes)
            : runtime(&runtime), steps(steps) {
            const auto & config = runtime.assets().config;
            ggml_init_params params{arena_bytes, nullptr, true};
            ctx.reset(ggml_init(params));
            if (ctx == nullptr) {
                throw std::runtime_error("failed to initialize Higgs TTS AR embedding graph context");
            }
            core::ModuleBuildContext build_ctx{ctx.get(), "higgs_audio_tts.ar.prefill.embedding", runtime.backend_type()};
            text_tokens = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, steps);
            fused_code_ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, config.audio.num_codebooks, steps);
            text_gate = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 1, steps, 1);
            code_gate = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 1, steps, 1);
            output = build_higgs_prefill_input_embedding(
                         build_ctx,
                         runtime.weights(),
                         config,
                         text_tokens,
                         fused_code_ids,
                         text_gate,
                         code_gate,
                         steps)
                         .tensor;
            graph = ggml_new_graph_custom(ctx.get(), 32768, false);
            ggml_set_output(output);
            ggml_build_forward_expand(graph, output);
            buffer = ggml_backend_alloc_ctx_tensors(ctx.get(), runtime.backend());
            if (buffer == nullptr) {
                throw std::runtime_error("failed to allocate Higgs TTS AR embedding graph");
            }
        }

        ~EmbeddingGraph() {
            engine::core::release_backend_graph_resources(runtime->backend(), graph);
            if (buffer != nullptr) {
                ggml_backend_buffer_free(buffer);
            }
        }

        std::vector<float> run(const HiggsARPrefillInput & input) {
            const auto & config = runtime->assets().config;
            ggml_backend_tensor_set(text_tokens, input.text_tokens.data(), 0, input.text_tokens.size() * sizeof(int32_t));
            ggml_backend_tensor_set(
                fused_code_ids,
                input.fused_code_ids.data(),
                0,
                input.fused_code_ids.size() * sizeof(int32_t));
            ggml_backend_tensor_set(text_gate, input.text_gate.data(), 0, input.text_gate.size() * sizeof(float));
            ggml_backend_tensor_set(code_gate, input.code_gate.data(), 0, input.code_gate.size() * sizeof(float));
            core::set_backend_threads(runtime->backend(), runtime->threads());
            const ggml_status status = engine::core::compute_backend_graph(runtime->backend(), graph);
            if (status != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("Higgs TTS AR embedding graph compute failed");
            }
            std::vector<float> hidden(static_cast<size_t>(steps * config.text.hidden_size));
            ggml_backend_tensor_get(output, hidden.data(), 0, hidden.size() * sizeof(float));
            return hidden;
        }

        const HiggsQwen3ARRuntime * runtime = nullptr;
        int64_t steps = 0;
        std::unique_ptr<ggml_context, GgmlContextDeleter> ctx;
        ggml_tensor * text_tokens = nullptr;
        ggml_tensor * fused_code_ids = nullptr;
        ggml_tensor * text_gate = nullptr;
        ggml_tensor * code_gate = nullptr;
        ggml_tensor * output = nullptr;
        ggml_cgraph * graph = nullptr;
        ggml_backend_buffer_t buffer = nullptr;
    };

    struct LayerGraph {
        LayerGraph(
            const HiggsQwen3ARRuntime & runtime,
            const modules::DecoderLayerWeights & layer,
            int64_t steps,
            size_t arena_bytes)
            : runtime(&runtime), steps(steps) {
            const auto & config = runtime.assets().config;
            ggml_init_params params{arena_bytes, nullptr, true};
            ctx.reset(ggml_init(params));
            if (ctx == nullptr) {
                throw std::runtime_error("failed to initialize Higgs TTS AR layer prefill graph context");
            }
            core::ModuleBuildContext build_ctx{ctx.get(), "higgs_audio_tts.ar.prefill.layer", runtime.backend_type()};
            auto x = core::make_tensor(
                build_ctx,
                GGML_TYPE_F32,
                core::TensorShape::from_dims({1, steps, config.text.hidden_size}));
            input = x.tensor;
            positions = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, steps);
            auto positions_value =
                core::wrap_tensor(positions, core::TensorShape::from_dims({steps}), GGML_TYPE_I32);
            attention_mask = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, steps, steps, 1, 1);
            auto attention_mask_value = core::wrap_tensor(
                attention_mask,
                core::TensorShape::from_dims({1, 1, steps, steps}),
                GGML_TYPE_F16);
            const HiggsQwen3DecoderComponent decoder(
                config.text, runtime.weights().packed_qkv, runtime.allow_flash_attention());
            auto out = decoder.build_prefill_layer(
                build_ctx,
                x,
                positions_value,
                layer,
                attention_mask_value);
            output = out.output.tensor;
            key = out.key.tensor;
            value = out.value.tensor;
            graph = ggml_new_graph_custom(ctx.get(), 65536, false);
            ggml_set_output(output);
            ggml_build_forward_expand(graph, output);
            buffer = ggml_backend_alloc_ctx_tensors(ctx.get(), runtime.backend());
            if (buffer == nullptr) {
                throw std::runtime_error("failed to allocate Higgs TTS AR layer prefill graph");
            }

            const auto position_values = modules::decoder_position_ids(steps);
            ggml_backend_tensor_set(positions, position_values.data(), 0, position_values.size() * sizeof(int32_t));
            auto mask = modules::causal_prefill_mask_values(1, steps);
            ggml_backend_tensor_set(attention_mask, mask.data(), 0, mask.size() * sizeof(ggml_fp16_t));
        }

        ~LayerGraph() {
            engine::core::release_backend_graph_resources(runtime->backend(), graph);
            if (buffer != nullptr) {
                ggml_backend_buffer_free(buffer);
            }
        }

        struct Output {
            std::vector<float> hidden;
            std::vector<float> key;
            std::vector<float> value;
        };

        Output run(const std::vector<float> & hidden) {
            const auto & config = runtime->assets().config;
            const size_t hidden_values = static_cast<size_t>(steps * config.text.hidden_size);
            if (hidden.size() != hidden_values) {
                throw std::runtime_error("Higgs TTS AR layer prefill input size mismatch");
            }
            ggml_backend_tensor_set(input, hidden.data(), 0, hidden.size() * sizeof(float));
            core::set_backend_threads(runtime->backend(), runtime->threads());
            const ggml_status status = engine::core::compute_backend_graph(runtime->backend(), graph);
            if (status != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("Higgs TTS AR layer prefill graph compute failed");
            }
            Output out;
            out.hidden.resize(hidden_values);
            ggml_backend_tensor_get(output, out.hidden.data(), 0, out.hidden.size() * sizeof(float));
            const size_t layer_values = static_cast<size_t>(
                steps * config.text.num_key_value_heads * config.text.head_dim);
            out.key.resize(layer_values);
            out.value.resize(layer_values);
            ggml_backend_tensor_get(key, out.key.data(), 0, out.key.size() * sizeof(float));
            ggml_backend_tensor_get(value, out.value.data(), 0, out.value.size() * sizeof(float));
            return out;
        }

        const HiggsQwen3ARRuntime * runtime = nullptr;
        int64_t steps = 0;
        std::unique_ptr<ggml_context, GgmlContextDeleter> ctx;
        ggml_tensor * input = nullptr;
        ggml_tensor * positions = nullptr;
        ggml_tensor * attention_mask = nullptr;
        ggml_tensor * output = nullptr;
        ggml_tensor * key = nullptr;
        ggml_tensor * value = nullptr;
        ggml_cgraph * graph = nullptr;
        ggml_backend_buffer_t buffer = nullptr;
    };

    struct FinalGraph {
        FinalGraph(const HiggsQwen3ARRuntime & runtime, size_t arena_bytes) : runtime(&runtime) {
            const auto & config = runtime.assets().config;
            ggml_init_params params{arena_bytes, nullptr, true};
            ctx.reset(ggml_init(params));
            if (ctx == nullptr) {
                throw std::runtime_error("failed to initialize Higgs TTS AR final prefill graph context");
            }
            core::ModuleBuildContext build_ctx{ctx.get(), "higgs_audio_tts.ar.prefill.final", runtime.backend_type()};
            auto x = core::make_tensor(
                build_ctx,
                GGML_TYPE_F32,
                core::TensorShape::from_dims({1, 1, config.text.hidden_size}));
            input = x.tensor;
            x = modules::RMSNormModule({config.text.hidden_size, config.text.rms_norm_eps, true, false})
                    .build(build_ctx, x, {runtime.weights().norm, std::nullopt});
            auto logits = build_modality_logits(build_ctx, x, runtime.weights(), config);
            output = logits.tensor;
            graph = ggml_new_graph_custom(ctx.get(), 8192, false);
            ggml_set_output(output);
            ggml_build_forward_expand(graph, output);
            buffer = ggml_backend_alloc_ctx_tensors(ctx.get(), runtime.backend());
            if (buffer == nullptr) {
                throw std::runtime_error("failed to allocate Higgs TTS AR final prefill graph");
            }
        }

        ~FinalGraph() {
            engine::core::release_backend_graph_resources(runtime->backend(), graph);
            if (buffer != nullptr) {
                ggml_backend_buffer_free(buffer);
            }
        }

        std::vector<float> run(const std::vector<float> & hidden) {
            const auto & config = runtime->assets().config;
            if (static_cast<int64_t>(hidden.size()) != config.text.hidden_size) {
                throw std::runtime_error("Higgs TTS AR final prefill input size mismatch");
            }
            ggml_backend_tensor_set(input, hidden.data(), 0, hidden.size() * sizeof(float));
            core::set_backend_threads(runtime->backend(), runtime->threads());
            const ggml_status status = engine::core::compute_backend_graph(runtime->backend(), graph);
            if (status != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("Higgs TTS AR final prefill graph compute failed");
            }
            std::vector<float> logits(static_cast<size_t>(
                config.audio.num_codebooks * config.audio.vocab_size));
            ggml_backend_tensor_get(output, logits.data(), 0, logits.size() * sizeof(float));
            return logits;
        }

        const HiggsQwen3ARRuntime * runtime = nullptr;
        std::unique_ptr<ggml_context, GgmlContextDeleter> ctx;
        ggml_tensor * input = nullptr;
        ggml_tensor * output = nullptr;
        ggml_cgraph * graph = nullptr;
        ggml_backend_buffer_t buffer = nullptr;
    };

    HiggsARPrefillOutput run_layerwise(const HiggsARPrefillInput & input) {
        const auto & config = runtime->assets().config;
        auto hidden = EmbeddingGraph(*runtime, prompt_steps, graph_arena_bytes).run(input);
        HiggsARPrefillOutput out;
        out.kv_state.current_end = prompt_steps;
        out.kv_state.layers.resize(runtime->weights().decoder.layers.size());
        for (size_t layer = 0; layer < runtime->weights().decoder.layers.size(); ++layer) {
            LayerGraph graph(
                *runtime,
                runtime->weights().decoder.layers[layer],
                prompt_steps,
                graph_arena_bytes);
            auto layer_out = graph.run(hidden);
            hidden = std::move(layer_out.hidden);
            auto & state = out.kv_state.layers[layer];
            state.valid_steps = prompt_steps;
            state.key = std::move(layer_out.key);
            state.value = std::move(layer_out.value);
        }
        std::vector<float> last_hidden(static_cast<size_t>(config.text.hidden_size));
        const auto last_begin = hidden.begin() +
            static_cast<std::ptrdiff_t>((prompt_steps - 1) * config.text.hidden_size);
        std::copy(
            last_begin,
            last_begin + static_cast<std::ptrdiff_t>(config.text.hidden_size),
            last_hidden.begin());
        out.output.codebook_logits = FinalGraph(*runtime, graph_arena_bytes).run(last_hidden);
        return out;
    }

    HiggsARPrefillOutput run(const HiggsARPrefillInput & input, int64_t candidate_start_step) {
        const auto & config = runtime->assets().config;
        if (input.steps != prompt_steps ||
            static_cast<int64_t>(input.text_tokens.size()) != prompt_steps ||
            static_cast<int64_t>(input.fused_code_ids.size()) != prompt_steps * config.audio.num_codebooks ||
            static_cast<int64_t>(input.text_gate.size()) != prompt_steps ||
            static_cast<int64_t>(input.code_gate.size()) != prompt_steps) {
            throw std::runtime_error("Higgs TTS AR prefill graph input shape mismatch");
        }
        if (candidate_start_step != start_step) {
            throw std::runtime_error("Higgs TTS AR prefill graph start step mismatch");
        }
        if (start_step > 0 &&
            (target_cache == nullptr || target_cache->valid_steps() < start_step ||
             target_cache->current_end() != start_step)) {
            throw std::runtime_error("Higgs TTS AR suffix prefill requires the retained prefix in KV cache");
        }
        if (layerwise) {
            return run_layerwise(input);
        }
        for (int64_t step = 0; step < run_steps; ++step) {
            const int64_t source_step = start_step + step;
            text_token_values[static_cast<size_t>(step)] =
                input.text_tokens[static_cast<size_t>(source_step)];
            text_gate_values[static_cast<size_t>(step)] =
                input.text_gate[static_cast<size_t>(source_step)];
            code_gate_values[static_cast<size_t>(step)] =
                input.code_gate[static_cast<size_t>(source_step)];
            for (int64_t codebook = 0; codebook < config.audio.num_codebooks; ++codebook) {
                fused_code_id_values[static_cast<size_t>(step * config.audio.num_codebooks + codebook)] =
                    input.fused_code_ids[static_cast<size_t>(source_step * config.audio.num_codebooks + codebook)];
            }
        }
        ggml_backend_tensor_set(text_tokens, text_token_values.data(), 0, text_token_values.size() * sizeof(int32_t));
        ggml_backend_tensor_set(
            fused_code_ids,
            fused_code_id_values.data(),
            0,
            fused_code_id_values.size() * sizeof(int32_t));
        ggml_backend_tensor_set(text_gate, text_gate_values.data(), 0, text_gate_values.size() * sizeof(float));
        ggml_backend_tensor_set(code_gate, code_gate_values.data(), 0, code_gate_values.size() * sizeof(float));
        ggml_backend_tensor_set(positions, positions_values.data(), 0, positions_values.size() * sizeof(int32_t));
        ggml_backend_tensor_set(
            attention_mask,
            attention_mask_values.data(),
            0,
            attention_mask_values.size() * sizeof(ggml_fp16_t));

        core::set_backend_threads(runtime->backend(), runtime->threads());
        const ggml_status status = engine::core::compute_backend_graph(runtime->backend(), graph);
        if (status != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("Higgs TTS AR prefill graph compute failed");
        }
        HiggsARPrefillOutput out;
        out.output.codebook_logits.resize(static_cast<size_t>(config.audio.num_codebooks * config.audio.vocab_size));
        ggml_backend_tensor_get(
            logits_output,
            out.output.codebook_logits.data(),
            0,
            out.output.codebook_logits.size() * sizeof(float));
        if (target_cache != nullptr) {
            target_cache->advance_after_direct_append(run_steps);
            out.wrote_cache = true;
            out.kv_state.current_end = prompt_steps;
            return out;
        }
        out.kv_state.current_end = prompt_steps;
        out.kv_state.layers.resize(keys.size());
        const size_t layer_values = static_cast<size_t>(
            prompt_steps * config.text.num_key_value_heads * config.text.head_dim);
        for (size_t layer = 0; layer < keys.size(); ++layer) {
            auto & state = out.kv_state.layers[layer];
            state.valid_steps = prompt_steps;
            state.key.resize(layer_values);
            state.value.resize(layer_values);
            ggml_backend_tensor_get(keys[layer], state.key.data(), 0, state.key.size() * sizeof(float));
            ggml_backend_tensor_get(values[layer], state.value.data(), 0, state.value.size() * sizeof(float));
        }
        return out;
    }

    std::shared_ptr<HiggsQwen3ARRuntime> runtime;
    HiggsQwen3KVCache * target_cache = nullptr;
    int64_t prompt_steps = 0;
    int64_t start_step = 0;
    int64_t run_steps = 0;
    int64_t prefill_cache_steps = 0;
    bool layerwise = false;
    size_t graph_arena_bytes = 0;
    std::unique_ptr<ggml_context, GgmlContextDeleter> ctx;
    ggml_tensor * text_tokens = nullptr;
    ggml_tensor * fused_code_ids = nullptr;
    ggml_tensor * text_gate = nullptr;
    ggml_tensor * code_gate = nullptr;
    ggml_tensor * positions = nullptr;
    ggml_tensor * attention_mask = nullptr;
    ggml_tensor * logits_output = nullptr;
    std::vector<ggml_tensor *> keys;
    std::vector<ggml_tensor *> values;
    std::vector<int32_t> text_token_values;
    std::vector<int32_t> fused_code_id_values;
    std::vector<float> text_gate_values;
    std::vector<float> code_gate_values;
    std::vector<int32_t> positions_values;
    std::vector<ggml_fp16_t> attention_mask_values;
    ggml_cgraph * graph = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> graph_allocator{nullptr, ggml_gallocr_free};
};

HiggsQwen3PrefillGraph::HiggsQwen3PrefillGraph(
    std::shared_ptr<HiggsQwen3ARRuntime> runtime,
    int64_t prompt_steps,
    int64_t start_step,
    HiggsQwen3KVCache * cache,
    size_t graph_arena_bytes)
    : impl_(std::make_unique<Impl>(std::move(runtime), prompt_steps, start_step, cache, graph_arena_bytes)) {}

HiggsQwen3PrefillGraph::~HiggsQwen3PrefillGraph() = default;

bool HiggsQwen3PrefillGraph::matches(
    const HiggsQwen3ARRuntime & runtime,
    int64_t prompt_steps,
    int64_t start_step) const {
    return impl_->matches(runtime, prompt_steps, start_step);
}

HiggsARPrefillOutput HiggsQwen3PrefillGraph::run(const HiggsARPrefillInput & input, int64_t start_step) {
    return impl_->run(input, start_step);
}


HiggsQwen3DecodeGraph::HiggsQwen3DecodeGraph(
    std::shared_ptr<HiggsQwen3ARRuntime> runtime,
    int64_t cache_steps,
    HiggsQwen3KVCache & cache,
    size_t graph_arena_bytes)
    : impl_(std::make_unique<Impl>(std::move(runtime), cache_steps, cache, graph_arena_bytes)) {}

HiggsQwen3DecodeGraph::~HiggsQwen3DecodeGraph() = default;

bool HiggsQwen3DecodeGraph::can_run(const HiggsQwen3ARRuntime & runtime, int64_t required_steps) const {
    return impl_->can_run(runtime, required_steps);
}

int64_t HiggsQwen3DecodeGraph::cache_steps() const {
    return impl_->cache_steps_value();
}

void HiggsQwen3DecodeGraph::import_prefill_state(const runtime::TransformerKVState & state) {
    impl_->import_prefill_state(state);
}

void HiggsQwen3DecodeGraph::begin_decode_run() {
    impl_->begin_decode_run();
}

HiggsARDecodeTiming HiggsQwen3DecodeGraph::timing() const {
    return impl_->timing();
}

void HiggsQwen3DecodeGraph::run_step_into(
    const HiggsARDecodeInput & input,
    HiggsARDecodeOutput & output,
    bool log_timing) {
    impl_->run_step_into(input, output, log_timing);
}

struct HiggsQwen3BatchDecodeGraph::Impl {
    Impl(std::shared_ptr<HiggsQwen3ARRuntime> input_runtime, int64_t input_lanes, int64_t input_cache_steps, size_t arena_bytes)
        : runtime(std::move(input_runtime)), lanes(input_lanes), cache_steps(input_cache_steps) {
        if (runtime == nullptr || lanes <= 0 || cache_steps <= 0) {
            throw std::runtime_error("Higgs TTS batch decode graph requires runtime, lanes and cache capacity");
        }
        const auto & config = runtime->assets().config;
        const auto & weights = runtime->weights();
        const int64_t books = config.audio.num_codebooks;
        ggml_init_params params{arena_bytes, nullptr, true};
        ctx.reset(ggml_init(params));
        if (ctx == nullptr) {
            throw std::runtime_error("failed to initialize Higgs TTS batch decode context");
        }
        core::ModuleBuildContext build_ctx{ctx.get(), "higgs_audio_tts.ar.batch_decode", runtime->backend_type()};
        const auto cache_shape = core::TensorShape::from_dims(
            {lanes, cache_steps, config.text.num_key_value_heads, config.text.head_dim});
        for (size_t layer = 0; layer < weights.decoder.layers.size(); ++layer) {
            keys.push_back(core::make_tensor(build_ctx, GGML_TYPE_F16, cache_shape));
            values.push_back(core::make_tensor(build_ctx, GGML_TYPE_F16, cache_shape));
        }
        code_ids = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, lanes * books);
        positions = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, lanes);
        cache_rows = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I64, lanes);
        mask = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, cache_steps, 1, 1, lanes);

        auto x = modules::EmbeddingModule({books * config.audio.vocab_size, config.text.hidden_size})
                     .build(build_ctx,
                            core::wrap_tensor(code_ids, core::TensorShape::from_dims({lanes * books}), GGML_TYPE_I32),
                            weights.modality_embedding);
        x = core::reshape_tensor(build_ctx, x, core::TensorShape::from_dims({lanes, books, config.text.hidden_size}));
        x = modules::ReduceSumModule({1}).build(build_ctx, x);
        x = core::reshape_tensor(build_ctx, x, core::TensorShape::from_dims({lanes, 1, config.text.hidden_size}));
        const auto positions_value = core::wrap_tensor(positions, core::TensorShape::from_dims({lanes}), GGML_TYPE_I32);
        const auto rows_value = core::wrap_tensor(cache_rows, core::TensorShape::from_dims({lanes}), GGML_TYPE_I64);
        const auto mask_value = core::wrap_tensor(mask, core::TensorShape::from_dims({lanes, 1, 1, cache_steps}), GGML_TYPE_F16);

        graph = ggml_new_graph_custom(ctx.get(), 65536, false);
        const HiggsQwen3DecoderComponent decoder(config.text, weights.packed_qkv, runtime->allow_flash_attention());
        for (size_t layer = 0; layer < weights.decoder.layers.size(); ++layer) {
            x = decoder.build_batched_decode_layer(build_ctx, graph, x, positions_value, weights.decoder.layers[layer],
                                                   keys[layer], values[layer], rows_value, mask_value).output;
        }
        x = modules::RMSNormModule({config.text.hidden_size, config.text.rms_norm_eps, true, false})
                .build(build_ctx, x, {weights.norm, std::nullopt});
        logits = modules::LinearModule({config.text.hidden_size, books * config.audio.vocab_size, false})
                     .build(build_ctx, x, {weights.modality_embedding, std::nullopt}).tensor;
        ggml_set_output(logits);
        ggml_build_forward_expand(graph, logits);
        buffer = ggml_backend_alloc_ctx_tensors(ctx.get(), runtime->backend());
        if (buffer == nullptr) {
            throw std::runtime_error("failed to allocate Higgs TTS batch decode graph");
        }
        ggml_backend_buffer_clear(buffer, 0);
        core::set_backend_threads(runtime->backend(), runtime->threads());
        lengths.assign(static_cast<size_t>(lanes), 0);
        code_values.assign(static_cast<size_t>(lanes * books), 0);
        position_values.assign(static_cast<size_t>(lanes), 0);
        row_values.assign(static_cast<size_t>(lanes), 0);
        mask_row.assign(static_cast<size_t>(cache_steps), 0);
        output.assign(static_cast<size_t>(lanes * books * config.audio.vocab_size), 0.0F);
        for (int64_t lane = 0; lane < lanes; ++lane) {
            set_length(lane, 0);
        }
    }

    ~Impl() {
        engine::core::release_backend_graph_resources(runtime->backend(), graph);
        if (buffer != nullptr) {
            ggml_backend_buffer_free(buffer);
        }
    }

    // An idle lane keeps rewriting its row 0, which stays visible so that its
    // attention has something finite to look at.
    void set_length(int64_t lane, int64_t steps) {
        lengths[static_cast<size_t>(lane)] = steps;
        const auto hidden = ggml_fp32_to_fp16(-INFINITY);
        const auto seen = ggml_fp32_to_fp16(0.0F);
        for (int64_t i = 0; i < cache_steps; ++i) {
            mask_row[static_cast<size_t>(i)] = i < std::max<int64_t>(steps, 1) ? seen : hidden;
        }
        ggml_backend_tensor_set(mask, mask_row.data(), static_cast<size_t>(lane) * mask->nb[3],
                                mask_row.size() * sizeof(ggml_fp16_t));
    }

    void load_lane(int64_t lane, const HiggsQwen3KVCache & source) {
        if (source.current_end() != source.valid_steps()) {
            throw std::runtime_error("Higgs TTS batch lane needs a contiguous prompt state");
        }
        copy_rows(lane, source.valid_steps(), 0, [&](size_t layer) {
            return std::pair{source.key_tensor(layer), source.value_tensor(layer)};
        });
    }

    void load_lanes(const Impl & source) {
        if (source.lanes != lanes) {
            throw std::runtime_error("Higgs TTS batch lane count mismatch");
        }
        for (int64_t lane = 0; lane < lanes; ++lane) {
            if (source.lengths[static_cast<size_t>(lane)] > 0) {
                copy_rows(lane, source.lengths[static_cast<size_t>(lane)], lane, [&](size_t layer) {
                    return std::pair{source.keys[layer], source.values[layer]};
                });
            }
        }
    }

    template <typename Tensors>
    void copy_rows(int64_t lane, int64_t steps, int64_t source_lane, const Tensors & source) {
        if (lane < 0 || lane >= lanes || steps <= 0 || steps > cache_steps) {
            throw std::runtime_error("Higgs TTS batch lane cannot take this state");
        }
        ggml_init_params params{4 * keys.size() * ggml_tensor_overhead(), nullptr, true};
        std::unique_ptr<ggml_context, GgmlContextDeleter> views(ggml_init(params));
        const auto copy = [&](const core::TensorValue & from, const core::TensorValue & to) {
            const int64_t elements = steps * from.tensor->ne[0] * from.tensor->ne[1];
            auto * src = ggml_view_1d(views.get(), from.tensor, elements,
                                      static_cast<size_t>(source_lane) * from.tensor->nb[3]);
            auto * dst = ggml_view_1d(views.get(), to.tensor, elements,
                                      static_cast<size_t>(lane) * to.tensor->nb[3]);
            if (ggml_backend_view_init(src) != GGML_STATUS_SUCCESS || ggml_backend_view_init(dst) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("failed to initialize Higgs TTS batch lane views");
            }
            ggml_backend_tensor_copy(src, dst);
        };
        for (size_t layer = 0; layer < keys.size(); ++layer) {
            const auto [key, value] = source(layer);
            copy(key, keys[layer]);
            copy(value, values[layer]);
        }
        set_length(lane, steps);
    }

    const std::vector<float> & step(const std::vector<int32_t> & codes) {
        const auto & config = runtime->assets().config;
        const int64_t books = config.audio.num_codebooks;
        if (codes.size() != code_values.size()) {
            throw std::runtime_error("Higgs TTS batch step code count mismatch");
        }
        const auto seen = ggml_fp32_to_fp16(0.0F);
        for (int64_t lane = 0; lane < lanes; ++lane) {
            const int64_t at = lengths[static_cast<size_t>(lane)];
            const bool busy = at > 0;
            if (at >= cache_steps) {
                throw std::runtime_error("Higgs TTS batch lane cache exhausted");
            }
            for (int64_t book = 0; book < books; ++book) {
                const size_t i = static_cast<size_t>(lane * books + book);
                const int32_t code = busy ? codes[i] : 0;
                if (code < 0 || code >= config.audio.vocab_size) {
                    throw std::runtime_error("Higgs TTS batch codebook token is outside vocabulary");
                }
                code_values[i] = static_cast<int32_t>(code + book * config.audio.vocab_size);
            }
            position_values[static_cast<size_t>(lane)] = static_cast<int32_t>(at);
            row_values[static_cast<size_t>(lane)] = lane * cache_steps + at;
            if (busy) {
                ggml_backend_tensor_set(mask, &seen,
                                        static_cast<size_t>(lane) * mask->nb[3] + static_cast<size_t>(at) * sizeof(seen),
                                        sizeof(seen));
                ++lengths[static_cast<size_t>(lane)];
            }
        }
        ggml_backend_tensor_set(code_ids, code_values.data(), 0, code_values.size() * sizeof(int32_t));
        ggml_backend_tensor_set(positions, position_values.data(), 0, position_values.size() * sizeof(int32_t));
        ggml_backend_tensor_set(cache_rows, row_values.data(), 0, row_values.size() * sizeof(int64_t));
        if (engine::core::compute_backend_graph(runtime->backend(), graph) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("Higgs TTS batch decode graph compute failed");
        }
        ggml_backend_tensor_get(logits, output.data(), 0, output.size() * sizeof(float));
        return output;
    }

    std::shared_ptr<HiggsQwen3ARRuntime> runtime;
    int64_t lanes = 0;
    int64_t cache_steps = 0;
    std::unique_ptr<ggml_context, GgmlContextDeleter> ctx;
    std::vector<core::TensorValue> keys;
    std::vector<core::TensorValue> values;
    ggml_tensor * code_ids = nullptr;
    ggml_tensor * positions = nullptr;
    ggml_tensor * cache_rows = nullptr;
    ggml_tensor * mask = nullptr;
    ggml_tensor * logits = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    std::vector<int64_t> lengths;  // 0 for an idle lane
    std::vector<int32_t> code_values;
    std::vector<int32_t> position_values;
    std::vector<int64_t> row_values;
    std::vector<ggml_fp16_t> mask_row;
    std::vector<float> output;
};

HiggsQwen3BatchDecodeGraph::HiggsQwen3BatchDecodeGraph(
    std::shared_ptr<HiggsQwen3ARRuntime> runtime, int64_t lanes, int64_t cache_steps, size_t graph_arena_bytes)
    : impl_(std::make_unique<Impl>(std::move(runtime), lanes, cache_steps, graph_arena_bytes)) {}
HiggsQwen3BatchDecodeGraph::~HiggsQwen3BatchDecodeGraph() = default;
int64_t HiggsQwen3BatchDecodeGraph::lanes() const { return impl_->lanes; }
int64_t HiggsQwen3BatchDecodeGraph::cache_steps() const { return impl_->cache_steps; }
void HiggsQwen3BatchDecodeGraph::load_lane(int64_t lane, const HiggsQwen3KVCache & source) { impl_->load_lane(lane, source); }
void HiggsQwen3BatchDecodeGraph::load_lanes(const HiggsQwen3BatchDecodeGraph & source) { impl_->load_lanes(*source.impl_); }
void HiggsQwen3BatchDecodeGraph::clear_lane(int64_t lane) { impl_->set_length(lane, 0); }
int64_t HiggsQwen3BatchDecodeGraph::used_steps() const {
    return *std::max_element(impl_->lengths.begin(), impl_->lengths.end());
}
const std::vector<float> & HiggsQwen3BatchDecodeGraph::step(const std::vector<int32_t> & codes) { return impl_->step(codes); }

}  // namespace engine::models::higgs_audio_tts
