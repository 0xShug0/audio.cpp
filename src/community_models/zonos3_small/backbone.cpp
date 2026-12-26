#include "engine/community_models/zonos3_small/backbone.h"

#include "engine/framework/core/backend.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/graph_workspace.h"
#include "engine/framework/debug/trace.h"
#include "engine/framework/modules/feed_forward_modules.h"
#include "engine/framework/modules/gated_delta_net_module.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/positional_modules.h"
#include "engine/framework/modules/weight_binding.h"
#include "engine/framework/moe_engine/moe_prepared_graph.h"

#include <ggml-backend.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

namespace engine::models::zonos3::small {
namespace {

constexpr int kPrefillChunk = 256;
constexpr int kGraphNodes = 16384;
constexpr size_t kMaxPrefillBytes = 160u * 1024u * 1024u;

using core::TensorValue;

struct LayerWeights {
    bool gdn = false;
    bool moe = false;
    modules::NormWeights attn_norm, ffn_norm;
    modules::LinearWeights attn_in, wo;  // global attention: attn_in rows q | k | v | gate
    TensorValue attn_temp;
    modules::GatedDeltaNetWeights gdn_weights;
    modules::GatedFeedForwardWeights ffn;  // dense SwiGLU
    modules::LinearWeights latent_down, latent_up;
    moe::LayerId expert;
    int state_index = -1;  // index into the KV caches (global layers) or GDN states
};

// Scoped to one backbone and one state allocation. The CPU buffer holds KV, GDN (including convolution
// history) and the AttnRes bank. Expert weights and sampling state are independent of this snapshot.
struct PrefillSnapshot {
    std::vector<int32_t> ids;
    std::vector<float> overrides;
    std::vector<uint8_t> mask;
    std::vector<float> logits;
    std::vector<uint8_t> state;

    bool matches(const int32_t * rows, int n, const float * voice, const uint8_t * override_mask) const {
        // The row widths are fixed by the model. Compare the actual compressor output bit for bit.
        return mask.size() == static_cast<size_t>(n) &&
               std::memcmp(ids.data(), rows, ids.size() * sizeof(int32_t)) == 0 &&
               std::memcmp(mask.data(), override_mask, mask.size()) == 0 &&
               std::memcmp(overrides.data(), voice, overrides.size() * sizeof(float)) == 0;
    }
};

// Persistent graph inputs; one set per prepared graph.
struct GraphInputs {
    ggml_tensor * ids = nullptr;        // I32 [N, context_codebooks + 1], column-major: embedded audio columns, text
    ggml_tensor * pos = nullptr;        // I32 [N]
    ggml_tensor * kv_rows = nullptr;    // I32 [n_head_kv * N]
    ggml_tensor * mask = nullptr;       // F16 [capacity, N]
    ggml_tensor * keep = nullptr;       // F32 [1, N]: 0 on override rows, 1 elsewhere
    ggml_tensor * overrides = nullptr;  // F32 [n_embd, N]: the override rows, zeros elsewhere
};

ggml_tensor * mul_mat_f32(ggml_context * g, ggml_tensor * a, ggml_tensor * b) {
    auto * out = ggml_mul_mat(g, a, b);
    ggml_mul_mat_set_prec(out, GGML_PREC_F32);
    return out;
}

}  // namespace

class Backbone::Impl {
public:
    Impl(std::shared_ptr<const Assets> assets, core::ExecutionContext & execution,
         BackboneOptions options)
        : assets_(std::move(assets)), hp_(assets_->hparams), execution_(execution), options_(std::move(options)) {
        load_weights();
    }

    ~Impl() {
        graphs_.clear();
        offload_.clear();
    }

    void begin(int capacity_rows) {
        if (capacity_rows <= 0 || capacity_rows > hp_.n_ctx_train) {
            throw std::runtime_error("zonos3_small: backbone capacity must be 1.." + std::to_string(hp_.n_ctx_train));
        }
        const int capacity = std::min(hp_.n_ctx_train, (capacity_rows + kPrefillChunk - 1) / kPrefillChunk * kPrefillChunk);
        if (capacity > capacity_) {
            graphs_.clear();
            offload_.clear();
            prefill_.reset();
            state_buffer_.reset();
            state_context_.reset();
            capacity_ = capacity;
            allocate_state();
        }
        ggml_backend_buffer_clear(state_buffer_.get(), 0);
        position_ = 0;
        resources_->begin_generation();
    }

    void feed(const int32_t * rows, int n, const float * overrides, const uint8_t * override_mask, Head head,
              std::vector<float> & logits) {
        if (!state_buffer_) throw std::runtime_error("zonos3_small: begin() must precede feed()");
        if (rows == nullptr || n <= 0) throw std::runtime_error("zonos3_small: feed needs at least one row");
        if (n > capacity_ - position_) throw std::runtime_error("zonos3_small: backbone capacity exceeded");
        if (override_mask != nullptr && overrides == nullptr) {
            throw std::runtime_error("zonos3_small: an override mask needs override rows");
        }
        const int width = hp_.n_codebooks + 1;
        for (int r = 0; r < n; ++r) {
            const int32_t * row = rows + static_cast<size_t>(r) * width;
            for (int c = 0; c < hp_.context_codebooks; ++c) {
                if (row[c] < 0 || row[c] >= hp_.audio_vocab) throw std::runtime_error("zonos3_small: audio id out of range");
            }
            if (row[hp_.n_codebooks] < 0 || row[hp_.n_codebooks] > hp_.text_vocab) {
                throw std::runtime_error("zonos3_small: text id out of range");
            }
        }
        uint8_t * state = nullptr;
        if (options_.reuse_prefill && position_ == 0 && head == Head::Audio && override_mask) {
            state = snapshot_storage(n);
            const bool hit = state && prefill_ && prefill_->matches(rows, n, overrides, override_mask);
            debug::timing_log_scalar("zonos3_small.prefill_reused", hit);
            if (hit) {
                logits = prefill_->logits;
                std::memcpy(state, prefill_->state.data(), prefill_->state.size());
                position_ = n;
                return;
            }
        }
        for (int start = 0; start < n; start += kPrefillChunk) {
            const int T = std::min(kPrefillChunk, n - start);
            const auto chunk_head = start + T == n ? head : Head::None;
            const int32_t * chunk = rows + static_cast<size_t>(start) * width;
            const float * chunk_overrides = override_mask ? overrides + static_cast<size_t>(start) * hp_.n_embd : nullptr;
            const uint8_t * chunk_mask = override_mask ? override_mask + start : nullptr;
            ggml_tensor * out = nullptr;
            if (resources_->staged() && T > 1) {
                auto & graph = offload_graph(T, chunk_head);
                set_inputs(graph.inputs, T, chunk, chunk_overrides, chunk_mask);
                graph.prepared->compute(graph.sequence);
                out = graph.logits;
            } else {
                auto & graph = forward_graph(T, chunk_head);
                set_inputs(graph.inputs, T, chunk, chunk_overrides, chunk_mask);
                graph.prepared->compute();
                out = graph.logits;
            }
            position_ += T;
            if (out) {
                logits.resize(static_cast<size_t>(ggml_nelements(out)));
                ggml_backend_tensor_get(out, logits.data(), 0, logits.size() * sizeof(float));
            }
        }
        if (state) {
            // Release the previous entry first to avoid holding two state copies on a miss.
            try {
                auto & saved = prefill_.emplace();
                saved.ids.assign(rows, rows + static_cast<size_t>(n) * width);
                saved.overrides.assign(overrides, overrides + static_cast<size_t>(n) * hp_.n_embd);
                saved.mask.assign(override_mask, override_mask + n);
                saved.logits = logits;
                saved.state.assign(state, state + ggml_backend_buffer_get_size(state_buffer_.get()));
            } catch (const std::bad_alloc &) {
                // The completed prefill is still usable without a snapshot.
                prefill_.reset();
            }
        }
    }

    int position() const { return position_; }
    int capacity() const { return capacity_; }

private:
    uint8_t * snapshot_storage(int n) const {
        auto * buffer = state_buffer_.get();
        if (n <= 1 || n > kPrefillChunk || capacity_ > 1024 || execution_.backend_type() != core::BackendType::Cpu ||
            ggml_backend_buffer_get_type(buffer) != ggml_backend_cpu_buffer_type()) return nullptr;
        const size_t row_bytes = (hp_.n_codebooks + 1) * sizeof(int32_t) + hp_.n_embd * sizeof(float) + sizeof(uint8_t);
        const size_t logits_bytes = static_cast<size_t>(hp_.n_codebooks) * hp_.audio_vocab * sizeof(float);
        const size_t state_bytes = ggml_backend_buffer_get_size(buffer);
        if (state_bytes > kMaxPrefillBytes || n * row_bytes + logits_bytes > kMaxPrefillBytes - state_bytes) return nullptr;
        return static_cast<uint8_t *>(ggml_backend_buffer_get_base(buffer));
    }

    struct ForwardGraph {
        std::unique_ptr<moe::MoePreparedGraph> prepared;
        int rows = 0;
        Head head = Head::None;
        GraphInputs inputs;
        ggml_tensor * logits = nullptr;
    };

    // Expert-cache prefill: a 256-row chunk routes more experts than the per-layer cache holds, so every MoE layer
    // runs through the engine between per-layer graphs. The running residual and the AttnRes bank cross graph
    // boundaries through persistent tensors.
    struct OffloadGraph {
        int rows = 0;
        Head head = Head::None;
        GraphInputs inputs;
        std::shared_ptr<core::GraphWorkspace> workspace;
        std::unique_ptr<moe::MoePreparedGraph> prepared;
        moe::MoePreparedGraph::SequenceId sequence{0};
        ggml_tensor * logits = nullptr;
    };

    // Block AttnRes. A completed block entry enters the bank once: it is stored transposed (sources[i, :, row]) so a
    // mix over the bank is one batched matmul, and scored against every query (scores[:, i, row]). The partial source
    // of a site is scored against that site's query only. Bank writes chain through ggml_set_inplace results, so every
    // later read of the bank in the same graph depends on them; the bank storage persists across graphs.
    class Bank {
    public:
        Bank(const Impl & model, ggml_context * g, int rows) : m_(model), g_(g), rows_(rows) { restart(); }

        // Reads and writes of a new graph start from the persistent storage.
        void restart() {
            sources_ = ggml_view_3d(g_, m_.bank_sources_, m_.bank_sources_->ne[0], m_.hp_.n_embd, rows_,
                                    m_.bank_sources_->nb[1], m_.bank_sources_->nb[2], 0);
            scores_ = ggml_view_3d(g_, m_.bank_scores_, m_.queries(), m_.bank_scores_->ne[1], rows_,
                                   m_.bank_scores_->nb[1], m_.bank_scores_->nb[2], 0);
        }

        void append(ggml_cgraph * graph, ggml_tensor * entry) {
            const int D = m_.hp_.n_embd;
            auto * sc = mul_mat_f32(g_, m_.attnres_q_.tensor, ggml_rms_norm(g_, entry, m_.hp_.rms_eps));  // [Q, rows]
            scores_ = ggml_set_inplace(g_, scores_, ggml_reshape_3d(g_, sc, m_.queries(), 1, rows_), scores_->nb[1],
                                       scores_->nb[2], scores_->nb[3], static_cast<size_t>(count_) * scores_->nb[1]);
            // The entry goes in as D * rows single elements along dim 3, one embedding stride apart (a bank row spans D
            // of them). As [1, D, rows], CUDA's copy would take a transposed path that ignores the slot's strides.
            auto * flat = ggml_reshape_4d(g_, entry, 1, 1, 1, static_cast<int64_t>(D) * rows_);
            sources_ = ggml_set_inplace(g_, sources_, flat, sources_->nb[1], sources_->nb[1], sources_->nb[1],
                                        static_cast<size_t>(count_) * sizeof(float));
            ggml_build_forward_expand(graph, scores_);
            ggml_build_forward_expand(graph, sources_);
            ++count_;
        }

        // softmax over [partial, bank...] of the source scores under query qi, then the weighted sum of the sources.
        ggml_tensor * mix(ggml_tensor * partial, int qi) const {
            if (count_ == 0) return partial;
            const int D = m_.hp_.n_embd;
            auto * table = m_.attnres_q_.tensor;
            auto * query = ggml_view_2d(g_, table, D, 1, table->nb[1], static_cast<size_t>(qi) * table->nb[1]);
            auto * own = mul_mat_f32(g_, query, ggml_rms_norm(g_, partial, m_.hp_.rms_eps));  // [1, rows]
            auto * bank = ggml_view_3d(g_, scores_, 1, count_, rows_, scores_->nb[1], scores_->nb[2],
                                       static_cast<size_t>(qi) * sizeof(float));
            bank = ggml_reshape_2d(g_, ggml_cont(g_, bank), count_, rows_);
            auto * weights = ggml_soft_max(g_, ggml_concat(g_, own, bank, 0));  // [1 + count, rows]
            auto * own_weight = ggml_cont(g_, ggml_view_2d(g_, weights, 1, rows_, weights->nb[1], 0));
            // Contiguous: CUDA's vector matmul reads src1 in float pairs and needs an even, aligned row stride.
            auto * bank_weights = ggml_cont(
                g_, ggml_view_3d(g_, weights, count_, 1, rows_, weights->nb[1], weights->nb[1], sizeof(float)));
            auto * sources = ggml_view_3d(g_, sources_, count_, D, rows_, sources_->nb[1], sources_->nb[2], 0);
            auto * mixed = ggml_reshape_2d(g_, mul_mat_f32(g_, sources, bank_weights), D, rows_);
            return ggml_add(g_, mixed, ggml_mul(g_, partial, own_weight));
        }

    private:
        const Impl & m_;
        ggml_context * g_;
        int rows_;
        int count_ = 0;
        ggml_tensor * sources_ = nullptr;
        ggml_tensor * scores_ = nullptr;
    };

    int queries() const { return hp_.queries(); }
    int bank_entries() const { return (hp_.n_layer + hp_.attnres_block_layers - 1) / hp_.attnres_block_layers; }
    bool starts_block(int layer) const { return layer % hp_.attnres_block_layers == 0; }
    static TensorValue matrix(ggml_tensor * x) { return core::wrap_tensor(x, core::TensorShape::from_dims({x->ne[1], x->ne[0]})); }

    ggml_tensor * linear(core::ModuleBuildContext & ctx, ggml_tensor * x, const modules::LinearWeights & w) const {
        return modules::LinearModule({w.weight.shape.dims[1], w.weight.shape.dims[0], w.bias.has_value(), GGML_PREC_F32})
            .build(ctx, matrix(x), w).tensor;
    }

    ggml_tensor * rms_weighted(core::ModuleBuildContext & ctx, ggml_tensor * x, const modules::NormWeights & w) const {
        return modules::RMSNormModule({w.weight->shape.dims[0], hp_.rms_eps, true, false}).build(ctx, matrix(x), w).tensor;
    }

    core::BackendWeightStore & extra_store(ggml_backend_buffer_type_t buffer_type) {
        for (auto & entry : extra_stores_) {
            if (entry.first == buffer_type) return *entry.second;
        }
        extra_stores_.emplace_back(buffer_type, std::make_unique<core::BackendWeightStore>(
            execution_.backend(), execution_.backend_type(),
            std::string("zonos3_small.backbone.") + ggml_backend_buft_name(buffer_type), 16 * 1024 * 1024, buffer_type));
        return *extra_stores_.back().second;
    }

    // The CPU buffer type whose MUL_MAT_ID kernels take every expert bank, or null.
    ggml_backend_buffer_type_t expert_buffer_type() const {
        const auto & source = *assets_->backbone;
        for (auto * buffer_type : extra_buffer_types_) {
            bool supported = true;
            for (int layer = hp_.moe_start_layer; layer < hp_.n_layer && supported; ++layer) {
                for (const auto * projection : {"ffn_up_exps.weight", "ffn_gate_exps.weight", "ffn_down_exps.weight"}) {
                    const auto & metadata = source.require_metadata("blk." + std::to_string(layer) + "." + projection);
                    const auto type = assets::ggml_type_for_tensor_storage(assets::tensor_storage_type_for_dtype(metadata.dtype));
                    // Expert banks need MUL_MAT_ID support; the framework's 2-D matmul probe does not establish that
                    // for every CPU buffer type.
                    std::unique_ptr<ggml_context, decltype(&ggml_free)> probe(
                        ggml_init({7 * ggml_tensor_overhead(), nullptr, true}), ggml_free);
                    if (!probe) throw std::runtime_error("zonos3_small: cannot allocate expert buffer probe metadata");
                    auto * bank = ggml_new_tensor_3d(probe.get(), type, metadata.shape.at(2), metadata.shape.at(1),
                                                     metadata.shape.at(0));
                    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
                        ggml_backend_buft_alloc_buffer(buffer_type, 0), ggml_backend_buffer_free);
                    bank->buffer = buffer.get();
                    for (const int rows : {1, kPrefillChunk}) {
                        auto * input = ggml_new_tensor_3d(probe.get(), GGML_TYPE_F32, bank->ne[0], 1, rows);
                        auto * ids = ggml_new_tensor_2d(probe.get(), GGML_TYPE_I32, hp_.n_expert_used, rows);
                        if (!ggml_backend_dev_supports_op(ggml_backend_get_device(execution_.backend()),
                                                          ggml_mul_mat_id(probe.get(), bank, input, ids))) {
                            supported = false;
                            break;
                        }
                    }
                    if (!supported) break;
                }
            }
            if (supported) return buffer_type;
        }
        return nullptr;
    }

    void load_weights() {
        const auto & source = *assets_->backbone;
        const int D = hp_.n_embd;
        const int hd = hp_.head_dim;
        const int kd = hp_.gdn_k_heads * hp_.gdn_head_dim;
        const int vd = hp_.gdn_v_heads * hp_.gdn_head_dim;
        if (options_.moe.pin_host_weights && options_.moe.residency != moe::Residency::Staged) {
            throw std::runtime_error("zonos3_small: pinned experts require disk experts");
        }
        if (options_.moe.residency == moe::Residency::Staged &&
            (options_.moe.cache_slots < 2 * hp_.n_expert_used || options_.moe.cache_slots > hp_.n_expert)) {
            throw std::runtime_error("zonos3_small: expert_cache_size must be between " +
                                     std::to_string(2 * hp_.n_expert_used) + " and " + std::to_string(hp_.n_expert));
        }
        store_ = std::make_unique<core::BackendWeightStore>(execution_.backend(), execution_.backend_type(),
                                                            "zonos3_small.backbone.weights", 16 * 1024 * 1024);
        extra_buffer_types_ = core::cpu_extra_buffer_types(execution_.backend());
        core::BackendWeightStore * expert_weights = store_.get();
        if (options_.moe.residency == moe::Residency::Resident && options_.repack_experts) {
            if (auto * buffer_type = expert_buffer_type()) expert_weights = &extra_store(buffer_type);
        }
        resources_ = std::make_unique<moe::MoeEngine>(execution_, *expert_weights, source, options_.moe,
                                                      "zonos3_small.backbone.experts", 16 * 1024 * 1024);
        auto native = [&](const std::string & name, std::vector<int64_t> shape) {
            consumed_.insert(name);
            return store_->load_tensor(source, name, assets::TensorStorageType::Native, shape);
        };
        auto f32 = [&](const std::string & name, std::vector<int64_t> shape) {
            consumed_.insert(name);
            return store_->load_f32_tensor(source, name, shape);
        };
        auto norm = [&](const std::string & prefix, int64_t size) {
            consumed_.insert(prefix + ".weight");
            return modules::binding::norm_weight_from_source(*store_, source, prefix, size);
        };
        // Quantized projection weights live in the CPU backend's repacked buffers when it has kernels for them.
        auto projection = [&](const std::string & prefix, int64_t out, int64_t in) {
            const auto name = prefix + ".weight";
            consumed_.insert(name);
            const ggml_type type = assets::ggml_type_for_tensor_storage(
                assets::tensor_storage_type_for_dtype(source.require_metadata(name).dtype));
            core::BackendWeightStore * store = store_.get();
            if (ggml_is_quantized(type)) {
                for (auto * buffer_type : extra_buffer_types_) {
                    if (core::buffer_type_supports_matmul_weight(execution_.backend(), buffer_type, type, in, out)) {
                        store = &extra_store(buffer_type);
                        break;
                    }
                }
            }
            return modules::binding::linear_from_source(*store, source, prefix, assets::TensorStorageType::Native, out, in, false);
        };
        for (int c = 0; c < hp_.context_codebooks; ++c) {
            audio_embd_.push_back(native("audio_embd." + std::to_string(c) + ".weight", {hp_.audio_vocab, D}));
        }
        text_embd_ = native("text_embd.weight", {hp_.text_vocab + 1, D});
        attnres_q_ = f32("attnres_q.weight", {queries(), D});
        output_norm_ = norm("output_norm", D);
        output_audio_ = projection("output", static_cast<int64_t>(hp_.audio_vocab) * hp_.n_codebooks, D);
        output_text_ = projection("output_text", hp_.text_vocab, D);
        int attention_layers = 0;
        int gdn_layers = 0;
        for (int layer = 0; layer < hp_.n_layer; ++layer) {
            const std::string p = "blk." + std::to_string(layer) + ".";
            LayerWeights w;
            w.attn_norm = norm(p + "attn_norm", D);
            w.ffn_norm = norm(p + "ffn_norm", D);
            w.gdn = hp_.is_gdn(layer);
            w.moe = hp_.is_moe(layer);
            if (w.gdn) {
                w.state_index = gdn_layers++;
                auto & gdn = w.gdn_weights;
                gdn.in_proj = projection(p + "gdn_in", 2 * kd + 2 * vd + 2 * hp_.gdn_v_heads, D);
                gdn.conv_weight = f32(p + "gdn_conv.weight", {2 * kd + vd, hp_.gdn_conv_kernel});
                gdn.norm = norm(p + "gdn_norm", hp_.gdn_head_dim);
                gdn.a_log = f32(p + "gdn_A_log", {hp_.gdn_v_heads});
                gdn.dt_bias = f32(p + "gdn_dt_bias", {hp_.gdn_v_heads});
                gdn.out_proj = projection(p + "attn_output", D, vd);
            } else {
                w.state_index = attention_layers++;
                w.attn_in = projection(p + "attn_in", hd * (hp_.n_head + 2 * hp_.n_head_kv) + hp_.n_head, D);
                w.attn_temp = f32(p + "attn_temp", {hp_.n_head});
                w.wo = projection(p + "attn_output", D, hd * hp_.n_head);
            }
            if (!w.moe) {
                w.ffn.up_proj = projection(p + "ffn_up", hp_.n_ff, D);
                w.ffn.gate_proj = projection(p + "ffn_gate", hp_.n_ff, D);
                w.ffn.down_proj = projection(p + "ffn_down", D, hp_.n_ff);
            } else {
                const int64_t experts = hp_.n_expert;
                const int64_t hidden = hp_.expert_ff;
                const int64_t latent = hp_.expert_latent;
                const std::vector<std::string> names{p + "ffn_up_exps.weight", p + "ffn_gate_exps.weight",
                                                     p + "ffn_down_exps.weight"};
                const std::vector<std::vector<int64_t>> shapes{{experts, hidden, latent}, {experts, hidden, latent},
                                                               {experts, latent, hidden}};
                moe::LayerBindings bindings;
                for (size_t i = 0; i < names.size(); ++i) {
                    consumed_.insert(names[i]);
                    bindings.experts.push_back({names[i], names[i], shapes[i], assets::TensorStorageType::Native});
                }
                bindings.experts[0].role = moe::ProjectionRole::Up;
                bindings.experts[1].role = moe::ProjectionRole::Gate;
                bindings.experts[2].role = moe::ProjectionRole::Down;
                w.latent_down = projection(p + "ffn_latent_down", latent, D);
                w.latent_up = projection(p + "ffn_latent_up", D, latent);
                bindings.router = f32(p + "router.weight", {experts, D});
                consumed_.insert(p + "router_bias");
                auto bias = source.require_f32(p + "router_bias", {experts});
                for (auto & value : bias) value = -value;  // routing ranks logits - router_bias
                bindings.selection_bias = store_->make_f32(core::TensorShape::from_dims({experts}), std::move(bias));
                moe::LayerMath math;
                math.routing.experts = experts;
                math.routing.selected = hp_.n_expert_used;
                math.routing.scoring = moe::Scoring::SelectedSoftmax;
                math.routing.normalization = moe::Normalization::None;
                math.routing.precision = GGML_PREC_F32;
                math.routing.contiguous_ids = resources_->staged();
                w.expert = resources_->register_layer(std::move(bindings), math);
            }
            layers_.push_back(std::move(w));
        }
        attention_layers_ = attention_layers;
        gdn_layers_ = gdn_layers;
        for (const auto & tensor : source.tensors()) {
            if (!consumed_.count(tensor.name)) {
                throw std::runtime_error("zonos3_small: backbone GGUF: unmapped tensor '" + tensor.name + "'");
            }
        }
        store_->upload();
        for (auto & extra : extra_stores_) extra.second->upload();
        resources_->finalize_weights();
        assets_->backbone->release_storage();
        if (resources_->staged()) {
            const auto stats = resources_->statistics();
            debug::timing_log_scalar("zonos3_small.expert_cache_mb", stats.buffer_bytes / (1024.0 * 1024.0));
            debug::timing_log_scalar("zonos3_small.host_experts_mb", stats.host_buffer_bytes / (1024.0 * 1024.0));
        }
    }

    // KV caches and GDN states for capacity_ rows, plus the AttnRes bank of one prefill chunk.
    void allocate_state() {
        const size_t tensors = static_cast<size_t>(2 * attention_layers_ + 2 * gdn_layers_ + 2);
        state_context_.reset(ggml_init({tensors * ggml_tensor_overhead(), nullptr, true}));
        if (!state_context_) throw std::runtime_error("zonos3_small: cannot allocate backbone state metadata");
        auto * g = state_context_.get();
        const int S = hp_.gdn_head_dim;
        const int channels = (2 * hp_.gdn_k_heads + hp_.gdn_v_heads) * S;
        keys_.clear();
        values_.clear();
        gdn_states_.clear();
        gdn_history_.clear();
        for (int i = 0; i < attention_layers_; ++i) {
            keys_.push_back(ggml_new_tensor_3d(g, GGML_TYPE_F32, hp_.head_dim, capacity_, hp_.n_head_kv));
            values_.push_back(ggml_new_tensor_3d(g, GGML_TYPE_F32, hp_.head_dim, capacity_, hp_.n_head_kv));
        }
        for (int i = 0; i < gdn_layers_; ++i) {
            gdn_states_.push_back(ggml_new_tensor_3d(g, GGML_TYPE_F32, static_cast<int64_t>(S) * S * hp_.gdn_v_heads, 1, 1));
            gdn_history_.push_back(ggml_new_tensor_3d(g, GGML_TYPE_F32, hp_.gdn_conv_kernel - 1, channels, 1));
        }
        bank_sources_ = ggml_new_tensor_3d(g, GGML_TYPE_F32, bank_entries(), hp_.n_embd, kPrefillChunk);
        bank_scores_ = ggml_new_tensor_3d(g, GGML_TYPE_F32, queries(), bank_entries(), kPrefillChunk);
        state_buffer_.reset(ggml_backend_alloc_ctx_tensors(g, execution_.backend()));
        if (!state_buffer_) throw std::runtime_error("zonos3_small: cannot allocate backbone state");
        debug::timing_log_scalar("zonos3_small.state_mb", ggml_backend_buffer_get_size(state_buffer_.get()) / (1024.0 * 1024.0));
    }

    GraphInputs make_inputs(moe::MoePreparedGraph & prepared, int rows) const {
        auto * g = prepared.persistent_build_context().ggml;
        GraphInputs in;
        in.ids = ggml_new_tensor_2d(g, GGML_TYPE_I32, rows, hp_.context_codebooks + 1);
        in.pos = ggml_new_tensor_1d(g, GGML_TYPE_I32, rows);
        in.kv_rows = ggml_new_tensor_1d(g, GGML_TYPE_I32, static_cast<int64_t>(hp_.n_head_kv) * rows);
        in.mask = ggml_new_tensor_4d(g, GGML_TYPE_F16, capacity_, rows, 1, 1);
        in.keep = ggml_new_tensor_2d(g, GGML_TYPE_F32, 1, rows);
        in.overrides = ggml_new_tensor_2d(g, GGML_TYPE_F32, hp_.n_embd, rows);
        for (auto * t : {in.ids, in.pos, in.kv_rows, in.mask, in.keep, in.overrides}) ggml_set_input(t);
        return in;
    }

    // Embedding sum of the context codebooks and the text column, override rows, weightless embedding norm.
    ggml_tensor * embed(core::ModuleBuildContext & ctx, const GraphInputs & in, int rows) const {
        auto * g = ctx.ggml;
        ggml_tensor * emb = nullptr;
        for (int c = 0; c <= hp_.context_codebooks; ++c) {
            auto * ids = ggml_view_1d(g, in.ids, rows, static_cast<size_t>(c) * in.ids->nb[1]);
            ids = core::ensure_backend_addressable_layout(
                ctx, core::wrap_tensor(ids, core::TensorShape::from_dims({rows}), GGML_TYPE_I32)).tensor;
            const auto & table = c < hp_.context_codebooks ? audio_embd_[static_cast<size_t>(c)] : text_embd_;
            auto * e = ggml_get_rows(g, table.tensor, ids);
            emb = emb ? ggml_add(g, emb, e) : e;
        }
        emb = ggml_add(g, ggml_mul(g, emb, in.keep), in.overrides);
        return ggml_rms_norm(g, emb, hp_.rms_eps);
    }

    ggml_tensor * attention(core::ModuleBuildContext & ctx, ggml_cgraph * graph, const LayerWeights & w, ggml_tensor * x,
                            const GraphInputs & in, int T) const {
        auto * g = ctx.ggml;
        const int hd = hp_.head_dim;
        const int nh = hp_.n_head;
        const int nkv = hp_.n_head_kv;
        const size_t f = sizeof(float);
        auto * raw = linear(ctx, x, w.attn_in);  // rows q | k | v | gate
        auto * q = ggml_view_3d(g, raw, hd, nh, T, hd * f, raw->nb[1], 0);
        auto * k = ggml_view_3d(g, raw, hd, nkv, T, hd * f, raw->nb[1], static_cast<size_t>(nh * hd) * f);
        auto * v = ggml_view_3d(g, raw, hd, nkv, T, hd * f, raw->nb[1], static_cast<size_t>((nh + nkv) * hd) * f);
        auto * gate = ggml_view_2d(g, raw, nh, T, raw->nb[1], static_cast<size_t>((nh + 2 * nkv) * hd) * f);
        gate = ggml_sigmoid(g, ggml_cont(g, gate));
        q = ggml_mul(g, ggml_rms_norm(g, q, hp_.qk_norm_eps), ggml_reshape_3d(g, w.attn_temp.tensor, 1, nh, 1));
        k = ggml_rms_norm(g, k, hp_.qk_norm_eps);
        const modules::RoPEModule rope({hd, GGML_ROPE_TYPE_NORMAL, hp_.rope_freq_base});
        const auto positions = core::wrap_tensor(in.pos, core::TensorShape::from_dims({T}), GGML_TYPE_I32);
        q = rope.build(ctx, core::wrap_tensor(q, core::TensorShape::from_dims({1, T, nh, hd})), positions).tensor;
        k = rope.build(ctx, core::wrap_tensor(k, core::TensorShape::from_dims({1, T, nkv, hd})), positions).tensor;
        auto * kc = keys_[static_cast<size_t>(w.state_index)];
        auto * vc = values_[static_cast<size_t>(w.state_index)];
        const int64_t cache_rows = static_cast<int64_t>(capacity_) * nkv;
        // The attention views hang off the set_rows results, so ggml orders the reads after the writes.
        auto * kset = ggml_set_rows(g, ggml_reshape_2d(g, kc, hd, cache_rows), ggml_reshape_2d(g, k, hd, nkv * T), in.kv_rows);
        auto * vset = ggml_set_rows(g, ggml_reshape_2d(g, vc, hd, cache_rows),
                                    ggml_reshape_2d(g, ggml_cont(g, v), hd, nkv * T), in.kv_rows);
        // A head-less feed may not read this layer's output; its cache writes still count.
        ggml_build_forward_expand(graph, kset);
        ggml_build_forward_expand(graph, vset);
        auto * k3 = ggml_view_3d(g, kset, hd, capacity_, nkv, kc->nb[1], kc->nb[2], 0);
        auto * v3 = ggml_view_3d(g, vset, hd, capacity_, nkv, vc->nb[1], vc->nb[2], 0);
        auto * q3 = ggml_cont(g, ggml_permute(g, ggml_reshape_3d(g, q, hd, nh, T), 0, 2, 1, 3));  // [hd, T, nh]
        auto * scores = mul_mat_f32(g, k3, q3);                                                  // [cap, T, nh]
        scores = ggml_soft_max_ext(g, scores, in.mask, 1.0f / std::sqrt(static_cast<float>(hd)), 0.0f);
        auto * vt = ggml_cont(g, ggml_permute(g, v3, 1, 0, 2, 3));                               // [cap, hd, nkv]
        auto * out = mul_mat_f32(g, vt, scores);                                                 // [hd, T, nh]
        out = ggml_reshape_3d(g, ggml_cont(g, ggml_permute(g, out, 0, 2, 1, 3)), hd, nh, T);
        out = ggml_mul(g, out, ggml_reshape_3d(g, gate, 1, nh, T));
        return linear(ctx, ggml_reshape_2d(g, out, hd * nh, T), w.wo);
    }

    ggml_tensor * gated_delta_net(core::ModuleBuildContext & ctx, ggml_cgraph * graph, const LayerWeights & w,
                                  ggml_tensor * x, int T) const {
        auto * g = ctx.ggml;
        const int S = hp_.gdn_head_dim;
        const int R = hp_.gdn_conv_kernel - 1;
        const int channels = (2 * hp_.gdn_k_heads + hp_.gdn_v_heads) * S;
        auto * history = gdn_history_[static_cast<size_t>(w.state_index)];
        auto * state = gdn_states_[static_cast<size_t>(w.state_index)];
        modules::GatedDeltaNetConfig config;
        config.hidden_size = hp_.n_embd;
        config.key_head_dim = config.value_head_dim = S;
        config.key_heads = hp_.gdn_k_heads;
        config.value_heads = hp_.gdn_v_heads;
        config.conv_kernel = hp_.gdn_conv_kernel;
        config.norm_epsilon = hp_.rms_eps;
        config.qk_norm = modules::GatedDeltaNetQkNorm::SumSquares;
        config.qk_epsilon = hp_.qk_norm_eps;
        config.projection_precision = GGML_PREC_F32;
        config.value_head_order = modules::GatedDeltaNetValueHeadOrder::Grouped;
        const auto output = modules::GatedDeltaNetModule(config).build(ctx,
            core::wrap_tensor(ggml_reshape_3d(g, x, hp_.n_embd, T, 1), core::TensorShape::from_dims({1, T, hp_.n_embd})),
            core::wrap_tensor(state, core::TensorShape::from_dims({1, 1, state->ne[0]})), w.gdn_weights,
            core::wrap_tensor(history, core::TensorShape::from_dims({1, channels, R})));
        ggml_build_forward_expand(graph, ggml_cpy(g, output.next_recurrent_state.tensor, state));
        ggml_build_forward_expand(graph, ggml_cpy(g, output.next_conv_tail.tensor, history));
        return ggml_reshape_2d(g, output.output.tensor, hp_.n_embd, T);
    }

    ggml_tensor * dense_ffn(core::ModuleBuildContext & ctx, const LayerWeights & w, ggml_tensor * x) const {
        modules::GatedFeedForwardConfig config;
        config.hidden_size = hp_.n_embd;
        config.intermediate_size = hp_.n_ff;
        config.use_bias = false;
        config.activation = modules::GatedFeedForwardActivation::Silu;
        config.projection_precision = GGML_PREC_F32;
        return modules::GatedFeedForwardModule(config).build(ctx, matrix(x), w.ffn).tensor;
    }

    // Router logits over the weightless RMS norm of the FFN input, expert ids from logits - router_bias.
    moe::Routing route(core::ModuleBuildContext & ctx, const LayerWeights & w, ggml_tensor * input) const {
        return resources_->route(ctx, w.expert, ggml_rms_norm(ctx.ggml, input, hp_.rms_eps));
    }

    ggml_tensor * moe(moe::MoePreparedGraph & graph, core::ModuleBuildContext & ctx, ggml_tensor * input,
                      const LayerWeights & w) {
        const auto routing = route(ctx, w, input);
        auto * latent = linear(ctx, input, w.latent_down);
        auto * routed = resources_->build(graph, w.expert, latent, &routing);
        return linear(ctx, routed, w.latent_up);
    }

    // output_norm, the requested head on the last row and the logit softcap.
    ggml_tensor * head_logits(core::ModuleBuildContext & ctx, ggml_tensor * mixed, int rows, Head head) const {
        auto * g = ctx.ggml;
        auto * last = rows == 1 ? mixed
            : ggml_view_2d(g, mixed, hp_.n_embd, 1, mixed->nb[1], static_cast<size_t>(rows - 1) * mixed->nb[1]);
        auto * h = rms_weighted(ctx, last, output_norm_);
        auto * logits = mul_mat_f32(g, (head == Head::Audio ? output_audio_ : output_text_).weight.tensor, h);
        return ggml_scale(g, ggml_tanh(g, ggml_scale(g, logits, 1.0f / hp_.logit_softcap)), hp_.logit_softcap);
    }

    // Graphs other than the full chunk and the single row are tails; keep at most one tail shape.
    template <typename Graph>
    static void drop_other_tails(std::vector<std::unique_ptr<Graph>> & cache, int rows) {
        if (rows == 1 || rows == kPrefillChunk) return;
        cache.erase(std::remove_if(cache.begin(), cache.end(), [&](const auto & graph) {
            return graph->rows != 1 && graph->rows != kPrefillChunk && graph->rows != rows;
        }), cache.end());
    }

    ForwardGraph & forward_graph(int rows, Head head) {
        for (auto & graph : graphs_) {
            if (graph->rows == rows && graph->head == head) return *graph;
        }
        drop_other_tails(graphs_, rows);
        auto out = std::make_unique<ForwardGraph>();
        out->rows = rows;
        out->head = head;
        const size_t metadata = ggml_graph_overhead_custom(kGraphNodes, false) + kGraphNodes * ggml_tensor_overhead();
        out->prepared = std::make_unique<moe::MoePreparedGraph>(execution_, core::PreparedGraphConfig{
            rows == 1 ? "zonos3_small.decode" : "zonos3_small.prefill", metadata, kGraphNodes, 64 * ggml_tensor_overhead()});
        out->inputs = make_inputs(*out->prepared, rows);
        out->prepared->allocate_persistent();
        out->prepared->clear_persistent();
        auto & ctx = out->prepared->build_context();
        auto * g = ctx.ggml;
        auto * graph = out->prepared->graph();
        Bank bank(*this, g, rows);
        auto * x = embed(ctx, out->inputs, rows);
        for (int layer = 0; layer < hp_.n_layer; ++layer) {
            const auto & w = layers_[static_cast<size_t>(layer)];
            auto * input = rms_weighted(ctx, bank.mix(x, 2 * layer), w.attn_norm);
            auto * mixer = w.gdn ? gated_delta_net(ctx, graph, w, input, rows) : attention(ctx, graph, w, input, out->inputs, rows);
            if (head == Head::None && layer + 1 == hp_.n_layer) break;  // only the states matter
            ggml_tensor * partial = mixer;
            if (starts_block(layer)) {
                bank.append(graph, x);
            } else {
                partial = ggml_add(g, x, mixer);
            }
            input = rms_weighted(ctx, bank.mix(partial, 2 * layer + 1), w.ffn_norm);
            x = ggml_add(g, partial, w.moe ? moe(*out->prepared, ctx, input, w) : dense_ffn(ctx, w, input));
        }
        if (head != Head::None) {
            out->logits = head_logits(ctx, bank.mix(x, 2 * hp_.n_layer), rows, head);
            ggml_set_output(out->logits);
            ggml_build_forward_expand(graph, out->logits);
        }
        out->prepared->allocate();
        graphs_.push_back(std::move(out));
        return *graphs_.back();
    }

    OffloadGraph & offload_graph(int rows, Head head) {
        for (auto & graph : offload_) {
            if (graph->rows == rows && graph->head == head) return *graph;
        }
        drop_other_tails(offload_, rows);
        offload_.push_back(build_offload(rows, head));
        return *offload_.back();
    }

    std::unique_ptr<OffloadGraph> build_offload(int T, Head head) {
        auto out = std::make_unique<OffloadGraph>();
        out->rows = T;
        out->head = head;
        const int D = hp_.n_embd;
        const int latent = hp_.expert_latent;
        out->workspace = std::make_shared<core::GraphWorkspace>(execution_.backend());
        const size_t nodes = 2048;
        const size_t graphs = static_cast<size_t>(2 * hp_.n_layer + 2);
        out->prepared = std::make_unique<moe::MoePreparedGraph>(execution_, core::PreparedGraphConfig{
            "zonos3_small.offload_prefill", graphs * (ggml_graph_overhead_custom(nodes, false) + 1024 * ggml_tensor_overhead()),
            nodes, 4 * 1024 * 1024}, out->workspace);
        out->inputs = make_inputs(*out->prepared, T);
        auto * persistent = out->prepared->persistent_build_context().ggml;
        auto * residual = ggml_new_tensor_2d(persistent, GGML_TYPE_F32, D, T);  // x between layers
        auto * partial = ggml_new_tensor_2d(persistent, GGML_TYPE_F32, D, T);   // the FFN residual across an expert call
        out->prepared->allocate_persistent();
        out->prepared->clear_persistent();
        auto & ctx = out->prepared->build_context();
        auto * g = ctx.ggml;
        Bank bank(*this, g, T);
        std::vector<moe::MoePreparedGraph::Step> sequence{size_t{0}};
        ggml_build_forward_expand(out->prepared->graph(0), ggml_cpy(g, embed(ctx, out->inputs, T), residual));
        for (int layer = 0; layer < hp_.n_layer; ++layer) {
            const auto & w = layers_[static_cast<size_t>(layer)];
            const auto id = out->prepared->add_graph("layer_" + std::to_string(layer), nodes);
            auto * graph = out->prepared->graph(id);
            sequence.emplace_back(id);
            bank.restart();
            auto * input = rms_weighted(ctx, bank.mix(residual, 2 * layer), w.attn_norm);
            auto * mixer = w.gdn ? gated_delta_net(ctx, graph, w, input, T) : attention(ctx, graph, w, input, out->inputs, T);
            if (head == Head::None && layer + 1 == hp_.n_layer) break;
            ggml_tensor * hh = mixer;
            if (starts_block(layer)) {
                bank.append(graph, residual);
            } else {
                hh = ggml_add(g, residual, mixer);
            }
            input = rms_weighted(ctx, bank.mix(hh, 2 * layer + 1), w.ffn_norm);
            if (!w.moe) {
                ggml_build_forward_expand(graph, ggml_cpy(g, ggml_add(g, hh, dense_ffn(ctx, w, input)), residual));
                continue;
            }
            ggml_build_forward_expand(graph, ggml_cpy(g, hh, partial));
            const auto routing = route(ctx, w, input);
            auto * down = linear(ctx, input, w.latent_down);
            const auto call = resources_->add_call(w.expert, {T, latent, latent, 32, GGML_TYPE_I32}, out->workspace);
            resources_->build_inputs(call, *out->prepared, id, down, &routing);
            const auto finish = out->prepared->add_graph("finish_" + std::to_string(layer), nodes);
            auto * routed = resources_->build_result(call, *out->prepared);
            auto * x = ggml_add(g, partial, linear(ctx, routed, w.latent_up));
            ggml_build_forward_expand(out->prepared->graph(finish), ggml_cpy(g, x, residual));
            sequence.emplace_back(call);
            sequence.emplace_back(finish);
        }
        if (head != Head::None) {
            const auto final_graph = out->prepared->add_graph("final", nodes);
            bank.restart();
            out->logits = head_logits(ctx, bank.mix(residual, 2 * hp_.n_layer), T, head);
            ggml_set_output(out->logits);
            ggml_build_forward_expand(out->prepared->graph(final_graph), out->logits);
            sequence.emplace_back(final_graph);
        }
        out->sequence = out->prepared->add_sequence(std::move(sequence));
        out->prepared->allocate();
        return out;
    }

    void set_inputs(const GraphInputs & in, int T, const int32_t * rows, const float * overrides, const uint8_t * mask) {
        const int width = hp_.n_codebooks + 1;
        const int C = hp_.context_codebooks;
        const int D = hp_.n_embd;
        const int nkv = hp_.n_head_kv;
        ids_host_.resize(static_cast<size_t>((C + 1) * T));
        positions_host_.resize(static_cast<size_t>(T));
        kv_rows_host_.resize(static_cast<size_t>(nkv * T));
        mask_host_.resize(static_cast<size_t>(capacity_) * static_cast<size_t>(T));
        keep_host_.assign(static_cast<size_t>(T), 1.0f);
        overrides_host_.assign(static_cast<size_t>(D) * static_cast<size_t>(T), 0.0f);
        const auto zero = ggml_fp32_to_fp16(0.0f);
        const auto blocked = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
        for (int t = 0; t < T; ++t) {
            const int32_t * row = rows + static_cast<size_t>(t) * width;
            for (int c = 0; c < C; ++c) ids_host_[static_cast<size_t>(c * T + t)] = row[c];
            ids_host_[static_cast<size_t>(C * T + t)] = row[hp_.n_codebooks];
            const int position = position_ + t;
            positions_host_[static_cast<size_t>(t)] = position;
            for (int h = 0; h < nkv; ++h) kv_rows_host_[static_cast<size_t>(t * nkv + h)] = h * capacity_ + position;
            auto * visible = mask_host_.data() + static_cast<size_t>(t) * static_cast<size_t>(capacity_);
            std::fill(visible, visible + position + 1, zero);
            std::fill(visible + position + 1, visible + capacity_, blocked);
            if (mask && mask[t]) {
                keep_host_[static_cast<size_t>(t)] = 0.0f;
                std::memcpy(overrides_host_.data() + static_cast<size_t>(t) * D, overrides + static_cast<size_t>(t) * D,
                            static_cast<size_t>(D) * sizeof(float));
            }
        }
        ggml_backend_tensor_set(in.ids, ids_host_.data(), 0, ids_host_.size() * sizeof(int32_t));
        ggml_backend_tensor_set(in.pos, positions_host_.data(), 0, positions_host_.size() * sizeof(int32_t));
        ggml_backend_tensor_set(in.kv_rows, kv_rows_host_.data(), 0, kv_rows_host_.size() * sizeof(int32_t));
        ggml_backend_tensor_set(in.mask, mask_host_.data(), 0, mask_host_.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(in.keep, keep_host_.data(), 0, keep_host_.size() * sizeof(float));
        ggml_backend_tensor_set(in.overrides, overrides_host_.data(), 0, overrides_host_.size() * sizeof(float));
    }

    std::shared_ptr<const Assets> assets_;
    const Hparams & hp_;
    core::ExecutionContext & execution_;
    BackboneOptions options_;
    std::unique_ptr<core::BackendWeightStore> store_;
    std::vector<ggml_backend_buffer_type_t> extra_buffer_types_;
    std::vector<std::pair<ggml_backend_buffer_type_t, std::unique_ptr<core::BackendWeightStore>>> extra_stores_;
    std::unique_ptr<moe::MoeEngine> resources_;
    std::set<std::string> consumed_;
    std::vector<TensorValue> audio_embd_;
    TensorValue text_embd_, attnres_q_;
    modules::NormWeights output_norm_;
    modules::LinearWeights output_audio_, output_text_;
    std::vector<LayerWeights> layers_;
    int attention_layers_ = 0;
    int gdn_layers_ = 0;

    std::optional<PrefillSnapshot> prefill_;
    int capacity_ = 0;
    int position_ = 0;
    std::vector<int32_t> ids_host_, positions_host_, kv_rows_host_;
    std::vector<float> keep_host_, overrides_host_;
    std::vector<ggml_fp16_t> mask_host_;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> state_context_{nullptr, ggml_free};
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> state_buffer_{nullptr, ggml_backend_buffer_free};
    std::vector<ggml_tensor *> keys_, values_, gdn_states_, gdn_history_;
    ggml_tensor * bank_sources_ = nullptr;  // F32 [bank entries, n_embd, chunk rows], entries transposed
    ggml_tensor * bank_scores_ = nullptr;   // F32 [queries, bank entries, chunk rows]
    std::vector<std::unique_ptr<ForwardGraph>> graphs_;
    std::vector<std::unique_ptr<OffloadGraph>> offload_;
};

Backbone::Backbone(std::shared_ptr<const Assets> assets, core::ExecutionContext & execution, BackboneOptions options)
    : impl_(std::make_unique<Impl>(std::move(assets), execution, std::move(options))) {}

Backbone::~Backbone() = default;

void Backbone::begin(int capacity_rows) { impl_->begin(capacity_rows); }

void Backbone::feed(const int32_t * rows, int n, const float * overrides, const uint8_t * override_mask, Head head,
                    std::vector<float> & logits) {
    impl_->feed(rows, n, overrides, override_mask, head, logits);
}

int Backbone::position() const { return impl_->position(); }

int Backbone::capacity() const { return impl_->capacity(); }

}  // namespace engine::models::zonos3::small
