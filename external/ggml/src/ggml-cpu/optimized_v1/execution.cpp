#include "execution.h"
#include "kernels.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <vector>

struct ggml_cpu_optimized_plan {
    std::vector<std::unique_ptr<ggml_tensor>> tensors;
    std::vector<const ggml_tensor *> original_tensors;
    std::vector<std::pair<const ggml_tensor *, ggml_tensor>> signatures;
    std::vector<const ggml_tensor *> original_nodes, original_leafs;
    int threads = 0;
    ggml_threadpool_t requested_pool = nullptr;
    bool use_ref = false;
    std::vector<ggml_tensor *> nodes;
    std::vector<ggml_tensor *> leafs;
    std::vector<std::unique_ptr<ggml_optimized_v1::kernel>> kernels;
    ggml_cgraph graph{};
    ggml_cplan cplan{};
    std::vector<uint8_t> work;
    std::vector<ggml_bf16_t> bf16_inputs;
    std::vector<float> rounded_inputs, bias_snapshot;
    std::vector<uint8_t> quantized_inputs, quantized_weights;
    std::vector<float> quantized_scales;
    std::shared_ptr<ggml_threadpool> owned_pool;
};

struct ggml_cpu_optimized {
    std::array<std::atomic<uint64_t>, GGML_OP_COUNT> executions{};
    bool avx512 = false;
    bool amx = false;
    std::unique_ptr<ggml_cpu_optimized_plan> cached;
    std::shared_ptr<ggml_threadpool> pool;
    int pool_threads = 0;
};

ggml_backend_buffer_t ggml_cpu_optimized_alloc_weights(const ggml_cpu_optimized * impl,
        ggml_backend_t backend, ggml_context * ctx, ggml_tensor * const * weights, size_t count) {
#if defined(GGML_CPU_OPTIMIZED_V1_SUPPORTED) && defined(GGML_USE_CPU_REPACK)
    if (impl && __builtin_cpu_supports("f16c")) {
        const bool vnni = impl->avx512 && __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("avx512bw");
        return ggml_optimized_v1::alloc_weights(backend, ctx, weights, count, vnni);
    }
#else
    GGML_UNUSED(impl);
    GGML_UNUSED(weights);
    GGML_UNUSED(count);
#endif
    return ggml_backend_alloc_ctx_tensors(ctx, backend);
}

bool ggml_cpu_optimized_available() { return ggml_optimized_v1::available(); }
// AMX-INT8 is used where the CPU and kernel allow it, unless isa=avx512 or isa=avx2 is given or GGML_OPTIMIZED_AMX=0
// is set (a switch for comparisons, since applications may not pass backend parameters); isa=amx requires it.
static bool amx_switched_off() {
    const char * value = getenv("GGML_OPTIMIZED_AMX");
    return value && (!value[0] || !strcmp(value, "0") || !strcmp(value, "off") || !strcmp(value, "false") ||
                     !strcmp(value, "no") || !strcmp(value, "none"));
}

ggml_cpu_optimized * ggml_cpu_optimized_create(const char * params) {
    bool avx512 = ggml_optimized_v1::has_avx512();
    bool amx = avx512 && !amx_switched_off() && ggml_optimized_v1::has_amx();
    if (params && params[0]) {
#if defined(__APPLE__) && defined(__aarch64__)
        GGML_LOG_ERROR("CPU: optimized_v1 ISA override is unavailable on Apple ARM64\n");
        return nullptr;
#else
        if (strcmp(params, "isa=amx") == 0) {
            amx = avx512 && ggml_optimized_v1::has_amx();
            if (!amx) {
                GGML_LOG_ERROR("CPU: optimized_v1 isa=amx is unavailable on this build/device\n");
                return nullptr;
            }
        } else if (strcmp(params, "isa=avx2") == 0) avx512 = amx = false;
        else if (strcmp(params, "isa=avx512") == 0 && avx512) amx = false;
        else {
            GGML_LOG_ERROR("CPU: optimized_v1 parameters '%s' are unsupported on this build/device\n", params);
            return nullptr;
        }
#endif
    }
    if (!ggml_optimized_v1::initialize_vector_math()) return nullptr;
    auto * impl = new ggml_cpu_optimized;
    impl->avx512 = avx512;
    impl->amx = amx;
#if defined(__APPLE__) && defined(__aarch64__)
    GGML_LOG_INFO("CPU: optimized_v1 isa=arm64\n");
#else
    GGML_LOG_INFO("CPU: optimized_v1 isa=%s\n", amx ? "avx512+amx" : avx512 ? "avx512" : "avx2");
#endif
    return impl;
}
void ggml_cpu_optimized_free(ggml_cpu_optimized * impl) { delete impl; }
uint64_t ggml_cpu_optimized_executions(const ggml_cpu_optimized * impl, ggml_op op) {
    if (!impl) return 0;
    if (op != GGML_OP_NONE) return impl->executions[op].load();
    uint64_t total = 0;
    for (const auto & count : impl->executions) total += count.load();
    return total;
}

ggml_cpu_optimized_plan * ggml_cpu_optimized_plan_create(ggml_cpu_optimized * impl, const ggml_cgraph * graph,
    int threads, ggml_threadpool_t pool, ggml_abort_callback abort, void * abort_data, bool use_ref) {
    auto plan = std::make_unique<ggml_cpu_optimized_plan>();
    plan->threads = threads;
    plan->requested_pool = pool;
    plan->use_ref = use_ref;
    std::unordered_map<const ggml_tensor *, bool> collected;
    const auto collect = [&](const auto & self, const ggml_tensor * t) -> void {
        if (!t || !collected.emplace(t, true).second) return;
        plan->signatures.emplace_back(t, *t);
        for (const auto * src : t->src) self(self, src);
        self(self, t->view_src);
    };
    for (int i = 0; i < graph->n_nodes; ++i) collect(collect, graph->nodes[i]);
    for (int i = 0; i < graph->n_leafs; ++i) collect(collect, graph->leafs[i]);
    std::unordered_map<const ggml_tensor *, ggml_tensor *> lowered;
    if (!pool) {
        auto params = ggml_threadpool_params_default(threads);
        // Keep workers ready across short decode steps using the minimum nonzero poll budget.
        params.poll = 1;
        if (!impl->pool || impl->pool_threads != threads) {
            impl->pool = std::shared_ptr<ggml_threadpool>(ggml_threadpool_new(&params), ggml_threadpool_free);
            impl->pool_threads = threads;
        }
        plan->owned_pool = impl->pool;
        pool = plan->owned_pool.get();
    }
    for (int i = 0; i < graph->n_nodes; ++i) {
        plan->original_nodes.push_back(graph->nodes[i]);
        auto * node = graph->nodes[i];
        if (lowered.count(node)) {
            plan->nodes.push_back(lowered.at(node));
            continue;
        }
        const ggml_tensor * bias_input = nullptr, * bias = nullptr;
        const ggml_tensor * affine_norm = nullptr, * affine_scale = nullptr, * affine_bias = nullptr;
        const ggml_tensor * snake_input = nullptr, * snake_alpha = nullptr, * snake_scale = nullptr;
        ggml_op snake_scale_op = GGML_OP_DIV;
        int fused_nodes[5] = {i}, fused_count = 0;
        int affine_nodes[3] = {i, i + 1, i + 2};
        const ggml_op affine_ops[3] = {GGML_OP_NORM, GGML_OP_MUL, GGML_OP_ADD};
        if (!use_ref && node->op == GGML_OP_ADD) {
            int count = 1, next = i + 1;
            const ggml_tensor * previous = node;
            ggml_op ops[5] = {GGML_OP_ADD};
            while (next < graph->n_nodes && count < 4 && graph->nodes[next]->op == GGML_OP_RESHAPE &&
                   graph->nodes[next]->src[0] == previous) {
                fused_nodes[count] = next;
                ops[count++] = GGML_OP_RESHAPE;
                previous = graph->nodes[next++];
            }
            if (next < graph->n_nodes && graph->nodes[next]->op == GGML_OP_UNARY &&
                graph->nodes[next]->src[0] == previous) {
                const auto * activation = graph->nodes[next];
                const auto unary = ggml_get_unary_op(activation);
                const auto * x = node->src[0];
                const auto * b = node->src[1];
                fused_nodes[count] = next;
                ops[count++] = GGML_OP_UNARY;
                const int outputs[] = {next};
                bool valid = unary == GGML_UNARY_OP_SILU;
                for (const auto * t : {x, b, activation})
                    valid = valid && t && t->type == GGML_TYPE_F32 && t->data && !t->extra &&
                        ggml_is_contiguous(t) && (!t->buffer || ggml_backend_buffer_is_host(t->buffer));
                if (valid && ggml_nelements(b) == x->ne[0] && b->ne[0] == x->ne[0] &&
                    ggml_nelements(activation) == ggml_nelements(x) &&
                    ggml_can_fuse_subgraph_ext(graph, fused_nodes, count, ops, outputs, 1)) {
                    bias_input = x; bias = b; fused_count = count;
                }
            }
        }
        if (node->op == GGML_OP_NORM) for (int j = 1; j < 3; ++j) {
            affine_nodes[j] = affine_nodes[j - 1] + 1;
            while (affine_nodes[j] < graph->n_nodes && ggml_op_is_empty(graph->nodes[affine_nodes[j]]->op))
                ++affine_nodes[j];
        }
        if (!use_ref && node->op == GGML_OP_NORM &&
            ggml_can_fuse_ext(graph, affine_nodes, affine_ops, 3)) {
            const auto * mul = graph->nodes[affine_nodes[1]];
            const auto * add = graph->nodes[affine_nodes[2]];
            if ((mul->src[0] == node || mul->src[1] == node) && (add->src[0] == mul || add->src[1] == mul)) {
                const auto * weight = mul->src[0] == node ? mul->src[1] : mul->src[0];
                const auto * bias = add->src[0] == mul ? add->src[1] : add->src[0];
                if (ggml_optimized_v1::supports(node, impl->avx512) && mul->type == GGML_TYPE_F32 && add->type == GGML_TYPE_F32 &&
                    ggml_are_same_shape(node, mul) && ggml_are_same_shape(node, add) &&
                    weight->type == GGML_TYPE_F32 && bias->type == GGML_TYPE_F32 &&
                    !weight->extra && !bias->extra &&
                    weight->op == GGML_OP_NONE && bias->op == GGML_OP_NONE &&
                    ggml_is_contiguous(weight) && ggml_is_contiguous(bias) && ggml_is_contiguous(add) &&
                    ggml_nelements(weight) == node->ne[0] && ggml_nelements(bias) == node->ne[0]) {
                    affine_norm = node; affine_scale = weight; affine_bias = bias;
                    fused_count = 3;
                    std::copy(affine_nodes, affine_nodes + 3, fused_nodes);
                }
            }
        }
        if (!use_ref && node->op == GGML_OP_MUL && !affine_norm) {
            fused_nodes[1] = i + 1;
            while (fused_nodes[1] < graph->n_nodes && ggml_op_is_empty(graph->nodes[fused_nodes[1]]->op))
                ++fused_nodes[1];
            if (fused_nodes[1] < graph->n_nodes && graph->nodes[fused_nodes[1]]->op == GGML_OP_SIN &&
                graph->nodes[fused_nodes[1]]->src[0] == node) {
                for (int j = 2; j < 5; ++j) {
                    fused_nodes[j] = fused_nodes[j - 1] + 1;
                    while (fused_nodes[j] < graph->n_nodes && ggml_op_is_empty(graph->nodes[fused_nodes[j]]->op))
                        ++fused_nodes[j];
                }
                if (fused_nodes[4] < graph->n_nodes) {
                    const auto * sine = graph->nodes[fused_nodes[1]];
                    const auto * square = graph->nodes[fused_nodes[2]];
                    const auto * fraction = graph->nodes[fused_nodes[3]];
                    const auto * output = graph->nodes[fused_nodes[4]];
                    const ggml_op ops[5] = {GGML_OP_MUL, GGML_OP_SIN, square->op, fraction->op, GGML_OP_ADD};
                    const int outputs[1] = {fused_nodes[4]};
                    if (sine->op == GGML_OP_SIN && sine->src[0] == node &&
                        ((square->op == GGML_OP_MUL && square->src[0] == sine && square->src[1] == sine) ||
                         (square->op == GGML_OP_SQR && square->src[0] == sine)) &&
                        (fraction->op == GGML_OP_MUL || fraction->op == GGML_OP_DIV) &&
                        (fraction->src[0] == square || (fraction->op == GGML_OP_MUL && fraction->src[1] == square)) &&
                        ggml_can_fuse_subgraph_ext(graph, fused_nodes, 5, ops, outputs, 1)) {
                        const auto * x = output->src[0] == fraction ? output->src[1] : output->src[0];
                        const auto * alpha = node->src[0] == x ? node->src[1] : node->src[0];
                        const auto * scale = fraction->src[0] == square ? fraction->src[1] : fraction->src[0];
                        bool valid = (output->src[0] == fraction || output->src[1] == fraction) &&
                            (node->src[0] == x || node->src[1] == x) && ggml_are_same_shape(x, output);
                        for (const auto * t : std::array<const ggml_tensor *, 8>{x, alpha, scale, node, sine, square, fraction, output})
                            valid = valid && t && t->type == GGML_TYPE_F32 && t->data && !t->extra &&
                                (!t->buffer || ggml_backend_buffer_is_host(t->buffer)) && ggml_is_contiguous(t);
                        if (valid && ggml_can_repeat(alpha, x) && ggml_can_repeat(scale, x)) {
                            snake_input = x; snake_alpha = alpha; snake_scale = scale;
                            snake_scale_op = fraction->op;
                            fused_count = 5;
                        }
                    }
                }
            }
        }
        if (fused_count) {
            // Private metadata copies elide arithmetic stages. Caller descriptors
            // and requested intermediate outputs remain protected by GGML fusion checks.
            for (int j = i; j < fused_nodes[fused_count - 1]; ++j) {
                auto * original = graph->nodes[j];
                if (j != i) plan->original_nodes.push_back(original);
                if (ggml_op_is_empty(original->op)) { plan->nodes.push_back(original); continue; }
                plan->original_tensors.push_back(original);
                auto view = std::make_unique<ggml_tensor>(*original);
                view->op = GGML_OP_VIEW;
                lowered.emplace(original, view.get());
                plan->nodes.push_back(view.get());
                plan->tensors.push_back(std::move(view));
            }
            i = fused_nodes[fused_count - 1];
            node = graph->nodes[i];
            plan->original_nodes.push_back(node);
        }
        bool native_fusion = false;
        if (node->op == GGML_OP_RMS_NORM && ggml_can_fuse(graph, i, {GGML_OP_RMS_NORM, GGML_OP_MUL})) {
            const auto * mul = graph->nodes[i + 1];
            const auto * weight = mul->src[0] == node ? mul->src[1] : mul->src[0];
            native_fusion = node->src[0]->type == GGML_TYPE_F32 && mul->type == GGML_TYPE_F32 &&
                weight->type == GGML_TYPE_F32 && weight->ne[0] == node->ne[0] && weight->nb[0] == sizeof(float);
        }
        bool packed_q8 = false;
#if defined(GGML_CPU_OPTIMIZED_V1_SUPPORTED) && defined(GGML_USE_CPU_REPACK)
        packed_q8 = node->op == GGML_OP_MUL_MAT && node->src[0]->extra &&
                    ggml_optimized_v1::is_packed_q8(node->src[0]);
#endif
        if (packed_q8 || (!use_ref && !native_fusion &&
            (affine_norm || snake_input || bias_input || ggml_optimized_v1::supports(node, impl->avx512)))) {
            plan->original_tensors.push_back(node);
            auto copy = std::make_unique<ggml_tensor>(*node);
            lowered.emplace(node, copy.get());
            node = copy.get();
            plan->tensors.push_back(std::move(copy));
            auto k = std::make_unique<ggml_optimized_v1::kernel>();
            k->op = affine_norm ? GGML_OP_NORM : snake_input ? GGML_OP_SNAKE_1D : node->op;
            k->bias_input = bias_input;
            k->bias = bias;
            if (bias_input) {
                k->bias_snapshot = &plan->bias_snapshot;
                plan->bias_snapshot.resize(std::max(plan->bias_snapshot.size(), static_cast<size_t>(ggml_nelements(bias))));
            }
            k->affine_input = affine_norm ? affine_norm->src[0] : nullptr;
            k->affine_scale = affine_scale;
            k->affine_bias = affine_bias;
            k->snake_input = snake_input;
            k->snake_alpha = snake_alpha;
            k->snake_scale = snake_scale;
            k->snake_scale_op = snake_scale_op;
            if (snake_input) k->snake_values.resize(ggml_nelements(snake_alpha) + ggml_nelements(snake_scale));
            if (affine_norm) k->affine_values.resize(2 * node->ne[0]);
            std::memcpy(k->params, affine_norm ? affine_norm->op_params : node->op_params, sizeof(k->params));
            k->pool = pool;
            k->avx512 = impl->avx512;
            k->amx = impl->amx;
            k->executions = &impl->executions[affine_norm ? GGML_OP_AFFINE : k->op];
#if defined(GGML_CPU_OPTIMIZED_V1_SUPPORTED) && defined(GGML_USE_CPU_REPACK)
            if (packed_q8) {
                ggml_optimized_v1::prepare_packed_q8(node, *k, threads, plan->quantized_inputs);
                plan->kernels.push_back(std::move(k));
                plan->nodes.push_back(node);
                continue;
            }
#endif
            k->reductions.resize(static_cast<size_t>(threads) * 2 + 2);
            if (node->op == GGML_OP_MUL_MAT && node->src[0]->type == GGML_TYPE_Q8_0) {
                k->quantized_inputs = &plan->quantized_inputs;
                k->quantized_weights = &plan->quantized_weights;
                k->quantized_scales = &plan->quantized_scales;
                const size_t row_bytes = ggml_row_size(GGML_TYPE_Q8_0, node->src[1]->ne[0]);
                // The AMX kernel loads 32 columns per tile pair: 32 more rows keep the last partial pair in bounds.
                const size_t count = row_bytes * (ggml_nrows(node->src[1]) + (impl->amx ? 32 : 0));
                plan->quantized_inputs.resize(std::max(plan->quantized_inputs.size(), count));
                if (impl->amx && node->src[1]->ne[1] != 1) {
                    // All weights of the product, packed once per execution: (rows rounded up to 32) * K bytes.
                    const auto * w = node->src[0];
                    const size_t rows = static_cast<size_t>((w->ne[1] + 31) / 32 * 32) * w->ne[2] * w->ne[3];
                    plan->quantized_weights.resize(std::max<size_t>(plan->quantized_weights.size(), rows * w->ne[0]));
                    plan->quantized_scales.resize(std::max<size_t>(plan->quantized_scales.size(), rows * (w->ne[0] / ggml_blck_size(GGML_TYPE_Q8_0))));
                } else if (node->src[1]->ne[1] != 1) {
                    const size_t packed = static_cast<size_t>(threads) * node->src[0]->ne[0] * 16;
                    plan->quantized_weights.resize(std::max(plan->quantized_weights.size(), packed));
                    plan->quantized_scales.resize(std::max<size_t>(plan->quantized_scales.size(), packed / ggml_blck_size(GGML_TYPE_Q8_0)));
                }
            } else if (node->op == GGML_OP_MUL_MAT && node->src[0]->type == GGML_TYPE_BF16) {
                const int64_t depth = (node->src[0]->ne[0] + 1) / 2 * 2;
                if (node->src[1]->ne[1] != 1)
                    k->bf16_weights.resize(static_cast<size_t>(threads) * depth * 16);
                k->bf16_inputs = &plan->bf16_inputs;
                const size_t count = static_cast<size_t>(depth) * ggml_nrows(node->src[1]);
                if (plan->bf16_inputs.size() < count) plan->bf16_inputs.resize(count);
            } else if (node->op == GGML_OP_MUL_MAT && node->src[0]->type == GGML_TYPE_F16) {
                const size_t depth = node->src[0]->ne[0];
                k->fp16_weights.resize(static_cast<size_t>(threads) * std::min<size_t>(depth, 256) * 16);
                if (node->src[1]->type == GGML_TYPE_F32) k->fp16_inputs.resize(static_cast<size_t>(threads) * depth);
                k->rounded_inputs = &plan->rounded_inputs;
                plan->rounded_inputs.resize(std::max(plan->rounded_inputs.size(), static_cast<size_t>(ggml_nelements(node->src[1]))));
            }
            if (node->op == GGML_OP_FLASH_ATTN_EXT)
                k->inputs.resize(static_cast<size_t>(threads) * ggml_optimized_v1::prefill_rows(node->src[0]->ne[0]) * node->src[1]->ne[1]);
            if (node->op == GGML_OP_CONV_TRANSPOSE_1D) {
                const auto * w = node->src[0];
                const int64_t lanes = k->avx512 ? 16 : 8;
                k->weights.resize(static_cast<size_t>((w->ne[1] + lanes - 1) / lanes) * w->ne[0] * w->ne[2] * lanes);
                k->inputs.resize(ggml_nelements(node->src[1]));
                if (w->type == GGML_TYPE_F16) k->fp16_inputs.resize(k->inputs.size());
            }
            if (ggml_optimized_v1::uses_f32_panels(node)) {
                // Both panel widths divide the row count. Allow up to 63 bytes for alignment.
                const auto * w = node->src[0];
                k->weights.resize(static_cast<size_t>(w->ne[1]) * w->ne[0] + 15);
            }
            if (node->op == GGML_OP_CONV_2D) {
                const auto * w = node->src[0];
                const int64_t depth = w->ne[0] * w->ne[1] * w->ne[2];
                if (depth >= 64) {
                    const int64_t lanes = k->avx512 ? 16 : 8;
                    k->weights.resize(static_cast<size_t>((w->ne[3] + lanes - 1) / lanes) * depth * lanes);
                    k->packing.resize(static_cast<size_t>(threads) * depth * 6);
                }
            }
            const ggml_custom_op_params params{ggml_optimized_v1::compute, GGML_N_TASKS_MAX, k.get()};
            node->op = GGML_OP_CUSTOM;
            std::memset(node->op_params, 0, sizeof(node->op_params));
            std::memcpy(node->op_params, &params, sizeof(params));
            plan->kernels.push_back(std::move(k));
        }
        plan->nodes.push_back(node);
    }
    for (int i = 0; i < graph->n_leafs; ++i) {
        plan->leafs.push_back(graph->leafs[i]);
        plan->original_leafs.push_back(graph->leafs[i]);
    }
    plan->graph = *graph;
    plan->graph.nodes = plan->nodes.data();
    plan->graph.leafs = plan->leafs.data();
    plan->cplan = ggml_graph_plan(&plan->graph, threads, pool);
    plan->work.resize(plan->cplan.work_size);
    plan->cplan.work_data = plan->work.data();
    plan->cplan.abort_callback = abort;
    plan->cplan.abort_callback_data = abort_data;
    plan->cplan.use_ref = use_ref;
    return plan.release();
}

void ggml_cpu_optimized_plan_free(ggml_cpu_optimized_plan * plan) { delete plan; }
ggml_status ggml_cpu_optimized_plan_compute(ggml_cpu_optimized_plan * plan) {
    // Plan layout/topology is fixed, but allocation addresses and input values are not.
    for (size_t i = 0; i < plan->tensors.size(); ++i) {
        plan->tensors[i]->data = plan->original_tensors[i]->data;
        plan->tensors[i]->buffer = plan->original_tensors[i]->buffer;
        plan->tensors[i]->extra = plan->original_tensors[i]->extra;
        std::copy(std::begin(plan->original_tensors[i]->src), std::end(plan->original_tensors[i]->src), plan->tensors[i]->src);
    }
    return ggml_graph_compute(&plan->graph, &plan->cplan);
}

ggml_status ggml_cpu_optimized_compute(ggml_cpu_optimized * impl, ggml_cgraph * graph,
    int threads, ggml_threadpool_t pool, ggml_abort_callback abort, void * abort_data, bool use_ref) {
    auto * old = impl->cached.get();
    bool matches = old && old->threads == threads && old->requested_pool == pool && old->use_ref == use_ref &&
        old->original_nodes.size() == static_cast<size_t>(graph->n_nodes) &&
        old->original_leafs.size() == static_cast<size_t>(graph->n_leafs);
    for (int i = 0; matches && i < graph->n_nodes; ++i)
        matches = old->original_nodes[i] == graph->nodes[i];
    for (int i = 0; matches && i < graph->n_leafs; ++i)
        matches = old->original_leafs[i] == graph->leafs[i];
    if (matches) for (const auto & entry : old->signatures) {
        const auto * t = entry.first;
        const auto & saved = entry.second;
        // Parent descriptors precede their sources. A changed source binding
        // invalidates the plan before any retired child pointer is inspected.
        if (t->op != saved.op || t->type != saved.type || t->data != saved.data || t->buffer != saved.buffer ||
            t->flags != saved.flags || t->extra != saved.extra || t->view_src != saved.view_src || t->view_offs != saved.view_offs ||
            std::memcmp(t->ne, saved.ne, sizeof(t->ne)) || std::memcmp(t->nb, saved.nb, sizeof(t->nb)) ||
            std::memcmp(t->op_params, saved.op_params, sizeof(t->op_params)) ||
            std::memcmp(t->src, saved.src, sizeof(t->src))) { matches = false; break; }
    }
    if (!matches) impl->cached.reset(ggml_cpu_optimized_plan_create(impl, graph, threads, pool, abort, abort_data, use_ref));
    // Native nodes retain their original hash/use-count metadata for CPU fusions.
    impl->cached->graph.visited_hash_set = graph->visited_hash_set;
    impl->cached->graph.use_counts = graph->use_counts;
    impl->cached->cplan.abort_callback = abort;
    impl->cached->cplan.abort_callback_data = abort_data;
    return ggml_cpu_optimized_plan_compute(impl->cached.get());
}
