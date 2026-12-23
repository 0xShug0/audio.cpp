#include "engine/community_models/kitten_tts/plbert.h"

#include "engine/community_models/kitten_tts/assets.h"

#include "engine/framework/core/backend.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/speech_decoders/styletts2_runtime.h"
#include "engine/framework/debug/trace.h"

#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <vector>

namespace engine::models::kitten_tts {

constexpr size_t kPlbertCtxBytes = 128ull * 1024ull * 1024ull;

namespace core = engine::core;

using engine::debug::measure_ms;

struct PlbertSession {
    std::shared_ptr<const KittenWeights> weights;
    ggml_backend_t backend = nullptr;
    int64_t token_count = 0;
    bool project_hidden = true;
    int n_threads = 1;
    bool use_device_backend = false;
    ggml_context *ctx = nullptr;
    engine::modules::StyleTts2PlbertModule plbert;
    ggml_tensor *output = nullptr;
    ggml_cgraph *graph = nullptr;
    ggml_gallocr_t gallocr = nullptr;
    ggml_backend_graph_plan_t plan = nullptr;
    std::unique_ptr<ggml_backend, decltype(&core::free_backend)> blas{nullptr, core::free_backend};
    std::unique_ptr<ggml_backend_sched, decltype(&ggml_backend_sched_free)> scheduler{nullptr, ggml_backend_sched_free};

    PlbertSession(std::shared_ptr<const KittenWeights> weights_in, ggml_backend_t backend_in, int64_t token_count_in,
                  bool project_hidden_in, int n_threads_in, bool use_device_backend_in)
        : weights(std::move(weights_in)), backend(backend_in), token_count(token_count_in),
          project_hidden(project_hidden_in), n_threads(n_threads_in), use_device_backend(use_device_backend_in) {
        ggml_init_params params{
            /*.mem_size   =*/kPlbertCtxBytes,
            /*.mem_buffer =*/nullptr,
            /*.no_alloc   =*/true,
        };
        ctx = ggml_init(params);
        if (!ctx) {
            throw std::runtime_error("failed to initialize ggml context for kitten_plbert_encode");
        }
        try {
            core::ModuleBuildContext build_ctx{ctx, "kitten.plbert"};
            using Gelu = engine::modules::StyleTts2PlbertModule::Gelu;
            output = plbert.build(build_ctx, token_count, *weights, project_hidden, Gelu::FusedTanh).tensor;
            ggml_set_output(output);
            if (output->view_src != nullptr) {
                ggml_set_output(output->view_src);
            }
            graph = ggml_new_graph_custom(ctx, 4096, false);
            ggml_build_forward_expand(graph, output);

            core::set_backend_threads(backend, n_threads);
            if (!use_device_backend && ggml_backend_reg_by_name("BLAS")) {
                blas.reset(ggml_backend_init_by_name("BLAS", nullptr));
                if (!blas) throw std::runtime_error("Kitten PL-BERT BLAS initialization failed");
                core::install_backend_cancellation_abort_hook(blas.get());
                const auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(blas.get()));
                const auto set_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
                    ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads"));
                if (!set_threads) throw std::runtime_error("Kitten BLAS backend has no thread control");
                set_threads(blas.get(), n_threads);
                // The scheduler can promote CPU nodes to BLAS when both use host buffers.
                // Keep mixed-precision graphs on CPU rather than dequantizing their matmuls.
                for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
                    const auto * node = ggml_graph_node(graph, i);
                    if (node->op == GGML_OP_MUL_MAT && node->src[0]->type != GGML_TYPE_F32 &&
                        ggml_backend_supports_op(blas.get(), node)) {
                        blas.reset();
                        break;
                    }
                }
            }
            engine::debug::trace_log_scalar("kitten.plbert.blas_enabled", static_cast<bool>(blas));
            const double alloc_ms = measure_ms([&]() {
                if (blas) {
                    ggml_backend_t backends[] = {blas.get(), backend};
                    scheduler.reset(ggml_backend_sched_new(backends, nullptr, 2, ggml_graph_size(graph), false, false));
                    if (!scheduler || !ggml_backend_sched_alloc_graph(scheduler.get(), graph))
                        throw std::runtime_error("Kitten PL-BERT scheduled allocation failed");
                    return;
                }
                gallocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
                if (gallocr == nullptr || !ggml_gallocr_reserve(gallocr, graph) ||
                    !ggml_gallocr_alloc_graph(gallocr, graph)) {
                    throw std::runtime_error("failed to allocate Kitten PL-BERT graph tensors");
                }
            });
            if (!scheduler && engine::core::uses_host_graph_plan(backend)) {
                plan = engine::core::create_backend_graph_plan_if_host(backend, graph);
                if (!plan) {
                    throw std::runtime_error("failed to create Kitten PL-BERT graph plan");
                }
            }
            plbert.initialize_inputs();
            engine::debug::timing_log_scalar("kitten.graph.build.plbert_alloc_ms", alloc_ms);
        } catch (...) {
            scheduler.reset();
            if (plan) {
                engine::core::free_backend_graph_plan(backend, plan);
            }
            core::release_backend_graph_resources(backend, graph);
            if (gallocr) {
                ggml_gallocr_free(gallocr);
                gallocr = nullptr;
            }
            ggml_free(ctx);
            ctx = nullptr;
            throw;
        }
    }

    ~PlbertSession() {
        scheduler.reset();
        if (plan) {
            engine::core::free_backend_graph_plan(backend, plan);
        }
        core::release_backend_graph_resources(backend, graph);
        if (gallocr) {
            ggml_gallocr_free(gallocr);
        }
        if (ctx) {
            ggml_free(ctx);
        }
    }

    bool matches(const std::shared_ptr<const KittenWeights> &weights_in, int64_t token_count_in, bool project_hidden_in,
                 int n_threads_in, bool use_device_backend_in) const {
        return weights.get() == weights_in.get() && token_count == token_count_in &&
               project_hidden == project_hidden_in && n_threads == n_threads_in &&
               use_device_backend == use_device_backend_in;
    }

    std::vector<float> run(const std::vector<int32_t> &input_ids, bool read_back = true) {
        plbert.set_tokens(input_ids, "kitten.plbert");
        core::set_backend_threads(backend, n_threads);
        ggml_status status = GGML_STATUS_SUCCESS;
        const double compute_ms =
            measure_ms([&]() { status = scheduler ? engine::core::compute_backend_sched_graph(scheduler.get(), graph) : engine::core::compute_backend_graph(backend, graph, plan); });
        if (status != GGML_STATUS_SUCCESS) {
            throw std::runtime_error(std::string("kitten_plbert_encode graph compute failed: ") +
                                     ggml_status_to_string(status));
        }
        engine::debug::timing_log_scalar("kitten.plbert.compute_ms", compute_ms);
        if (!read_back) return {};
        std::vector<float> result;
        const double output_read_ms = measure_ms([&]() { core::read_tensor_f32_into(output, result); });
        const double output_slice_ms = measure_ms([&]() { result.resize(input_ids.size() * output->ne[0]); });
        engine::debug::timing_log_scalar("kitten.plbert.output_read_ms", output_read_ms);
        engine::debug::timing_log_scalar("kitten.plbert.output_slice_ms", output_slice_ms);
        return result;
    }
};

struct KittenPlbertRuntime::Impl {
    std::shared_ptr<const KittenWeights> weights;
    ggml_backend_t backend = nullptr;
    int n_threads = 1;
    bool use_device_backend = false;
    int64_t fixed_token_capacity = 0;
    std::unique_ptr<PlbertSession> session;

    Impl(std::shared_ptr<const KittenWeights> weights_in, ggml_backend_t backend_in, int n_threads_in,
         bool use_device_backend_in, int64_t fixed_token_capacity_in)
        : weights(std::move(weights_in)), backend(backend_in), n_threads(std::max(1, n_threads_in)),
          use_device_backend(use_device_backend_in), fixed_token_capacity(fixed_token_capacity_in) {}

    PlbertSession &session_for(int64_t token_count, bool project_hidden) {
        const int64_t effective_token_count = fixed_token_capacity > 0 ? fixed_token_capacity : token_count;
        if (token_count > effective_token_count) {
            throw std::runtime_error("Kitten PL-BERT request length exceeds fixed token capacity");
        }
        if (session &&
            session->matches(weights, effective_token_count, project_hidden, n_threads, use_device_backend)) {
            return *session;
        }
        session.reset();
        const double build_ms = measure_ms([&]() {
            session = std::make_unique<PlbertSession>(weights, backend, effective_token_count, project_hidden,
                                                      n_threads, use_device_backend);
        });
        engine::debug::timing_log_scalar("kitten.graph.build.plbert_ms", build_ms);
        return *session;
    }
};

KittenPlbertRuntime::KittenPlbertRuntime(std::shared_ptr<const KittenWeights> weights, ggml_backend_t backend,
                                         int n_threads, bool use_device_backend, int64_t fixed_token_capacity)
    : impl_(std::make_unique<Impl>(std::move(weights), backend, n_threads, use_device_backend, fixed_token_capacity)) {
    if (!impl_->weights) {
        throw std::runtime_error("Kitten weights are null");
    }
}

KittenPlbertRuntime::~KittenPlbertRuntime() = default;

void KittenPlbertRuntime::prepare(bool project_hidden) {
    if (impl_->fixed_token_capacity <= 0) {
        throw std::runtime_error("kitten_plbert prepare requires a fixed token capacity");
    }
    (void)impl_->session_for(impl_->fixed_token_capacity, project_hidden);
}

std::vector<float> KittenPlbertRuntime::encode(const std::vector<int32_t> &input_ids, bool project_hidden) {
    if (input_ids.empty()) {
        throw std::runtime_error("kitten_plbert_encode requires non-empty input_ids");
    }
    if (static_cast<int64_t>(input_ids.size()) > impl_->weights->context_length) {
        throw std::runtime_error("kitten_plbert_encode input length exceeds PL-BERT context length");
    }
    return impl_->session_for(static_cast<int64_t>(input_ids.size()), project_hidden).run(input_ids);
}

const ggml_tensor * KittenPlbertRuntime::encode_tensor(const std::vector<int32_t> & input_ids, bool project_hidden) {
    if (input_ids.empty() || static_cast<int64_t>(input_ids.size()) > impl_->weights->context_length)
        throw std::runtime_error("Kitten PL-BERT input is outside the checkpoint context");
    auto & session = impl_->session_for(static_cast<int64_t>(input_ids.size()), project_hidden);
    session.run(input_ids, false);
    return session.output;
}

} // namespace engine::models::kitten_tts
