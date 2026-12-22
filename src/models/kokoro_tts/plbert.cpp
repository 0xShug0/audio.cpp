#include "engine/models/kokoro_tts/plbert.h"

#include "engine/models/kokoro_tts/assets.h"

#include "engine/framework/core/backend.h"
#include "engine/framework/core/graph_workspace.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/speech_decoders/styletts2_runtime.h"
#include "engine/framework/debug/trace.h"

#include <ggml.h>
#include <ggml-backend.h>

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <vector>

namespace kokoro_ggml {

constexpr size_t kPlbertCtxBytes = 128ull * 1024ull * 1024ull;

namespace core = engine::core;

using engine::debug::measure_ms;

struct PlbertSession {
    std::shared_ptr<const KokoroWeights> weights;
    ggml_backend_t backend = nullptr;
    int64_t token_count = 0;
    bool project_hidden = true;
    int n_threads = 1;
    bool use_device_backend = false;
    ggml_context * ctx = nullptr;
    engine::modules::StyleTts2PlbertModule plbert;
    ggml_tensor * output = nullptr;
    ggml_cgraph * graph = nullptr;
    std::unique_ptr<core::GraphWorkspace> workspace;
    std::unique_ptr<ggml_backend, decltype(&core::free_backend)> blas{nullptr, core::free_backend};
    std::unique_ptr<ggml_backend_sched, decltype(&ggml_backend_sched_free)> scheduler{nullptr, ggml_backend_sched_free};

    PlbertSession(
        std::shared_ptr<const KokoroWeights> weights_in,
        ggml_backend_t backend_in,
        int64_t token_count_in,
        bool project_hidden_in,
        int n_threads_in,
        bool use_device_backend_in)
        : weights(std::move(weights_in)),
          backend(backend_in),
          token_count(token_count_in),
          project_hidden(project_hidden_in),
          n_threads(n_threads_in),
          use_device_backend(use_device_backend_in) {
        ggml_init_params params{
            /*.mem_size   =*/ kPlbertCtxBytes,
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ctx = ggml_init(params);
        if (!ctx) {
            throw std::runtime_error("failed to initialize ggml context for kokoro_plbert_encode");
        }
        try {
            core::ModuleBuildContext build_ctx{ctx, "kokoro.plbert"};
            using Gelu = engine::modules::StyleTts2PlbertModule::Gelu;
            output = plbert.build(build_ctx, token_count, *weights, project_hidden, Gelu::ExplicitTanh).tensor;
            ggml_set_output(output);
            graph = ggml_new_graph_custom(ctx, 4096, false);
            ggml_build_forward_expand(graph, output);

            core::set_backend_threads(backend, n_threads);
            if (!use_device_backend && ggml_backend_reg_by_name("BLAS")) {
                blas.reset(ggml_backend_init_by_name("BLAS", nullptr));
                if (!blas) throw std::runtime_error("Kokoro PL-BERT BLAS initialization failed");
                core::install_backend_cancellation_abort_hook(blas.get());
                const auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(blas.get()));
                const auto set_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
                    ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads"));
                if (!set_threads) throw std::runtime_error("Kokoro BLAS backend has no thread control");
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
            engine::debug::trace_log_scalar("kokoro.plbert.blas_enabled", static_cast<bool>(blas));
            const double alloc_ms = measure_ms([&]() {
                if (blas) {
                    ggml_backend_t backends[] = {blas.get(), backend};
                    scheduler.reset(ggml_backend_sched_new(backends, nullptr, 2, ggml_graph_size(graph), false, false));
                    if (!scheduler) throw std::runtime_error("Kokoro BLAS scheduler creation failed");
                    if (!ggml_backend_sched_alloc_graph(scheduler.get(), graph))
                        throw std::runtime_error("Kokoro PL-BERT scheduled allocation failed");
                } else {
                    workspace = std::make_unique<core::GraphWorkspace>(backend);
                    workspace->add(graph);
                    workspace->prepare();
                }
            });
            engine::debug::trace_log_scalar("kokoro.plbert.graph_buffer_mb",
                static_cast<double>(scheduler
                    ? ggml_backend_sched_get_buffer_size(scheduler.get(), blas.get()) +
                      ggml_backend_sched_get_buffer_size(scheduler.get(), backend)
                    : workspace->bytes()) / (1024.0 * 1024.0));
            if (scheduler) {
                int blas_nodes = 0;
                for (int i = 0; i < ggml_graph_n_nodes(graph); ++i)
                    blas_nodes += ggml_graph_node(graph, i)->op == GGML_OP_MUL_MAT &&
                        ggml_backend_sched_get_tensor_backend(scheduler.get(), ggml_graph_node(graph, i)) == blas.get();
                engine::debug::trace_log_scalar("kokoro.plbert.blas_matmul_nodes", blas_nodes);
            }
            const double fixed_input_upload_ms = measure_ms([&]() { plbert.initialize_inputs(); });
            engine::debug::timing_log_scalar("kokoro.graph.build.plbert_alloc_ms", alloc_ms);
            engine::debug::timing_log_scalar("kokoro.graph.build.plbert_fixed_input_upload_ms", fixed_input_upload_ms);
        } catch (...) {
            scheduler.reset();
            workspace.reset();
            ggml_free(ctx);
            ctx = nullptr;
            throw;
        }
    }

    ~PlbertSession() {
        core::release_backend_graph_resources(backend, graph, true);
        scheduler.reset();
        workspace.reset();
        if (ctx) {
            ggml_free(ctx);
        }
    }

    bool matches(
        const std::shared_ptr<const KokoroWeights> & weights_in,
        int64_t token_count_in,
        bool project_hidden_in,
        int n_threads_in,
        bool use_device_backend_in) const {
        return weights.get() == weights_in.get() &&
               token_count == token_count_in &&
               project_hidden == project_hidden_in &&
               n_threads == n_threads_in &&
               use_device_backend == use_device_backend_in;
    }

    std::vector<float> run(const std::vector<int32_t> & input_ids) {
        plbert.set_tokens(input_ids);
        core::set_backend_threads(backend, n_threads);
        const ggml_status status = scheduler
            ? engine::core::compute_backend_sched_graph(scheduler.get(), graph)
            : engine::core::compute_backend_graph(backend, graph);
        if (status != GGML_STATUS_SUCCESS) {
            throw std::runtime_error(std::string("kokoro_plbert_encode graph compute failed: ") + ggml_status_to_string(status));
        }
        auto result = core::read_tensor_f32(output);
        result.resize(input_ids.size() * output->ne[0]);
        return result;
    }
};

struct KokoroPlbertRuntime::Impl {
    std::shared_ptr<const KokoroWeights> weights;
    ggml_backend_t backend = nullptr;
    int n_threads = 1;
    bool use_device_backend = false;
    int64_t fixed_token_capacity = 0;
    std::unique_ptr<PlbertSession> session;

    Impl(
        std::shared_ptr<const KokoroWeights> weights_in,
        ggml_backend_t backend_in,
        int n_threads_in,
        bool use_device_backend_in,
        int64_t fixed_token_capacity_in)
        : weights(std::move(weights_in)),
          backend(backend_in),
          n_threads(std::max(1, n_threads_in)),
          use_device_backend(use_device_backend_in),
          fixed_token_capacity(fixed_token_capacity_in) {}

    PlbertSession & session_for(int64_t token_count, bool project_hidden) {
        const int64_t effective_token_count = fixed_token_capacity > 0 ? fixed_token_capacity : token_count;
        if (token_count > effective_token_count) {
            throw std::runtime_error("Kokoro PL-BERT request length exceeds fixed token capacity");
        }
        if (session && session->matches(weights, effective_token_count, project_hidden, n_threads, use_device_backend)) {
            return *session;
        }
        session.reset();
        const double build_ms = measure_ms([&]() {
            session = std::make_unique<PlbertSession>(
                weights,
                backend,
                effective_token_count,
                project_hidden,
                n_threads,
                use_device_backend);
        });
        engine::debug::timing_log_scalar("kokoro.graph.build.plbert_ms", build_ms);
        return *session;
    }
};

KokoroPlbertRuntime::KokoroPlbertRuntime(
    std::shared_ptr<const KokoroWeights> weights,
    ggml_backend_t backend,
    int n_threads,
    bool use_device_backend,
    int64_t fixed_token_capacity)
    : impl_(std::make_unique<Impl>(std::move(weights), backend, n_threads, use_device_backend, fixed_token_capacity)) {
    if (!impl_->weights) {
        throw std::runtime_error("Kokoro weights are null");
    }
}

KokoroPlbertRuntime::~KokoroPlbertRuntime() = default;

std::vector<float> KokoroPlbertRuntime::encode(const std::vector<int32_t> & input_ids, bool project_hidden) {
    if (input_ids.empty()) {
        throw std::runtime_error("kokoro_plbert_encode requires non-empty input_ids");
    }
    if (static_cast<int64_t>(input_ids.size()) > impl_->weights->context_length) {
        throw std::runtime_error("kokoro_plbert_encode input length exceeds PL-BERT context length");
    }
    return impl_->session_for(static_cast<int64_t>(input_ids.size()), project_hidden).run(input_ids);
}

}  // namespace kokoro_ggml
