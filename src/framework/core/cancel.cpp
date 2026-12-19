#include "engine/framework/core/backend.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>

namespace engine::core {
namespace {

std::mutex g_backend_cancellation_states_mutex;
std::unordered_map<ggml_backend_t, std::shared_ptr<BackendCancellationState>> g_backend_cancellation_states;
std::atomic<uint64_t> g_next_run_id{0};
thread_local std::shared_ptr<RunCancellationState> t_current_run_cancellation_state;

uint64_t allocate_run_id() {
    return g_next_run_id.fetch_add(1, std::memory_order_relaxed) + 1;
}

// Lock order: run-state mutex, registry mutex, then backend-state mutex.
void clear_backend_observations_locked(const std::shared_ptr<RunCancellationState> & run) {
    const auto run_id = run->run_id.load(std::memory_order_relaxed);
    for (auto & entry : run->backend_states) {
        auto & state = entry.second;
        std::lock_guard<std::mutex> lock(state->observing_runs_mutex);
        state->observing_run_states.erase(run_id);
    }
    run->backend_states.clear();
}

void observe_backend(const std::shared_ptr<RunCancellationState> & run, ggml_backend_t backend) {
    if (backend == nullptr) return;
    std::lock_guard<std::mutex> run_lock(run->backend_states_mutex);
    auto found = run->backend_states.find(backend);
    if (found != run->backend_states.end()) {
        auto & state = found->second;
        std::lock_guard<std::mutex> state_lock(state->observing_runs_mutex);
        state->observing_run_states[run->run_id.load(std::memory_order_relaxed)] = run;
        return;
    }

    std::lock_guard<std::mutex> states_lock(g_backend_cancellation_states_mutex);
    auto registered = g_backend_cancellation_states.find(backend);
    if (registered == g_backend_cancellation_states.end()) return;
    auto state = registered->second;
    run->backend_states.emplace(backend, state);
    std::lock_guard<std::mutex> state_lock(state->observing_runs_mutex);
    state->observing_run_states[run->run_id.load(std::memory_order_relaxed)] = run;
}

} // namespace

bool BackendCancellationState::observes_run_id(uint64_t run_id) {
    std::lock_guard<std::mutex> lock(observing_runs_mutex);
    return observing_run_states.find(run_id) != observing_run_states.end();
}

bool BackendCancellationState::abort_if_all_observers_cancelled() {
    std::lock_guard<std::mutex> lock(observing_runs_mutex);
    bool any = false;
    for (const auto & entry : observing_run_states) {
        auto run = entry.second.lock();
        if (run == nullptr || !run->run_active.load(std::memory_order_acquire)) continue;
        any = true;
        if (!run->cancellation_requested.load(std::memory_order_acquire)) return false;
    }
    if (!any) return false;
    for (const auto & entry : observing_run_states) {
        auto run = entry.second.lock();
        if (run != nullptr && run->run_active.load(std::memory_order_acquire) &&
            run->cancellation_requested.load(std::memory_order_acquire)) {
            run->run_stopped.store(true, std::memory_order_release);
        }
    }
    return true;
}

RunCancellationScope enter_cancellable_run_scope(const std::shared_ptr<RunCancellationState> & run) {
    if (run == nullptr) return {};
    {
        std::lock_guard<std::mutex> lock(run->backend_states_mutex);
        clear_backend_observations_locked(run);
        run->run_id.store(allocate_run_id(), std::memory_order_release);
        run->cancellation_requested.store(false, std::memory_order_release);
        run->run_stopped.store(false, std::memory_order_release);
        run->run_active.store(true, std::memory_order_release);
    }

    RunCancellationScope scope;
    scope.previous_run_state = t_current_run_cancellation_state;
    scope.run_state = run;
    t_current_run_cancellation_state = run;
    return scope;
}

RunCancellationScope::~RunCancellationScope() {
    if (run_state == nullptr) return;
    {
        std::lock_guard<std::mutex> lock(run_state->backend_states_mutex);
        run_state->run_active.store(false, std::memory_order_release);
        clear_backend_observations_locked(run_state);
    }
    t_current_run_cancellation_state = std::move(previous_run_state);
    run_state.reset();
}

RunCancellationScope::RunCancellationScope(RunCancellationScope && other) noexcept
    : run_state(std::move(other.run_state)),
      previous_run_state(std::move(other.previous_run_state)) {
}

void request_run_cancellation(const std::shared_ptr<RunCancellationState> & run) {
    if (run == nullptr) return;
    std::lock_guard<std::mutex> lock(run->backend_states_mutex);
    if (!run->run_active.load(std::memory_order_acquire)) return;
    run->cancellation_requested.store(true, std::memory_order_release);
}

std::shared_ptr<RunCancellationState> current_run_cancellation_state() noexcept {
    return t_current_run_cancellation_state;
}

void set_thread_run_cancellation_state(std::shared_ptr<RunCancellationState> run) {
    t_current_run_cancellation_state = std::move(run);
}

bool is_run_cancelled() noexcept {
    auto run = current_run_cancellation_state();
    return run != nullptr && run->run_active.load(std::memory_order_acquire) &&
        run->run_stopped.load(std::memory_order_acquire);
}

bool should_refuse_dispatch(ggml_backend_t backend) {
    auto run = current_run_cancellation_state();
    if (run == nullptr || !run->run_active.load(std::memory_order_acquire)) return false;
    observe_backend(run, backend);
    if (!run->cancellation_requested.load(std::memory_order_acquire)) return false;
    run->run_stopped.store(true, std::memory_order_release);
    return true;
}

std::shared_ptr<BackendCancellationState> register_backend_cancellation_state(ggml_backend_t backend) {
    if (backend == nullptr) return nullptr;
    std::lock_guard<std::mutex> lock(g_backend_cancellation_states_mutex);
    auto found = g_backend_cancellation_states.find(backend);
    if (found != g_backend_cancellation_states.end()) return found->second;
    auto state = std::make_shared<BackendCancellationState>();
    g_backend_cancellation_states.emplace(backend, state);
    return state;
}

std::shared_ptr<BackendCancellationState> detach_backend_cancellation_state(ggml_backend_t backend) {
    if (backend == nullptr) return nullptr;
    std::lock_guard<std::mutex> lock(g_backend_cancellation_states_mutex);
    auto found = g_backend_cancellation_states.find(backend);
    if (found == g_backend_cancellation_states.end()) return nullptr;
    auto state = found->second;
    g_backend_cancellation_states.erase(found);
    return state;
}

} // namespace engine::core
