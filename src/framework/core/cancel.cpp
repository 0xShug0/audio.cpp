#include "engine/framework/core/backend.h"

#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace engine::core {
namespace {

std::mutex g_states_mutex;
std::unordered_map<ggml_backend_t, CancelState *> g_states;

std::atomic<uint64_t> g_epoch{0};

thread_local CancelRecord * t_current_record = nullptr;

// Stamp and raise one state for the record that owns the press. Callers hold
// record.mutex, the same mutex the run-end drain takes.
void press_state(CancelState * state, CancelRecord * record) {
    state->owner.store(record, std::memory_order_release);
    state->epoch.store(g_epoch.fetch_add(1, std::memory_order_relaxed) + 1, std::memory_order_release);
    state->pending.store(true, std::memory_order_release);
}

} // namespace

CancelState * cancel_register_backend(ggml_backend_t backend) {
    std::lock_guard<std::mutex> lock(g_states_mutex);
    auto entry = g_states.find(backend);
    if (entry != g_states.end()) return entry->second;
    auto state = new CancelState();
    g_states.emplace(backend, state);
    return state;
}

void cancel_unregister_backend(ggml_backend_t backend) {
    std::lock_guard<std::mutex> lock(g_states_mutex);
    auto entry = g_states.find(backend);
    if (entry == g_states.end()) return;
    delete entry->second;
    g_states.erase(entry);
}

CancelRecord * current_cancel_record() {
    return t_current_record;
}

void set_cancel_thread_record(CancelRecord * record) {
    t_current_record = record;
}

CancelRunScope begin_cancel_run(CancelRecord & record) {
    {
        std::lock_guard<std::mutex> record_lock(record.mutex);
        record.start_epoch = g_epoch.load(std::memory_order_acquire);
        record.observed.clear();
        record.press_pending = false;
    }
    record.active.store(true, std::memory_order_release);
    CancelRunScope scope;
    scope.previous = t_current_record;
    scope.record = &record;
    t_current_record = &record;
    return scope;
}

CancelRunScope::~CancelRunScope() {
    if (record == nullptr) return;
    record->active.store(false, std::memory_order_release);
    {
        // Drain the states the run observed: a press that landed after the
        // run's last dispatch has nothing left to stop.
        std::lock_guard<std::mutex> record_lock(record->mutex);
        for (const auto & entry : record->observed)
            entry.second->pending.store(false, std::memory_order_release);
    }
    t_current_record = previous;
    record = nullptr;
}

CancelRunScope::CancelRunScope(CancelRunScope && other) noexcept
    : record(other.record), previous(other.previous) {
    other.record = nullptr;
}

void cancel_run(CancelRecord & record) {
    // A press before the run stops nothing: the record is active only while a
    // run is in flight. The check and the stamps share record.mutex with the
    // run-end drain, so a press cannot stamp states after the drain passed.
    std::lock_guard<std::mutex> lock(record.mutex);
    if (!record.active.load(std::memory_order_acquire)) return;
    for (const auto & entry : record.observed) press_state(entry.second, &record);
    record.press_pending = true;
}

bool cancel_dispatch_check(ggml_backend_t backend) {
    CancelRecord * record = t_current_record;
    // A dispatch on a thread with no run open is not a cancel target.
    if (record == nullptr) return false;
    std::lock_guard<std::mutex> record_lock(record->mutex);
    auto entry = record->observed.find(backend);
    CancelState * state = entry != record->observed.end() ? entry->second : nullptr;
    if (state == nullptr) {
        // Registration only ever takes g_states_mutex, so this is the one
        // place the two mutexes nest, in a single order.
        std::lock_guard<std::mutex> states_lock(g_states_mutex);
        auto registered = g_states.find(backend);
        if (registered == g_states.end()) return false;
        state = registered->second;
        record->observed.emplace(backend, state);
    }
    if (record->press_pending) {
        press_state(state, record);
        return true;
    }
    if (!state->pending.load(std::memory_order_acquire)) return false;

    // The epoch separates this run's own press from leftovers: a state stamped
    // at or before the run's start belongs to a run that ended without
    // consuming it, unless its owner is still active.
    const uint64_t epoch = state->epoch.load(std::memory_order_acquire);
    if (epoch <= record->start_epoch) {
        CancelRecord * owner = state->owner.load(std::memory_order_acquire);
        if (owner == nullptr || owner == record || !owner->active.load(std::memory_order_acquire)) {
            state->pending.store(false, std::memory_order_release);
        }
        return false;
    }
    return state->owner.load(std::memory_order_relaxed) == record;
}

bool take_cancel_attribution() noexcept {
    CancelRecord * record = t_current_record;
    if (record == nullptr) return false;
    bool attributed = false;
    std::lock_guard<std::mutex> lock(record->mutex);
    for (const auto & entry : record->observed) {
        CancelState * state = entry.second;
        if (!state->pending.load(std::memory_order_acquire)) continue;
        if (state->owner.load(std::memory_order_acquire) != record) continue;
        if (state->epoch.load(std::memory_order_acquire) <= record->start_epoch) continue;
        state->pending.store(false, std::memory_order_release);
        attributed = true;
    }
    return attributed;
}

} // namespace engine::core