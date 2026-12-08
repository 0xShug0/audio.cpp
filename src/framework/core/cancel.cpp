#include "engine/framework/core/backend.h"

#include <atomic>

namespace engine::core {
namespace {

std::atomic<bool> g_cancel_requested{false};

} // namespace

void request_cancel() {
    g_cancel_requested.store(true, std::memory_order_release);
}

bool cancel_requested() {
    return g_cancel_requested.load(std::memory_order_acquire);
}

void clear_cancel() {
    g_cancel_requested.store(false, std::memory_order_relaxed);
}

} // namespace engine::core
