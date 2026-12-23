#pragma once

#include "engine/framework/core/backend.h"

#include <chrono>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>

namespace minitts::server {

// Returns true once the client has closed its side of the connection.
using ClientDisconnectProbe = std::function<bool()>;

// The client left before its result was ready, so nobody will read the response.
struct ClientDisconnectedError final : std::runtime_error {
    ClientDisconnectedError() : std::runtime_error("client disconnected before the request finished") {}
};

namespace detail {
inline thread_local const ClientDisconnectProbe * t_client_disconnect_probe = nullptr;
}

// Publishes the current request's probe to the model runs it makes on this thread.
// Handlers receive only the request body, and a recipe reaches run_model() through
// callbacks, so the probe travels beside them instead of through every signature.
// A null or empty probe leaves runs uninterrupted.
class ScopedClientDisconnectProbe {
public:
    explicit ScopedClientDisconnectProbe(const ClientDisconnectProbe * probe) noexcept
        : previous_(std::exchange(
              detail::t_client_disconnect_probe, probe != nullptr && *probe ? probe : nullptr)) {}
    ~ScopedClientDisconnectProbe() { detail::t_client_disconnect_probe = previous_; }

    ScopedClientDisconnectProbe(const ScopedClientDisconnectProbe &) = delete;
    ScopedClientDisconnectProbe & operator=(const ScopedClientDisconnectProbe &) = delete;

private:
    const ClientDisconnectProbe * previous_;
};

inline void throw_if_client_disconnected() {
    if (detail::t_client_disconnect_probe != nullptr && (*detail::t_client_disconnect_probe)()) {
        throw ClientDisconnectedError();
    }
}

// Makes the enclosing scope a cancellable run and cancels it when the client leaves.
// The compute thread is busy inside the model, so a helper thread does the polling;
// it exists only for requests that have a probe.
class CancelRunOnDisconnect {
public:
    CancelRunOnDisconnect() : probe_(detail::t_client_disconnect_probe) {
        if (probe_ == nullptr) {
            return;
        }
        run_ = std::make_shared<engine::core::RunCancellationState>();
        scope_.emplace(engine::core::enter_cancellable_run_scope(run_));
        watcher_ = std::thread([this] { watch(); });
    }

    ~CancelRunOnDisconnect() {
        if (watcher_.joinable()) {
            {
                std::lock_guard<std::mutex> lock(mutex_);
                finished_ = true;
            }
            finished_cv_.notify_one();
            watcher_.join();
        }
    }

    CancelRunOnDisconnect(const CancelRunOnDisconnect &) = delete;
    CancelRunOnDisconnect & operator=(const CancelRunOnDisconnect &) = delete;

    // True when a graph was refused or aborted. A run that finished before the
    // cancellation reached it is not stopped and its session is still good.
    bool stopped() const noexcept {
        return run_ != nullptr && run_->run_stopped.load(std::memory_order_acquire);
    }

private:
    static constexpr std::chrono::milliseconds kPollInterval{100};

    void watch() {
        std::unique_lock<std::mutex> lock(mutex_);
        while (!finished_) {
            if ((*probe_)()) {
                engine::core::request_run_cancellation(run_);
                return;
            }
            finished_cv_.wait_for(lock, kPollInterval, [this] { return finished_; });
        }
    }

    const ClientDisconnectProbe * probe_;
    std::shared_ptr<engine::core::RunCancellationState> run_;
    std::optional<engine::core::RunCancellationScope> scope_;
    std::mutex mutex_;
    std::condition_variable finished_cv_;
    bool finished_ = false;
    std::thread watcher_;
};

}  // namespace minitts::server
