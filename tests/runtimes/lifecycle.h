#pragma once

#include "engine/framework/core/execution_context.h"
#include <ggml-cpu.h>
#include <string>
#include <iostream>
#include <stdexcept>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <type_traits>

template <bool FixedEmbedding, class Factory, class Encode, class Input, class Release>
void check_runtime_lifecycle(Factory make, Encode encode, const Input & a, const Input & b, const Input & c,
                             const Input & larger, Release release) {
    const auto fresh_a = encode(*make(), a);
    const auto fresh_b = encode(*make(), b);
    const auto fresh_c = encode(*make(), c);
    if (fresh_a.empty() || fresh_b.empty() || fresh_c.empty()) throw std::runtime_error("empty fresh reference");
    const auto fresh_large = encode(*make(), larger);
    if constexpr (FixedEmbedding) {
        if (larger.size() <= a.size() || fresh_large.size() != fresh_a.size() || fresh_large == fresh_a)
            throw std::runtime_error("Longer input must change the fixed-size embedding");
    } else {
        if (fresh_large.size() <= fresh_a.size()) throw std::runtime_error("Growth case did not increase output size");
    }
    bool passed = true;
    const auto check = [&](const char * phase, const auto & actual, const auto & expected) {
        const bool equal = actual == expected;
        size_t different = 0, nonfinite = 0;
        double error = 0, dot = 0, aa = 0, bb = 0;
        for (size_t i = 0; i < std::min(actual.size(), expected.size()); ++i) {
            const double x = actual[i], y = expected[i];
            different += actual[i] != expected[i];
            if (!std::isfinite(x) || !std::isfinite(y)) { ++nonfinite; continue; }
            error = std::max(error, std::abs(x - y));
            dot += x * y; aa += x * x; bb += y * y;
        }
        std::cout << std::setprecision(12) << phase << " exact=" << equal << " values=" << actual.size()
                  << " different=" << different << " nonfinite=" << nonfinite << " max_abs=" << error;
        if constexpr (std::is_floating_point_v<typename std::decay_t<decltype(actual)>::value_type>) {
            if (aa > 0 && bb > 0) std::cout << " cosine=" << dot / std::sqrt(aa * bb);
        }
        std::cout << std::endl;
        passed = passed && equal && nonfinite == 0;
    };
    {
        auto runtime = make();
        check("first_A", encode(*runtime, a), fresh_a);
        check("repeat_A", encode(*runtime, a), fresh_a);
        check("same_shape_B", encode(*runtime, b), fresh_b);
        check("return_A", encode(*runtime, a), fresh_a);
        check("changed_shape_C", encode(*runtime, c), fresh_c);
        check("shape_return_A", encode(*runtime, a), fresh_a);
        check("growth_D", encode(*runtime, larger), fresh_large);
        check("repeat_D", encode(*runtime, larger), fresh_large);
        check("growth_return_A", encode(*runtime, a), fresh_a);
        if constexpr (!std::is_same_v<Release, std::nullptr_t>) {
            release(*runtime);
            check("release_reprepare_A", encode(*runtime, a), fresh_a);
            release(*runtime);
            release(*runtime);
            check("double_release_reprepare_B", encode(*runtime, b), fresh_b);
        }
    }
    check("destroy_recreate_A", encode(*make(), a), fresh_a);
    if (!passed) throw std::runtime_error("framework runtime lifecycle output changed");
}

// Prepared CPU plans capture the callback and its data when built. Keep the
// state alive until the runtime is destroyed, including on exceptional exits.
template<class Factory, class Run, class Input, class Backend, class AfterRetry = std::nullptr_t>
void check_runtime_abort_retry(Factory make, Run run, const Input & a, const Input & interrupted,
                               const char * midpoint_error, const char * first_error, Backend backend,
                               AfterRetry after_retry = nullptr) {
    struct AbortState { size_t calls = 0, stop = 0; } state;
    const auto expected = run(*make(), a);
    auto runtime = make();
    struct ClearCallback {
        ggml_backend_t handle;
        ~ClearCallback() { ggml_backend_cpu_set_abort_callback(handle, nullptr, nullptr); }
    } cleanup{backend(*runtime)};
    ggml_backend_cpu_set_abort_callback(cleanup.handle, [](void * data) {
        auto & s = *static_cast<AbortState *>(data);
        ++s.calls;
        return s.stop && s.calls >= s.stop;
    }, &state);
    if (run(*runtime, a) != expected) throw std::runtime_error("CPU callback changed output");
    const auto total = state.calls;
    const auto interrupt = [&](size_t stop, const char * message) {
        state.calls = 0;
        state.stop = stop;
        try { (void)run(*runtime, interrupted); }
        catch (const std::runtime_error & error) {
            if (state.calls < stop || std::string(error.what()) != message) throw;
            state.stop = 0;
            std::cout << "abort_at=" << stop << " error=" << message << std::endl;
            return;
        }
        throw std::runtime_error("Runtime did not report the requested graph abort");
    };
    if (first_error) interrupt(1, first_error);
    interrupt(std::max(size_t{1}, total / 2), midpoint_error);
    const auto actual = run(*runtime, a);
    if (expected.empty() || actual != expected) throw std::runtime_error("Retry differs from fresh runtime");
    if constexpr (!std::is_same_v<AfterRetry, std::nullptr_t>) after_retry(*runtime);
    std::cout << "abort_retry_A exact=1 full_callbacks=" << total << std::endl;
}

// Device counters include other processes and allocator caches. Report each
// phase separately and verify execution on the same context after teardown.
template<class Factory, class Run, class Input, class Release>
void check_runtime_memory_cycles(const engine::core::ExecutionContext & execution, Factory make, Run run,
                                 const Input & a, Release release, bool verify_separate_release = false) {
    if (execution.backend_type() == engine::core::BackendType::Cpu)
        throw std::invalid_argument("--memory-cycles requires a device backend");
    const auto used = [&] {
        ggml_backend_synchronize(execution.backend());
        const auto snapshot = engine::core::query_backend_memory(execution.backend(), execution.config().device);
        if (!snapshot.available) throw std::runtime_error("backend memory reporting unavailable");
        return snapshot.used_bytes;
    };
    const auto expected = run(*make(), a);
    const auto baseline = used();
    for (int cycle = 0; cycle < 4; ++cycle) {
        const auto before = used();
        auto runtime = make();
        if (run(*runtime, a) != expected || run(*runtime, a) != expected)
            throw std::runtime_error("Memory cycle output changed");
        const auto loaded = used();
        auto after_graphs = loaded;
        // Alternate explicit graph release and destruction with live graphs.
        if constexpr (!std::is_same_v<Release, std::nullptr_t>) {
            if (cycle % 2 || verify_separate_release) {
                release(*runtime);
                after_graphs = used();
                std::cout << "graphs_released_bytes=" << after_graphs << " ";
            }
        }
        runtime.reset();
        const auto released = used();
        std::cout << "destroy_cycle=" << cycle << " before_bytes=" << before
                  << " loaded_bytes=" << loaded << " released_bytes=" << released << std::endl;
        if (released >= loaded || released > baseline || released > before)
            throw std::runtime_error("Device memory did not return to the warmed baseline");
        if (verify_separate_release && (after_graphs >= loaded || released >= after_graphs))
            throw std::runtime_error("Graph and weight release must each reclaim device memory");
    }
    if (run(*make(), a) != expected) throw std::runtime_error("Execution after destruction changed");
    std::cout << "context_reuse_A exact=1" << std::endl;
}

struct RuntimeLifecycleSuite {
    engine::core::ExecutionContext & execution;

    template<bool FixedEmbedding = false, class Factory, class Run, class Input, class Release, class Backend = std::nullptr_t>
    void run(Factory make, Run invoke, const Input & a, const Input & b, const Input & c,
             const Input & larger, Release release, const char * midpoint_error, const char * first_error = nullptr,
             Backend backend = nullptr) const {
        check_runtime_lifecycle<FixedEmbedding>(make, invoke, a, b, c, larger, release);
        if (execution.backend_type() == engine::core::BackendType::Cpu) {
            check_runtime_abort_retry(make, invoke, a, b, midpoint_error, first_error, [&](auto & runtime) {
                if constexpr (std::is_same_v<Backend, std::nullptr_t>) return execution.backend();
                else return backend(runtime);
            });
        } else {
            check_runtime_memory_cycles(execution, make, invoke, a, release);
        }
    }
};
