#pragma once

#include <cstdint>

#ifdef _OPENMP
#include <omp.h>
#include <thread>
#endif

namespace engine::core {

// Runs f(0) ... f(count - 1), which must not throw, on an OpenMP team that ends with the call. For work on the thread
// that loads a model: libgomp keeps the team of a thread until that thread exits and counts it as busy. Weights prepared
// on the loading thread and graphs computed on another one then make two teams, and once both together exceed the CPUs,
// every ggml_barrier sleeps in the kernel instead of spinning. Inside a parallel region it runs on the calling thread, as
// a nested region would.
template <typename Fn>
void for_each_on_transient_team(int64_t count, bool parallel, const Fn & f) {
#ifdef _OPENMP
    if (parallel && count > 1 && !omp_in_parallel()) {
        const int threads = omp_get_max_threads();
        std::thread([&] {
            #pragma omp parallel for schedule(static) num_threads(threads)
            for (int64_t i = 0; i < count; ++i) {
                f(i);
            }
        }).join();
        return;
    }
#else
    (void) parallel;
#endif
    for (int64_t i = 0; i < count; ++i) {
        f(i);
    }
}

}  // namespace engine::core
