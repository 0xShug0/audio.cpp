#pragma once

#ifdef _OPENMP
#include <omp.h>
#endif

namespace minitts::server {

// Applies the server's configured thread count to OpenMP on the calling thread.
// Matches audiocpp_cli's --threads behavior for work that runs on the main thread
// (startup, eager model loads, etc.).
inline void apply_omp_num_threads(int threads) noexcept {
#ifdef _OPENMP
    if (threads > 0) {
        omp_set_num_threads(threads);
    }
#else
    (void) threads;
#endif
}

// RAII guard that applies the server's configured thread count to OpenMP on the
// current thread and restores the previous OpenMP thread count on scope exit.
//
// OpenMP's nthreads-var ICV is per-thread: newly spawned std::thread workers
// (such as HTTP connection workers) initialize from OMP_NUM_THREADS / host CPU
// count rather than inheriting omp_set_num_threads() from main(). Scoping this
// around request handling, streaming callbacks, and model loading ensures every
// worker thread respects --threads / "threads" without leaking thread-local
// OpenMP state to callers or across requests if a model mutates it.
class ScopedOmpNumThreads {
public:
    explicit ScopedOmpNumThreads(int threads) noexcept {
#ifdef _OPENMP
        if (threads > 0) {
            previous_ = omp_get_max_threads();
            omp_set_num_threads(threads);
            active_ = true;
        }
#else
        (void) threads;
#endif
    }

    ~ScopedOmpNumThreads() {
#ifdef _OPENMP
        if (active_) {
            omp_set_num_threads(previous_);
        }
#endif
    }

    ScopedOmpNumThreads(const ScopedOmpNumThreads &) = delete;
    ScopedOmpNumThreads & operator=(const ScopedOmpNumThreads &) = delete;

private:
#ifdef _OPENMP
    int previous_ = 0;
    bool active_ = false;
#endif
};

}  // namespace minitts::server
