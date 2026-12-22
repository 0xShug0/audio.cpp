#include "engine/framework/core/backend.h"
#include "test_assert.h"

#include <exception>
#include <iostream>
#include <memory>

namespace {

ggml_backend_t fake_backend() {
    return reinterpret_cast<ggml_backend_t>(0x1);
}

void test_detach_preserves_observed_state() {
    const auto backend = fake_backend();
    engine::core::register_backend_cancellation_state(backend);
    auto run = std::make_shared<engine::core::RunCancellationState>();
    {
        auto scope = engine::core::enter_cancellable_run_scope(run);
        engine::test::require(!engine::core::should_refuse_dispatch(backend),
            "new run must not refuse its first dispatch");
        (void)engine::core::detach_backend_cancellation_state(backend);
        engine::core::request_run_cancellation(run);
        engine::test::require(engine::core::should_refuse_dispatch(backend),
            "observed state must survive registry detachment");
        engine::test::require(engine::core::is_run_cancelled(),
            "refused dispatch must be attributed to cancellation");
    }
    engine::test::require(!engine::core::is_run_cancelled(),
        "run scope must restore the previous thread state");
}

void test_runs_have_independent_cancellation() {
    const auto backend = fake_backend();
    engine::core::register_backend_cancellation_state(backend);
    auto first = std::make_shared<engine::core::RunCancellationState>();
    auto second = std::make_shared<engine::core::RunCancellationState>();
    {
        auto first_scope = engine::core::enter_cancellable_run_scope(first);
        engine::test::require(!engine::core::should_refuse_dispatch(backend),
            "first run must start without cancellation");
        {
            auto second_scope = engine::core::enter_cancellable_run_scope(second);
            engine::test::require(!engine::core::should_refuse_dispatch(backend),
                "second run must start without cancellation");
            engine::test::require(first->run_id.load() != second->run_id.load(),
                "each run must have a distinct run_id");

            engine::core::request_run_cancellation(first);
            engine::core::set_thread_run_cancellation_state(first);
            engine::test::require(engine::core::should_refuse_dispatch(backend),
                "first run must honor its own cancellation");
            engine::core::set_thread_run_cancellation_state(second);
            engine::test::require(!engine::core::should_refuse_dispatch(backend),
                "first run cancellation must not affect the second run");

            engine::core::request_run_cancellation(second);
            engine::test::require(engine::core::should_refuse_dispatch(backend),
                "second run must honor its own cancellation");
        }
    }
    engine::test::require(!engine::core::is_run_cancelled(),
        "nested run scopes must restore the previous thread state");
    (void)engine::core::detach_backend_cancellation_state(backend);
}

} // namespace

int main() try {
    test_detach_preserves_observed_state();
    test_runs_have_independent_cancellation();
    return 0;
} catch (const std::exception & error) {
    std::cerr << "cancel_state_test: " << error.what() << '\n';
    return 1;
}
