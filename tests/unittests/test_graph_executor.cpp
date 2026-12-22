#include "engine/framework/runtime/graph_executor.h"
#include "engine/framework/core/execution_context.h"
#include "test_assert.h"

#include <iostream>
#include <memory>
#include <string>

namespace {

namespace core = engine::core;
using engine::test::require;

}  // namespace

int main() try {
    core::BackendConfig config;
    config.type = core::BackendType::Cpu;
    config.threads = 1;
    core::ExecutionContext execution(config);

    ggml_init_params params{};
    params.mem_size = 16 * 1024 * 1024;
    params.no_alloc = true;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init(params), &ggml_free);
    require(ctx != nullptr, "graph executor test context allocation");

    auto * input = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 4);
    auto * output = ggml_add(ctx.get(), input, input);
    ggml_set_input(input);
    ggml_set_output(output);

    auto run = std::make_shared<core::RunCancellationState>();
    {
        auto scope = core::enter_cancellable_run_scope(run);
        core::request_run_cancellation(run);
        engine::runtime::GraphExecutor executor(execution);
        const auto expect_failure = [&](int warmup, const char * expected) {
            std::string message;
            try {
                (void)executor.run(ctx.get(), output, warmup, 1);
            } catch (const std::exception & error) {
                message = error.what();
            }
            require(message.find(expected) != std::string::npos,
                    std::string("expected graph failure '") + expected + "', got '" + message + "'");
        };

        expect_failure(1, "GraphExecutor warmup graph compute failed");
        expect_failure(0, "GraphExecutor iteration graph compute failed");
        require(run->run_stopped.load(), "cancelled dispatch must be marked as stopped");
    }

    return 0;
} catch (const std::exception & error) {
    std::cerr << "graph_executor_test: " << error.what() << '\n';
    return 1;
}
