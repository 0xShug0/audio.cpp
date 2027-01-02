#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/modules/unet.h"
#include "test_assert.h"
#include "test_cpu_threads.h"

#include <cmath>
#include <iostream>

using namespace engine;
using test::require;

namespace {

void check_skip_order(core::ExecutionContext & execution) {
    core::PreparedGraph graph(execution, {"unet.skips", 1 << 20, 256});
    auto & ctx = graph.build_context();
    auto x = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({1, 1, 3}));
    ggml_set_input(x.tensor);
    modules::UNetStages stages;
    stages.encoder = [&](size_t, core::TensorValue h) {
        return modules::ScaleBiasModule({2, 0}).build(ctx, h);
    };
    stages.middle = [&](core::TensorValue h) { return modules::ScaleBiasModule({-1, 0}).build(ctx, h); };
    stages.decoder = [](size_t, core::TensorValue h) { return h; };
    auto y = modules::UNetModule({2}).build(ctx, x, stages);
    ggml_set_output(y.tensor);
    ggml_build_forward_expand(graph.graph(), y.tensor);
    graph.allocate();
    core::write_tensor_f32(x, {1, 2, 3});
    graph.compute();
    require(core::read_tensor_f32(y.tensor) == std::vector<float>{-4,-8,-12, 4,8,12, 2,4,6},
        "channel order must be bottleneck, deepest skip, shallowest skip");
}

void check_reuse(core::ExecutionContext & execution) {
    for (int width : {7, 7, 3, 7}) {
        core::PreparedGraph graph(execution, {"unet.add", 1 << 20, 256});
        auto & ctx = graph.build_context();
        const auto shape = core::TensorShape::from_dims({1, 1, 2, width});
        auto x = core::make_tensor(ctx, GGML_TYPE_F32, shape);
        auto y = core::make_tensor(ctx, GGML_TYPE_F32, shape);
        auto time = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({1}));
        ggml_set_input(x.tensor);
        ggml_set_input(y.tensor);
        ggml_set_input(time.tensor);
        modules::UNetStages stages;
        stages.encoder = [&](size_t, core::TensorValue h) { return modules::AddModule().build(ctx, h, y); };
        stages.middle = [&](core::TensorValue h) {
            return core::wrap_tensor(ggml_mul(ctx.ggml, h.tensor, time.tensor), h.shape);
        };
        stages.decoder = [](size_t, core::TensorValue h) { return h; };
        auto out = modules::UNetModule({1, modules::UNetSkip::Add}).build(ctx, x, stages);
        ggml_set_output(out.tensor);
        ggml_build_forward_expand(graph.graph(), out.tensor);
        graph.allocate();
        for (float t : {2.f, -3.f}) {
            const float a = t > 0 ? 2.f : -7.f;
            const float b = t > 0 ? -1.f : 4.f;
            core::write_tensor_f32(x, std::vector<float>(2 * width, a));
            core::write_tensor_f32(y, std::vector<float>(2 * width, b));
            core::write_tensor_f32(time, &t, 1);
            graph.compute();
            require(core::read_tensor_f32(out.tensor) == std::vector<float>(2 * width, (a + b) * (t + 1)),
                "stale step or conditioning");
        }
    }
}

void check_affine(core::ExecutionContext & execution) {
    // Zero first convolution and norm bias of two make the normalized response
    // exactly two. The center tap of the last convolution selects SiLU(2 * (1 + scale) + shift).
    core::BackendWeightStore store(execution.backend(), execution.backend_type(), "unet.weights", 1 << 20);
    const auto zero = store.make_f32(core::TensorShape::from_dims({1}), {0});
    const auto one = store.make_f32(core::TensorShape::from_dims({1}), {1});
    modules::UNetResBlock2dWeights w;
    w.in_norm = {one, zero};
    w.out_norm = {one, store.make_f32(core::TensorShape::from_dims({1}), {2})};
    auto kernel = core::TensorShape::from_dims({1, 1, 3, 3});
    w.in_conv = {store.make_f32(kernel, std::vector<float>(9, 0)), zero};
    w.out_conv = {store.make_f32(kernel, {0,0,0,0,1,0,0,0,0}), zero};
    w.projection = {store.make_f32(core::TensorShape::from_dims({2, 1}), {3, -1}),
        store.make_f32(core::TensorShape::from_dims({2}), {0, 0})};
    store.upload();
    core::PreparedGraph graph(execution, {"unet.affine", 1 << 20, 256});
    auto & ctx = graph.build_context();
    auto x = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({2, 1, 3, 5}));
    auto time = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({2, 1}));
    ggml_set_input(x.tensor);
    ggml_set_input(time.tensor);
    auto y = modules::UNetResBlock2dModule({1, 1e-5f, modules::UNetConditioning::ShiftScaleAfterNorm})
        .build(ctx, x, time, w);
    ggml_set_output(y.tensor);
    ggml_build_forward_expand(graph.graph(), y.tensor);
    graph.allocate();
    core::write_tensor_f32(x, std::vector<float>(30, 0));
    core::write_tensor_f32(time, {1, -3});
    graph.compute();
    const auto values = core::read_tensor_f32(y.tensor);
    require(values.size() == 30, "wrong residual shape");
    for (size_t i = 0; i < values.size(); ++i) {
        const float z = i < 15 ? 3 : -1;
        require(std::abs(values[i] - z / (1 + std::exp(-z))) < 0.001f, "affine batch mismatch");
    }
}

}  // namespace

int main(int argc, char ** argv) {
    if ((argc != 3 && argc != 5) || std::string(argv[1]) != "--log" ||
        (argc == 5 && std::string(argv[3]) != "--backend")) {
        std::cerr << "Usage: unet_test --log PATH [--backend cpu|cuda|vulkan]\n";
        return 1;
    }
    debug::LoggingConfig logging;
    logging.enabled = true;
    logging.file_path = argv[2];
    debug::configure_logging(logging);
    const auto started = std::chrono::steady_clock::now();
    try {
        auto type = core::BackendType::Cpu;
        if (argc == 5) {
            const std::string backend = argv[4];
            if (backend == "cuda") type = core::BackendType::Cuda;
            else if (backend == "vulkan") type = core::BackendType::Vulkan;
            else if (backend != "cpu") throw std::runtime_error("Unsupported test backend: " + backend);
        }
        core::ExecutionContext execution({type, 0, engine::test::cpu_threads(8)});
        check_skip_order(execution);
        check_reuse(execution);
        check_affine(execution);
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started));
        std::cout << "unet: PASS\n";
        return 0;
    } catch (const std::exception & error) {
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started));
        std::cerr << error.what() << '\n';
        return 1;
    }
}
