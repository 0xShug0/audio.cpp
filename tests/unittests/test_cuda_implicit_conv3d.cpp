#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/modules/conv_modules.h"
#include "test_assert.h"

#include <cmath>
#include <iostream>
#include <optional>
#include <vector>

namespace {
using namespace engine;

void check(core::ExecutionContext & execution, int batch, int ic, int oc, int depth, int height, int width,
           int k, bool bias_enabled) {
    core::PreparedGraph graph(execution, {"implicit Conv3D", 4 * 1024 * 1024, 128});
    auto & ctx = graph.build_context();
    const int pad = k / 2;
    modules::Conv3dConfig config{ic, oc, k, k, k, 1, 1, 1, pad, pad, pad, 1, 1, 1, bias_enabled};
    auto input = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({batch * ic, depth, height, width}));
    auto weight = core::make_tensor(ctx, GGML_TYPE_F16, core::TensorShape::from_dims({oc * ic, k, k, k}));
    std::optional<core::TensorValue> bias;
    if (bias_enabled) bias = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({oc}));
    ggml_set_input(input.tensor);
    ggml_set_input(weight.tensor);
    if (bias) ggml_set_input(bias->tensor);
    const auto ordinary = modules::Conv3dModule(config).build(ctx, input, {weight, bias});
    ggml_build_forward_expand(graph.graph(), ordinary.tensor);
    bool im2col = false;
    for (int i = 0; i < ggml_graph_n_nodes(graph.graph()); ++i)
        im2col |= ggml_graph_node(graph.graph(), i)->op == GGML_OP_IM2COL_3D;
    test::require(im2col, "default Conv3D must use im2col");
    ggml_graph_clear(graph.graph());

    config.implicit_gemm = true;
    const auto output = modules::Conv3dModule(config).build(ctx, input, {weight, bias});
    ggml_set_output(output.tensor);
    ggml_build_forward_expand(graph.graph(), output.tensor);
    auto * conv = bias ? output.tensor->src[0] : output.tensor;
    test::require(conv->op == GGML_OP_CONV_3D && conv->op_params[12] == 2, "expected implicit Conv3D");
    test::require(ggml_backend_supports_op(execution.backend(), conv), "implicit Conv3D unsupported");
    conv->op_params[0] = 2;
    test::require(!ggml_backend_supports_op(execution.backend(), conv), "invalid stride accepted");
    conv->op_params[0] = 1;
    graph.allocate();
    const int volume = depth * height * width;
    std::vector<float> x(batch * ic * volume), w(oc * ic * k * k * k), b(oc);
    for (int pass = 0; pass < 2; ++pass) {
        for (size_t i = 0; i < x.size(); ++i) x[i] = 0.25f * std::sin(0.17f * i + pass);
        for (size_t i = 0; i < w.size(); ++i) w[i] = 0.07f * std::cos(0.31f * i - pass);
        if (bias) {
            for (int i = 0; i < oc; ++i) b[i] = (i - pass) * 0.01f;
            core::write_tensor_f32(*bias, b);
        }
        core::write_tensor_f32(input, x);
        core::write_tensor_f16(weight, w);
        for (auto & v : x) v = ggml_fp16_to_fp32(ggml_fp32_to_fp16(v));
        for (auto & v : w) v = ggml_fp16_to_fp32(ggml_fp32_to_fp16(v));
        graph.compute();
        const auto actual = core::read_tensor_f32(output.tensor);
        test::require_eq(actual.size(), size_t(batch * oc * volume), "output size");
        for (int n = 0; n < batch; ++n) for (int o = 0; o < oc; ++o) for (int i = 0; i < volume; ++i) {
            double sum = b[o];
            for (int c = 0; c < ic; ++c) for (int z = 0; z < k; ++z)
                for (int y = 0; y < k; ++y) for (int r = 0; r < k; ++r) {
                    const int iz = i / (width * height) + z - pad;
                    const int iy = i / width % height + y - pad;
                    const int ix = i % width + r - pad;
                    if (iz < 0 || iz >= depth || iy < 0 || iy >= height || ix < 0 || ix >= width) continue;
                    sum += x[(((n * ic + c) * depth + iz) * height + iy) * width + ix] *
                           w[(((o * ic + c) * k + z) * k + y) * k + r];
                }
            const float value = actual[(n * oc + o) * volume + i];
            test::require(std::isfinite(value), "nonfinite Conv3D result");
            test::require_close(value, float(sum), 0.0001f, "implicit Conv3D scalar reference");
        }
    }
}
} // namespace

int main() try {
    for (const auto & device : engine::core::list_backend_devices()) {
        if (device.backend != "CUDA") continue;
        engine::core::ExecutionContext execution({engine::core::BackendType::Cuda, 0, 2});
        check(execution, 2, 3, 67, 3, 5, 7, 3, true);
        check(execution, 1, 8, 2, 1, 9, 8, 3, false);
        check(execution, 2, 5, 3, 8, 7, 9, 7, false);
        check(execution, 1, 142, 22, 2, 3, 5, 7, true);
        std::cout << "4 implicit Conv3D scalar comparisons passed, two executions each\n";
        return 0;
    }
    return 77;
} catch (const std::exception & e) {
    std::cerr << e.what() << '\n';
    return 1;
}
