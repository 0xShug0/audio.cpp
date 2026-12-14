#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/modules/conv_modules.h"
#include "test_assert.h"

#include <cmath>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

namespace {
void check_opt_in() {
    using namespace engine;
    auto * ctx = ggml_init({4 * 1024 * 1024, nullptr, true});
    for (auto backend : {core::BackendType::Metal, core::BackendType::Cpu,
                         core::BackendType::Cuda, core::BackendType::Hip, core::BackendType::Vulkan}) {
        for (auto type : {GGML_TYPE_F16, GGML_TYPE_F32}) for (int channels : {31, 32}) for (bool enabled : {false, true}) {
            core::ModuleBuildContext build{ctx, nullptr, backend};
            auto config = modules::Conv2dConfig{channels, 17, 3, 3, 1, 1, 1, 1, 1, 1, false};
            config.implicit_gemm = enabled;
            auto * x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 9, 7, channels, 1);
            auto * w = ggml_new_tensor_4d(ctx, type, 3, 3, channels, 17);
            auto * output = modules::Conv2dModule(config).build(build,
                core::wrap_tensor(x, core::TensorShape::from_dims({1, channels, 7, 9})),
                {core::wrap_tensor(w, core::TensorShape::from_dims({17, channels, 3, 3}), type), std::nullopt}).tensor;
            const bool metal = enabled && backend == core::BackendType::Metal && channels == 32;
            const bool vulkan = enabled && backend == core::BackendType::Vulkan;
#ifdef GGML_USE_MUSA
            const bool cuda = false;
#else
            const bool cuda = enabled && type == GGML_TYPE_F16 &&
                (backend == core::BackendType::Cuda || backend == core::BackendType::Hip);
#endif
            if (output->op != (metal || vulkan || cuda ? GGML_OP_CONV_2D : GGML_OP_CONT) ||
                (output->op == GGML_OP_CONV_2D && (output->op_params[8] != metal || output->op_params[9] != cuda))) {
                ggml_free(ctx);
                throw std::runtime_error("unexpected implicit convolution dispatch");
            }
        }
    }
    ggml_free(ctx);
}


struct Shape {
    int batch, channels, outputs, height, width, kh, kw, sh, sw, ph, pw, dh, dw;
};

void check(const Shape & s, bool depthwise, bool bias_enabled,
    engine::modules::Conv2dLayout layout, engine::modules::Conv2dImpl impl,
    engine::core::BackendType backend = engine::core::BackendType::Cpu, bool implicit_gemm = false) {
    using namespace engine;
    const bool last = layout == modules::Conv2dLayout::ChannelsLast;
    const int outputs = depthwise ? s.channels : s.outputs;
    const int inputs_per_group = depthwise ? 1 : s.channels;
    const int oh = (s.height + 2 * s.ph - s.dh * (s.kh - 1) - 1) / s.sh + 1;
    const int ow = (s.width + 2 * s.pw - s.dw * (s.kw - 1) - 1) / s.sw + 1;
    const auto input_shape = last
        ? core::TensorShape::from_dims({s.batch, s.height, s.width, s.channels})
        : core::TensorShape::from_dims({s.batch, s.channels, s.height, s.width});
    const auto expected_shape = last
        ? core::TensorShape::from_dims({s.batch, oh, ow, outputs})
        : core::TensorShape::from_dims({s.batch, outputs, oh, ow});
    const auto index = [last](int n, int c, int h, int w, int channels, int height, int width) {
        return static_cast<size_t>(last ? ((n * height + h) * width + w) * channels + c
                                      : ((n * channels + c) * height + h) * width + w);
    };
    core::ExecutionContext execution({backend, 0, 2});
    core::PreparedGraph graph(execution, {"conv2d scalar reference", 4 * 1024 * 1024, 1024});
    auto & ctx = graph.build_context();
    auto input = core::make_tensor(ctx, GGML_TYPE_F32, input_shape);
    auto weight = core::make_tensor(ctx, implicit_gemm ? GGML_TYPE_F16 : GGML_TYPE_F32,
        core::TensorShape::from_dims({outputs, inputs_per_group, s.kh, s.kw}));
    std::optional<core::TensorValue> bias;
    if (bias_enabled) bias = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({outputs}));
    ggml_set_input(input.tensor);
    ggml_set_input(weight.tensor);
    if (bias) ggml_set_input(bias->tensor);
    core::TensorValue output;
    if (depthwise) {
        modules::DepthwiseConv2dConfig config{s.channels, s.kh, s.kw, s.sh, s.sw, s.ph, s.pw, s.dh, s.dw, bias_enabled};
        if (impl != modules::Conv2dImpl::Default) config.impl = impl;
        const modules::DepthwiseConv2dModule module(config);
        output = last ? module.build(ctx, input, {weight, bias}, layout) : module.build(ctx, input, {weight, bias});
    } else {
        modules::Conv2dConfig config{s.channels, outputs, s.kh, s.kw, s.sh, s.sw, s.ph, s.pw, s.dh, s.dw, bias_enabled};
        if (impl != modules::Conv2dImpl::Default) config.impl = impl;
        config.implicit_gemm = implicit_gemm;
        const modules::Conv2dModule module(config);
        output = last ? module.build(ctx, input, {weight, bias}, layout) : module.build(ctx, input, {weight, bias});
    }
    for (size_t axis = 0; axis < expected_shape.rank; ++axis)
        test::require_eq(output.shape.dims[axis], expected_shape.dims[axis], "convolution output dimension");
    output = core::ensure_backend_addressable_layout(ctx, output);
    ggml_set_output(output.tensor);
    ggml_build_forward_expand(graph.graph(), output.tensor);
    graph.allocate();
    std::vector<float> x(static_cast<size_t>(input_shape.num_elements()));
    std::vector<float> w(static_cast<size_t>(outputs * inputs_per_group * s.kh * s.kw));
    std::vector<float> b(static_cast<size_t>(outputs));
    // Reuse the same graph with different inputs and weights to catch stale data.
    for (int pass = 0; pass < 2; ++pass) {
        for (size_t i = 0; i < x.size(); ++i) x[i] = 0.25F * std::sin(0.31F * static_cast<float>(i) + pass);
        for (size_t i = 0; i < w.size(); ++i) w[i] = 0.2F * std::cos(0.17F * static_cast<float>(i) - pass);
        for (size_t i = 0; i < b.size(); ++i) b[i] = 0.03F * static_cast<float>(static_cast<int>(i) - 2 + pass);
        core::write_tensor_f32(input, x);
        if (implicit_gemm) {
            core::write_tensor_f16(weight, w);
            for (auto & value : x) value = ggml_fp16_to_fp32(ggml_fp32_to_fp16(value));
            for (auto & value : w) value = ggml_fp16_to_fp32(ggml_fp32_to_fp16(value));
        } else {
            core::write_tensor_f32(weight, w);
        }
        if (bias) core::write_tensor_f32(*bias, b);
        graph.compute();
        const auto actual = core::read_tensor_f32(output.tensor);
        test::require_eq(actual.size(), static_cast<size_t>(expected_shape.num_elements()), "convolution output size");
        for (int n = 0; n < s.batch; ++n) for (int oc = 0; oc < outputs; ++oc)
            for (int h = 0; h < oh; ++h) for (int v = 0; v < ow; ++v) {
                double expected = bias_enabled ? b[static_cast<size_t>(oc)] : 0.0;
                for (int ic = 0; ic < inputs_per_group; ++ic)
                    for (int kh = 0; kh < s.kh; ++kh) for (int kw = 0; kw < s.kw; ++kw) {
                        const int ih = h * s.sh - s.ph + kh * s.dh;
                        const int iw = v * s.sw - s.pw + kw * s.dw;
                        if (ih < 0 || ih >= s.height || iw < 0 || iw >= s.width) continue;
                        const auto xi = index(n, depthwise ? oc : ic, ih, iw, s.channels, s.height, s.width);
                        const auto wi = static_cast<size_t>(((oc * inputs_per_group + ic) * s.kh + kh) * s.kw + kw);
                        expected += static_cast<double>(x[xi]) * w[wi];
                    }
                const auto oi = index(n, oc, h, v, outputs, oh, ow);
                test::require(std::isfinite(actual[oi]), "convolution produced non-finite output");
                test::require_close(actual[oi], static_cast<float>(expected), 2e-5F,
                    std::string(depthwise ? "depthwise" : "conv2d") + (last ? " ChannelsLast" : " ChannelsFirst") +
                    (implicit_gemm ? " implicit GEMM" : impl == modules::Conv2dImpl::Direct ? " Direct" :
                        impl == modules::Conv2dImpl::Default ? " Default" : " ChannelFast"));
            }
    }
}

}  // namespace

int main() try {
    check_opt_in();
    using namespace engine::modules;
    const Shape cases[] = {
        {1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1},
        {2, 3, 5, 7, 9, 3, 3, 1, 1, 1, 1, 1, 1},
        {1, 5, 3, 8, 11, 3, 2, 2, 1, 1, 0, 1, 1},
        {2, 3, 7, 9, 10, 2, 3, 1, 2, 0, 2, 2, 2},
        {1, 4, 3, 5, 7, 1, 1, 2, 2, 0, 0, 1, 1},
    };
    int count = 0;
    for (const auto & shape : cases) for (bool depthwise : {false, true}) for (bool bias : {false, true})
        for (auto layout : {Conv2dLayout::ChannelsFirst, Conv2dLayout::ChannelsLast})
            for (auto impl : {Conv2dImpl::Default, Conv2dImpl::ChannelFast}) {
                check(shape, depthwise, bias, layout, impl);
                ++count;
            }
    for (const auto & device : engine::core::list_backend_devices()) {
        if (device.backend != "CUDA" && device.backend != "ROCm") continue;
        const auto backend = device.backend == "ROCm" ? engine::core::BackendType::Hip : engine::core::BackendType::Cuda;
        const Shape gpu_cases[] = {
            {2, 16, 9, 8, 13, 1, 1, 1, 1, 0, 0, 1, 1},
            {2, 17, 67, 9, 11, 3, 3, 1, 1, 1, 1, 1, 1},
            {1, 8, 2, 13, 17, 7, 7, 1, 1, 3, 3, 1, 1},
            {1, 11, 7, 12, 9, 2, 3, 1, 2, 0, 2, 2, 2},
        };
        for (const auto & shape : gpu_cases) {
            check(shape, false, true, Conv2dLayout::ChannelsFirst, Conv2dImpl::Direct, backend);
            check(shape, false, true, Conv2dLayout::ChannelsFirst, Conv2dImpl::Default, backend, true);
            count += 2;
        }
        break;
    }
    std::cout << count << " convolution cases passed against scalar reference (two executions each)\n";
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << '\n';
    return 1;
}
