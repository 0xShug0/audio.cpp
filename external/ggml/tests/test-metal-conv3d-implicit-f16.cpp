#include <ggml.h>
#include <ggml-backend.h>
#include <ggml-metal.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
struct Shape { int w, h, d, ic, oc, kernel, stride, padding, dilation, batch; };

void check(ggml_backend_t backend, const Shape & s) {
    auto * ctx = ggml_init({4*1024*1024, nullptr, true});
    ggml_backend_buffer_t buffer = nullptr;
    try {
        auto * x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, s.w, s.h, s.d, s.ic*s.batch);
        auto * w = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, s.kernel, s.kernel, s.kernel, s.ic*s.oc);
        auto * selected = ggml_conv_3d_direct(ctx, w, x,
            s.stride, s.stride, s.stride, s.padding, s.padding, s.padding,
            s.dilation, s.dilation, s.dilation, s.ic, s.batch, s.oc);
        ggml_conv_3d_direct_set_metal_implicit(selected);
        if (selected->op_params[12] != 3 || !ggml_backend_supports_op(backend, selected))
            throw std::runtime_error("Metal implicit dispatch unavailable");
        selected->op_params[12] = 2;
        if (ggml_backend_supports_op(backend, selected))
            throw std::runtime_error("Metal accepted CUDA-only dispatch");
        selected->op_params[12] = 3;
        auto * legacy = ggml_conv_3d(ctx, w, x, s.ic,
            s.stride, s.stride, s.stride, s.padding, s.padding, s.padding,
            s.dilation, s.dilation, s.dilation);
        auto * graph = ggml_new_graph(ctx);
        for (auto * output : {legacy, selected}) {
            ggml_set_output(output);
            ggml_build_forward_expand(graph, output);
        }
        buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (!buffer) throw std::runtime_error("allocation failed");
        std::vector<float> input(ggml_nelements(x)), actual(ggml_nelements(selected)), gold(actual.size());
        std::vector<ggml_fp16_t> weights(ggml_nelements(w));
        std::vector<double> oracle(actual.size()), product_rounding(actual.size());
        const int ow = selected->ne[0], oh = selected->ne[1], od = selected->ne[2];
        double worst = 0;
        for (int pattern = 0; pattern < 3; ++pattern) {
            for (size_t i = 0; i < input.size(); ++i)
                input[i] = pattern == 0 ? float(int(i%13) - 6)/16 :
                    pattern == 1 ? std::sin(float(i%997)*.017f)*.9f : 0.f;
            for (size_t i = 0; i < weights.size(); ++i)
                weights[i] = ggml_fp32_to_fp16(pattern == 0 ? float(int(i%11) - 5)/32 :
                    std::cos(float(i%337)*.031f)*.2f);
            ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
            ggml_backend_tensor_set(w, weights.data(), 0, ggml_nbytes(w));
            // Independent convolution of rounded inputs, alongside complete legacy GPU readback.
            for (int b = 0; b < s.batch; ++b) for (int c = 0; c < s.oc; ++c)
            for (int z = 0; z < od; ++z) for (int y = 0; y < oh; ++y) for (int col = 0; col < ow; ++col) {
                double sum = 0, rounding = 0;
                for (int ic = 0; ic < s.ic; ++ic) for (int kz = 0; kz < s.kernel; ++kz)
                for (int ky = 0; ky < s.kernel; ++ky) for (int kx = 0; kx < s.kernel; ++kx) {
                    const int ix = col*s.stride + kx*s.dilation - s.padding;
                    const int iy = y*s.stride + ky*s.dilation - s.padding;
                    const int iz = z*s.stride + kz*s.dilation - s.padding;
                    if (ix < 0 || ix >= s.w || iy < 0 || iy >= s.h || iz < 0 || iz >= s.d) continue;
                    const size_t xi = (((b*s.ic + ic)*s.d + iz)*s.h + iy)*s.w + ix;
                    const size_t wi = (((c*s.ic + ic)*s.kernel + kz)*s.kernel + ky)*s.kernel + kx;
                    const double product = double(ggml_fp16_to_fp32(ggml_fp32_to_fp16(input[xi]))) * ggml_fp16_to_fp32(weights[wi]);
                    sum += product;
                    rounding += std::abs(product - ggml_fp16_to_fp32(ggml_fp32_to_fp16(float(product))));
                }
                const size_t index = (((b*s.oc + c)*od + z)*oh + y)*ow + col;
                oracle[index] = sum;
                product_rounding[index] = rounding;
            }
            std::vector<float> first;
            for (int repeat = 0; repeat < 2; ++repeat) {
                if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
                    throw std::runtime_error("compute failed");
                ggml_backend_tensor_get(selected, actual.data(), 0, ggml_nbytes(selected));
                ggml_backend_tensor_get(legacy, gold.data(), 0, ggml_nbytes(legacy));
                for (size_t i = 0; i < actual.size(); ++i) {
                    const double tolerance = pattern == 0 || pattern == 2 ? 0 : 5e-5 + 5e-5*std::abs(oracle[i]);
                    worst = std::max(worst, std::abs(actual[i] - oracle[i]));
                    // Legacy's small-OC F16/F16 mul_mv rounds each product to half;
                    // MMA accumulates full half-products in float. Bound that difference
                    // by the measured sum of per-product half rounding, not a loose epsilon.
                    const double legacy_tolerance = tolerance + product_rounding[i];
                    if (!std::isfinite(actual[i]) || !std::isfinite(gold[i]) ||
                        std::abs(actual[i] - oracle[i]) > tolerance ||
                        std::abs(gold[i] - oracle[i]) > legacy_tolerance ||
                        std::abs(actual[i] - gold[i]) > legacy_tolerance) {
                        std::cerr << "index=" << i << " selected=" << actual[i] << " legacy=" << gold[i]
                                  << " oracle=" << oracle[i] << '\n';
                        throw std::runtime_error("Conv3D parity failure");
                    }
                }
                if (repeat && actual != first) throw std::runtime_error("non-repeatable result");
                first = actual;
            }
        }
        std::cout << "PASS " << s.w << 'x' << s.h << 'x' << s.d << " IC=" << s.ic << " OC=" << s.oc
                  << " K=" << s.kernel << " batch=" << s.batch << " max_abs=" << worst << '\n';
    } catch (...) {
        if (buffer) ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        throw;
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}
}

int main() {
    auto * backend = ggml_backend_metal_init();
    if (!backend) return 77;
    try {
        for (const auto & s : std::vector<Shape>{
            {8, 7, 3, 3, 5, 3, 1, 1, 1, 1},
            {11, 9, 4, 32, 33, 3, 1, 1, 1, 2},
            {7, 5, 3, 2, 7, 7, 1, 3, 1, 1},
            {8, 8, 4, 8, 32, 3, 1, 1, 1, 1},
            {9, 7, 5, 3, 9, 3, 2, 1, 1, 2},
            {9, 8, 5, 3, 7, 3, 1, 2, 2, 1},
            {3, 3, 1, 1, 1, 7, 1, 3, 1, 1},
        }) check(backend, s);
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        ggml_backend_free(backend);
        return 1;
    }
    ggml_backend_free(backend);
    return 0;
}
