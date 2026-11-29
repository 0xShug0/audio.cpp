#include <ggml.h>
#include <ggml-backend.h>
#include <ggml-metal.h>
#include "engine/framework/modules/conv_modules.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
struct Shape { int w, h, ic, oc, kw, kh, sw, sh, pw, ph, dw, dh, batch; };

void gates() {
    using namespace engine;
    auto * ctx = ggml_init({4*1024*1024, nullptr, true});
    for (auto backend : {core::BackendType::Cpu, core::BackendType::Cuda,
                         core::BackendType::Vulkan, core::BackendType::Metal}) {
        for (bool enabled : {false, true}) for (int channels : {31, 32}) {
            core::ModuleBuildContext build{ctx, nullptr, backend};
            auto c = modules::Conv2dConfig{channels, 17, 3, 3, 1, 1, 1, 1, 1, 1, false};
            c.implicit_gemm = enabled;
            auto * x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 9, 7, channels, 1);
            auto * w = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 3, 3, channels, 17);
            auto * y = modules::Conv2dModule(c).build(build,
                core::wrap_tensor(x, core::TensorShape::from_dims({1, channels, 7, 9})),
                {core::wrap_tensor(w, core::TensorShape::from_dims({17, channels, 3, 3})), std::nullopt}).tensor;
            const bool selected = y->op == GGML_OP_CONV_2D && y->op_params[8] == 1;
            if (selected != (enabled && backend == core::BackendType::Metal && channels == 32))
                throw std::runtime_error("F16 lowering escaped its opt-in/backend/shape gate");
            if (!selected && y->op != GGML_OP_CONT)
                throw std::runtime_error("ordinary F16 convolution graph changed");
        }
    }
    ggml_free(ctx);
}

void check(ggml_backend_t backend, const Shape & s) {
    using namespace engine;
    auto * ctx = ggml_init({4*1024*1024, nullptr, true});
    ggml_backend_buffer_t buffer = nullptr;
    try {
        auto * backing = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, s.w + 3, s.h + 2, s.ic, s.batch);
        auto * x = ggml_view_4d(ctx, backing, s.w, s.h, s.ic, s.batch,
            backing->nb[1], backing->nb[2], backing->nb[3], backing->nb[1] + sizeof(float));
        auto * w = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, s.kw, s.kh, s.ic, s.oc);
        core::ModuleBuildContext build{ctx, nullptr, core::BackendType::Metal};
        auto c = modules::Conv2dConfig{s.ic, s.oc, s.kh, s.kw, s.sh, s.sw, s.ph, s.pw, s.dh, s.dw, false};
        c.implicit_gemm = true;
        auto weight = core::wrap_tensor(w, core::TensorShape::from_dims({s.oc, s.ic, s.kh, s.kw}));
        auto * selected = modules::Conv2dModule(c).build(build,
            core::wrap_tensor(x, core::TensorShape::from_dims({s.batch, s.ic, s.h, s.w})),
            {weight, std::nullopt}).tensor;
        if (selected->op != GGML_OP_CONV_2D || selected->op_params[8] != 1 ||
            selected->type != GGML_TYPE_F32 || selected->src[0]->type != GGML_TYPE_F16 ||
            selected->src[2]->type != GGML_TYPE_F16 || selected->src[3]->type != GGML_TYPE_F16 ||
            ggml_nbytes(selected->src[2]) != ggml_nbytes(w) ||
            ggml_nbytes(selected->src[3]) != size_t(ggml_nelements(x))*sizeof(ggml_fp16_t))
            throw std::runtime_error("F16 packs were not selected or weights were promoted");
        if (!ggml_backend_supports_op(backend, selected)) throw std::runtime_error("F16 kernel unsupported");
        auto * packed = selected->src[3];
        selected->src[3] = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, s.ic, s.w, s.h, s.batch);
        if (ggml_backend_supports_op(backend, selected)) throw std::runtime_error("accepted wrong packed-input dtype");
        selected->src[3] = packed;
        auto * legacy = ggml_conv_2d(ctx, w, ggml_cont(ctx, x), s.sw, s.sh, s.pw, s.ph, s.dw, s.dh);
        auto * channel_input = ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 0, 3));
        auto * channel_output = modules::Conv2dModule(c).build(build,
            core::wrap_tensor(channel_input, core::TensorShape::from_dims({s.batch, s.h, s.w, s.ic})),
            {weight, std::nullopt}, modules::Conv2dLayout::ChannelsLast).tensor;
        auto * graph = ggml_new_graph(ctx);
        for (auto * output : {legacy, selected, channel_output}) {
            ggml_set_output(output);
            ggml_build_forward_expand(graph, output);
        }
        buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (!buffer) throw std::runtime_error("allocation failed");
        std::vector<float> xv(ggml_nelements(backing)), actual(ggml_nelements(selected)), gold(actual.size()), first;
        std::vector<ggml_fp16_t> wv(ggml_nelements(w));
        std::vector<double> oracle(actual.size());
        const int ow = selected->ne[0], oh = selected->ne[1];
        double worst = 0;
        for (int pattern = 0; pattern < 3; ++pattern) {
            for (size_t i = 0; i < xv.size(); ++i)
                xv[i] = pattern == 2 ? 65536.f : pattern == 0 ? float(int(i%13) - 6)/16 : std::sin(float(i%997)*.017f)*.9f;
            for (size_t i = 0; i < wv.size(); ++i)
                wv[i] = ggml_fp32_to_fp16(pattern == 2 ? 1.f : pattern == 0 ? float(int(i%11) - 5)/32 : std::cos(float(i%337)*.031f)*.2f);
            ggml_backend_tensor_set(backing, xv.data(), 0, ggml_nbytes(backing));
            ggml_backend_tensor_set(w, wv.data(), 0, ggml_nbytes(w));
            // Independent double convolution of the explicitly rounded F16 operands.
            for (int b = 0; b < s.batch; ++b) for (int oc = 0; oc < s.oc; ++oc)
            for (int y = 0; y < oh; ++y) for (int col = 0; col < ow; ++col) {
                double sum = 0;
                for (int ic = 0; ic < s.ic; ++ic) for (int ky = 0; ky < s.kh; ++ky) for (int kx = 0; kx < s.kw; ++kx) {
                    const int ix = col*s.sw + kx*s.dw - s.pw, iy = y*s.sh + ky*s.dh - s.ph;
                    if (ix < 0 || ix >= s.w || iy < 0 || iy >= s.h) continue;
                    const size_t xi = ((b*s.ic + ic)*(s.h + 2) + iy + 1)*(s.w + 3) + ix + 1;
                    const size_t wi = ((oc*s.ic + ic)*s.kh + ky)*s.kw + kx;
                    sum += double(ggml_fp16_to_fp32(ggml_fp32_to_fp16(xv[xi]))) * ggml_fp16_to_fp32(wv[wi]);
                }
                oracle[((b*s.oc + oc)*oh + y)*ow + col] = sum;
            }
            for (int repeat = 0; repeat < 2; ++repeat) {
                if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) throw std::runtime_error("compute failed");
                ggml_backend_tensor_get(selected, actual.data(), 0, ggml_nbytes(selected));
                ggml_backend_tensor_get(legacy, gold.data(), 0, ggml_nbytes(legacy));
                std::vector<float> channel_values(actual.size());
                ggml_backend_tensor_get(channel_output, channel_values.data(), 0, ggml_nbytes(channel_output));
                for (size_t i = 0; i < actual.size(); ++i) {
                    if (std::isinf(oracle[i])) {
                        if (actual[i] != oracle[i] || gold[i] != oracle[i]) throw std::runtime_error("F16 overflow classification mismatch");
                        continue;
                    }
                    const double tolerance = pattern == 0 ? 0 : 3e-5 + 3e-5*std::abs(oracle[i]);
                    worst = std::max(worst, std::abs(actual[i] - oracle[i]));
                    if (!std::isfinite(actual[i]) || !std::isfinite(gold[i]) ||
                        std::abs(actual[i] - oracle[i]) > tolerance || std::abs(actual[i] - gold[i]) > tolerance)
                        throw std::runtime_error("F16 kernel disagrees with legacy GPU or independent double");
                }
                for (int b = 0; b < s.batch; ++b) for (int oc = 0; oc < s.oc; ++oc)
                for (int y = 0; y < oh; ++y) for (int col = 0; col < ow; ++col)
                    if (channel_values[((b*oh + y)*ow + col)*s.oc + oc] != actual[((b*s.oc + oc)*oh + y)*ow + col])
                        throw std::runtime_error("channels-last mismatch");
                if (repeat && actual != first) throw std::runtime_error("repeated output changed");
                first = actual;
            }
        }
        std::cout << "PASS " << s.w << 'x' << s.h << " IC=" << s.ic << " OC=" << s.oc
                  << " batch=" << s.batch << " max_abs=" << worst << '\n';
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
    gates();
    auto backend = ggml_backend_metal_init();
    if (!backend) return 77;
    int result = 0;
    try {
        for (const auto & s : {
            Shape{1,1,32,1,1,1,1,1,0,0,1,1,2},
            Shape{8,8,32,32,1,1,1,1,0,0,1,1,1},
            Shape{17,9,32,17,3,3,1,1,1,1,1,1,2},
            Shape{35,19,64,33,3,1,2,1,1,0,1,1,2},
            Shape{19,17,96,65,1,3,1,2,0,2,1,2,2},
            Shape{31,21,64,64,3,3,2,2,2,2,2,2,1},
            Shape{9,7,128,7,3,3,1,1,3,3,3,3,2}}) check(backend, s);
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        result = 1;
    }
    ggml_backend_free(backend);
    return result;
}
