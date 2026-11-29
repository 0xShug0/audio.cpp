#include <ggml.h>
#include <ggml-backend.h>
#include <ggml-metal.h>

#include <array>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
struct Shape { int w, h, c, n; };

float value(size_t i) {
    static const std::array<float, 16> special = {
        0.f, -0.f, 65504.f, 65536.f, -65536.f,
        std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN(),
        0x1p-24f, -0x1p-24f, 0x1p-25f, -0x1p-25f,
        1.f + 0x1p-11f, 1.f + 3*0x1p-11f, 0x1p-126f, -0x1p-126f,
    };
    return i % 97 < special.size() ? special[i % 97] : (int((i*17)%151) - 75)/16.f;
}

void check(ggml_backend_t backend, Shape s, int offset, bool benchmark) {
    auto * ctx = ggml_init({2*1024*1024, nullptr, true});
    if (!ctx) throw std::runtime_error("context allocation failed");
    ggml_backend_buffer_t buffer = nullptr;
    try {
        const size_t count = size_t(s.w)*s.h*s.c*s.n;
        std::array<ggml_tensor *, 2> backing{};
        std::vector<ggml_tensor *> output(2);
        auto * graph = ggml_new_graph(ctx);
        for (int variant = 0; variant < 2; ++variant) {
            // Spacing two makes the same logical transpose use the original generic GPU copy.
            const int spacing = variant + 1;
            backing[variant] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, count*spacing + offset);
            auto * view = ggml_view_4d(ctx, backing[variant], s.w, s.h, s.c, s.n,
                size_t(s.w)*spacing*sizeof(float), size_t(s.w)*s.h*spacing*sizeof(float),
                size_t(s.w)*s.h*s.c*spacing*sizeof(float), offset*sizeof(float));
            view->nb[0] = spacing*sizeof(float);
            auto * transposed = ggml_permute(ctx, view, 1, 2, 0, 3);
            if (transposed->nb[1] != spacing*sizeof(float))
                throw std::runtime_error("test did not construct the intended transpose");
            output[variant] = ggml_cast(ctx, transposed, GGML_TYPE_F16);
            if (output[variant]->op_params[0] != 0)
                throw std::runtime_error("ordinary cast opted into convolution packing");
            ggml_set_output(output[variant]);
            ggml_build_forward_expand(graph, output[variant]);
            if (variant == 0 && s.c % 32 == 0) {
                auto * weight = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 1, 1, s.c, 1);
                auto * conv = ggml_conv_2d_direct(ctx, weight, ggml_cont(ctx, view), 1, 1, 0, 0, 1, 1);
                ggml_conv_2d_direct_set_metal_implicit(ctx, conv);
                auto * packed = conv->src[3];
                if (packed->op != GGML_OP_CPY || packed->op_params[0] == 0)
                    throw std::runtime_error("convolution builder did not select its packing helper");
                output.push_back(packed);
                ggml_set_output(packed);
                ggml_build_forward_expand(graph, packed);
            }
        }
        buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (!buffer) throw std::runtime_error("buffer allocation failed");
        for (int variant = 0; variant < 2; ++variant) {
            const int spacing = variant + 1;
            std::vector<float> data(count*spacing + offset, -1234.f);
            for (size_t i = 0; i < count; ++i) data[offset + i*spacing] = value(i);
            ggml_backend_tensor_set(backing[variant], data.data(), 0, data.size()*sizeof(float));
        }
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("graph execution failed");
        std::vector<std::vector<ggml_fp16_t>> actual(output.size());
        for (size_t variant = 0; variant < output.size(); ++variant) {
            actual[variant].resize(count);
            ggml_backend_tensor_get(output[variant], actual[variant].data(), 0, count*sizeof(ggml_fp16_t));
        }
        for (int n = 0; n < s.n; ++n) for (int c = 0; c < s.c; ++c)
            for (int y = 0; y < s.h; ++y) for (int x = 0; x < s.w; ++x) {
                const size_t src = ((size_t(n)*s.c + c)*s.h + y)*s.w + x;
                const size_t dst = ((size_t(n)*s.h + y)*s.w + x)*s.c + c;
                const auto expected = ggml_fp32_to_fp16(value(src));
                for (size_t variant = 0; variant < output.size(); ++variant) {
                    const auto result = actual[variant][dst];
                    if (std::isnan(value(src)) ? !std::isnan(ggml_fp16_to_fp32(result)) : result != expected)
                        throw std::runtime_error("transpose conversion differs from independent CPU oracle");
                    if (!std::isnan(value(src)) && result != actual[1][dst])
                        throw std::runtime_error("transpose conversion differs from original GPU copy");
                }
            }
        if (benchmark) {
            // Time the marked helper when present; ordinary casts remain regression controls.
            // Synchronize every call; report wall time rather than enqueue time.
            auto * timing_graph = ggml_new_graph(ctx);
            ggml_build_forward_expand(timing_graph, output.back());
            std::vector<double> rounds;
            for (int round = 0; round < 10; ++round) {
                const auto begin = std::chrono::steady_clock::now();
                for (int call = 0; call < 20; ++call) {
                    if (ggml_backend_graph_compute(backend, timing_graph) != GGML_STATUS_SUCCESS)
                        throw std::runtime_error("benchmark graph execution failed");
                    ggml_backend_synchronize(backend);
                }
                rounds.push_back(std::chrono::duration<double, std::micro>(
                    std::chrono::steady_clock::now() - begin).count() / 20.0);
            }
            std::sort(rounds.begin(), rounds.end());
            std::cout << "shape=" << s.w << ',' << s.h << ',' << s.c << ',' << s.n
                      << " offset=" << offset << " calls=200 median_us="
                      << (rounds[4] + rounds[5]) / 2.0 << '\n';
        }
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    } catch (...) {
        if (buffer) ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        throw;
    }
}
}

int main(int argc, char ** argv) {
    const bool benchmark = argc == 2 && std::string(argv[1]) == "--benchmark";
    if (argc != 1 && !benchmark) return 2;
    auto backend = ggml_backend_metal_init();
    if (!backend) return 77;
    try {
        int cases = 0;
        for (auto s : {Shape{1, 1, 1, 1}, Shape{2, 3, 2, 1}, Shape{31, 3, 33, 2},
                       Shape{32, 2, 32, 2}, Shape{33, 5, 31, 1}, Shape{65, 3, 7, 2},
                       Shape{128, 2, 128, 2}, Shape{256, 2, 256, 1},
                       // Model-derived dimensions, not model-level performance claims:
                       // Breeze main attention: 128-wide heads, eight KV heads.
                       Shape{128, 1, 128, 8}, Shape{512, 1, 128, 8}, Shape{2048, 1, 128, 8},
                       // Breeze text/depth attention: 256/128-wide heads, one/two KV heads.
                       Shape{128, 1, 256, 1}, Shape{2048, 1, 256, 1}, Shape{16, 1, 128, 2},
                       // VAE feature maps: spatial/channel transpose packing.
                       Shape{128, 256, 128, 1}, Shape{64, 128, 256, 1},
                       // Narrow-matrix performance regression controls.
                       Shape{65536, 1, 2, 1}, Shape{2, 1, 65536, 1},
                       Shape{65, 3, 96, 2}, Shape{1, 7, 64, 2}, Shape{2, 5, 64, 1}})
            for (int offset : {0, 7}) { check(backend, s, offset, benchmark); ++cases; }
        ggml_backend_free(backend);
        std::cout << cases << " transpose cases matched CPU half conversion and legacy GPU output\n";
        return 0;
    } catch (const std::exception & error) {
        ggml_backend_free(backend);
        std::cerr << error.what() << '\n';
        return 1;
    }
}
