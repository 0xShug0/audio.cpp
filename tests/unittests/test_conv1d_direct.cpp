// conv1d_direct against the ggml path it replaces (concat + leaky + pad_ext + ggml_conv_1d / ggml_conv_transpose_1d +
// bias + leaky + residual) on random data, for the shapes of the GigaEdge TTS decoder and flow and some odd ones.
// ENGINE_CONV1D_DIRECT=avx2|scalar runs the narrower kernels.
#include "test_assert.h"

#include "engine/framework/modules/optimizations/conv1d_direct.h"

#include "ggml.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

namespace cd = engine::modules::conv1d_direct;

namespace {

struct Case {
    int64_t ic, oc, k, d, t, s, pad_left, pad_right;
    float pre, post;
    bool bias, residual;
    // transposed
    int64_t stride = 0, out_begin = 0, out_length = 0;
};

std::vector<float> random_values(std::mt19937 & rng, size_t n, float scale) {
    std::normal_distribution<float> dist(0.0F, scale);
    std::vector<float> v(n);
    for (auto & x : v) {
        x = dist(rng);
    }
    return v;
}

ggml_tensor * tensor_with(ggml_context * ctx, const std::vector<float> & v, int64_t ne0, int64_t ne1 = 1,
                          int64_t ne2 = 1) {
    auto * t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne0, ne1, ne2);
    std::memcpy(t->data, v.data(), v.size() * sizeof(float));
    return t;
}

bool run(const Case & c, int threads, std::mt19937 & rng) {
    const bool transposed = c.stride > 0;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init({512ULL * 1024 * 1024, nullptr, false}), ggml_free);
    auto * g = ctx.get();
    const auto xv = random_values(rng, static_cast<size_t>(c.t * c.ic), 1.0F);
    const auto sv = random_values(rng, static_cast<size_t>(std::max<int64_t>(1, c.s) * c.ic), 1.0F);
    const float wscale = 1.0F / std::sqrt(static_cast<float>(c.ic * c.k));
    const auto wv = random_values(rng, static_cast<size_t>(c.k * c.ic * c.oc), wscale);  // [OC][IC][K] or [IC][OC][K]
    const auto bv = random_values(rng, static_cast<size_t>(c.oc), 0.5F);
    auto * x = tensor_with(g, xv, c.t, c.ic);
    auto * state = c.s > 0 ? tensor_with(g, sv, c.s, c.ic) : nullptr;
    auto * bias = c.bias ? tensor_with(g, bv, c.oc) : nullptr;

    // reference
    ggml_tensor * xa = c.pre != 1.0F ? ggml_leaky_relu(g, x, c.pre, false) : x;
    ggml_tensor * cat = state != nullptr ? ggml_concat(g, state, xa, 0) : xa;
    ggml_tensor * ref = nullptr;
    int64_t T_out = 0;
    if (transposed) {
        auto * kernel = tensor_with(g, wv, c.k, c.oc, c.ic);
        auto * padded = c.pad_right > 0 ? ggml_pad_ext(g, cat, 0, static_cast<int>(c.pad_right), 0, 0, 0, 0, 0, 0) : cat;
        auto * full = ggml_conv_transpose_1d(g, kernel, ggml_cont(g, padded), static_cast<int>(c.stride), 0, 1);
        full = ggml_reshape_2d(g, full, full->ne[0], c.oc);
        T_out = c.out_length;
        ref = ggml_cont(g, ggml_view_2d(g, full, T_out, c.oc, full->nb[1], static_cast<size_t>(c.out_begin) * sizeof(float)));
    } else {
        auto * kernel = tensor_with(g, wv, c.k, c.ic, c.oc);
        auto * padded = (c.pad_left > 0 || c.pad_right > 0)
                            ? ggml_pad_ext(g, cat, static_cast<int>(c.pad_left), static_cast<int>(c.pad_right), 0, 0, 0, 0, 0, 0)
                            : cat;
        auto * y = ggml_conv_1d(g, kernel, ggml_reshape_3d(g, ggml_cont(g, padded), padded->ne[0], c.ic, 1), 1, 0,
                                static_cast<int>(c.d));
        ref = ggml_reshape_2d(g, y, y->ne[0], c.oc);
        T_out = ref->ne[0];
    }
    if (bias != nullptr) {
        ref = ggml_add(g, ref, ggml_reshape_2d(g, bias, 1, c.oc));
    }
    if (c.post != 1.0F) {
        ref = ggml_leaky_relu(g, ref, c.post, false);
    }
    ggml_tensor * residual = nullptr;
    if (c.residual) {
        residual = tensor_with(g, random_values(rng, static_cast<size_t>(T_out * c.oc), 1.0F), T_out, c.oc);
        ref = ggml_add(g, ref, residual);
    }

    // direct
    cd::Params p;
    p.in_channels = c.ic;
    p.out_channels = c.oc;
    p.kernel = c.k;
    p.dilation = c.d;
    p.pad_left = c.pad_left;
    p.pad_right = c.pad_right;
    p.pre_slope = c.pre;
    p.post_slope = c.post;
    std::vector<float> packed;
    if (transposed) {
        p.transposed = true;
        p.stride = c.stride;
        p.out_begin = c.out_begin;
        p.out_length = c.out_length;
        packed = cd::pack_transposed_weight(wv.data(), c.ic, c.oc, c.k, c.stride);
    } else {
        packed = cd::pack_weight(wv.data(), c.oc, c.ic, c.k);
    }
    auto * pw = tensor_with(g, packed, static_cast<int64_t>(packed.size()));
    auto * out = cd::conv(g, x, state, pw, bias, residual, &p);

    auto * graph = ggml_new_graph_custom(g, 4096, false);
    ggml_build_forward_expand(graph, ref);
    ggml_build_forward_expand(graph, out);
    engine::test::require(ggml_graph_compute_with_ctx(g, graph, threads) == GGML_STATUS_SUCCESS, "graph compute");
    engine::test::require(out->ne[0] == ref->ne[0] && out->ne[1] == ref->ne[1], "output shape");
    const auto * a = static_cast<const float *>(ref->data);
    const auto * b = static_cast<const float *>(out->data);
    const int64_t n = ggml_nelements(ref);
    double num = 0.0, den = 0.0, max_d = 0.0, max_r = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double d = static_cast<double>(a[i]) - b[i];
        num += d * d;
        den += static_cast<double>(a[i]) * a[i];
        max_d = std::max(max_d, std::fabs(d));
        max_r = std::max(max_r, static_cast<double>(std::fabs(a[i])));
    }
    const double rel = std::sqrt(num / std::max(den, 1e-30));
    const bool ok = rel < 1e-5 && max_d < 1e-4 * std::max(1.0, max_r);
    std::printf("%s %s ic=%lld oc=%lld k=%lld d/s=%lld t=%lld s=%lld T_out=%lld threads=%d: max|d| %.2e rel L2 %.2e\n",
                ok ? "ok  " : "FAIL", transposed ? "convT" : "conv ", static_cast<long long>(c.ic),
                static_cast<long long>(c.oc), static_cast<long long>(c.k),
                static_cast<long long>(transposed ? c.stride : c.d), static_cast<long long>(c.t),
                static_cast<long long>(c.s), static_cast<long long>(T_out), threads, max_d, rel);
    return ok;
}

// The WaveNet gate against ggml add + tanh + sigmoid + mul.
bool run_gate(int64_t T, int64_t C, bool with_cond, int threads, std::mt19937 & rng) {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init({64ULL * 1024 * 1024, nullptr, false}), ggml_free);
    auto * g = ctx.get();
    auto * x = tensor_with(g, random_values(rng, static_cast<size_t>(T * 2 * C), 3.0F), T, 2 * C);
    auto * cond = with_cond ? tensor_with(g, random_values(rng, static_cast<size_t>(2 * C), 1.0F), 1, 2 * C) : nullptr;
    auto * y = cond != nullptr ? ggml_add(g, x, cond) : x;
    auto * t = ggml_tanh(g, ggml_view_2d(g, y, T, C, y->nb[1], 0));
    auto * s = ggml_sigmoid(g, ggml_view_2d(g, y, T, C, y->nb[1], static_cast<size_t>(C) * y->nb[1]));
    auto * ref = ggml_mul(g, t, s);
    auto * out = cd::gate_tanh_sigmoid(g, x, cond);
    auto * graph = ggml_new_graph_custom(g, 256, false);
    ggml_build_forward_expand(graph, ref);
    ggml_build_forward_expand(graph, out);
    engine::test::require(ggml_graph_compute_with_ctx(g, graph, threads) == GGML_STATUS_SUCCESS, "graph compute");
    const auto * a = static_cast<const float *>(ref->data);
    const auto * b = static_cast<const float *>(out->data);
    double max_d = 0.0;
    for (int64_t i = 0; i < ggml_nelements(ref); ++i) {
        max_d = std::max(max_d, std::fabs(static_cast<double>(a[i]) - b[i]));
    }
    const bool ok = max_d < 2e-7;
    std::printf("%s gate  T=%lld C=%lld cond=%d threads=%d: max|d| %.2e\n", ok ? "ok  " : "FAIL",
                static_cast<long long>(T), static_cast<long long>(C), with_cond ? 1 : 0, threads, max_d);
    return ok;
}

}  // namespace

int main() {
    std::printf("conv1d_direct isa: %s\n", cd::isa());
    if (!cd::enabled()) {
        std::printf("direct convolution is off on this CPU / by the environment: nothing to test\n");
        return 0;
    }
    std::mt19937 rng(1234);
    const std::vector<Case> cases = {
        // GigaEdge decoder resblocks: [state | x | zeros], leaky before and after, residual on convs2
        {8, 8, 3, 1, 8192, 1, 0, 1, 0.1F, 0.1F, true, false},
        {8, 8, 11, 5, 8192, 25, 0, 25, 0.1F, 1.0F, true, true},
        {16, 16, 7, 3, 4096, 9, 0, 9, 0.1F, 0.1F, true, false},
        {32, 32, 11, 1, 2048, 5, 0, 5, 1.0F, 1.0F, true, true},
        {64, 64, 11, 5, 256, 25, 0, 25, 0.1F, 0.1F, true, false},
        {64, 64, 3, 3, 256, 3, 0, 3, 1.0F, 1.0F, true, true},
        // conv_pre, conv_post (OC = 1, no bias)
        {192, 128, 7, 1, 32, 3, 0, 3, 1.0F, 1.0F, true, false},
        {8, 1, 7, 1, 8192, 3, 0, 3, 0.01F, 1.0F, false, false},
        // flow: k5 with a 2-frame state, 1x1 layers
        {192, 384, 5, 1, 44, 2, 0, 2, 1.0F, 1.0F, true, false},
        {192, 384, 1, 1, 56, 0, 0, 0, 1.0F, 1.0F, true, false},
        {96, 192, 1, 1, 44, 0, 0, 0, 1.0F, 1.0F, true, false},
        // odd shapes: symmetric padding without a state, OC not a multiple of 8, short input
        {5, 13, 4, 2, 37, 0, 3, 3, 0.2F, 0.3F, true, true},
        {3, 9, 3, 1, 5, 2, 1, 0, 1.0F, 1.0F, false, false},
        // GigaEdge decoder upsampling: ConvTranspose1d of concat(state[1], leaky(x)) + 1 zero frame, window from the crop
        {128, 64, 16, 1, 32, 1, 0, 1, 0.1F, 1.0F, true, false, 8, 12, 256},
        {64, 32, 16, 1, 256, 1, 0, 1, 0.1F, 1.0F, true, false, 8, 12, 2048},
        {32, 16, 4, 1, 2048, 1, 0, 1, 0.1F, 1.0F, true, false, 2, 3, 4096},
        {16, 8, 4, 1, 4096, 1, 0, 1, 0.1F, 1.0F, true, false, 2, 3, 8192},
        // odd transposed: OC not a multiple of 8, K not a multiple of the stride, full output
        {7, 5, 5, 1, 33, 0, 0, 0, 1.0F, 0.5F, true, true, 4, 0, 32 * 4 + 5},
        {6, 11, 3, 1, 20, 2, 0, 1, 1.0F, 1.0F, false, false, 2, 1, 40},
    };
    bool ok = true;
    for (const auto & c : cases) {
        for (const int threads : {1, 4}) {
            ok = run(c, threads, rng) && ok;
        }
    }
    for (const int threads : {1, 4}) {
        ok = run_gate(44, 192, true, threads, rng) && ok;
        ok = run_gate(37, 5, false, threads, rng) && ok;
    }
    engine::test::require(ok, "conv1d_direct differs from the ggml path");
    std::printf("all ok\n");
    return 0;
}
