// conv1d_direct against the ggml path it replaces (concat + leaky + pad_ext + ggml_conv_1d / ggml_conv_transpose_1d +
// bias + leaky + residual) on random data, for the shapes of the GigaEdge TTS decoder and flow and some odd ones, with
// every kernel this CPU supports; and the kernel selection: the op only on CPU sessions.
#include "test_assert.h"

#include "engine/framework/core/module.h"
#include "engine/framework/modules/conv_modules.h"

#include "ggml.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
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

bool run(const Case & c, cd::Isa isa, int threads, std::mt19937 & rng) {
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

    // Exercise the module boundary, including parameter lifetime after the module is destroyed.
    namespace modules = engine::modules;
    namespace core = engine::core;
    core::ModuleBuildContext build_ctx{g};
    const auto input = core::wrap_tensor(x, core::TensorShape::from_dims({1, c.ic, c.t}));
    std::optional<core::TensorValue> history_value, residual_value;
    if (state) history_value = core::wrap_tensor(state, core::TensorShape::from_dims({1, c.ic, c.s}));
    if (residual) residual_value = core::wrap_tensor(residual, core::TensorShape::from_dims({1, c.oc, T_out}));
    std::optional<core::TensorValue> bias_value;
    if (bias) bias_value = core::wrap_tensor(bias, core::TensorShape::from_dims({c.oc}));
    auto weight = [&](const std::vector<float> & data) {
        const auto count = static_cast<int64_t>(data.size());
        return core::wrap_tensor(tensor_with(g, data, count), core::TensorShape::from_dims({count}));
    };
    cd::Params p;
    ggml_tensor * out = nullptr;
    ggml_tensor * streamed = nullptr;
    if (!transposed || cd::uses_transposed_lanes(isa, c.stride)) {
        p.in_channels = c.ic;
        p.out_channels = c.oc;
        p.kernel = c.k;
        p.dilation = c.d;
        p.pad_left = c.pad_left;
        p.pad_right = c.pad_right;
        p.pre_slope = c.pre;
        p.post_slope = c.post;
        p.isa = isa;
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
        out = cd::conv(g, x, state, pw, bias, residual, &p);
    }
    auto * kernel_out = out;
    if (!transposed) {
        modules::Conv1dConfig config{c.ic, c.oc, c.k, 1, 0, static_cast<int>(c.d), c.bias};
        config.impl = modules::Conv1dImpl::Direct;
        config.direct_config = {isa, c.pad_left, c.pad_right, c.pre, c.post};
        modules::Conv1dWeights weights{weight(cd::pack_weight(wv.data(), c.oc, c.ic, c.k)), bias_value};
        out = modules::Conv1dModule(config).build_with_history(
            build_ctx, input, weights, history_value, residual_value).tensor;
    } else if (!c.residual) {
        const auto right = (c.t + c.s + c.pad_right - 1) * c.stride + c.k - c.out_begin - c.out_length;
        modules::ConvTranspose1dConfig config{c.ic, c.oc, c.k, static_cast<int>(c.stride), 0, 1, c.bias};
        config.impl = modules::ConvTranspose1dImpl::Direct;
        config.direct_config = {isa, c.pad_right, c.out_begin, right, c.pre};
        auto packed = cd::pack_transposed_weight(wv.data(), c.ic, c.oc, c.k, c.stride, isa);
        modules::ConvTranspose1dWeights weights{weight(packed), bias_value};
        const modules::ConvTranspose1dModule module(config);
        out = state ? module.build_with_history(build_ctx, input, weights, history_value).tensor
                    : module.build(build_ctx, input, weights).tensor;
        // Compare an offline causal decode with successive chunks. The caller
        // supplies the preceding input frame and discards its output.
        if (!state && c.t == 17 && c.k == 2 * c.stride && c.out_length == c.t * c.stride) {
            int64_t start = 0;
            for (const int64_t count : {1, 4, 12}) {
                auto * chunk = ggml_view_2d(g, x, count, c.ic, x->nb[1], start * sizeof(float));
                auto * history = start ? ggml_view_2d(g, x, 1, c.ic, x->nb[1], (start - 1) * sizeof(float)) : nullptr;
                config.direct_config.crop_left = history ? c.stride : 0;
                const auto part = core::wrap_tensor(chunk, core::TensorShape::from_dims({1, c.ic, count}));
                std::optional<core::TensorValue> previous;
                if (history) previous = core::wrap_tensor(history, core::TensorShape::from_dims({1, c.ic, 1}));
                auto * y = modules::ConvTranspose1dModule(config).build_with_history(
                    build_ctx, part, weights, previous).tensor;
                streamed = streamed ? ggml_concat(g, streamed, y, 0) : y;
                start += count;
            }
        }
    }

    auto * graph = ggml_new_graph_custom(g, 4096, false);
    ggml_build_forward_expand(graph, ref);
    ggml_build_forward_expand(graph, out);
    if (kernel_out && kernel_out != out) ggml_build_forward_expand(graph, kernel_out);
    if (streamed) ggml_build_forward_expand(graph, streamed);
    engine::test::require(ggml_graph_compute_with_ctx(g, graph, threads) == GGML_STATUS_SUCCESS, "graph compute");
    engine::test::require(out->ne[0] == ref->ne[0] && out->ne[1] == ref->ne[1], "output shape");
    if (streamed)
        engine::test::require(ggml_nbytes(out) == ggml_nbytes(streamed) &&
            std::memcmp(out->data, streamed->data, ggml_nbytes(out)) == 0, "causal chunk boundary mismatch");
    if (kernel_out && kernel_out != out)
        engine::test::require(ggml_nbytes(out) == ggml_nbytes(kernel_out) &&
            std::memcmp(out->data, kernel_out->data, ggml_nbytes(out)) == 0, "direct module differs from kernel");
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
    std::printf("%s %-6s %s ic=%lld oc=%lld k=%lld d/s=%lld t=%lld s=%lld T_out=%lld threads=%d: max|d| %.2e rel L2 %.2e\n",
                ok ? "ok  " : "FAIL", cd::isa_name(isa), transposed ? "convT" : "conv ", static_cast<long long>(c.ic),
                static_cast<long long>(c.oc), static_cast<long long>(c.k),
                static_cast<long long>(transposed ? c.stride : c.d), static_cast<long long>(c.t),
                static_cast<long long>(c.s), static_cast<long long>(T_out), threads, max_d, rel);
    return ok;
}

// The WaveNet gate against ggml add + tanh + sigmoid + mul.
bool run_gate(cd::Isa isa, int64_t T, int64_t C, bool with_cond, int threads, std::mt19937 & rng) {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init({64ULL * 1024 * 1024, nullptr, false}), ggml_free);
    auto * g = ctx.get();
    auto * x = tensor_with(g, random_values(rng, static_cast<size_t>(T * 2 * C), 3.0F), T, 2 * C);
    auto * cond = with_cond ? tensor_with(g, random_values(rng, static_cast<size_t>(2 * C), 1.0F), 1, 2 * C) : nullptr;
    auto * y = cond != nullptr ? ggml_add(g, x, cond) : x;
    auto * t = ggml_tanh(g, ggml_view_2d(g, y, T, C, y->nb[1], 0));
    auto * s = ggml_sigmoid(g, ggml_view_2d(g, y, T, C, y->nb[1], static_cast<size_t>(C) * y->nb[1]));
    auto * ref = ggml_mul(g, t, s);
    auto * out = cd::gate_tanh_sigmoid(g, x, cond, isa);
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
    std::printf("%s %-6s gate  T=%lld C=%lld cond=%d threads=%d: max|d| %.2e\n", ok ? "ok  " : "FAIL",
                cd::isa_name(isa), static_cast<long long>(T), static_cast<long long>(C), with_cond ? 1 : 0, threads, max_d);
    return ok;
}

bool throws(cd::Policy policy, engine::core::BackendType backend) {
    try {
        cd::select(policy, backend);
    } catch (const std::invalid_argument &) {
        return true;
    }
    return false;
}

// The op is a ggml-cpu custom op: auto never selects it off the CPU backend, a forced kernel there is an error.
void check_selection() {
    using engine::core::BackendType;
    using cd::Isa;
    using cd::Policy;
    engine::test::require(cd::parse_policy("auto") == Policy::Auto && cd::parse_policy("off") == Policy::Off &&
                              cd::parse_policy("scalar") == Policy::Scalar && cd::parse_policy("avx2") == Policy::Avx2 &&
                              cd::parse_policy("avx512") == Policy::Avx512,
                          "parse_policy");
    bool bad_value = false;
    try {
        cd::parse_policy("1");
    } catch (const std::invalid_argument &) {
        bad_value = true;
    }
    engine::test::require(bad_value, "parse_policy rejects unknown values");
    const Isa best = cd::cpu_supports(Isa::Avx512) ? Isa::Avx512 : cpu_supports(Isa::Avx2) ? Isa::Avx2 : Isa::Off;
    engine::test::require(cd::select(Policy::Auto, BackendType::Cpu) == best, "auto on CPU: the widest kernel");
    engine::test::require(cd::select(Policy::Off, BackendType::Cpu) == Isa::Off, "off on CPU");
    engine::test::require(cd::select(Policy::Scalar, BackendType::Cpu) == Isa::Scalar, "scalar on CPU");
    for (const auto policy : {Policy::Avx2, Policy::Avx512}) {
        const Isa isa = policy == Policy::Avx2 ? Isa::Avx2 : Isa::Avx512;
        if (cd::cpu_supports(isa)) {
            engine::test::require(cd::select(policy, BackendType::Cpu) == isa, "a supported kernel on CPU");
        } else {
            engine::test::require(throws(policy, BackendType::Cpu), "a kernel the CPU lacks is rejected");
        }
    }
    for (const auto backend : {BackendType::Cuda, BackendType::Hip, BackendType::Vulkan, BackendType::Metal,
                               BackendType::WebGPU, BackendType::Sycl}) {
        engine::test::require(cd::select(Policy::Auto, backend) == Isa::Off, "auto off the CPU backend is off");
        engine::test::require(cd::select(Policy::Off, backend) == Isa::Off, "off off the CPU backend");
        for (const auto policy : {Policy::Scalar, Policy::Avx2, Policy::Avx512}) {
            engine::test::require(throws(policy, backend), "a forced kernel off the CPU backend is rejected");
        }
    }
    std::printf("selection ok (auto on this CPU: %s)\n", cd::isa_name(best));
}

}  // namespace

int main() {
    check_selection();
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
    // Keep the original convolution and gate fixtures independent of the new streaming cases.
    std::mt19937 streaming_rng(1234);
    const std::vector<Case> streaming_cases = {
        // Causal upsampling with and without history, then a non-aligned crop.
        {32, 13, 6, 1, 1, 1, 0, 0, 1.0F, 1.0F, true, false, 3, 3, 3},
        {32, 16, 10, 1, 4, 1, 0, 0, 1.0F, 1.0F, true, false, 5, 5, 20},
        {32, 16, 10, 1, 17, 0, 0, 0, 1.0F, 1.0F, true, false, 5, 0, 85},
        {32, 16, 6, 1, 17, 0, 0, 0, 1.0F, 1.0F, true, false, 3, 0, 51},
        {19, 7, 9, 1, 37, 2, 0, 1, 0.1F, 1.0F, false, false, 3, 7, 113},
        {64, 32, 16, 1, 12, 1, 0, 0, 1.0F, 1.0F, true, false, 8, 8, 96},
        // Stride 16 fits AVX-512 lanes but requires phase interleaving on AVX2.
        {12, 5, 32, 1, 17, 0, 0, 0, 1.0F, 1.0F, true, false, 16, 0, 272},
    };
    // Shapes of the Qwen3 speech decoder with fewer channels: a history longer than the chunk, then K equal to the stride.
    std::mt19937 decoder_rng(1234);
    const std::vector<Case> decoder_cases = {
        {48, 48, 7, 9, 4, 54, 0, 0, 1.0F, 1.0F, true, true},
        {48, 48, 7, 9, 32, 54, 0, 0, 1.0F, 1.0F, true, true},
        {64, 64, 2, 1, 1, 0, 0, 0, 1.0F, 1.0F, true, false, 2, 0, 2},
        {64, 64, 2, 1, 17, 0, 0, 0, 1.0F, 1.0F, true, false, 2, 0, 34},
    };
    bool ok = true;
    for (const auto isa : {cd::Isa::Avx512, cd::Isa::Avx2, cd::Isa::Scalar}) {
        if (!cd::cpu_supports(isa)) {
            std::printf("%s: not on this CPU, skipped\n", cd::isa_name(isa));
            continue;
        }
        for (const auto & c : streaming_cases) {
            for (const int threads : {1, 4}) {
                ok = run(c, isa, threads, streaming_rng) && ok;
            }
        }
        for (const auto & c : cases) {
            for (const int threads : {1, 4}) {
                ok = run(c, isa, threads, rng) && ok;
            }
        }
        for (const auto & c : decoder_cases) {
            for (const int threads : {1, 4}) {
                ok = run(c, isa, threads, decoder_rng) && ok;
            }
        }
        for (const int threads : {1, 4}) {
            ok = run_gate(isa, 44, 192, true, threads, rng) && ok;
            ok = run_gate(isa, 37, 5, false, threads, rng) && ok;
        }
    }
    engine::test::require(ok, "conv1d_direct differs from the ggml path");
    std::printf("all ok\n");
    return 0;
}
