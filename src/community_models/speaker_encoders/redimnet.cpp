#include "graph.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace engine::community_models::speaker_encoders {
namespace {

// Reflect one sample for pre-emphasis, then zero-pad both ends by 80.
std::vector<float> frame_audio(const std::vector<float> & mono, const assets::TensorSource & source) {
    auto kernel = source.require_f32("pre.weight", {1, 1, 2});
    std::vector<float> padded(mono.size() + 160);
    for (size_t i = 0; i < mono.size(); ++i)
        padded[i + 80] = kernel[0] * mono[i ? i - 1 : 1] + kernel[1] * mono[i];
    const auto n = (padded.size() - 400) / 160 + 1;
    std::vector<float> frames(n * 400);
    for (size_t i = 0; i < n; ++i)
        std::copy_n(padded.data() + i * 160, 400, frames.data() + i * 400);
    return frames;
}

struct ReDimNet : Graph {
    Tensor affine(Tensor x, const std::string & p) {
        return add(mul(x, w(p + ".weight", {x->ne[0]})), w(p + ".bias", {x->ne[0]}));
    }
    Tensor norm(Tensor x, const std::string & p) { return affine(ggml_norm(c, x, 1e-6f), p); }
    Tensor pointwise(Tensor x, const std::string & p, int out) {
        auto input = transpose(ggml_reshape_2d(c, x, x->ne[0] * x->ne[1], x->ne[2]));
        auto kernel = ggml_reshape_2d(c, w(p + ".weight", {out, x->ne[2], 1, 1}), x->ne[2], out);
        auto y = add(ggml_mul_mat(c, kernel, input), w(p + ".bias", {out}));
        return ggml_reshape_3d(c, transpose(y), x->ne[0], x->ne[1], out);
    }
    Tensor spatial_affine(Tensor x, const std::string & p) {
        auto scale = ggml_reshape_3d(c, w(p + ".weight", {x->ne[2]}), 1, 1, x->ne[2]);
        auto bias = ggml_reshape_3d(c, w(p + ".bias", {x->ne[2]}), 1, 1, x->ne[2]);
        return add(mul(x, scale), bias);
    }
    Tensor depthwise(Tensor x, const std::string & p) {
        auto kernel = w(p + ".weight", {x->ne[2], 1, 3, 3});
        return ggml_conv_2d_dw_direct(c, kernel, x, 1, 1, 1, 1, 1, 1);
    }
    Tensor frontend(Tensor frames) {
        auto spectrum = [&](const std::string & name) {
            return ggml_sqr(
                c, ggml_mul_mat(c, ggml_reshape_2d(c, w(name + ".weight", {256, 1, 400}), 400, 256), frames));
        };
        auto power = ggml_clamp(c, add(spectrum("real"), spectrum("imag")), 1e-8f, 1e8f);
        auto mel = ggml_mul_mat(c, w("mel.weight", {72, 256}), power);
        auto logmel = transpose(ggml_log(c, ggml_scale_bias(c, ggml_clamp(c, mel, 1e-8f, 1e8f), 1, 1e-8f)));
        auto centered = ggml_sub(c, logmel, ggml_repeat(c, ggml_mean(c, logmel), logmel));
        // Center before cropping to the multiple of four required by the time strides.
        const auto t = frames->ne[1] / 4 * 4;
        auto x = conv(ggml_cont(c, ggml_view_2d(c, centered, t, 72, centered->nb[1], 0)), "stem", 64);
        x = norm(transpose(ggml_reshape_2d(c, x, t * 72, 64)), "norm");
        return ggml_reshape_2d(c, swap12(ggml_reshape_3d(c, transpose(x), t, 72, 64)), t, 4608);
    }
    Tensor attention(Tensor x, const std::string & p, int dim) {
        const auto t = x->ne[1];
        const int d = dim / 4;
        auto heads = [&](const std::string & name) {
            return swap12(ggml_reshape_3d(c, linear(x, p + name, dim), d, 4, t));
        };
        auto q = ggml_scale(c, heads("q"), 1.f / std::sqrt(float(d)));
        auto scores = ggml_soft_max(c, ggml_mul_mat(c, heads("k"), q));
        auto context = ggml_mul_mat(c, transpose(heads("v")), scores);
        auto merged = ggml_reshape_2d(c, swap12(context), dim, t);
        x = norm(add(x, linear(merged, p + "out", dim)), p + "attn_norm");
        auto ff = ggml_gelu(c, linear(x, p + "fc1", dim));
        return norm(add(x, linear(ff, p + "fc2", dim)), p + "ff_norm");
    }
    Tensor temporal(Tensor x, const std::string & p, int dim) {
        auto y = norm(linear(transpose(x), p + "reduce", dim), p + "norm");
        int j = 0;
        for (int k : {7, 19, 31, 59}) {
            const auto b = p + "t" + std::to_string(j++) + ".";
            auto kernel = ggml_reshape_4d(c, w(b + "dw.weight", {dim, 1, k}), k, 1, 1, dim);
            auto input = ggml_reshape_3d(c, transpose(y), x->ne[0], 1, dim);
            auto dw = ggml_conv_2d_dw_direct(c, kernel, input, 1, 1, k / 2, 0, 1, 1);
            auto z = add(transpose(ggml_reshape_2d(c, dw, x->ne[0], dim)), w(b + "dw.bias", {dim}));
            y = add(y, linear(ggml_gelu_erf(c, affine(z, b + "bn")), b + "pw", dim));
        }
        return add(x, transpose(linear(attention(y, p, dim), p + "expand", 4608)));
    }
    Tensor pool(Tensor x) {
        x = ggml_reshape_2d(c, x, x->ne[0], 2016);
        auto mean = ggml_mean(c, x);
        auto stddev = deviation(x, mean, 1e-7f);
        auto all = ggml_concat(c, ggml_concat(c, x, ggml_repeat(c, mean, x), 1), ggml_repeat(c, stddev, x), 1);
        auto h = ggml_tanh(c, linear(transpose(all), "pool1", 128));
        auto alpha = ggml_soft_max(c, transpose(linear(h, "pool2", 2016)));
        auto mu = ggml_sum_rows(c, mul(x, alpha));
        auto second = ggml_sum_rows(c, mul(ggml_sqr(c, x), alpha));
        auto sigma = ggml_sqrt(c, ggml_clamp(c, ggml_sub(c, second, ggml_sqr(c, mu)), 1e-7f, INFINITY));
        auto stats = ggml_reshape_1d(c, ggml_concat(c, mu, sigma, 1), 4032);
        return linear(affine(stats, "pool_norm"), "head", 192);
    }
    Tensor build(Tensor frames) {
        struct Stage {
            int channels, groups, kt, kf, width, blocks, dim;
        };
        static constexpr Stage stages[] = {{64, 64, 1, 1, 192, 3, 72},   {64, 64, 1, 2, 256, 4, 72},
                                           {128, 128, 2, 1, 256, 5, 96}, {128, 128, 2, 2, 256, 5, 96},
                                           {256, 64, 4, 1, 192, 4, 144}, {256, 256, 4, 2, 256, 3, 192}};
        std::vector<Tensor> skips{frontend(frames)};
        const auto t = skips.front()->ne[0];
        // Every stage reinterprets the same 4608 features as frequency x channels.
        for (int i = 0; i <= 6; ++i) {
            const auto p = "s" + std::to_string(i) + ".";
            Tensor mix = nullptr;
            for (int j = 0; j <= i; ++j) {
                auto weight = ggml_reshape_2d(c, w(p + "mix" + std::to_string(j), {4608}), 1, 4608);
                auto z = mul(skips[j], weight);
                mix = mix ? add(mix, z) : z;
            }
            if (i == 6) return pool(pointwise(swap12(ggml_reshape_3d(c, mix, t, 512, 9)), "final", 224));
            const auto & s = stages[i];
            auto x = swap12(ggml_reshape_3d(c, mix, t, s.channels, 4608 / s.channels));
            x = conv(x, p + "down", s.width, s.kt, s.kf, 1, s.groups);
            for (int j = 0; j < s.blocks; ++j) {
                const auto b = p + "b" + std::to_string(j) + ".";
                auto y = relu(pointwise(depthwise(x, b + "dw1"), b + "pw1", s.width));
                y = depthwise(spatial_affine(y, b + "bn"), b + "dw2");
                x = relu(add(x, pointwise(y, b + "pw2", s.width)));
            }
            if (i != 3) x = pointwise(x, p + "project", 4608 / x->ne[1]);
            auto z = temporal(ggml_reshape_2d(c, swap12(x), t / s.kt, 4608), p, s.dim);
            skips.push_back(s.kt == 1 ? z : ggml_interpolate(c, z, t, 4608, 1, 1, GGML_SCALE_MODE_NEAREST));
        }
        throw std::logic_error("missing ReDimNet pooling stage");
    }
};

}  // namespace

EncoderGraph build_redimnet(Graph graph, const std::vector<float> & mono) {
    auto data = frame_audio(mono, graph.w.source);
    auto input = ggml_new_tensor_2d(graph.c, GGML_TYPE_F32, 400, data.size() / 400);
    return {input, ReDimNet{graph}.build(input), std::move(data)};
}

}  // namespace engine::community_models::speaker_encoders
