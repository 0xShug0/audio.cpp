#include "engine/community_models/pokka_tts/vocoder.h"

#include "engine/framework/audio/fft.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/modules/streaming_conv_modules.h"
#include "engine/framework/modules/weight_binding.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <stdexcept>
#include <string>
#include <utility>

namespace engine::community_models::pokka_tts {
namespace {

using core::TensorShape;
using core::TensorValue;

constexpr size_t kGraphNodes = 4096;
constexpr int64_t kFrameBucket = 32;

struct NormWeights {
    TensorValue weight, bias;
};

struct BlockWeights {
    TensorValue dwconv, dwconv_bias, gamma, pw1, pw1_bias, pw2, pw2_bias;
    NormWeights norm;
};

struct Weights {
    std::shared_ptr<core::BackendWeightStore> store;
    TensorValue pre_conv, pre_conv_bias, up_proj, up_proj_bias, head, head_bias;
    NormWeights pre_norm, up_norm, final_norm;
    std::vector<BlockWeights> blocks;
};

Weights load_weights(const PokkaAssets & assets, core::ExecutionContext & execution, assets::TensorStorageType storage) {
    const auto & c = assets.vocos;
    const auto & source = *assets.vocos_weights;
    Weights out;
    out.store = std::make_shared<core::BackendWeightStore>(execution.backend(), execution.backend_type(),
        "pokka_tts.vocos.weights", 4ull * 1024ull * 1024ull);
    auto & store = *out.store;
    const auto norm = [&](const std::string & name) {
        return NormWeights{store.load_f32_tensor(source, name + ".weight", {c.dim}),
                           store.load_f32_tensor(source, name + ".bias", {c.dim})};
    };
    const auto vector = [&](const std::string & name, int64_t width) {
        return store.load_f32_tensor(source, name, {width});
    };
    out.pre_conv = store.load_f32_tensor(source, "pre_conv.conv.weight", {c.dim, c.in_dim, c.pre_kernel});
    out.pre_conv_bias = vector("pre_conv.conv.bias", c.dim);
    out.pre_norm = norm("pre_norm");
    out.up_proj = store.load_tensor(source, "up_proj.weight", storage, {c.dim * c.upsample, c.dim});
    out.up_proj_bias = vector("up_proj.bias", c.dim * c.upsample);
    out.up_norm = norm("up_norm");
    for (int64_t i = 0; i < c.layers; ++i) {
        const std::string p = "blocks." + std::to_string(i);
        BlockWeights block;
        block.dwconv = store.load_f32_tensor(source, p + ".dwconv.conv.weight", {c.dim, 1, c.kernel});
        block.dwconv_bias = vector(p + ".dwconv.conv.bias", c.dim);
        block.norm = norm(p + ".norm");
        block.pw1 = store.load_tensor(source, p + ".pwconv1.weight", storage, {c.dim * c.mult, c.dim});
        block.pw1_bias = vector(p + ".pwconv1.bias", c.dim * c.mult);
        block.pw2 = store.load_tensor(source, p + ".pwconv2.weight", storage, {c.dim, c.dim * c.mult});
        block.pw2_bias = vector(p + ".pwconv2.bias", c.dim);
        block.gamma = vector(p + ".gamma", c.dim);
        out.blocks.push_back(std::move(block));
    }
    out.final_norm = norm("final_norm");
    out.head = store.load_tensor(source, "head.weight", storage, {c.n_fft + 2, c.dim});
    out.head_bias = vector("head.bias", c.n_fft + 2);
    store.upload();
    return out;
}

ggml_tensor * layer_norm(ggml_context * g, ggml_tensor * x, const NormWeights & w) {
    return ggml_add(g, ggml_mul(g, ggml_norm(g, x, 1e-6F), w.weight.tensor), w.bias.tensor);
}

// F32 accumulation for F16/Q8_0 weights on backends that would otherwise accumulate in F16.
ggml_tensor * matmul(ggml_context * g, ggml_tensor * w, ggml_tensor * x) {
    auto * out = ggml_mul_mat(g, w, x);
    ggml_mul_mat_set_prec(out, GGML_PREC_F32);
    return out;
}

ggml_tensor * linear(ggml_context * g, ggml_tensor * x, const TensorValue & w, const TensorValue & b) {
    return ggml_add(g, matmul(g, w.tensor, x), b.tensor);
}

}  // namespace

struct Vocoder::Impl {
    std::shared_ptr<const PokkaAssets> assets;
    core::ExecutionContext & execution;
    Weights weights;
    std::vector<float> spectrum;
    std::vector<float> window;

    struct Graph {
        int64_t frames = 0;  // latent frames the graph holds; inputs beyond the request are zero
        core::PreparedGraph graph;
        TensorValue latents, row_mask;
        ggml_tensor * output = nullptr;

        Graph(core::ExecutionContext & execution, const PokkaAssets & assets, const Weights & w, int64_t frame_capacity)
            : frames(frame_capacity), graph(execution, {"pokka_tts.vocos", 16 * 1024 * 1024, kGraphNodes, 64 * 1024}) {
            const auto & c = assets.vocos;
            const int64_t rows = frames * c.upsample;
            auto & state = graph.persistent_build_context();
            latents = core::make_tensor(state, GGML_TYPE_F32, TensorShape::from_dims({frames, c.in_dim}));
            row_mask = core::make_tensor(state, GGML_TYPE_F32, TensorShape::from_dims({rows, 1}));
            graph.allocate_persistent();

            auto & ctx = graph.build_context();
            ctx.module_instance_name = "pokka_tts.vocos";
            ggml_set_input(latents.tensor);
            ggml_set_input(row_mask.tensor);
            auto * g = ctx.ggml;
            // Pre-conv: per-tap matmuls over a zero-padded window (left K-1-right, right `right`).
            const int64_t pre_left = c.pre_kernel - 1 - c.pre_right_pad;
            auto * taps = ggml_cont(g, ggml_permute(g, w.pre_conv.tensor, 2, 0, 1, 3));  // [in, out, K]
            auto * padded = ggml_pad_ext(g, latents.tensor, 0, 0, static_cast<int>(pre_left),
                                         static_cast<int>(c.pre_right_pad), 0, 0, 0, 0);
            ggml_tensor * h = nullptr;
            for (int64_t k = 0; k < c.pre_kernel; ++k) {
                auto * tap = ggml_view_2d(g, taps, c.in_dim, c.dim, taps->nb[1], static_cast<size_t>(k) * taps->nb[2]);
                auto * window_rows = ggml_view_2d(g, padded, c.in_dim, frames, padded->nb[1],
                                                  static_cast<size_t>(k) * padded->nb[1]);
                auto * term = matmul(g, tap, window_rows);
                h = h == nullptr ? term : ggml_add(g, h, term);
            }
            h = ggml_add(g, h, w.pre_conv_bias.tensor);
            h = layer_norm(g, h, w.pre_norm);
            h = linear(g, h, w.up_proj, w.up_proj_bias);                 // [dim * upsample, frames]
            h = layer_norm(g, ggml_reshape_2d(g, h, c.dim, rows), w.up_norm);  // [dim, rows]
            for (int64_t i = 0; i < c.layers; ++i) {
                const auto & b = w.blocks[static_cast<size_t>(i)];
                const int64_t right = c.block_right_pads[static_cast<size_t>(i)];
                const int64_t left = c.kernel - 1 - right;
                // Rows past the request are zeroed so each conv sees offline zero padding.
                auto * x = ggml_mul(g, h, row_mask.tensor);
                x = ggml_pad_ext(g, x, 0, 0, static_cast<int>(left), static_cast<int>(right), 0, 0, 0, 0);
                const auto conv_input = core::wrap_tensor(ggml_cont(g, x),
                    TensorShape::from_dims({1, rows + c.kernel - 1, c.dim}));
                auto conv = modules::DepthwiseConv1dModule({c.dim, c.kernel, 1, 0, 1, false})
                    .build_time_major(ctx, conv_input, {b.dwconv, std::nullopt});
                auto * r = ggml_add(g, ggml_reshape_2d(g, conv.tensor, c.dim, rows), b.dwconv_bias.tensor);
                r = layer_norm(g, r, b.norm);
                r = ggml_gelu_erf(g, linear(g, r, b.pw1, b.pw1_bias));  // upstream uses the exact GELU
                r = linear(g, r, b.pw2, b.pw2_bias);
                h = ggml_add(g, h, ggml_mul(g, r, b.gamma.tensor));
            }
            h = layer_norm(g, h, w.final_norm);
            output = linear(g, h, w.head, w.head_bias);                  // [n_fft + 2, rows]
            ggml_set_output(output);
            ggml_build_forward_expand(graph.graph(), output);
            graph.allocate();
        }

        ~Graph() { ggml_backend_synchronize(graph.execution().backend()); }
    };

    std::unique_ptr<Graph> graph;

    Impl(std::shared_ptr<const PokkaAssets> source_assets, core::ExecutionContext & context,
         assets::TensorStorageType storage)
        : assets(std::move(source_assets)), execution(context), weights(load_weights(*assets, context, storage)) {
        const auto n_fft = assets->vocos.n_fft;
        window.resize(static_cast<size_t>(n_fft));
        // Periodic Hann divided by the squared-window overlap-add envelope, 3/8 n_fft / hop
        // (1.5 for Pokka's 960/240). The asset loader checks n_fft >= 3 hops.
        const double envelope = 0.375 * static_cast<double>(n_fft) / static_cast<double>(assets->vocos.hop);
        for (int64_t i = 0; i < n_fft; ++i) {
            const double phase = 2.0 * 3.14159265358979323846 * static_cast<double>(i) / static_cast<double>(n_fft);
            window[static_cast<size_t>(i)] = static_cast<float>((0.5 - 0.5 * std::cos(phase)) / envelope);
        }
    }

    std::vector<float> decode(const std::vector<float> & latents) {
        const auto & c = assets->vocos;
        if (latents.empty() || latents.size() % static_cast<size_t>(c.in_dim) != 0)
            throw std::invalid_argument("pokka_tts Vocos expects [frames, latent_dim] latents");
        const int64_t frames = static_cast<int64_t>(latents.size()) / c.in_dim;
        const int64_t capacity = (frames + kFrameBucket - 1) / kFrameBucket * kFrameBucket;
        if (!graph || graph->frames < capacity) {
            graph.reset();
            graph = std::make_unique<Graph>(execution, *assets, weights, capacity);
        }
        auto & gr = *graph;
        std::vector<float> input(static_cast<size_t>(gr.frames * c.in_dim), 0.0F);
        std::copy(latents.begin(), latents.end(), input.begin());
        std::vector<float> mask(static_cast<size_t>(gr.frames * c.upsample), 0.0F);
        std::fill_n(mask.begin(), frames * c.upsample, 1.0F);
        core::write_tensor_f32(gr.latents, input);
        core::write_tensor_f32(gr.row_mask, mask);
        gr.graph.compute();
        core::read_tensor_f32_into(gr.output, spectrum);
        const int64_t rows = frames * c.upsample;
        spectrum.resize(static_cast<size_t>(rows * (c.n_fft + 2)));
        return istft(rows);
    }

    std::vector<float> istft(int64_t rows) const {
        const auto & c = assets->vocos;
        const int64_t half = c.n_fft / 2 + 1;
        std::vector<std::complex<float>> bins(static_cast<size_t>(rows * half));
        for (int64_t r = 0; r < rows; ++r) {
            const float * row = spectrum.data() + r * (c.n_fft + 2);
            for (int64_t f = 0; f < half; ++f) {
                const float magnitude = std::exp(std::clamp(row[f], c.log_mag_min, c.log_mag_max));
                const float phase = row[half + f];
                const bool real_only = f == 0 || f == half - 1;
                bins[static_cast<size_t>(r * half + f)] = {magnitude * std::cos(phase),
                                                           real_only ? 0.0F : magnitude * std::sin(phase)};
            }
        }
        std::vector<float> frames(static_cast<size_t>(rows * c.n_fft));
        audio::real_fft_inverse({static_cast<size_t>(rows), static_cast<size_t>(c.n_fft)},
            {static_cast<std::ptrdiff_t>(half * sizeof(std::complex<float>)), sizeof(std::complex<float>)},
            {static_cast<std::ptrdiff_t>(c.n_fft * sizeof(float)), sizeof(float)}, 1, bins.data(), frames.data(),
            1.0F / static_cast<float>(c.n_fft));
        std::vector<float> ola(static_cast<size_t>((rows - 1) * c.hop + c.n_fft), 0.0F);
        for (int64_t r = 0; r < rows; ++r) {
            float * dst = ola.data() + r * c.hop;
            const float * src = frames.data() + r * c.n_fft;
            for (int64_t i = 0; i < c.n_fft; ++i) dst[i] += src[i] * window[static_cast<size_t>(i)];
        }
        // No centering; the first istft_lookahead_hops hops are upstream's lookahead and are dropped.
        const auto begin = ola.begin() + c.istft_lookahead_hops * c.hop;
        return std::vector<float>(begin, begin + rows * c.hop);
    }
};

Vocoder::Vocoder(std::shared_ptr<const PokkaAssets> assets, core::ExecutionContext & execution,
                 assets::TensorStorageType storage_type)
    : impl_(std::make_unique<Impl>(std::move(assets), execution, storage_type)) {}
Vocoder::~Vocoder() = default;

std::vector<float> Vocoder::decode(const std::vector<float> & latents) { return impl_->decode(latents); }
const std::vector<float> & Vocoder::last_spectrum() const noexcept { return impl_->spectrum; }

}  // namespace engine::community_models::pokka_tts
