#include "engine/community_models/pokka_tts/vocoder.h"

#include "engine/framework/audio/fft.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/modules/conv_modules.h"
#include "engine/framework/modules/feed_forward_modules.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/streaming_conv_modules.h"
#include "engine/framework/modules/weight_binding.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <utility>

namespace engine::community_models::pokka_tts {
namespace {

using core::TensorShape;
using core::TensorValue;

constexpr size_t kGraphNodes = 4096;
constexpr int64_t kFrameBucket = 32;

namespace binding = modules::binding;

struct BlockWeights {
    modules::DepthwiseConv1dWeights dwconv;
    modules::NormWeights norm;
    modules::FeedForwardWeights mlp;  // pwconv1 -> exact GELU -> pwconv2
    TensorValue gamma;
};

struct Weights {
    std::shared_ptr<core::BackendWeightStore> store;
    modules::Conv1dWeights pre_conv;
    modules::LinearWeights up_proj, head;
    modules::NormWeights pre_norm, up_norm, final_norm;
    std::vector<BlockWeights> blocks;
};

Weights load_weights(const PokkaAssets & assets, core::ExecutionContext & execution, assets::TensorStorageType storage) {
    const auto & c = assets.vocos;
    const auto & source = *assets.vocos_weights;
    const auto f32 = assets::TensorStorageType::F32;
    Weights out;
    out.store = std::make_shared<core::BackendWeightStore>(execution.backend(), execution.backend_type(),
        "pokka_tts.vocos.weights", 4ull * 1024ull * 1024ull);
    auto & store = *out.store;
    out.pre_conv = binding::conv1d_from_source(store, source, "pre_conv.conv", f32, c.dim, c.in_dim, c.pre_kernel, true);
    out.pre_norm = binding::norm_from_source(store, source, "pre_norm", c.dim);
    out.up_proj = binding::linear_from_source(store, source, "up_proj", storage, c.dim * c.upsample, c.dim, true);
    out.up_norm = binding::norm_from_source(store, source, "up_norm", c.dim);
    for (int64_t i = 0; i < c.layers; ++i) {
        const std::string p = "blocks." + std::to_string(i);
        BlockWeights block;
        block.dwconv = binding::depthwise_conv1d_from_source(store, source, p + ".dwconv.conv", f32, c.dim, c.kernel, true);
        block.norm = binding::norm_from_source(store, source, p + ".norm", c.dim);
        block.mlp = binding::feed_forward_from_source(store, source, p + ".pwconv1", p + ".pwconv2", storage,
            c.dim, c.dim * c.mult, true);
        block.gamma = store.load_f32_tensor(source, p + ".gamma", {c.dim});
        out.blocks.push_back(std::move(block));
    }
    out.final_norm = binding::norm_from_source(store, source, "final_norm", c.dim);
    out.head = binding::linear_from_source(store, source, "head", storage, c.n_fft + 2, c.dim, true);
    store.upload();
    return out;
}

TensorValue wrap(ggml_tensor * tensor, std::initializer_list<int64_t> dims) {
    return core::wrap_tensor(tensor, TensorShape::from_dims(dims));
}

// Projections accumulate in F32, also for F16/Q8_0 weights on backends that would otherwise use F16.
modules::LinearModule linear(int64_t in, int64_t out) {
    return modules::LinearModule({in, out, true, GGML_PREC_F32});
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
            const modules::LayerNormModule norm({c.dim, 1e-6F, true, true});
            // Upstream's ConvNeXt MLP uses the exact (erf) GELU.
            const modules::FeedForwardModule mlp({c.dim, c.dim * c.mult, true, modules::GeluApproximation::ExactErf,
                GGML_PREC_F32, modules::FeedForwardActivation::Gelu});
            const modules::DepthwiseConv1dModule depthwise({c.dim, c.kernel, 1, 0, 1, false});
            // Causal pre-conv: K - 1 - right zero frames on the left, `right` on the right.
            modules::Conv1dConfig pre_config;
            pre_config.in_channels = c.in_dim;
            pre_config.out_channels = c.dim;
            pre_config.kernel_size = c.pre_kernel;
            pre_config.impl = modules::Conv1dImpl::PerTap;
            const int64_t pre_left = c.pre_kernel - 1 - c.pre_right_pad;
            auto * padded = ggml_pad_ext(g, latents.tensor, 0, 0, static_cast<int>(pre_left),
                                         static_cast<int>(c.pre_right_pad), 0, 0, 0, 0);
            auto h = modules::Conv1dModule(pre_config).build(ctx, wrap(padded, {1, frames + c.pre_kernel - 1, c.in_dim}),
                                                             w.pre_conv, modules::Conv1dLayout::ChannelsLast);
            h = norm.build(ctx, wrap(h.tensor, {frames, c.dim}), w.pre_norm);
            h = linear(c.dim, c.dim * c.upsample).build(ctx, h, w.up_proj);        // [frames, dim * upsample]
            h = norm.build(ctx, wrap(ggml_reshape_2d(g, h.tensor, c.dim, rows), {rows, c.dim}), w.up_norm);
            for (int64_t i = 0; i < c.layers; ++i) {
                const auto & b = w.blocks[static_cast<size_t>(i)];
                const int64_t right = c.block_right_pads[static_cast<size_t>(i)];
                const int64_t left = c.kernel - 1 - right;
                // Rows past the request are zeroed so each conv sees offline zero padding.
                auto * x = ggml_mul(g, h.tensor, row_mask.tensor);
                x = ggml_pad_ext(g, x, 0, 0, static_cast<int>(left), static_cast<int>(right), 0, 0, 0, 0);
                auto conv = depthwise.build_time_major(ctx, wrap(ggml_cont(g, x), {1, rows + c.kernel - 1, c.dim}),
                                                       {b.dwconv.weight, std::nullopt});
                auto r = wrap(ggml_add(g, ggml_reshape_2d(g, conv.tensor, c.dim, rows), b.dwconv.bias->tensor),
                              {rows, c.dim});
                r = mlp.build(ctx, norm.build(ctx, r, b.norm), b.mlp);
                h = wrap(ggml_add(g, h.tensor, ggml_mul(g, r.tensor, b.gamma.tensor)), {rows, c.dim});
            }
            h = norm.build(ctx, h, w.final_norm);
            output = linear(c.dim, c.n_fft + 2).build(ctx, h, w.head).tensor;  // [rows, n_fft + 2]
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
