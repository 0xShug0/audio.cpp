#include "engine/framework/codecs/wav_vae_runtime.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/conv_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include <chrono>
#include <algorithm>
#include <unordered_map>
#include <stdexcept>
#include <cmath>
#include <numeric>
#include <functional>
#include <utility>
namespace engine::codecs {
namespace {
using core::TensorShape;
using core::TensorValue;
} // namespace
class WavVaeRuntime::Impl {
  public:
    core::ExecutionContext &execution;
    WavVaeRuntimeOptions options;
    std::string prefix;
    int64_t hop = 1;
    core::BackendWeightStore store;
    std::unordered_map<std::string, TensorValue> weights;
    struct Graph {
        std::unique_ptr<core::PreparedGraph> owner;
        TensorValue input, output;
        int64_t frames = 0;
    } encoder, decoder;
    int64_t channels = 0, latent = 0, encoder_latent = 0;
    std::vector<int64_t> multipliers, strides;
    float scale = 1;
    Impl(std::shared_ptr<const assets::TensorSource> source, core::ExecutionContext &e,
         WavVaeConfig config, WavVaeRuntimeOptions runtime_options)
        : execution(e), options(runtime_options),
          prefix(config.weight_prefix.empty() ? "" : config.weight_prefix + "."),
          store(e.backend(), e.backend_type(), "wav_vae.weights", options.weight_context_bytes) {
        channels = config.channels;
        latent = config.latent_dim;
        encoder_latent = 2 * latent;
        scale = config.scale;
        strides = std::move(config.strides);
        multipliers = std::move(config.c_mults);
        if (channels <= 0 || latent <= 0 || strides.empty() || multipliers.size() != strides.size() ||
            !std::isfinite(scale) || scale <= 0 ||
            std::any_of(strides.begin(), strides.end(), [](int64_t n) { return n <= 0; }) ||
            std::any_of(multipliers.begin(), multipliers.end(), [](int64_t n) { return n <= 0; }))
            throw std::invalid_argument("Invalid WavVAE dimensions or scale");
        hop = std::accumulate(strides.begin(), strides.end(), int64_t{1}, std::multiplies<int64_t>());
        multipliers.insert(multipliers.begin(), 1);
        for (const auto &tensor : source->tensors()) {
            if (tensor.name.rfind(prefix, 0) != 0)
                continue;
            auto shape = tensor.shape;
            const bool activation =
                tensor.name.size() > 6 && (tensor.name.compare(tensor.name.size() - 6, 6, ".alpha") == 0 ||
                                           tensor.name.compare(tensor.name.size() - 5, 5, ".beta") == 0);
            if (activation) {
                int64_t count = 1;
                for (auto n : shape)
                    count *= n;
                weights.emplace(tensor.name, store.make_f32(TensorShape::from_dims({count}),
                                                            source->require_f32(tensor.name, shape)));
            } else
                weights.emplace(tensor.name, store.load_tensor(*source, tensor.name,
                                                               assets::TensorStorageType::Native, shape));
        }
        store.upload();
    }
    TensorValue activate(core::ModuleBuildContext &ctx, TensorValue x, const std::string &p) {
        return modules::SnakeBeta1dModule({x.shape.dims[1], true})
            .build(ctx, x, {weights.at(p + ".alpha"), weights.at(p + ".beta")});
    }
    TensorValue convolution(core::ModuleBuildContext &ctx, TensorValue x, const std::string &p, int stride, int padding,
                            int dilation = 1, bool transpose = false) {
        const auto &weight = weights.at(p + ".weight");
        const auto bias = weights.find(p + ".bias");
        const auto b = bias == weights.end() ? std::optional<TensorValue>{} : std::optional<TensorValue>{bias->second};
        x = core::ensure_backend_addressable_layout(ctx, x);
        if (transpose) {
            // GGML's native transposed convolution requires zero padding.
            // PyTorch's symmetric padding crops this full convolution.
            x = modules::ConvTranspose1dModule({weight.shape.dims[0], weight.shape.dims[1], weight.shape.dims[2],
                                                stride, 0, dilation, b.has_value()})
                    .build(ctx, x, {weight, b, {}});
            return padding ? modules::SliceModule({2, padding, x.shape.dims[2] - 2 * padding}).build(ctx, x) : x;
        }
        return modules::Conv1dModule({weight.shape.dims[1], weight.shape.dims[0], weight.shape.dims[2], stride, padding,
                                      dilation, b.has_value()})
            .build(ctx, x, {weight, b});
    }
    TensorValue residual(core::ModuleBuildContext &ctx, TensorValue x, const std::string &p, int dilation) {
        auto y = activate(ctx, x, p + ".layers.0");
        y = convolution(ctx, y, p + ".layers.1", 1, 3 * dilation, dilation);
        y = activate(ctx, y, p + ".layers.2");
        y = convolution(ctx, y, p + ".layers.3", 1, 0);
        return modules::AddModule().build(ctx, x, y);
    }
    TensorValue downsample(core::ModuleBuildContext &ctx, TensorValue x, int64_t out, int64_t factor) {
        const auto n = x.shape.dims[2] / factor, c = x.shape.dims[1];
        x = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, x),
                                 TensorShape::from_dims({1, c, n, factor}));
        x = modules::TransposeModule({{0, 1, 3, 2}, 4}).build(ctx, x);
        x = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, x),
                                 TensorShape::from_dims({1, out, c * factor / out, n}));
        x = modules::ReduceMeanModule({2}).build(ctx, x);
        return core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, x),
                                    TensorShape::from_dims({1, out, n}));
    }
    TensorValue upsample(core::ModuleBuildContext &ctx, TensorValue x, int64_t out, int64_t factor) {
        const auto n = x.shape.dims[2], c = x.shape.dims[1], repeat = out * factor / c;
        x = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, x),
                                 TensorShape::from_dims({1, c, 1, n}));
        x = modules::RepeatModule({TensorShape::from_dims({1, c, repeat, n})}).build(ctx, x);
        x = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, x),
                                 TensorShape::from_dims({1, out, factor, n}));
        x = modules::TransposeModule({{0, 1, 3, 2}, 4}).build(ctx, x);
        return core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, x),
                                    TensorShape::from_dims({1, out, n * factor}));
    }
    void prepare(Graph &g, int64_t frames, bool encode) {
        if (g.owner && g.frames == frames) {
            if (!g.owner->allocated())
                g.owner->allocate_releasable();
            return;
        }
        g = {};
        Graph next;
        next.frames = frames;
        next.owner = std::make_unique<core::PreparedGraph>(
            execution,
            core::PreparedGraphConfig{encode ? "wav_vae.encode" : "wav_vae.decode",
                                      options.graph_arena_bytes, 32768});
        auto &ctx = next.owner->build_context();
        next.input = core::make_tensor(ctx, GGML_TYPE_F32, TensorShape::from_dims({1, encode ? 1 : latent, frames}));
        ggml_set_input(next.input.tensor);
        auto x = next.input;
        if (encode) {
            x = convolution(ctx, x, prefix + "encoder.layers.0", 1, 3);
            for (size_t i = 0; i < strides.size(); ++i) {
                const auto p = prefix + "encoder.layers." + std::to_string(i + 1);
                const auto shortcut = downsample(ctx, x, channels * multipliers[i + 1], strides[i]);
                for (int j = 0, d = 1; j < 3; ++j, d *= 3)
                    x = residual(ctx, x, p + ".layers." + std::to_string(j), d);
                x = activate(ctx, x, p + ".layers.3");
                x = convolution(ctx, x, p + ".layers.4", static_cast<int>(strides[i]),
                                static_cast<int>((strides[i] + 1) / 2));
                x = modules::AddModule().build(ctx, x, shortcut);
            }
            const auto shortcut = downsample(ctx, x, encoder_latent, 1);
            x = convolution(ctx, x, prefix + "encoder.layers." + std::to_string(strides.size() + 1), 1, 1);
            x = modules::AddModule().build(ctx, x, shortcut);
        } else {
            x = modules::ScaleBiasModule({scale, 0}).build(ctx, x);
            const auto shortcut = upsample(ctx, x, channels * multipliers.back(), 1);
            x = convolution(ctx, x, prefix + "decoder.layers.0", 1, 3);
            x = modules::AddModule().build(ctx, x, shortcut);
            for (size_t j = 0; j < strides.size(); ++j) {
                const auto i = strides.size() - 1 - j;
                const auto p = prefix + "decoder.layers." + std::to_string(j + 1);
                const auto shortcut = upsample(ctx, x, channels * multipliers[i], strides[i]);
                x = activate(ctx, x, p + ".layers.0");
                x = convolution(ctx, x, p + ".layers.1", static_cast<int>(strides[i]),
                                static_cast<int>((strides[i] + 1) / 2), 1, true);
                for (int k = 0, d = 1; k < 3; ++k, d *= 3)
                    x = residual(ctx, x, p + ".layers." + std::to_string(k + 2), d);
                x = modules::AddModule().build(ctx, x, shortcut);
            }
            x = activate(ctx, x, prefix + "decoder.layers." + std::to_string(strides.size() + 1));
            x = convolution(ctx, x, prefix + "decoder.layers." + std::to_string(strides.size() + 2), 1, 3);
        }
        next.output = x;
        ggml_set_output(x.tensor);
        ggml_build_forward_expand(next.owner->graph(), x.tensor);
        next.owner->allocate_releasable();
        g = std::move(next);
    }
    std::vector<float> run(Graph &g, const std::vector<float> &input, int64_t frames, bool encode) {
        const auto started = std::chrono::steady_clock::now();
        auto &other = encode ? decoder : encoder;
        if (options.release_inactive_buffers && other.owner && other.owner->allocated())
            other.owner->release_buffers();
        prepare(g, frames, encode);
        core::write_tensor_f32(g.input, input);
        g.owner->compute();
        auto output = core::read_tensor_f32(g.output.tensor);
        debug::timing_log_scalar(encode ? "wav_vae.encode_ms" : "wav_vae.decode_ms",
                                 debug::elapsed_ms(started));
        return output;
    }
};
WavVaeRuntime::WavVaeRuntime(std::shared_ptr<const assets::TensorSource> source,
                             core::ExecutionContext & execution, WavVaeConfig config,
                             WavVaeRuntimeOptions options)
    : impl_(std::make_unique<Impl>(std::move(source), execution, std::move(config), options)) {}
WavVaeRuntime::~WavVaeRuntime() = default;
std::vector<float> WavVaeRuntime::encode_moments(const std::vector<float> & x) {
    if (x.empty() || x.size() % static_cast<size_t>(impl_->hop))
        throw std::invalid_argument("WavVAE input must contain complete latent hops");
    return impl_->run(impl_->encoder, x, static_cast<int64_t>(x.size()), true);
}
std::vector<float> WavVaeRuntime::decode(const std::vector<float> & x, int64_t frames) {
    if (frames <= 0 || x.size() % static_cast<size_t>(impl_->latent) ||
        x.size() / static_cast<size_t>(impl_->latent) != static_cast<size_t>(frames))
        throw std::invalid_argument("WavVAE latent shape mismatch");
    return impl_->run(impl_->decoder, x, frames, false);
}
void WavVaeRuntime::release_runtime_graphs() {
    impl_->encoder = {};
    impl_->decoder = {};
}
} // namespace engine::codecs
