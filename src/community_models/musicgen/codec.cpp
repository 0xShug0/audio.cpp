#include "codec.h"

#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/conv_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/recurrent_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/weight_binding.h"

#include "ggml-alloc.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <memory>
#include <stdexcept>
#include <utility>

namespace engine::community_models::musicgen {
namespace {

using core::TensorShape;

struct ResidualWeights {
    modules::Conv1dWeights conv1;
    modules::Conv1dWeights conv2;
};

struct StageWeights {
    modules::ConvTranspose1dWeights up;
    ResidualWeights residual;
    int64_t in_channels = 0;
    int64_t out_channels = 0;
    int64_t stride = 1;
};

struct CodecWeights {
    std::shared_ptr<core::BackendWeightStore> store;
    modules::Conv1dWeights in_conv;
    std::vector<modules::LSTMCellWeights> lstm_layers;
    std::vector<StageWeights> stages;
    modules::Conv1dWeights out_conv;
    std::vector<float> codebooks; // [n_q][bins][dim], host-resident for RVQ decode
};

struct GgmlContextDeleter {
    void operator()(ggml_context * context) const noexcept { if (context) ggml_free(context); }
};
struct GallocrDeleter {
    void operator()(ggml_gallocr_t allocator) const noexcept { if (allocator) ggml_gallocr_free(allocator); }
};

// StreamableConv1d padding (AudioCraft modules/conv.py): padding_total =
// effective_kernel - stride, split with the extra frame on the left, applied as one
// reflect pad. All decoder convs here are stride 1.
void reflect_pad(core::ModuleBuildContext & ctx, core::TensorValue & x,
                 int64_t kernel, int64_t dilation) {
    const int64_t padding_total = (kernel - 1) * dilation;
    if (padding_total <= 0) return;
    const int64_t right = padding_total / 2;
    const int64_t left = padding_total - right;
    x = modules::ReflectPad1dModule({left, right}).build(ctx, x);
}

core::TensorValue streamable_conv1d(core::ModuleBuildContext & ctx, const core::TensorValue & input,
                                    const modules::Conv1dWeights & weights,
                                    int64_t in_channels, int64_t out_channels,
                                    int64_t kernel, int64_t dilation) {
    auto x = input;
    reflect_pad(ctx, x, kernel, dilation);
    return modules::Conv1dModule({in_channels, out_channels, kernel, 1, 0, static_cast<int>(dilation), true})
        .build(ctx, x, weights);
}

core::TensorValue transpose_frames_channels(core::ModuleBuildContext & ctx, const core::TensorValue & input) {
    // [1, C, T] <-> [T, C] logical layouts (ggml dims are the reverse).
    auto * transposed = ggml_transpose(ctx.ggml, input.tensor);
    auto * cont = ggml_cont(ctx.ggml, transposed);
    if (input.shape.rank == 3)
        return core::wrap_tensor(cont, TensorShape::from_dims({input.shape.dims[2], input.shape.dims[1]}), GGML_TYPE_F32);
    return core::wrap_tensor(cont, TensorShape::from_dims({1, input.shape.dims[1], input.shape.dims[0]}), GGML_TYPE_F32);
}

} // namespace

struct EncodecDecoderRuntime::Impl {
    const MusicGenAssets & assets;
    core::ExecutionContext & execution;
    CodecWeights weights;

    struct Graph {
        std::unique_ptr<ggml_context, GgmlContextDeleter> context;
        std::unique_ptr<std::remove_pointer_t<ggml_gallocr_t>, GallocrDeleter> allocator;
        ggml_cgraph * graph = nullptr;
        core::TensorValue latent;
        std::vector<core::TensorValue> lstm_hidden, lstm_cell;
        core::TensorValue output;
        int64_t frames = 0;
    };
    std::unique_ptr<Graph> graph;

    Impl(const MusicGenAssets & source_assets, core::ExecutionContext & source_execution)
        : assets(source_assets), execution(source_execution) {
        weights = load_weights();
    }

    CodecWeights load_weights() {
        namespace binding = modules::binding;
        CodecWeights out;
        out.store = std::make_shared<core::BackendWeightStore>(execution.backend(), execution.backend_type(),
            "musicgen.codec.weights", 8ull * 1024ull * 1024ull);
        auto & store = *out.store;
        const auto & source = *assets.codec_weights;
        const int64_t bottleneck = assets.codec_bottleneck_channels;
        // EnCodec convolutions stay F32 (the GGUF stores them unquantized); weight norm
        // was fused by the converter, so these are plain conv weights.
        out.in_conv = binding::conv1d_from_source(store, source, "in", assets::TensorStorageType::F32,
            bottleneck, assets.codec_latent_dim, assets.codec_kernel_size, true);
        for (int64_t layer = 0; layer < assets.codec_lstm_layers; ++layer) {
            const std::string prefix = "lstm." + std::to_string(layer);
            modules::LSTMCellWeights cell;
            cell.weight_ih = store.load_f32_tensor(source, prefix + ".weight_ih", {4 * bottleneck, bottleneck});
            cell.weight_hh = store.load_f32_tensor(source, prefix + ".weight_hh", {4 * bottleneck, bottleneck});
            cell.bias_ih = store.load_f32_tensor(source, prefix + ".bias_ih", {4 * bottleneck});
            cell.bias_hh = store.load_f32_tensor(source, prefix + ".bias_hh", {4 * bottleneck});
            out.lstm_layers.push_back(std::move(cell));
        }
        int64_t channels = bottleneck;
        for (size_t stage = 0; stage < assets.codec_ratios.size(); ++stage) {
            const int64_t ratio = assets.codec_ratios[stage];
            const int64_t out_channels = channels / 2;
            const std::string prefix = "stage." + std::to_string(stage);
            StageWeights weights_stage;
            weights_stage.in_channels = channels;
            weights_stage.out_channels = out_channels;
            weights_stage.stride = ratio;
            weights_stage.up = binding::conv_transpose1d_from_source(store, source, prefix + ".up",
                assets::TensorStorageType::F32, channels, out_channels, 2 * ratio, true);
            // SEANetResnetBlock runs at the stage output width, halving inside:
            // conv1: stage_out -> stage_out/2 (k=3), conv2: stage_out/2 -> stage_out (k=1).
            weights_stage.residual.conv1 = binding::conv1d_from_source(store, source, prefix + ".res.conv1",
                assets::TensorStorageType::F32, out_channels / 2, out_channels, assets.codec_residual_kernel_size, true);
            weights_stage.residual.conv2 = binding::conv1d_from_source(store, source, prefix + ".res.conv2",
                assets::TensorStorageType::F32, out_channels, out_channels / 2, 1, true);
            out.stages.push_back(std::move(weights_stage));
            channels = out_channels;
        }
        out.out_conv = binding::conv1d_from_source(store, source, "out", assets::TensorStorageType::F32,
            1, channels, assets.codec_last_kernel_size, true);
        out.codebooks.resize(static_cast<size_t>(assets.n_q * assets.rvq_bins * assets.rvq_dim));
        for (int64_t q = 0; q < assets.n_q; ++q) {
            const auto table = source.require_f32("rvq." + std::to_string(q) + ".embed",
                {assets.rvq_bins, assets.rvq_dim});
            std::copy(table.begin(), table.end(),
                out.codebooks.begin() + static_cast<size_t>(q * assets.rvq_bins * assets.rvq_dim));
        }
        out.store->upload();
        return out;
    }

    std::unique_ptr<Graph> build_graph(int64_t frames) {
        auto graph = std::make_unique<Graph>();
        graph->frames = frames;
        // LSTMSequenceModule unrolls per frame; size the arena for the unroll.
        const size_t nodes = 65536 + static_cast<size_t>(frames) * 96;
        const size_t context_bytes = ggml_tensor_overhead() * (nodes + 1024) +
            ggml_graph_overhead_custom(nodes, false) + (1ull << 20);
        graph->context.reset(ggml_init({context_bytes, nullptr, true}));
        if (!graph->context) throw std::runtime_error("MusicGen EnCodec graph context allocation failed");
        core::ModuleBuildContext ctx{graph->context.get(), "musicgen.codec", execution.backend_type()};

        graph->latent = core::make_tensor(ctx, GGML_TYPE_F32,
            TensorShape::from_dims({1, assets.codec_latent_dim, frames}));
        ggml_set_input(graph->latent.tensor);
        for (int64_t layer = 0; layer < assets.codec_lstm_layers; ++layer) {
            graph->lstm_hidden.push_back(core::make_tensor(ctx, GGML_TYPE_F32,
                TensorShape::from_dims({1, assets.codec_bottleneck_channels})));
            graph->lstm_cell.push_back(core::make_tensor(ctx, GGML_TYPE_F32,
                TensorShape::from_dims({1, assets.codec_bottleneck_channels})));
            ggml_set_input(graph->lstm_hidden.back().tensor);
            ggml_set_input(graph->lstm_cell.back().tensor);
        }

        const int64_t bottleneck = assets.codec_bottleneck_channels;
        auto x = streamable_conv1d(ctx, graph->latent, weights.in_conv,
            assets.codec_latent_dim, bottleneck, assets.codec_kernel_size, 1);

        // LSTM bottleneck with the StreamableLSTM residual skip.
        {
            auto sequence = transpose_frames_channels(ctx, x);
            for (size_t layer = 0; layer < weights.lstm_layers.size(); ++layer) {
                const auto out = modules::LSTMSequenceModule({bottleneck, bottleneck, false, false})
                    .build(ctx, sequence, graph->lstm_hidden[layer], graph->lstm_cell[layer],
                           modules::LSTMSequenceWeights{weights.lstm_layers[layer]});
                sequence = out.sequence;
            }
            auto decoded = transpose_frames_channels(ctx, sequence);
            x = modules::ResidualAddModule{}.build(ctx, x, decoded);
        }

        int64_t current_frames = frames;
        for (const auto & stage : weights.stages) {
            x = modules::EluModule{}.build(ctx, x);
            const int64_t padding_total = stage.stride; // kernel (2*stride) - stride
            const int64_t pad_left = padding_total - padding_total / 2;
            // ggml's transposed conv takes no padding; the module emits the full
            // (T-1)*s + k frames and StreamableConvTranspose1d's asymmetric trim
            // (pad_left + pad_right == stride here) is applied with a slice.
            x = modules::ConvTranspose1dModule({stage.in_channels, stage.out_channels,
                    2 * stage.stride, static_cast<int>(stage.stride), 0, 1, true})
                .build(ctx, x, stage.up);
            current_frames *= stage.stride;
            x = modules::SliceModule({2, pad_left, current_frames}).build(ctx, x);
            // SEANetResnetBlock: ELU -> conv(k=3, dilation=1) -> ELU -> conv(k=1), true skip.
            auto hidden = modules::EluModule{}.build(ctx, x);
            hidden = streamable_conv1d(ctx, hidden, stage.residual.conv1,
                stage.out_channels, stage.out_channels / 2, assets.codec_residual_kernel_size, 1);
            hidden = modules::EluModule{}.build(ctx, hidden);
            hidden = streamable_conv1d(ctx, hidden, stage.residual.conv2,
                stage.out_channels / 2, stage.out_channels, 1, 1);
            x = modules::ResidualAddModule{}.build(ctx, x, hidden);
        }
        x = modules::EluModule{}.build(ctx, x);
        x = streamable_conv1d(ctx, x, weights.out_conv, weights.stages.back().out_channels, 1,
            assets.codec_last_kernel_size, 1);
        graph->output = x;
        ggml_set_output(x.tensor);

        graph->graph = ggml_new_graph_custom(graph->context.get(), nodes, false);
        ggml_build_forward_expand(graph->graph, x.tensor);
        graph->allocator.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(execution.backend())));
        if (!graph->allocator || !ggml_gallocr_alloc_graph(graph->allocator.get(), graph->graph))
            throw std::runtime_error("MusicGen EnCodec graph allocation failed");
        return graph;
    }

    runtime::AudioBuffer decode(const std::vector<int32_t> & codes, int64_t frames) {
        if (static_cast<int64_t>(codes.size()) != assets.n_q * frames)
            throw std::runtime_error("MusicGen EnCodec codes do not hold n_q * frames values");
        // RVQ decode on the host: sum one codebook lookup per level, channel-major.
        std::vector<float> latent(static_cast<size_t>(assets.codec_latent_dim * frames), 0.0f);
        const int64_t dim = assets.rvq_dim;
        for (int64_t q = 0; q < assets.n_q; ++q) {
            const float * table = weights.codebooks.data() + static_cast<size_t>(q * assets.rvq_bins * dim);
            for (int64_t t = 0; t < frames; ++t) {
                const int32_t code = codes[static_cast<size_t>(q * frames + t)];
                if (code < 0 || code >= assets.rvq_bins)
                    throw std::runtime_error("MusicGen EnCodec code is out of range");
                const float * vector = table + static_cast<size_t>(code) * dim;
                for (int64_t c = 0; c < dim; ++c)
                    latent[static_cast<size_t>(c * frames + t)] += vector[c];
            }
        }
        if (!graph || graph->frames != frames) graph = build_graph(frames);
        core::write_tensor_f32(graph->latent, latent);
        const int64_t bottleneck = assets.codec_bottleneck_channels;
        for (size_t layer = 0; layer < graph->lstm_hidden.size(); ++layer) {
            core::write_tensor_f32(graph->lstm_hidden[layer], std::vector<float>(static_cast<size_t>(bottleneck), 0.0f));
            core::write_tensor_f32(graph->lstm_cell[layer], std::vector<float>(static_cast<size_t>(bottleneck), 0.0f));
        }
        const auto started = std::chrono::steady_clock::now();
        if (core::compute_backend_graph(execution.backend(), graph->graph) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("MusicGen EnCodec decode failed");
        ggml_backend_synchronize(execution.backend());
        debug::timing_log_scalar("musicgen.codec_ms", debug::elapsed_ms(started));

        runtime::AudioBuffer audio;
        audio.sample_rate = static_cast<int>(assets.sample_rate);
        audio.channels = 1;
        const int64_t samples = graph->output.tensor->ne[0];
        audio.samples.resize(static_cast<size_t>(samples));
        ggml_backend_tensor_get(graph->output.tensor, audio.samples.data(), 0,
                                audio.samples.size() * sizeof(float));
        return audio;
    }
};

EncodecDecoderRuntime::EncodecDecoderRuntime(const MusicGenAssets & assets, core::ExecutionContext & execution)
    : impl_(std::make_unique<Impl>(assets, execution)) {}
EncodecDecoderRuntime::~EncodecDecoderRuntime() = default;

runtime::AudioBuffer EncodecDecoderRuntime::decode(const std::vector<int32_t> & codes, int64_t frames) {
    return impl_->decode(codes, frames);
}

void EncodecDecoderRuntime::release_graphs() { impl_->graph.reset(); }

} // namespace engine::community_models::musicgen
