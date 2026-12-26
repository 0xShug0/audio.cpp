#include "engine/community_models/musicgen/codec.h"

#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/conv_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/recurrent_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/weight_binding.h"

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
    // Declared before graph so graph metadata referencing these weights is
    // released before the weight store.
    CodecWeights weights;

    // Prepared graph keyed by frame count, with a lifetime independent of the
    // LM graphs: rebuilding for a new duration never touches LM state.
    std::unique_ptr<core::PreparedGraph> graph;
    int64_t graph_frames = 0;
    core::TensorValue latent;
    std::vector<core::TensorValue> lstm_hidden, lstm_cell;
    core::TensorValue output;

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
        out.lstm_layers = binding::lstm_stack_from_source(store, source, "lstm",
            assets.codec_lstm_layers, bottleneck, bottleneck, assets::TensorStorageType::F32).layers;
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

    void build_graph(int64_t frames) {
        // LSTMSequenceModule unrolls per frame; size the arena for the unroll.
        const size_t nodes = 65536 + static_cast<size_t>(frames) * 96;
        const size_t context_bytes = ggml_tensor_overhead() * (nodes + 1024) +
            ggml_graph_overhead_custom(nodes, false) + (1ull << 20);
        auto owner = std::make_unique<core::PreparedGraph>(execution,
            core::PreparedGraphConfig{"musicgen.codec", context_bytes, nodes, 1024 * 1024});

        auto & persistent = owner->persistent_build_context();
        latent = core::make_tensor(persistent, GGML_TYPE_F32,
            TensorShape::from_dims({1, assets.codec_latent_dim, frames}));
        lstm_hidden.clear();
        lstm_cell.clear();
        for (int64_t layer = 0; layer < assets.codec_lstm_layers; ++layer) {
            lstm_hidden.push_back(core::make_tensor(persistent, GGML_TYPE_F32,
                TensorShape::from_dims({1, assets.codec_bottleneck_channels})));
            lstm_cell.push_back(core::make_tensor(persistent, GGML_TYPE_F32,
                TensorShape::from_dims({1, assets.codec_bottleneck_channels})));
        }
        owner->allocate_persistent();

        auto & ctx = owner->build_context();
        ggml_set_input(latent.tensor);
        for (size_t layer = 0; layer < lstm_hidden.size(); ++layer) {
            ggml_set_input(lstm_hidden[layer].tensor);
            ggml_set_input(lstm_cell[layer].tensor);
        }

        const int64_t bottleneck = assets.codec_bottleneck_channels;
        auto x = streamable_conv1d(ctx, latent, weights.in_conv,
            assets.codec_latent_dim, bottleneck, assets.codec_kernel_size, 1);

        // LSTM bottleneck with the StreamableLSTM residual skip. DirectWrite
        // assembly writes each hidden state into the sequence buffer instead of
        // the unbatched Concat tree (quadratic in frames).
        {
            modules::LSTMSequenceConfig lstm_config{bottleneck, bottleneck, false, false};
            lstm_config.assembly = modules::LSTMSequenceAssembly::DirectWrite;
            auto sequence = transpose_frames_channels(ctx, x);
            for (size_t layer = 0; layer < weights.lstm_layers.size(); ++layer) {
                const auto out = modules::LSTMSequenceModule(lstm_config)
                    .build(ctx, sequence, lstm_hidden[layer], lstm_cell[layer],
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
        output = x;
        ggml_set_output(x.tensor);

        ggml_build_forward_expand(owner->graph(), x.tensor);
        owner->allocate();
        graph = std::move(owner);
        graph_frames = frames;
    }

    runtime::AudioBuffer decode(const std::vector<int32_t> & codes, int64_t frames) {
        if (static_cast<int64_t>(codes.size()) != assets.n_q * frames)
            throw std::runtime_error("MusicGen EnCodec codes do not hold n_q * frames values");
        // RVQ decode on the host: sum one codebook lookup per level, channel-major.
        std::vector<float> latent_data(static_cast<size_t>(assets.codec_latent_dim * frames), 0.0f);
        const int64_t dim = assets.rvq_dim;
        for (int64_t q = 0; q < assets.n_q; ++q) {
            const float * table = weights.codebooks.data() + static_cast<size_t>(q * assets.rvq_bins * dim);
            for (int64_t t = 0; t < frames; ++t) {
                const int32_t code = codes[static_cast<size_t>(q * frames + t)];
                if (code < 0 || code >= assets.rvq_bins)
                    throw std::runtime_error("MusicGen EnCodec code is out of range");
                const float * vector = table + static_cast<size_t>(code) * dim;
                for (int64_t c = 0; c < dim; ++c)
                    latent_data[static_cast<size_t>(c * frames + t)] += vector[c];
            }
        }
        if (!graph || graph_frames != frames) build_graph(frames);
        core::write_tensor_f32(latent, latent_data);
        const int64_t bottleneck = assets.codec_bottleneck_channels;
        for (size_t layer = 0; layer < lstm_hidden.size(); ++layer) {
            core::write_tensor_f32(lstm_hidden[layer], std::vector<float>(static_cast<size_t>(bottleneck), 0.0f));
            core::write_tensor_f32(lstm_cell[layer], std::vector<float>(static_cast<size_t>(bottleneck), 0.0f));
        }
        const auto started = std::chrono::steady_clock::now();
        graph->compute();
        ggml_backend_synchronize(execution.backend());
        debug::timing_log_scalar("musicgen.codec_ms", debug::elapsed_ms(started));

        runtime::AudioBuffer audio;
        audio.sample_rate = static_cast<int>(assets.sample_rate);
        audio.channels = 1;
        const int64_t samples = output.tensor->ne[0];
        audio.samples.resize(static_cast<size_t>(samples));
        ggml_backend_tensor_get(output.tensor, audio.samples.data(), 0,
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

void EncodecDecoderRuntime::release_graphs() {
    impl_->graph.reset();
    impl_->graph_frames = 0;
    impl_->latent = {};
    impl_->lstm_hidden.clear();
    impl_->lstm_cell.clear();
    impl_->output = {};
}

} // namespace engine::community_models::musicgen
