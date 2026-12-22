#include "engine/framework/modules/vocoders/vocos_vocoder.h"
#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/audio/istft_graph.h"
#include "engine/framework/modules/convnext_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/core/prepared_graph.h"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <stdexcept>

namespace engine::modules {
core::TensorValue build_vocos_backbone(core::ModuleBuildContext & ctx,
    const core::TensorValue & mel, const VocosBackboneWeights & weights) {
    const auto channels = weights.embed.weight.shape.at(0);
    const auto kernel = weights.embed.weight.shape.last_dim();
    auto x = TransposeModule({{0, 2, 1, 3}, 3}).build(ctx, mel);
    x = Conv1dModule({mel.shape.last_dim(), channels, kernel, 1, int(kernel / 2), 1, true}).build(ctx, x, weights.embed);
    x = TransposeModule({{0, 2, 1, 3}, 3}).build(ctx, x);
    x = LayerNormModule({channels, 1e-6f, true, true}).build(ctx, x, weights.input_norm);
    for (const auto & block : weights.blocks) x = build_convnext1d(ctx, x, block);
    x = LayerNormModule({channels, 1e-6f, true, true}).build(ctx, x, weights.final_norm);
    return LinearModule({channels, weights.head.weight.shape.at(0), true}).build(ctx, x, weights.head);
}
class VocosVocoder::Impl {
public:
    VocosVocoderConfig config;
    core::ExecutionContext & execution;
    core::BackendWeightStore store;
    VocosBackboneWeights weights;
    std::vector<float> window;

    struct Graph {
        core::PreparedGraph owner;
        core::TensorValue mel, spec;
        audio::HostLogMagnitudePhaseISTFT istft;

        Graph(Impl & runtime, int64_t frames)
            : owner(runtime.execution, {"vocos", 16ULL << 20, 8192}),
              istft({frames, runtime.config.n_fft, runtime.config.hop_length, runtime.config.n_fft + 2,
                     size_t(std::max(1, runtime.execution.config().threads))}) {
            auto & ctx = owner.build_context();
            mel = core::make_tensor(ctx, GGML_TYPE_F32,
                core::TensorShape::from_dims({1, frames, runtime.config.mel_bins}));
            ggml_set_input(mel.tensor);
            spec = build_vocos_backbone(ctx, mel, runtime.weights);
            ggml_set_output(spec.tensor);
            auto * graph = owner.graph();
            ggml_build_forward_expand(graph, spec.tensor);
            if (runtime.execution.backend_type() != core::BackendType::Cpu) {
                for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
                    auto * node = ggml_graph_node(graph, i);
                    if (node->op == GGML_OP_MUL_MAT) ggml_mul_mat_set_prec(node, GGML_PREC_F32);
                }
            }
            owner.allocate();
        }
    };
    std::unique_ptr<Graph> graph;

    Impl(std::shared_ptr<const assets::TensorSource> source, core::ExecutionContext & e, VocosVocoderConfig c)
        : config(c), execution(e), store(e.backend(), e.backend_type(), "vocos", 8ULL << 20) {
        if (config.mel_bins <= 0 || config.n_fft <= 0 || config.hop_length <= 0 || config.hop_length > config.n_fft)
            throw std::invalid_argument("Invalid Vocos audio geometry");
        initialize(source);
    }

    void initialize(const std::shared_ptr<const assets::TensorSource> & source) {
        const auto f32 = [&](const std::string & name) {
            return store.load_f32_tensor(*source, name, source->require_metadata(name).shape);
        };
        const auto norm = [&](const std::string & name) -> NormWeights {
            return {f32(name + ".weight"), f32(name + ".bias")};
        };
        const auto linear = [&](const std::string & name) -> LinearWeights {
            // Keep matrix weights quantized; convolution and norm weights stay F32.
            const auto weight = name + ".weight";
            return {store.load_tensor(*source, weight, assets::TensorStorageType::Native,
                                     source->require_metadata(weight).shape),
                    f32(name + ".bias")};
        };
        weights.embed = {f32("backbone.embed.weight"), f32("backbone.embed.bias")};
        weights.input_norm = norm("backbone.norm");
        weights.final_norm = norm("backbone.final_layer_norm");
        weights.head = linear("head.out");
        for (int i = 0; source->has_tensor("backbone.convnext." + std::to_string(i) + ".dwconv.weight"); ++i) {
            const auto p = "backbone.convnext." + std::to_string(i);
            weights.blocks.push_back({{f32(p + ".dwconv.weight"), f32(p + ".dwconv.bias")},
                norm(p + ".norm"), linear(p + ".pwconv1"), linear(p + ".pwconv2"), f32(p + ".gamma")});
        }
        if (weights.blocks.empty()) throw std::runtime_error("Vocos has no ConvNeXt blocks");
        store.upload();
        source->release_storage();
        window.resize(config.n_fft);
        for (int i = 0; i < config.n_fft; ++i) window[i] = 0.5f * (1 - std::cos(2.0f * 3.14159265358979323846f * i / config.n_fft));
    }

    std::vector<float> decode(const std::vector<float> & mel) {
        if (mel.size() < static_cast<size_t>(2 * config.mel_bins) || mel.size() % config.mel_bins) throw std::invalid_argument("Vocos needs complete " + std::to_string(config.mel_bins) + "-bin mel frames");
        const int64_t frames = mel.size() / config.mel_bins;
        if (!graph || graph->mel.shape.at(1) != frames) {
            graph.reset();
            graph = std::make_unique<Graph>(*this, frames);
        }
        core::write_tensor_f32(graph->mel, mel.data(), mel.size());
        graph->owner.compute();
        ggml_backend_synchronize(execution.backend());
        auto spec = core::read_tensor_f32(graph->spec.tensor);
        auto audio = graph->istft.compute(spec, window).audio;
        // Framework ISTFT uses same padding (T*hop). Vocos uses center=True:
        // trim a further half hop at each end to obtain (T-1)*hop samples.
        if (config.center_padding)
            return {audio.begin() + config.hop_length / 2, audio.end() - config.hop_length / 2};
        return audio;
    }
};
VocosVocoder::VocosVocoder(const std::string & path, core::ExecutionContext & execution) {
    auto source = assets::open_tensor_source(path);
    if (std::filesystem::path(path).extension() == ".gguf")
        source = assets::make_prefixed_tensor_source(source, "vocos");
    impl_ = std::make_unique<Impl>(std::move(source), execution, VocosVocoderConfig{});
}
VocosVocoder::VocosVocoder(std::shared_ptr<const assets::TensorSource> source, core::ExecutionContext & execution,
    VocosVocoderConfig config)
    : impl_(std::make_unique<Impl>(std::move(source), execution, config)) {}
VocosVocoder::~VocosVocoder() = default;
std::vector<float> VocosVocoder::decode(const std::vector<float> & mel) { return impl_->decode(mel); }
void VocosVocoder::release_runtime_graphs() { impl_->graph.reset(); }
size_t VocosVocoder::cached_graph_count() const { return impl_->graph ? 1 : 0; }
}
