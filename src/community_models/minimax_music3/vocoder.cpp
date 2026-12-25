#include "engine/community_models/minimax_music3/vocoder.h"

#include "engine/framework/core/backend.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/codecs/dac_autoencoder_runtime.h"
#include "engine/framework/modules/conv_modules.h"
#include "engine/framework/modules/weight_binding.h"

#include <ggml.h>

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace engine::models::minimax_music3 {
namespace {

namespace binding = engine::modules::binding;

struct GgmlContextDeleter {
    void operator()(ggml_context * ctx) const noexcept {
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
    }
};

struct GgmlGallocrDeleter {
    void operator()(ggml_gallocr_t alloc) const noexcept {
        if (alloc != nullptr) {
            ggml_gallocr_free(alloc);
        }
    }
};

codecs::DacAutoencoderConfig decoder_config(const MiniMaxMusic3Assets & assets) {
    const auto & model = assets.config.vocoder;
    codecs::DacAutoencoderConfig config;
    config.latent_dim = model.decoder_input_dim;
    config.decoder_dim = model.decoder_hidden_dim;
    config.decoder_rates = model.upsample_ratios;
    config.output_sample_rate = model.sample_rate;
    config.decoder_batch = 2;
    config.padding = codecs::DacPadding::SymmetricCrop;
    config.precompute_inverse_alpha = true;
    auto & keys = config.decoder_binding.emplace();
    keys.input = "conv_in";
    keys.output_activation = "snake_out";
    keys.output = "conv_out";
    for (size_t i = 0; i < config.decoder_rates.size(); ++i) {
        const auto prefix = "blocks." + std::to_string(i);
        auto & stage = keys.stages.emplace_back();
        stage.activation = prefix + ".snake1";
        stage.upsample = prefix + ".conv_t1";
        for (size_t j = 0; j < stage.residuals.size(); ++j) {
            const auto unit = prefix + ".res_unit" + std::to_string(j + 1);
            stage.residuals[j] = {unit + ".snake1", unit + ".conv1", unit + ".snake2", unit + ".conv2"};
        }
    }
    return config;
}

}  // namespace

struct MiniMaxMusic3VocoderRuntime::Impl {
    Impl(
        std::shared_ptr<const MiniMaxMusic3Assets> input_assets,
        core::ExecutionContext & input_execution,
        size_t input_graph_arena_bytes,
        size_t weight_context_bytes,
        assets::TensorStorageType storage_type,
        bool input_evict_cuda_graph_cache_on_release,
        MiniMaxMusic3PerfOptions perf)
        : assets(std::move(input_assets)),
          execution(input_execution),
          graph_arena_bytes(input_graph_arena_bytes),
          evict_cuda_graph_cache_on_release(input_evict_cuda_graph_cache_on_release),
          projection_store(execution.backend(), execution.backend_type(), "minimax_music3.projection", 1u << 20) {
        const auto & source = *assets->vocoder_weights;
        const auto & model = assets->config.vocoder;
        projection = binding::conv1d_from_source(projection_store, source, "dec_in_proj",
            conv_safe_storage_type(source, "dec_in_proj", storage_type), model.decoder_input_dim,
            model.latent_channels / 2, 1, true);
        projection_store.upload();
        codecs::DacAutoencoderOptions options;
        options.trace_name = "minimax_music3.vocoder";
        options.weight_context_bytes = weight_context_bytes;
        options.weight_storage_type = storage_type;
        const auto backend = execution.backend_type();
        options.pointwise_as_linear = backend == core::BackendType::Cuda || backend == core::BackendType::Vulkan;
        if (perf.implicit_gemm) {
            options.decoder_conv = codecs::DacConvImpl::ImplicitGemm;
            if (storage_type == assets::TensorStorageType::Native)
                options.temporal_weight_storage = assets::TensorStorageType::F16;
        }
        decoder = std::make_unique<codecs::DacAutoencoderRuntime>(source, execution, decoder_config(*assets), options);
        source.release_storage();
    }

    ~Impl() {
        release_runtime_graphs();
    }

    void release_runtime_graphs() {
        if (graph != nullptr) {
            core::release_backend_graph_resources(
                execution.backend(), graph, evict_cuda_graph_cache_on_release);
        }
        graph = nullptr;
        input = {};
        output = nullptr;
        gallocr.reset();
        ggml.reset();
        plan.reset();
        latent_frames = 0;
    }

    void ensure_graph(int64_t frames) {
        if (graph != nullptr && latent_frames == frames) {
            return;
        }
        release_runtime_graphs();
        const auto & config = assets->config.vocoder;
        ggml_init_params params{graph_arena_bytes, nullptr, true};
        ggml.reset(ggml_init(params));
        if (ggml == nullptr) {
            throw std::runtime_error("failed to initialize MiniMax Music 3 vocoder graph context");
        }
        core::ModuleBuildContext ctx{ggml.get(), "minimax_music3.vocoder", execution.backend_type()};
        input = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({2, config.latent_channels / 2, frames}));
        ggml_set_input(input.tensor);
        auto x = modules::Conv1dModule({config.latent_channels / 2, config.decoder_input_dim, 1, 1, 0, 1, true})
                     .build(ctx, input, projection);
        x = decoder->build_decoder(ctx, x);
        output = x.tensor;
        graph = ggml_new_graph_custom(ggml.get(), 262144, false);
        ggml_build_forward_expand(graph, output);
        gallocr.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(execution.backend())));
        if (gallocr == nullptr || !ggml_gallocr_reserve(gallocr.get(), graph) ||
            !ggml_gallocr_alloc_graph(gallocr.get(), graph)) {
            throw std::runtime_error("failed to allocate MiniMax Music 3 vocoder graph");
        }
        core::prepare_host_graph_plan(execution, graph, plan);
        latent_frames = frames;
    }

    runtime::AudioBuffer decode(const std::vector<float> & latents, int64_t frames) {
        const auto & config = assets->config.vocoder;
        if (static_cast<int64_t>(latents.size()) != config.latent_channels * frames) {
            throw std::runtime_error("MiniMax Music 3 vocoder latent shape mismatch");
        }
        ensure_graph(frames);
        core::write_tensor_f32(input, latents);
        if (core::compute_graph(execution, graph, plan, "minimax_music3.vocoder") != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("MiniMax Music 3 vocoder graph compute failed");
        }
        auto decoded = core::read_tensor_f32(output);
        const int64_t samples_per_channel = static_cast<int64_t>(decoded.size()) / 2;
        std::vector<float> interleaved(static_cast<size_t>(samples_per_channel * 2));
        for (int64_t i = 0; i < samples_per_channel; ++i) {
            interleaved[static_cast<size_t>(2 * i)] = decoded[static_cast<size_t>(i)];
            interleaved[static_cast<size_t>(2 * i + 1)] = decoded[static_cast<size_t>(samples_per_channel + i)];
        }
        return runtime::AudioBuffer{config.sample_rate, 2, std::move(interleaved)};
    }

    std::shared_ptr<const MiniMaxMusic3Assets> assets;
    core::ExecutionContext & execution;
    size_t graph_arena_bytes = 0;
    bool evict_cuda_graph_cache_on_release = false;
    core::BackendWeightStore projection_store;
    modules::Conv1dWeights projection;
    std::unique_ptr<codecs::DacAutoencoderRuntime> decoder;
    int64_t latent_frames = 0;
    std::unique_ptr<std::remove_pointer_t<ggml_context *>, GgmlContextDeleter> ggml;
    ggml_cgraph * graph = nullptr;
    std::unique_ptr<std::remove_pointer_t<ggml_gallocr_t>, GgmlGallocrDeleter> gallocr;
    core::HostGraphPlan plan;
    core::TensorValue input;
    ggml_tensor * output = nullptr;
};

MiniMaxMusic3VocoderRuntime::MiniMaxMusic3VocoderRuntime(
    std::shared_ptr<const MiniMaxMusic3Assets> assets,
    core::ExecutionContext & execution,
    size_t graph_arena_bytes,
    size_t weight_context_bytes,
    assets::TensorStorageType storage_type,
    bool evict_cuda_graph_cache_on_release,
    MiniMaxMusic3PerfOptions perf)
    : impl_(std::make_unique<Impl>(
          std::move(assets),
          execution,
          graph_arena_bytes,
          weight_context_bytes,
          storage_type,
          evict_cuda_graph_cache_on_release,
          perf)) {}

MiniMaxMusic3VocoderRuntime::~MiniMaxMusic3VocoderRuntime() = default;

runtime::AudioBuffer MiniMaxMusic3VocoderRuntime::decode(const std::vector<float> & latents, int64_t latent_frames) {
    return impl_->decode(latents, latent_frames);
}

void MiniMaxMusic3VocoderRuntime::release_runtime_graphs() {
    if (impl_ != nullptr) {
        impl_->release_runtime_graphs();
    }
}

}  // namespace engine::models::minimax_music3
