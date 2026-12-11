#include "engine/models/longcat_audiodit2/denoiser.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/convnext_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/transformers/dit_runtime.h"
#include "engine/framework/modules/weight_binding.h"
#include <chrono>
#include <stdexcept>
namespace engine::models::longcat_audiodit2 {
namespace {
using core::TensorShape;
using core::TensorValue;
const std::string prefix = "generator.transformer.";
modules::DitRuntimeConfig configuration(const Assets &a, core::BackendType backend, assets::TensorStorageType storage) {
    modules::DitRuntimeConfig r;
    r.label = "longcat_audiodit2.dit";
    r.weight_type = storage;
    r.time_features = modules::DitTimeFeatures::SinCos;
    r.timestep_embedding_order = modules::TimestepEmbeddingOrder::SinCos;
    r.time_scale = 1000;
    r.time_frequency_denominator = 127;
    auto &c = r.model;
    c.hidden_size = c.input_channels = a.hidden;
    c.input_embedding = modules::DitInputEmbedding::None;
    c.output_channels = a.latent;
    c.intermediate_size = a.intermediate;
    c.layers = a.layers;
    c.time_features = a.time_width;
    c.global_dim = a.hidden;
    c.context_dim = a.hidden;
    c.modulation = modules::DitModulation::SharedTable;
    c.cross_normalization = modules::DitNormalization::None;
    if (a.config.require("hparams").require("dit_long_skip").as_bool()) {
        c.residual_layers.push_back(a.config.require("hparams").require("dit_long_skip_layer").as_i64());
        c.residual_layers.push_back(a.layers);
    }
    c.self_attention.heads = c.self_attention.kv_heads = a.heads;
    c.self_attention.head_dim = a.hidden / a.heads;
    c.self_attention.qk_norm = modules::DitQKNorm::Projection;
    c.self_attention.rotary.dimensions = c.self_attention.head_dim;
    c.self_attention.rotary.theta = 100000;
    c.self_attention.rotary.mode = GGML_ROPE_TYPE_NEOX;
    c.self_attention.lowering = backend == core::BackendType::Cpu || backend == core::BackendType::Metal
                                    ? modules::ScaledDotProductAttentionLowering::Explicit
                                    : modules::ScaledDotProductAttentionLowering::Flash;
    c.cross_attention = c.self_attention;
    if (backend == core::BackendType::Metal)
        c.cross_attention.query_projection_precision = GGML_PREC_F32;
    c.cross_rotary = c.self_attention.rotary;
    c.projection_precision = GGML_PREC_DEFAULT;
    return r;
}
modules::DitWeightNames bindings() {
    modules::DitWeightNames n;
    const auto linear = [](const std::string &p) {
        return modules::DitLinearNames{prefix + p + ".weight", prefix + p + ".bias"};
    };
    n.time_embedding = {linear("time_embed.time_mlp.0"), linear("time_embed.time_mlp.2")};
    n.time_modulation = linear("adaln_global_mlp.mlp.1");
    const auto attention = [&](const std::string &p) {
        modules::DitAttentionNames out;
        out.query = linear(p + ".to_q");
        out.key = linear(p + ".to_k");
        out.value = linear(p + ".to_v");
        out.output = linear(p + ".to_out.0");
        out.query_norm.weight = prefix + p + ".q_norm.weight";
        out.key_norm.weight = prefix + p + ".k_norm.weight";
        return out;
    };
    n.layer.self_attention = attention("transformer_blocks.{layer}.attn");
    n.layer.cross_attention = attention("transformer_blocks.{layer}.cross_attn");
    n.layer.feed_forward_in = linear("transformer_blocks.{layer}.ff.ff.0.0");
    n.layer.feed_forward_out = linear("transformer_blocks.{layer}.ff.ff.2");
    n.layer.modulation_table = prefix + "transformer_blocks.{layer}.adaln_scale_shift";
    n.modulation_planes = {2, 1, 0, 5, 4, 3};
    n.final_modulation = linear("norm_out.linear");
    n.final_scale_plane = 0;
    n.final_shift_plane = 1;
    n.output = linear("proj_out");
    return n;
}
} // namespace
class Denoiser::Impl {
  public:
    core::ExecutionContext &execution;
    std::shared_ptr<const Assets> assets;
    core::BackendWeightStore store;
    std::unique_ptr<modules::DitRuntime> runtime;
    std::vector<modules::LinearWeights> text_embedding, input_embedding, reference_embedding, combined_embedding;
    std::vector<modules::ConvNeXt1dWeights> text_convs;
    std::unique_ptr<core::PreparedGraph> text_graph, input_graph;
    TensorValue text_input, text_output, latent_input, reference_input, hidden_output;
    std::vector<float> global;
    int64_t text_length = 0, frames = 0;
    Impl(core::ExecutionContext &e, std::shared_ptr<const Assets> a, assets::TensorStorageType storage)
        : execution(e), assets(std::move(a)),
          store(e.backend(), e.backend_type(), "longcat_audiodit2.embedding.weights", 4 * 1024 * 1024) {
        const auto &source = *assets->weights;
        const auto linear = [&](const std::string &p) {
            const auto name = prefix + p;
            const auto shape = source.require_metadata(name + ".weight").shape;
            return modules::binding::linear_from_source(store, source, name, storage, shape[0], shape[1], true);
        };
        for (int i : {0, 2}) {
            text_embedding.push_back(linear("text_embed.proj." + std::to_string(i)));
            input_embedding.push_back(linear("input_embed.proj." + std::to_string(i)));
            reference_embedding.push_back(linear("latent_embed.proj." + std::to_string(i)));
            combined_embedding.push_back(linear("latent_cond_embedder.proj." + std::to_string(i)));
        }
        for (int i = 0; i < 4; ++i) {
            const auto p = prefix + "text_conv_layer." + std::to_string(i);
            modules::ConvNeXt1dWeights w;
            const auto dw = source.require_metadata(p + ".dwconv.weight").shape;
            w.depthwise = {store.load_tensor(source, p + ".dwconv.weight", storage, dw),
                           store.load_f32_tensor(source, p + ".dwconv.bias", {assets->hidden})};
            w.norm = {store.load_f32_tensor(source, p + ".norm.weight", {assets->hidden}),
                      store.load_f32_tensor(source, p + ".norm.bias", {assets->hidden})};
            w.expansion = linear("text_conv_layer." + std::to_string(i) + ".pwconv1");
            w.projection = linear("text_conv_layer." + std::to_string(i) + ".pwconv2");
            w.response_gamma =
                store.make_f32(TensorShape::from_dims({2 * assets->hidden}),
                               source.require_f32(p + ".grn.gamma", source.require_metadata(p + ".grn.gamma").shape));
            w.response_beta =
                store.make_f32(TensorShape::from_dims({2 * assets->hidden}),
                               source.require_f32(p + ".grn.beta", source.require_metadata(p + ".grn.beta").shape));
            text_convs.push_back(w);
        }
        store.upload();
        runtime = std::make_unique<modules::DitRuntime>(e, source, configuration(*assets, e.backend_type(), storage),
                                                        bindings());
    }
    TensorValue embed(core::ModuleBuildContext &ctx, TensorValue x, const std::vector<modules::LinearWeights> &layers) {
        for (size_t i = 0; i < layers.size(); ++i) {
            if (i)
                x = modules::SiluModule().build(ctx, x);
            const auto &w = layers[i];
            x = modules::LinearModule({w.weight.shape.dims[1], w.weight.shape.dims[0], true, GGML_PREC_DEFAULT})
                    .build(ctx, x, w);
        }
        return x;
    }
    void prepare(const std::vector<float> &text, int64_t tokens, const std::vector<float> &reference, int64_t count) {
        if (tokens <= 0 || count <= 0 || text.size() != static_cast<size_t>(tokens * assets->text_width) ||
            reference.size() != static_cast<size_t>(count * assets->latent))
            throw std::invalid_argument("LongCat denoiser conditioning shape mismatch");
        if (!text_graph || text_length != tokens) {
            text_graph.reset();
            text_length = tokens;
            text_graph = std::make_unique<core::PreparedGraph>(
                execution, core::PreparedGraphConfig{"longcat_audiodit2.text_projection", 8 * 1024 * 1024, 8192});
            auto &ctx = text_graph->build_context();
            text_input = core::make_tensor(ctx, GGML_TYPE_F32, TensorShape::from_dims({1, tokens, assets->text_width}));
            ggml_set_input(text_input.tensor);
            text_output = embed(ctx, text_input, text_embedding);
            for (const auto &w : text_convs)
                text_output = modules::build_convnext1d(ctx, text_output, w, false, modules::ConvNeXtActivation::Silu);
            ggml_set_output(text_output.tensor);
            ggml_build_forward_expand(text_graph->graph(), text_output.tensor);
            text_graph->allocate();
        }
        core::write_tensor_f32(text_input, text);
        text_graph->compute();
        const auto context = core::read_tensor_f32(text_output.tensor);
        global.assign(static_cast<size_t>(assets->hidden), 0);
        for (int64_t t = 0; t < tokens; ++t)
            for (int64_t c = 0; c < assets->hidden; ++c)
                global[static_cast<size_t>(c)] +=
                    context[static_cast<size_t>(t * assets->hidden + c)] / static_cast<float>(tokens);
        if (!input_graph || frames != count) {
            input_graph.reset();
            frames = count;
            input_graph = std::make_unique<core::PreparedGraph>(
                execution, core::PreparedGraphConfig{"longcat_audiodit2.input_embedding", 4 * 1024 * 1024, 4096});
            auto &ctx = input_graph->build_context();
            latent_input = core::make_tensor(ctx, GGML_TYPE_F32, TensorShape::from_dims({1, count, assets->latent}));
            ggml_set_input(latent_input.tensor);
            reference_input = core::make_tensor(ctx, GGML_TYPE_F32, latent_input.shape);
            ggml_set_input(reference_input.tensor);
            ggml_set_output(reference_input.tensor);
            auto x = embed(ctx, latent_input, input_embedding);
            const auto prompt = embed(ctx, reference_input, reference_embedding);
            x = modules::ConcatModule({2}).build(ctx, x, prompt);
            hidden_output = embed(ctx, x, combined_embedding);
            ggml_set_output(hidden_output.tensor);
            ggml_build_forward_expand(input_graph->graph(), hidden_output.tensor);
            input_graph->allocate();
        }
        core::write_tensor_f32(reference_input, reference);
        modules::DitConditioning c;
        c.frames = count;
        c.context_tokens = tokens;
        c.context = context;
        c.global = global;
        runtime->prepare_sequence_conditioning(std::move(c));
    }
    std::vector<float> predict(const std::vector<float> &x, float time) {
        const auto started = std::chrono::steady_clock::now();
        core::write_tensor_f32(latent_input, x);
        input_graph->compute();
        const auto hidden = core::read_tensor_f32(hidden_output.tensor);
        const std::vector<float> times{time};
        modules::DitSequenceRequest request{hidden};
        request.frames = frames;
        request.timesteps = &times;
        request.global = &global;
        auto output = runtime->predict_conditioned_sequence(request);
        debug::timing_log_scalar("longcat_audiodit2.dit.predict_ms", debug::elapsed_ms(started));
        return output;
    }
};
Denoiser::Denoiser(core::ExecutionContext &e, std::shared_ptr<const Assets> a, assets::TensorStorageType s)
    : impl_(std::make_unique<Impl>(e, std::move(a), s)) {}
Denoiser::~Denoiser() = default;
void Denoiser::prepare(const std::vector<float> &t, int64_t n, const std::vector<float> &r, int64_t f) {
    impl_->prepare(t, n, r, f);
}
std::vector<float> Denoiser::predict(const std::vector<float> &x, float t) { return impl_->predict(x, t); }
} // namespace engine::models::longcat_audiodit2
