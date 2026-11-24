#include "engine/community_models/ditto/lmdm.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/attention_modules.h"
#include "engine/framework/modules/feed_forward_modules.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/weight_binding.h"
#include "engine/framework/sampling/device_denoiser_runtime.h"
#include <array>
#include <cmath>
#include <map>
#include <numeric>
namespace engine::community_models::ditto {
LmdmConfig LmdmConfig::from_json(const io::json::Value & value) {
    LmdmConfig config;
    config.frames = io::json::require_i64(value, "sequence_length");
    config.motion_dim = io::json::require_i64(value, "motion_feat_dim");
    config.hidden_size = io::json::require_i64(value, "latent_dim");
    config.intermediate_size = io::json::require_i64(value, "feedforward_dim");
    config.heads = io::json::require_i64(value, "head_count");
    config.layers = io::json::require_i64(value, "layer_count");
    config.audio_dim = io::json::require_i64(value, "audio_feat_dim");
    config.time_steps = io::json::require_i64(value, "time_steps");
    return config;
}
class LmdmRuntime::Impl {
    public:
    LmdmConfig config;
    core::BackendWeightStore weights;
    core::PreparedGraph graph;
    std::map<std::string, core::TensorValue> tensors;
    core::TensorValue noise, initial, audio, time_embedding, guidance, positions, output;
    std::array<core::TensorValue, 5> ddim_coefficients;
    core::TensorValue ddim_noise;
    core::PreparedGraph::GraphId prediction_graph = 0;
    std::vector<float> alphas, reciprocal, reciprocal_m1;
    using Value = core::TensorValue;
    using Shape = core::TensorShape;
    using Context = core::ModuleBuildContext;

    // DITTO uses sin/cos ordering and a half-1 frequency denominator. The
    // framework timestep MLP instead uses cos/sin ordering and SiLU.
    void timestep_embedding(float time, float * output) const {
        const auto half = static_cast<size_t>(config.hidden_size) / 2;
        for (size_t i = 0; i < half; ++i) {
            const float angle =
                time * std::exp(-static_cast<float>(i) * std::log(10000.f) / static_cast<float>(half - 1));
            output[i] = std::sin(angle);
            output[i + half] = std::cos(angle);
        }
    }

    Value linear(Context & ctx, const Value & input, const std::string & name) const {
        const auto & weight = tensors.at(name + ".weight");
        const auto bias = tensors.find(name + ".bias");
        return modules::LinearModule({weight.shape.dims[1], weight.shape.dims[0], bias != tensors.end()})
            .build(ctx, input, {weight, bias == tensors.end() ? std::nullopt : std::make_optional(bias->second)});
    }
    Value norm(Context & ctx, const Value & input, const std::string & name) const {
        return modules::LayerNormModule({config.hidden_size, 1e-5f, true, true})
            .build(ctx, input, {tensors.at(name + ".weight"), tensors.at(name + ".bias")});
    }
    Value rotary(Context & ctx, const Value & input) const {
        auto contiguous = core::ensure_backend_addressable_layout(ctx, input);
        auto * view = ggml_reshape_4d(ctx.ggml, contiguous.tensor, config.hidden_size, 1, input.shape.dims[1], 1);
        auto pos = modules::SliceModule({0, 0, input.shape.dims[1]}).build(ctx, positions);
        auto * rotated = ggml_rope_ext(ctx.ggml, view, pos.tensor, nullptr, static_cast<int>(config.hidden_size), 0, 0,
                                       10000.f, 1.f, 0.f, 1.f, 0.f, 0.f);
        return core::wrap_tensor(ggml_reshape_3d(ctx.ggml, rotated, config.hidden_size, input.shape.dims[1], 1),
                                 input.shape);
    }
    Value attention(Context & ctx, const Value & query, const Value & memory, const std::string & name) const {
        const auto q_input = rotary(ctx, query), k_input = rotary(ctx, memory);
        std::array<Value, 3> projected;
        for (int part = 0; part < 3; ++part) {
            auto weight = modules::SliceModule({0, part * config.hidden_size, config.hidden_size})
                              .build(ctx, tensors.at(name + ".in_proj_weight"));
            auto bias = modules::SliceModule({0, part * config.hidden_size, config.hidden_size})
                            .build(ctx, tensors.at(name + ".in_proj_bias"));
            const auto & input = part == 0 ? q_input : part == 1 ? k_input : memory;
            auto x =
                modules::LinearModule({config.hidden_size, config.hidden_size, true}).build(ctx, input, {weight, bias});
            x = core::reshape_tensor(
                ctx, x, Shape::from_dims({1, input.shape.dims[1], config.heads, config.hidden_size / config.heads}));
            projected[part] = modules::TransposeModule({{0, 2, 1, 3}, 4}).build(ctx, x);
        }
        auto x = modules::ScaledDotProductAttentionModule({config.hidden_size / config.heads})
                     .build(ctx, projected[0], projected[1], projected[2]);
        x = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, x), query.shape);
        return linear(ctx, x, name + ".out_proj");
    }
    Value ffn(Context & ctx, const Value & input, const std::string & prefix) const {
        return modules::FeedForwardModule({config.hidden_size, config.intermediate_size, true})
            .build(ctx, input,
                   {tensors.at(prefix + ".linear1.weight"), tensors.at(prefix + ".linear1.bias"),
                    tensors.at(prefix + ".linear2.weight"), tensors.at(prefix + ".linear2.bias")});
    }
    Value hidden_projection(Context & ctx, const Value & input, const std::string & prefix) const {
        auto x = norm(ctx, input, prefix + ".0");
        x = modules::SiluModule().build(ctx, linear(ctx, x, prefix + ".1"));
        return linear(ctx, x, prefix + ".3");
    }
    Value film(Context & ctx, const Value & input, const Value & time, const std::string & prefix) const {
        auto x = core::wrap_tensor(
            ggml_mul(ctx.ggml, time.tensor, ggml_tanh(ctx.ggml, ggml_softplus(ctx.ggml, time.tensor))), time.shape);
        x = linear(ctx, x, prefix + ".block.1");
        auto scale =
            modules::ScaleBiasModule({1, 1}).build(ctx, modules::SliceModule({2, 0, config.hidden_size}).build(ctx, x));
        auto shift = modules::SliceModule({2, config.hidden_size, config.hidden_size}).build(ctx, x);
        return modules::AddModule(false, true).build(ctx, modules::MulModule(true).build(ctx, input, scale), shift);
    }
    Value branch(Context & ctx, bool conditional, const Value & t_hidden) const {
        Value cond, cond_hidden;
        if (conditional) {
            cond = linear(ctx, audio, "cond_projection");
            for (int i = 0; i < 2; ++i) {
                const auto prefix = "cond_encoder." + std::to_string(i);
                const auto normalized = norm(ctx, cond, prefix + ".norm1");
                cond = modules::AddModule().build(ctx, cond,
                                                  attention(ctx, normalized, normalized, prefix + ".self_attn"));
                cond = modules::AddModule().build(ctx, cond, ffn(ctx, norm(ctx, cond, prefix + ".norm2"), prefix));
            }
            const auto pooled = config.frames == 1
                                    ? core::reshape_tensor(ctx, cond, Shape::from_dims({1, config.hidden_size}))
                                    : modules::ReduceMeanModule({1}).build(ctx, cond);
            cond_hidden = hidden_projection(ctx, pooled, "non_attn_cond_projection");
        } else {
            cond = modules::SliceModule({1, 0, config.frames}).build(ctx, tensors.at("null_cond_embed"));
            cond_hidden =
                core::reshape_tensor(ctx, tensors.at("null_cond_hidden"), Shape::from_dims({1, 1, config.hidden_size}));
        }
        cond_hidden = core::reshape_tensor(ctx, cond_hidden, Shape::from_dims({1, 1, config.hidden_size}));
        auto time = modules::AddModule().build(ctx, linear(ctx, t_hidden, "to_time_cond.0"), cond_hidden);
        auto time_tokens = core::reshape_tensor(ctx, linear(ctx, t_hidden, "to_time_tokens.0"),
                                                Shape::from_dims({1, 2, config.hidden_size}));
        auto memory = norm(ctx, modules::ConcatModule({1}).build(ctx, cond, time_tokens), "norm_cond");
        auto initial_frames = modules::RepeatModule({noise.shape}).build(ctx, initial);
        auto x = linear(ctx, modules::ConcatModule({2}).build(ctx, noise, initial_frames), "input_projection");
        for (int i = 0; i < config.layers; ++i) {
            const auto prefix = "seq_decoder.layers." + std::to_string(i);
            auto normalized = norm(ctx, x, prefix + ".norm1");
            x = modules::AddModule().build(
                ctx, x,
                film(ctx, attention(ctx, normalized, normalized, prefix + ".self_attn"), time, prefix + ".film1"));
            normalized = norm(ctx, x, prefix + ".norm2");
            x = modules::AddModule().build(
                ctx, x,
                film(ctx, attention(ctx, normalized, memory, prefix + ".multihead_attn"), time, prefix + ".film2"));
            x = modules::AddModule().build(
                ctx, x, film(ctx, ffn(ctx, norm(ctx, x, prefix + ".norm3"), prefix), time, prefix + ".film3"));
        }
        return linear(ctx, x, "final_layer");
    }
    Impl(const assets::TensorSource & source, core::ExecutionContext & execution, LmdmConfig c)
        : config(c), weights(execution.backend(), execution.backend_type(), "ditto.motion.weights", 8ull << 20),
          graph(execution, {"ditto.motion", 64ull << 20, 32768, 2ull << 20}) {
        if (config.frames <= 0 || config.motion_dim <= 0 || config.audio_dim <= 0 || config.intermediate_size <= 0 ||
            config.layers <= 0 || config.time_steps <= 0 || config.hidden_size < 2 || config.hidden_size % 2 ||
            config.heads <= 0 || config.hidden_size % config.heads)
            throw std::invalid_argument("Invalid DITTO motion dimensions");
        for (const auto & tensor : source.tensors()) {
            if (tensor.name.rfind("conditioning.", 0) == 0 || tensor.name.rfind("diffusion.", 0) == 0)
                continue;
            tensors.emplace(tensor.name, modules::binding::tensor_from_named_source(
                                             weights, source, tensor.name,
                                             tensor.shape.size() < 2 ? assets::TensorStorageType::F32
                                                                     : assets::TensorStorageType::Native));
        }
        weights.upload();
        auto & ctx = graph.build_context();
        auto & inputs = graph.persistent_build_context();
        noise = core::make_tensor(inputs, GGML_TYPE_F32, Shape::from_dims({1, config.frames, config.motion_dim}));
        initial = core::make_tensor(inputs, GGML_TYPE_F32, Shape::from_dims({1, 1, config.motion_dim}));
        audio = core::make_tensor(inputs, GGML_TYPE_F32, Shape::from_dims({1, config.frames, config.audio_dim}));
        time_embedding = core::make_tensor(ctx, GGML_TYPE_F32, Shape::from_dims({1, 1, config.hidden_size}));
        guidance = core::make_tensor(inputs, GGML_TYPE_F32, Shape::from_dims({1, 1, 1}));
        for (const auto & value : {noise, initial, audio, time_embedding, guidance})
            ggml_set_input(value.tensor);
        positions =
            core::make_tensor(graph.persistent_build_context(), GGML_TYPE_I32, Shape::from_dims({config.frames + 4}));
        auto t_hidden = linear(ctx, time_embedding, "time_mlp.1");
        t_hidden = core::wrap_tensor(
            ggml_mul(ctx.ggml, t_hidden.tensor, ggml_tanh(ctx.ggml, ggml_softplus(ctx.ggml, t_hidden.tensor))),
            t_hidden.shape);
        auto uncond = branch(ctx, false, t_hidden), cond = branch(ctx, true, t_hidden);
        auto difference = core::wrap_tensor(ggml_sub(ctx.ggml, cond.tensor, uncond.tensor), cond.shape);
        output = modules::AddModule().build(ctx, uncond, modules::MulModule(true).build(ctx, difference, guidance));
        ggml_set_output(output.tensor);
        ggml_build_forward_expand(graph.graph(), output.tensor);
        {
            alphas = source.require_f32("diffusion.alphas_cumprod", {config.time_steps});
            reciprocal = source.require_f32("diffusion.sqrt_recip1m_alphas_cumprod", {config.time_steps});
            reciprocal_m1 = source.require_f32("diffusion.sqrt_recipm1_alphas_cumprod", {config.time_steps});
            for (auto & coefficient : ddim_coefficients) {
                coefficient = core::make_tensor(ctx, GGML_TYPE_F32, Shape::from_dims({1, 1, 1}));
                ggml_set_input(coefficient.tensor);
            }
            ddim_noise = core::make_tensor(ctx, GGML_TYPE_F32, noise.shape);
            ggml_set_input(ddim_noise.tensor);
            auto estimated_noise = core::wrap_tensor(
                ggml_sub(ctx.ggml, modules::MulModule(true).build(ctx, noise, ddim_coefficients[1]).tensor,
                         ggml_div(ctx.ggml, output.tensor, ddim_coefficients[2].tensor)),
                output.shape);
            auto update =
                modules::AddModule().build(ctx, modules::MulModule(true).build(ctx, output, ddim_coefficients[0]),
                                           modules::MulModule(true).build(ctx, estimated_noise, ddim_coefficients[3]));
            update = modules::AddModule().build(ctx, update,
                                                modules::MulModule(true).build(ctx, ddim_noise, ddim_coefficients[4]));
            ggml_build_forward_expand(graph.graph(), ggml_cpy(ctx.ggml, update.tensor, noise.tensor));
            prediction_graph = graph.add_entry_point("prediction", 0);
            ggml_build_forward_expand(graph.graph(prediction_graph), output.tensor);
        }
        graph.allocate_persistent();
        std::vector<int32_t> values(static_cast<size_t>(config.frames + 4));
        std::iota(values.begin(), values.end(), 0);
        ggml_backend_tensor_set(positions.tensor, values.data(), 0, values.size() * sizeof(int32_t));
        graph.allocate();
    }
};
LmdmRuntime::LmdmRuntime(const assets::TensorSource & source, core::ExecutionContext & execution, LmdmConfig config)
    : impl_(std::make_unique<Impl>(source, execution, config)) {}
LmdmRuntime::~LmdmRuntime() = default;
std::vector<float> LmdmRuntime::predict(const std::vector<float> & noise, const std::vector<float> & initial,
                                        const std::vector<float> & audio, float time, float guidance) {
    std::vector<float> embedding(static_cast<size_t>(impl_->config.hidden_size));
    impl_->timestep_embedding(time, embedding.data());
    core::write_tensor_f32(impl_->noise, noise);
    core::write_tensor_f32(impl_->initial, initial);
    core::write_tensor_f32(impl_->audio, audio);
    core::write_tensor_f32(impl_->time_embedding, embedding);
    core::write_tensor_f32(impl_->guidance, {guidance});
    impl_->graph.compute(impl_->prediction_graph);
    return core::read_tensor_f32(impl_->output.tensor);
}

std::vector<float> LmdmRuntime::sample_ddim(const std::vector<float> & noise, const std::vector<float> & initial,
                                            const std::vector<float> & audio, const std::vector<float> & step_noise,
                                            int steps, float guidance) {
    if (steps <= 0 || steps > impl_->config.time_steps)
        throw std::invalid_argument("Invalid DITTO LMDM sampling configuration");
    const auto count = static_cast<size_t>(impl_->config.frames * impl_->config.motion_dim);
    if (step_noise.size() != static_cast<size_t>(steps - 1) * count)
        throw std::invalid_argument("LMDM requires one noise tensor per non-final DDIM step");
    core::write_tensor_f32(impl_->initial, initial);
    core::write_tensor_f32(impl_->audio, audio);
    core::write_tensor_f32(impl_->guidance, {guidance});
    const auto hidden = static_cast<size_t>(impl_->config.hidden_size);
    std::vector<float> embeddings(static_cast<size_t>(steps) * hidden);
    std::array<std::vector<float>, 5> coefficients;
    for (auto & values : coefficients)
        values.resize(static_cast<size_t>(steps));
    for (int i = 0; i < steps; ++i) {
        const int time = static_cast<int>(-1.f + static_cast<float>(impl_->config.time_steps) * (steps - i) / steps);
        const int next =
            static_cast<int>(-1.f + static_cast<float>(impl_->config.time_steps) * (steps - i - 1) / steps);
        impl_->timestep_embedding(static_cast<float>(time), embeddings.data() + static_cast<size_t>(i) * hidden);
        if (next < 0) {
            coefficients[0][i] = 1.f;
            coefficients[2][i] = 1.f;
            continue;
        }
        const float alpha = impl_->alphas[time], alpha_next = impl_->alphas[next];
        const float sigma = std::sqrt((1.f - alpha / alpha_next) * (1.f - alpha_next) / (1.f - alpha));
        coefficients[0][i] = std::sqrt(alpha_next);
        coefficients[1][i] = impl_->reciprocal[time];
        coefficients[2][i] = impl_->reciprocal_m1[time];
        coefficients[3][i] = std::sqrt(1.f - alpha_next - sigma * sigma);
        coefficients[4][i] = sigma;
    }
    auto noises = step_noise;
    noises.resize(static_cast<size_t>(steps) * count, 0.f);
    modules::FlowSamplerGraphSequence sequence;
    sequence.steps = static_cast<size_t>(steps);
    sequence.step_bindings.push_back(
        {impl_->time_embedding, 0, hidden * sizeof(float), embeddings.data(), embeddings.size() * sizeof(float)});
    sequence.step_bindings.push_back(
        {impl_->ddim_noise, 0, count * sizeof(float), noises.data(), noises.size() * sizeof(float)});
    for (size_t i = 0; i < coefficients.size(); ++i)
        sequence.step_bindings.push_back({impl_->ddim_coefficients[i], 0, sizeof(float), coefficients[i].data(),
                                          coefficients[i].size() * sizeof(float)});
    modules::DeviceFlowSamplerRuntime sampler(impl_->graph, impl_->noise);
    return sampler.run(noise, sequence);
}

} // namespace engine::community_models::ditto
