#include "engine/models/yingmusic_singer_plus/denoiser.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/transformers/dit.h"
#include "engine/framework/modules/weight_binding.h"
#include "engine/framework/sampling/device_denoiser_runtime.h"
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace engine::models::yingmusic_singer_plus {
namespace {
using core::TensorShape;
using core::TensorValue;
constexpr int64_t hidden = 1024, latent = 64, condition_width = 704;
const std::string prefix = "model.transformer.";

modules::DitConfig configuration(core::BackendType backend) {
    modules::DitConfig c;
    c.input_channels = c.hidden_size = hidden;
    c.input_embedding = modules::DitInputEmbedding::None;
    c.output_channels = latent;
    c.intermediate_size = 2048;
    c.layers = 22;
    c.time_features = 256;
    c.modulation = modules::DitModulation::PerLayer;
    c.self_attention.heads = c.self_attention.kv_heads = 16;
    c.self_attention.head_dim = 64;
    c.self_attention.rotary.dimensions = 64;
    c.self_attention.lowering = backend == core::BackendType::Cpu
        ? modules::ScaledDotProductAttentionLowering::Explicit
        : modules::ScaledDotProductAttentionLowering::Flash;
    return c;
}

modules::DitWeightNames names() {
    modules::DitWeightNames n;
    const auto linear = [](const std::string & name) {
        return modules::DitLinearNames{prefix + name + ".weight", prefix + name + ".bias"};
    };
    n.time_embedding = {linear("time_embed.time_mlp.0"), linear("time_embed.time_mlp.2")};
    n.layer.self_attention.query = linear("transformer_blocks.{layer}.attn.to_q");
    n.layer.self_attention.key = linear("transformer_blocks.{layer}.attn.to_k");
    n.layer.self_attention.value = linear("transformer_blocks.{layer}.attn.to_v");
    n.layer.self_attention.output = linear("transformer_blocks.{layer}.attn.to_out.0");
    n.layer.feed_forward_in = linear("transformer_blocks.{layer}.ff.ff.0.0");
    n.layer.feed_forward_out = linear("transformer_blocks.{layer}.ff.ff.2");
    n.layer.modulation = linear("transformer_blocks.{layer}.attn_norm.linear");
    n.final_modulation = linear("norm_out.linear");
    n.final_scale_plane = 0;
    n.final_shift_plane = 1;
    n.output = linear("proj_out");
    n.rotary_inv_frequencies = prefix + "rotary_embed.inv_freq";
    return n;
}
} // namespace

class Denoiser::Impl {
public:
    Impl(core::ExecutionContext & execution, const assets::TensorSource & source,
         assets::TensorStorageType storage)
        : execution_(execution), weights_(execution.backend(), execution.backend_type(),
          "yingmusic_singer_plus.dit.weights", 4 * 1024 * 1024), config_(configuration(execution.backend_type())) {
        weights_dit_ = modules::load_dit_weights(weights_, source, config_, names(), storage, execution.backend_type());
        input_projection_ = modules::binding::linear_from_source(weights_, source,
            prefix + "input_embed_with_midi.proj", storage, hidden, 768, true);
        for (int index : {0, 2}) {
            const auto name = prefix + "input_embed_with_midi.conv_pos_embed.conv1d." + std::to_string(index);
            position_convs_.push_back({weights_.load_tensor(source, name + ".weight", storage, {hidden, 64, 31}),
                                      weights_.load_f32_tensor(source, name + ".bias", {hidden})});
        }
        weights_.upload();
    }

    void prepare(int64_t frames, int64_t branches) {
        if (runtime_ && frames_ == frames && branches_ == branches) return;
        runtime_.reset();
        request_ = std::make_unique<core::PreparedGraph>(execution_, core::PreparedGraphConfig{
            "yingmusic_singer_plus.inputs", 1024 * 1024, 1024, 1024 * 1024});
        auto & p = request_->persistent_build_context();
        condition_ = core::make_tensor(p, GGML_TYPE_F32, TensorShape::from_dims({branches, frames, condition_width}));
        time_ = core::make_tensor(p, GGML_TYPE_F32, TensorShape::from_dims({branches, 256}));
        positions_ = core::make_tensor(p, GGML_TYPE_I32, TensorShape::from_dims({frames}));
        guidance_ = core::make_tensor(p, GGML_TYPE_F32, TensorShape::from_dims({1}));
        dt_ = core::make_tensor(p, GGML_TYPE_F32, TensorShape::from_dims({1}));
        request_->allocate_persistent();
        std::vector<int32_t> positions(static_cast<size_t>(frames));
        std::iota(positions.begin(), positions.end(), int32_t{0});
        core::write_tensor_i32(positions_, positions);
        runtime_ = std::make_unique<modules::DeviceDenoiserRuntime>(execution_, core::PreparedGraphConfig{
            "yingmusic_singer_plus.dit", 32 * 1024 * 1024, 32768, 0},
            [&](core::ModuleBuildContext & ctx) {
                auto state = core::make_tensor(ctx, GGML_TYPE_F32, TensorShape::from_dims({1, frames, latent}));
                ggml_set_input(state.tensor);
                ggml_set_output(state.tensor);
                auto x = branches == 1 ? state : modules::RepeatModule({TensorShape::from_dims({branches, frames, latent})}).build(ctx, state);
                x = modules::ConcatModule({2}).build(ctx, x, condition_);
                x = modules::LinearModule({768, hidden, true}).build(ctx, x, input_projection_);
                const auto residual = x;
                x = modules::TransposeModule({{0, 2, 1, 3}, 3}).build(ctx, x);
                for (const auto & weights : position_convs_) {
                    TensorValue joined;
                    x = core::ensure_backend_addressable_layout(ctx, x);
                    for (int64_t group = 0; group < 16; ++group) {
                        auto part = modules::SliceModule({1, group * 64, 64}).build(ctx, x);
                        modules::Conv1dWeights w{
                            modules::SliceModule({0, group * 64, 64}).build(ctx, weights.weight),
                            modules::SliceModule({0, group * 64, 64}).build(ctx, *weights.bias)};
                        auto value = modules::Conv1dModule({64, 64, 31, 1, 15, 1, true}).build(ctx, part, w);
                        joined = joined.valid() ? modules::ConcatModule({1}).build(ctx, joined, value) : value;
                    }
                    auto softplus = core::wrap_tensor(ggml_softplus(ctx.ggml, joined.tensor), joined.shape);
                    x = modules::MulModule().build(ctx, joined, modules::TanhModule().build(ctx, softplus));
                }
                x = modules::TransposeModule({{0, 2, 1, 3}, 3}).build(ctx, x);
                x = modules::AddModule().build(ctx, residual, x);
                modules::DitForwardInputs inputs;
                inputs.latent = x;
                inputs.time = time_;
                inputs.positions = positions_;
                auto prediction = modules::DitModule(config_).build(ctx, inputs, weights_dit_);
                if (branches == 2) {
                    auto positive = modules::SliceModule({0, 0, 1}).build(ctx, prediction);
                    auto negative = modules::SliceModule({0, 1, 1}).build(ctx, prediction);
                    // Upstream: positive + guidance * (positive - negative).
                    // Existing linear CFG uses negative + scale * (positive-negative).
                    prediction = modules::FlowSamplerCfgGraphModule().build(ctx, positive, negative, guidance_);
                }
                auto updated = modules::FlowSamplerEulerGraphModule({}).build(ctx, state, prediction, dt_);
                return modules::DeviceDenoiserGraph{state, prediction, updated};
            });
        frames_ = frames;
        branches_ = branches;
    }

    std::vector<float> sample(const std::vector<float> & conditions, int64_t frames,
        const std::vector<float> & noise, const std::vector<float> & schedule, float guidance) {
        const int64_t branches = guidance < 1e-5f ? 1 : 2;
        if (frames <= 0 || conditions.size() != static_cast<size_t>(branches * frames * condition_width) ||
            noise.size() != static_cast<size_t>(frames * latent) || schedule.size() < 2)
            throw std::invalid_argument("YingMusic DiT input shape or schedule mismatch");
        prepare(frames, branches);
        core::write_tensor_f32(condition_, conditions);
        core::write_tensor_f32(guidance_, std::vector<float>{guidance + 1.0f});
        const size_t steps = schedule.size() - 1;
        std::vector<float> times(steps * static_cast<size_t>(branches) * 256), deltas(steps);
        for (size_t step = 0; step < steps; ++step) {
            deltas[step] = schedule[step + 1] - schedule[step];
            for (int64_t branch = 0; branch < branches; ++branch)
                for (size_t i = 0; i < 128; ++i) {
                    const double angle = schedule[step] * 1000.0 * std::exp(-std::log(10000.0) * i / 127.0);
                    const auto offset = (step * static_cast<size_t>(branches) + static_cast<size_t>(branch)) * 256;
                    times[offset + i] = static_cast<float>(std::sin(angle));
                    times[offset + 128 + i] = static_cast<float>(std::cos(angle));
                }
        }
        modules::FlowSamplerGraphSequence sequence;
        sequence.steps = steps;
        sequence.step_bindings = {{time_, 0, static_cast<size_t>(branches) * 256 * sizeof(float), times.data(), times.size() * sizeof(float)},
                                  {dt_, 0, sizeof(float), deltas.data(), deltas.size() * sizeof(float)}};
        return runtime_->sample(noise, sequence);
    }
private:
    core::ExecutionContext & execution_;
    core::BackendWeightStore weights_;
    modules::DitConfig config_;
    modules::DitWeights weights_dit_;
    modules::LinearWeights input_projection_;
    std::vector<modules::Conv1dWeights> position_convs_;
    std::unique_ptr<core::PreparedGraph> request_;
    std::unique_ptr<modules::DeviceDenoiserRuntime> runtime_;
    TensorValue condition_, time_, positions_, guidance_, dt_;
    int64_t frames_ = 0, branches_ = 0;
};

Denoiser::Denoiser(core::ExecutionContext & execution, const assets::TensorSource & source,
    assets::TensorStorageType storage) : impl_(std::make_unique<Impl>(execution, source, storage)) {}
Denoiser::~Denoiser() = default;
std::vector<float> Denoiser::sample(const std::vector<float> & conditions, int64_t frames,
    const std::vector<float> & noise, const std::vector<float> & schedule, float guidance) {
    return impl_->sample(conditions, frames, noise, schedule, guidance);
}
} // namespace engine::models::yingmusic_singer_plus
