#include "test_cpu_threads.h"
#include "engine/framework/modules/transformers/dit_runtime.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/io/safetensors.h"
#include "engine/framework/sampling/flow_sampler_runtime.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/core/backend_weight_store.h"
#include "test_assert.h"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <iostream>

using namespace engine;
using test::require;

namespace {

void check_solvers() {
    for (const auto rule : {modules::FlowSamplerUpdateRule::Euler, modules::FlowSamplerUpdateRule::Midpoint,
             modules::FlowSamplerUpdateRule::Rk4}) {
        modules::FlowSamplerRuntimeConfig config;
        config.label = "test.solver"; config.latent_shape = {2}; config.branches = {{"velocity", 1}};
        config.update_rule = rule;
        for (int i = 0; i < 4; ++i) config.schedule.push_back({i, i * .25f, (i + 1) * .25f, 0, 0});
        std::vector<float> observed;
        modules::FlowSamplerSingleBranchDenoiserConfig denoiser;
        denoiser.label = config.label; denoiser.branch_name = "velocity";
        denoiser.sampler_mode = [](const modules::FlowSamplerStepState &) { return "test"; };
        denoiser.predict = [&](const modules::FlowSamplerDenoiserInput & input) {
            require(input.state.graph_key.sampler_mode == "test", "solver must forward prepared graph key");
            observed.push_back(input.state.schedule.t);
            return std::vector<float>{input.latent[0] + input.state.schedule.t, input.latent[1] + input.state.schedule.t};
        };
        modules::FlowSamplerRuntime runtime(config, modules::make_flow_sampler_single_branch_denoiser(std::move(denoiser)));
        // w = y+t+1 obeys w'=w. The three stability polynomials provide an
        // independent closed-form result for all intermediate solver stages.
        const double h = .25;
        const double amplification = 1 + h + (rule == modules::FlowSamplerUpdateRule::Euler ? 0 : h*h/2) +
            (rule == modules::FlowSamplerUpdateRule::Rk4 ? h*h*h/6 + h*h*h*h/24 : 0);
        for (const float initial : {1.f, 2.f, 1.f}) {
            observed.clear(); runtime.run_sequence({initial, -initial});
            require(observed == modules::flow_sampler_evaluation_times(config.schedule, rule), "solver evaluation order");
            test::require_close(runtime.latent()[0], float((initial + 1) * std::pow(amplification, 4) - 2), 2e-6f, "solver positive result");
            test::require_close(runtime.latent()[1], float((1 - initial) * std::pow(amplification, 4) - 2), 2e-6f, "solver negative result");
        }
    }
    modules::FlowSamplerRuntimeConfig fixed;
    fixed.label = "test.fixed_step"; fixed.latent_shape = {1}; fixed.branches = {{"velocity", 1}};
    fixed.step_size = .1f;
    for (int i = 0; i < 10; ++i) fixed.schedule.push_back({i, i*.1f, i*.1f+.1f, 0, 0});
    modules::FlowSamplerSingleBranchDenoiserConfig denoiser;
    denoiser.label = fixed.label; denoiser.branch_name = "velocity";
    denoiser.sampler_mode = [](const modules::FlowSamplerStepState &) { return "fixed"; };
    denoiser.predict = [](const modules::FlowSamplerDenoiserInput & input) {
        require(input.state.step_size == .1f, "fixed step must not be recovered from rounded endpoint labels");
        return std::vector<float>{1};
    };
    modules::FlowSamplerRuntime runtime(fixed, modules::make_flow_sampler_single_branch_denoiser(std::move(denoiser)));
    runtime.run_sequence({0});
    float expected = 0;
    for (int i = 0; i < 10; ++i) expected += .1f;
    require(runtime.latent()[0] == expected, "fixed-step Euler result");
}

void check_condition_prefix(core::ExecutionContext & execution, const assets::TensorSource & source) {
    modules::DitRuntimeConfig config;
    config.label = "test.condition_prefix";
    config.graph_metadata_bytes = 2 * 1024 * 1024;
    config.graph_nodes = 1024;
    auto & c = config.model;
    c.input_channels = c.output_channels = c.hidden_size = c.intermediate_size = 4;
    c.layers = 1; c.time_features = 4; c.norm_eps = 1e-5f;
    c.modulation = modules::DitModulation::PerLayer;
    c.self_attention = {1, 1, 4, modules::DitQKNorm::None, 1e-6f, {}, modules::ScaledDotProductAttentionLowering::Explicit};
    modules::DitWeightNames names;
    names.input.weight = names.output.weight = "input";
    names.layer.self_attention = {{"self.q", ""}, {"self.k", ""}, {"self.v", ""}, {"self.out", ""}, {}, {}, {}, {}};
    names.layer.feed_forward_in.weight = "up"; names.layer.feed_forward_out.weight = "down";
    names.layer.modulation = {"modulation", "gates"};
    names.time_frequencies = "learned_frequencies";
    const std::vector<float> latent{1,-1,2,0,3,4,-2,1}; // C,T.
    for (const bool prefix : {false, true}) {
        c.prepend_condition_token = prefix;
        modules::DitRuntime runtime(execution, source, config, names);
        modules::DitConditioning condition; condition.frames = 2;
        runtime.prepare_conditioning(condition);
        std::vector<float> expected(latent.size());
        for (const float time : {.25f, .5f, .25f}) {
            std::vector<std::vector<double>> rows;
            if (prefix) rows.push_back({1, std::cos(6.283185307179586 * time), 0, std::sin(6.283185307179586 * time)});
            for (size_t t = 0; t < 2; ++t)
                rows.push_back({latent[t], latent[2+t], latent[4+t], latent[6+t]});
            std::vector<double> mean_value(4, 0);
            for (const auto & row : rows) {
                double mean = 0, variance = 0;
                for (double value : row) mean += value / 4;
                for (double value : row) variance += (value - mean) * (value - mean) / 4;
                for (size_t ch = 0; ch < 4; ++ch)
                    mean_value[ch] += (row[ch] - mean) / std::sqrt(variance + c.norm_eps) / rows.size();
            }
            const auto output = runtime.predict(latent, time);
            require(output.size() == latent.size(), "prefix must not escape the output");
            for (size_t ch = 0; ch < 4; ++ch) for (size_t t = 0; t < 2; ++t) {
                expected[ch * 2 + t] = static_cast<float>(latent[ch * 2 + t] + mean_value[ch]);
                test::require_close(output[ch * 2 + t], expected[ch * 2 + t],
                    2e-5f, "independent uniform-attention condition prefix");
            }
        }
        runtime.release_graphs();
        runtime.prepare_conditioning(condition);
        const auto reloaded = runtime.predict(latent, .25f);
        require(reloaded.size() == expected.size(), "prefix release/reprepare shape");
        for (size_t i = 0; i < expected.size(); ++i)
            test::require_close(reloaded[i], expected[i], 2e-5f, "prefix release/reprepare scalar reference");
    }
    c.prepend_condition_token = false;
    modules::DitConditioning condition; condition.frames = 2;
    modules::DitRuntime projected(execution, source, config, names);
    projected.prepare_conditioning(condition);
    const auto projected_output = projected.predict(latent, .25f);
    names.input = {};
    bool rejected = false;
    try {
        modules::DitRuntime missing(execution, source, config, names);
        missing.prepare_conditioning(condition);
        (void)missing.predict(latent, .25f);
    } catch (const std::runtime_error &) { rejected = true; }
    require(rejected, "configured DiT input embedding requires weights");
    c.input_embedding = modules::DitInputEmbedding::None;
    modules::DitRuntime embedded(execution, source, config, names);
    embedded.prepare_conditioning(condition);
    const auto actual = embedded.predict(latent, .25f);
    require(actual == projected_output, "pre-embedded input matches configured identity projection");
    c.input_channels = c.output_channels = 3;
    rejected = false;
    try {
        modules::DitRuntime wrong_width(execution, source, config, names);
        wrong_width.prepare_conditioning(condition);
        (void)wrong_width.predict(std::vector<float>(6), .25f);
    } catch (const std::runtime_error & error) {
        rejected = std::string(error.what()).find("DiT hidden input last dimension mismatch") != std::string::npos;
    }
    require(rejected, "pre-embedded input requires hidden-width tokens");
}

void check_checkpoint_rope(core::ExecutionContext & execution, const assets::TensorSource & source) {
    modules::DitRuntimeConfig config;
    config.label = "test.checkpoint_rope";
    config.graph_metadata_bytes = 2 * 1024 * 1024;
    config.graph_nodes = 1024;
    auto & c = config.model;
    c.input_channels = c.output_channels = c.hidden_size = c.intermediate_size = 4;
    c.layers = 1; c.time_features = 4;
    c.modulation = modules::DitModulation::PerLayer;
    c.self_attention = {1, 1, 4, modules::DitQKNorm::None, 1e-6f, {4, GGML_ROPE_TYPE_NEOX, 10000.f}};
    modules::DitWeightNames names;
    names.input.weight = names.output.weight = "input";
    names.layer.self_attention.query.weight = names.layer.self_attention.key.weight = "input";
    names.layer.self_attention.value.weight = names.layer.self_attention.output.weight = "input";
    names.layer.feed_forward_in.weight = "up"; names.layer.feed_forward_out.weight = "down";
    names.layer.modulation = {"modulation", "gates"};
    const std::vector<float> latent{1,-1,2, 0,3,4, -2,1,.5f, 2,-3,1}; // C,T.
    std::vector<std::vector<double>> normalized(3, std::vector<double>(4));
    for (size_t t = 0; t < 3; ++t) {
        double mean = 0, variance = 0;
        for (size_t ch = 0; ch < 4; ++ch) mean += latent[ch * 3 + t] / 4.;
        for (size_t ch = 0; ch < 4; ++ch) variance += std::pow(latent[ch * 3 + t] - mean, 2) / 4.;
        for (size_t ch = 0; ch < 4; ++ch)
            normalized[t][ch] = (latent[ch * 3 + t] - mean) / std::sqrt(variance + c.norm_eps);
    }
    for (const auto lowering : {modules::ScaledDotProductAttentionLowering::Explicit,
             modules::ScaledDotProductAttentionLowering::Flash}) for (const bool checkpoint : {false, true}) {
        c.self_attention.lowering = lowering;
        names.rotary_inv_frequencies = checkpoint ? "rotary_inv_frequencies" : "";
        auto rotated = normalized;
        for (size_t t = 0; t < 3; ++t) for (size_t ch = 0; ch < 2; ++ch) {
            const double frequency = checkpoint ? (ch == 0 ? .75 : .09375) : std::pow(10000., -double(ch) / 2);
            const double angle = t * frequency, a = normalized[t][ch], b = normalized[t][ch + 2];
            rotated[t][ch] = a * std::cos(angle) - b * std::sin(angle);
            rotated[t][ch + 2] = a * std::sin(angle) + b * std::cos(angle);
        }
        std::vector<float> expected(latent);
        for (size_t q = 0; q < 3; ++q) {
            std::vector<double> scores(3, 0);
            for (size_t k = 0; k < 3; ++k) for (size_t ch = 0; ch < 4; ++ch)
                scores[k] += rotated[q][ch] * rotated[k][ch] / 2;
            double total = 0;
            for (auto & score : scores) { score = std::exp(score); total += score; }
            for (size_t ch = 0; ch < 4; ++ch) for (size_t k = 0; k < 3; ++k)
                expected[ch * 3 + q] += static_cast<float>(scores[k] / total * normalized[k][ch]);
        }
        modules::DitRuntime runtime(execution, source, config, names);
        modules::DitConditioning condition; condition.frames = 3;
        runtime.prepare_conditioning(condition);
        const auto actual = runtime.predict(latent, .25f);
        for (size_t i = 0; i < actual.size(); ++i)
            test::require_close(actual[i], expected[i], 2e-5f, "independent checkpoint/default RoPE attention");
        runtime.release_graphs();
        runtime.prepare_conditioning(condition);
        require(runtime.predict(latent, .25f) == actual, "checkpoint RoPE survives graph recreation");
    }
}

void check_apg(core::ExecutionContext & execution) {
    constexpr int B = 2, T = 3, C = 4, N = B*T*C;
    std::vector<float> positive(N), negative(N), reference(N), mask{1,0,1, 0,1,1};
    for (int i = 0; i < N; ++i) {
        positive[i] = std::sin(i * .37f); negative[i] = std::cos(i * .41f); reference[i] = std::cos(i * .23f);
    }
    for (const bool channels : {false, true}) for (const bool masked : {false, true}) {
        core::PreparedGraph graph(execution, {"test.apg", 1024*1024, 256});
        auto & ctx = graph.build_context();
        const auto input = [&](core::TensorShape shape) {
            auto value = core::make_tensor(ctx, GGML_TYPE_F32, shape);
            ggml_set_input(value.tensor); ggml_set_output(value.tensor); return value;
        };
        const auto shape = core::TensorShape::from_dims({B,T,C});
        auto cond = input(shape), uncond = input(shape), direction = input(shape);
        auto scale = input(core::TensorShape::from_dims({1})), strength = input(core::TensorShape::from_dims({1}));
        core::TensorValue padding;
        if (masked) padding = input(core::TensorShape::from_dims({B,T,1}));
        const auto out = modules::FlowSamplerApgGraphModule(channels ? std::vector<int>{1,2} : std::vector<int>{1}).build(
            ctx, cond, uncond, direction, scale, strength, padding);
        ggml_set_output(out.tensor); ggml_build_forward_expand(graph.graph(), out.tensor); graph.allocate();
        core::write_tensor_f32(cond, positive); core::write_tensor_f32(uncond, negative); core::write_tensor_f32(direction, reference);
        core::write_tensor_f32(scale, {4}); if (masked) core::write_tensor_f32(padding, mask);
        for (const float amount : {0.f, .4f, 1.f}) {
            core::write_tensor_f32(strength, {amount}); graph.compute();
            const auto actual = core::read_tensor_f32(out.tensor);
            for (int b = 0; b < B; ++b) for (int group = 0; group < (channels ? 1 : C); ++group) {
                double dot = 0, norm = 0;
                for (int t = 0; t < T; ++t) for (int c = 0; c < C; ++c) if (channels || group == c) {
                    const auto i = (b*T+t)*C+c;
                    const double r = reference[i] * (masked ? mask[b*T+t] : 1);
                    dot += (positive[i] - negative[i]) * r; norm += r*r;
                }
                for (int t = 0; t < T; ++t) for (int c = 0; c < C; ++c) if (channels || group == c) {
                    const auto i = (b*T+t)*C+c;
                    const double m = masked ? mask[b*T+t] : 1, diff = positive[i] - negative[i];
                    const double orthogonal = (diff - dot / (norm + 1e-16) * reference[i] * m) * m;
                    const double expected = positive[i] + 3 * (amount * orthogonal + (1-amount)*diff);
                    test::require_close(actual[i], float(expected), 3e-6f, "APG masked projection");
                    // Independent denoised-space equation used by Stable Audio:
                    // x0_cond - x0_uncond = -sigma * (cond - uncond).
                    // Verify the velocity simplification across noise levels.
                    for (const double sigma : {.01, .3, 1.}) {
                        const double x = reference[i] + sigma * positive[i];
                        const double x0_difference = -sigma * diff;
                        const double direction = reference[i] * m / std::sqrt(norm + 1e-16);
                        const double projection = -sigma * dot / std::sqrt(norm + 1e-16) * direction;
                        const double x0_orthogonal = (x0_difference - projection) * m;
                        const double guided_x0 = reference[i] + 3 *
                            (amount * x0_orthogonal + (1-amount) * x0_difference);
                        test::require_close(actual[i], float((x-guided_x0)/sigma), 3e-6f,
                            "APG denoised-space equivalence");
                    }
                }
            }
        }
    }
}

void check_rescaled_cfg(core::ExecutionContext &execution) {
    const std::vector<float> positive{.3f, -.7f, .2f, .9f, 1.3f, -2.1f,  .03f, -.07f, .02f, .09f, .13f, -.21f},
        negative{1.3f, .2f, .7f, -.4f, .1f, .6f, -.2f, .7f, -.4f, .1f, .3f, -.6f};
    for (const float rescale : {0.f, .75f, 1.f}) {
        core::PreparedGraph graph(execution, {"test.rescaled_cfg", 1024 * 1024, 128});
        auto &ctx = graph.build_context();
        auto p = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({2, 2, 3}));
        auto n = core::make_tensor(ctx, GGML_TYPE_F32, p.shape);
        auto g = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({1}));
        for (auto value : {p, n, g}) {
            ggml_set_input(value.tensor);
            ggml_set_output(value.tensor);
        }
        const auto output = modules::FlowSamplerRescaledCfgGraphModule(rescale).build(ctx, p, n, g);
        ggml_set_output(output.tensor);
        ggml_build_forward_expand(graph.graph(), output.tensor);
        graph.allocate();
        core::write_tensor_f32(p, positive);
        core::write_tensor_f32(n, negative);
        for (const float gain : {1.f, 4.f, 1.f}) {
            core::write_tensor_f32(g, {gain});
            graph.compute();
            const auto actual = core::read_tensor_f32(output.tensor);
            for (size_t batch = 0; batch < 2; ++batch) {
                std::vector<double> guided;
                double pm = 0, gm = 0;
                for (size_t j = 0; j < 6; ++j) {
                    const auto index = batch * 6 + j;
                    guided.push_back(negative[index] + double(gain) * (positive[index] - negative[index]));
                    pm += positive[index];
                    gm += guided.back();
                }
                pm /= 6;
                gm /= 6;
                double pv = 0, gv = 0;
                for (size_t j = 0; j < 6; ++j) {
                    pv += (positive[batch * 6 + j] - pm) * (positive[batch * 6 + j] - pm);
                    gv += (guided[j] - gm) * (guided[j] - gm);
                }
                for (size_t j = 0; j < 6; ++j)
                    test::require_close(actual[batch * 6 + j],
                        float(guided[j] * (1 - rescale + rescale * std::sqrt(pv / gv))), 3e-6f,
                        "rescaled CFG independent per-batch reference");
            }
        }
    }
}

void check_adaptive_prefix(core::ExecutionContext &execution, const assets::TensorSource &source) {
    modules::DitRuntimeConfig config;
    config.label = "test.adaptive_rms";
    config.graph_metadata_bytes = 2 * 1024 * 1024;
    config.graph_nodes = 2048;
    auto &c = config.model;
    c.input_channels = c.output_channels = 2;
    c.hidden_size = c.intermediate_size = 4;
    c.layers = 1;
    c.time_features = 4;
    c.modulation = modules::DitModulation::AdaptiveRms;
    c.normalization = modules::DitNormalization::Rms;
    c.additive_frame_conditioning = true;
    c.self_attention = {
        1, 1, 4, modules::DitQKNorm::None, 1e-6f, {}, modules::ScaledDotProductAttentionLowering::Explicit};
    modules::DitWeightNames names;
    names.input_embedding = {{"input_two", ""}};
    names.frame_embedding = {{"frame_two", ""}};
    names.output_embedding = {{"output", ""}};
    names.final_modulation.weight = "input";
    names.layer.self_scale.weight = names.layer.feed_forward_scale.weight = "input";
    names.layer.self_attention = {
        {"self.q", ""}, {"self.k", ""}, {"self.v", ""}, {"self.out", ""}, {}, {}, {}, {}};
    names.layer.feed_forward_in.weight = "up";
    names.layer.feed_forward_out.weight = "down";
    modules::DitConditioning plain;
    plain.frames = 2;
    plain.frame_channels = {2};
    plain.frame_features = {{.7f, -.3f, .2f, .9f}};
    const std::vector<float> latent{.2f, -.7f, .5f, 1.f};
    modules::DitRuntime runtime(execution, source, config, names);
    runtime.prepare_conditioning(plain);
    const auto expected = runtime.predict(latent, .2f);
    // Scalar reference: uniform QK attention over independently RMS-normalized rows.
    const double t[] = {std::cos(.2), std::cos(.002), std::sin(.2), std::sin(.002)};
    double x[2][4] = {{.2, .5, .7, -.3}, {-.7, 1, .2, .9}}, mean[4] = {};
    for (const auto &row : x) {
        double squares = 0;
        for (double v : row)
            squares += v * v;
        for (int j = 0; j < 4; ++j)
            mean[j] += .5 * row[j] / std::sqrt(squares / 4 + c.norm_eps) * t[j];
    }
    for (int row = 0; row < 2; ++row) {
        double squares = 0;
        for (int j = 0; j < 4; ++j) {
            x[row][j] += mean[j];
            squares += x[row][j] * x[row][j];
        }
        for (int j = 0; j < 2; ++j)
            test::require_close(expected[static_cast<size_t>(j * 2 + row)],
                                float(x[row][j + 2] / std::sqrt(squares / 4 + c.norm_eps) * t[j + 2]), 2e-5f,
                                "adaptive RMS independent reference");
    }
    auto prefixed = plain;
    prefixed.frames = 3;
    modules::DitFixedPrefixConditioning prefix;
    prefix.frames = 1;
    prefix.latent = {12, -7};
    prefixed.frame_features = {{20, -30, .7f, -.3f, .2f, .9f}};
    prefix.key_mask = {0, 1, 1};
    runtime.prepare_conditioning(prefixed, prefix);
    const auto compare = [&](const std::vector<float> &actual) {
        for (size_t i = 0; i < expected.size(); ++i)
            test::require_close(actual[i], expected[i], 2e-5f, "masked fixed prefix preserves target result");
    };
    compare(runtime.predict(latent, .2f));
    auto invalid_prefix = prefix;
    invalid_prefix.latent.pop_back();
    bool rejected = false;
    try {
        runtime.prepare_conditioning(prefixed, invalid_prefix);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    require(rejected, "fixed prefix validates its own latent shape");
    compare(runtime.predict(latent, .2f));
    prefix.latent = {-80, 300};
    prefixed.frame_features[0][0] = -100;
    runtime.prepare_conditioning(prefixed, prefix);
    compare(runtime.predict(latent, .2f));
    prefix.key_mask = {1, 1, 1};
    runtime.prepare_conditioning(prefixed, prefix);
    const auto unmasked = runtime.predict(latent, .2f);
    bool different = false;
    for (size_t i = 0; i < expected.size(); ++i)
        different |= std::abs(unmasked[i] - expected[i]) > 1e-4f;
    require(different, "unmasked prefix must contribute to attention");
    prefix.key_mask.clear();
    runtime.prepare_conditioning(prefixed, prefix);
    const auto no_mask = runtime.predict(latent, .2f);
    for (size_t i = 0; i < unmasked.size(); ++i)
        test::require_close(no_mask[i], unmasked[i], 2e-5f, "removing all-visible key mask preserves output");
    runtime.release_graphs();
    runtime.prepare_conditioning(prefixed, prefix);
    const auto rebuilt = runtime.predict(latent, .2f);
    for (size_t i = 0; i < unmasked.size(); ++i)
        test::require_close(rebuilt[i], unmasked[i], 2e-5f, "fixed prefix release/reprepare preserves output");
    // The full denoiser extent stays the same, but sampled state now includes all rows.
    const std::vector<float> full_latent{12, .2f, -.7f, -7, .5f, 1.f};
    modules::DitRuntime direct(execution, source, config, names);
    direct.prepare_conditioning(prefixed);
    const auto direct_expected = direct.predict(full_latent, .2f);
    runtime.prepare_conditioning(prefixed);
    const auto direct_restored = runtime.predict(full_latent, .2f);
    for (size_t i = 0; i < direct_expected.size(); ++i)
        test::require_close(direct_restored[i], direct_expected[i], 2e-5f,
                            "returning to direct input with unchanged extent rebuilds the graph");
    runtime.prepare_conditioning(plain);
    compare(runtime.predict(latent, .2f));
}

void check_cross_normalization_binding(core::ExecutionContext & execution, const assets::TensorSource & source) {
    for (const auto precision : {GGML_PREC_DEFAULT, GGML_PREC_F32})
    for (const auto projection : {modules::DitProjectionType::Bf16Autocast, modules::DitProjectionType::Native}) {
        for (const auto normalization : {std::optional<modules::DitNormalization>{},
                 std::optional<modules::DitNormalization>{modules::DitNormalization::Layer},
                 std::optional<modules::DitNormalization>{modules::DitNormalization::Rms},
                 std::optional<modules::DitNormalization>{modules::DitNormalization::None}}) {
            modules::DitConfig config;
            config.input_channels = config.output_channels = config.hidden_size = config.intermediate_size = 4;
            config.layers = 1; config.context_dim = 4;
            config.input_embedding = modules::DitInputEmbedding::None;
            config.self_attention = {1, 1, 4, modules::DitQKNorm::None, 1e-6f, {}, modules::ScaledDotProductAttentionLowering::Explicit};
            config.cross_attention = config.self_attention;
            config.cross_attention.query_projection_precision = precision;
            config.projection_type = projection;
            config.cross_normalization = normalization;
            modules::DitWeightNames names;
            names.output.weight = "input";
            names.layer.self_attention = {{"self.q", ""}, {"self.k", ""}, {"self.k", ""}, {"input", ""}, {}, {}, {}, {}};
            names.layer.feed_forward_in.weight = "up"; names.layer.feed_forward_out.weight = "down";
            names.layer.cross_attention.query = {"cross_bf16", "cross_bias"};
            names.layer.cross_attention.key.weight = names.layer.cross_attention.value.weight =
                names.layer.cross_attention.output.weight = "input";
            names.layer.cross_norm = {"cross_scale", "cross_shift"};
            core::BackendWeightStore store(execution.backend(), execution.backend_type(), "test.cross_norm", 1024 * 1024);
            const auto weights = modules::load_dit_weights(store, source, config, names,
                assets::TensorStorageType::Native, execution.backend_type());
            store.upload();
            const auto & layer = weights.layers.front();
            const bool disabled = normalization == modules::DitNormalization::None;
            const bool folded = precision == GGML_PREC_DEFAULT &&
                projection == modules::DitProjectionType::Bf16Autocast && !disabled;
            require(layer.cross_attention.query.weight.type ==
                (precision == GGML_PREC_F32 ? GGML_TYPE_F32 : GGML_TYPE_BF16),
                "query precision must control query weight storage");
            require(layer.cross_attention.key.weight.type == GGML_TYPE_F32,
                "query precision must preserve key weight storage");
            const auto matrix = precision == GGML_PREC_F32
                ? core::read_tensor_f32(layer.cross_attention.query.weight.tensor)
                : core::read_tensor_bf16(layer.cross_attention.query.weight.tensor);
            for (size_t i = 0; i < matrix.size(); ++i)
                test::require_close(matrix[i], i / 4 == i % 4 ? (folded ? 2.f : 1.f) : 0.f, 0.f,
                    "query matrix must include affine scale only when cross normalization is enabled");
            const auto bias = core::read_tensor_f32(layer.cross_attention.query.bias->tensor);
            for (const auto value : bias)
                test::require_close(value, folded ? .75f : .5f, 0.f,
                    "disabled cross normalization must not be folded into query bias");
            require(layer.cross_norm.weight.has_value() == (!disabled && !folded),
                "load cross normalization weights only when normalization is enabled and not folded");
            require(layer.cross_norm.bias.has_value() == (!disabled && !folded),
                "load cross normalization bias only when normalization is enabled and not folded");
            if (disabled) {
                core::PreparedGraph graph(execution, {"test.cross_norm.forward", 2 * 1024 * 1024, 2048});
                auto & ctx = graph.build_context();
                modules::DitForwardInputs in;
                in.latent = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({1, 2, 4}));
                in.context = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({1, 2, 4}));
                in.time = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({1, 4}));
                ggml_set_input(in.latent.tensor); ggml_set_input(in.context.tensor);
                const auto output = modules::DitModule(config).build(ctx, in, weights);
                ggml_set_output(output.tensor); ggml_build_forward_expand(graph.graph(), output.tensor);
                graph.allocate();
                const std::vector<float> tokens{0, .5f, 1, 1.5f, 1, 0, -.5f, .5f};
                core::write_tensor_f32(in.latent, tokens);
                core::write_tensor_f32(in.context, {1, 0, 0, 0, 0, 1, 0, 0});
                graph.compute();
                // Zero self-attention/FFN contributions; identity cross K/V/output.
                // Q = raw tokens + .5, with no normalization or affine scale/shift.
                std::vector<float> expected(tokens.size(), 0.f);
                for (size_t row = 0; row < 2; ++row) {
                    const double a = std::exp((tokens[row * 4] + .5) / 2);
                    const double b = std::exp((tokens[row * 4 + 1] + .5) / 2);
                    expected[row * 4] = static_cast<float>(a / (a + b));
                    expected[row * 4 + 1] = static_cast<float>(b / (a + b));
                }
                if (projection == modules::DitProjectionType::Bf16Autocast)
                    core::round_f32_to_bf16_in_place(expected); // Cross output projection input.
                for (size_t i = 0; i < expected.size(); ++i) expected[i] += tokens[i];
                if (projection == modules::DitProjectionType::Bf16Autocast)
                    core::round_f32_to_bf16_in_place(expected); // Final output projection input.
                const auto actual = core::read_tensor_f32(output.tensor);
                for (size_t i = 0; i < expected.size(); ++i)
                    test::require_close(actual[i], expected[i], 2e-6f,
                        "disabled cross normalization full forward against scalar attention reference");
            }
        }
    }
}

void check_cross_sequence(core::ExecutionContext & execution, const assets::TensorSource & source) {
    modules::DitRuntimeConfig config;
    config.label = "test.cross_sequence";
    config.graph_metadata_bytes = 2 * 1024 * 1024;
    config.graph_nodes = 2048;
    auto & c = config.model;
    c.input_channels = c.output_channels = c.hidden_size = c.intermediate_size = 4;
    c.layers = 1; c.time_features = 4; c.context_dim = 4;
    c.input_embedding = modules::DitInputEmbedding::None;
    c.cross_normalization = modules::DitNormalization::None;
    c.residual_layers = {1};
    c.self_attention = {1, 1, 4, modules::DitQKNorm::None, 1e-6f, {}, modules::ScaledDotProductAttentionLowering::Explicit};
    c.cross_attention = c.self_attention;
    c.cross_attention.rotary = {4, GGML_ROPE_TYPE_NEOX, 100.f};
    modules::DitWeightNames names;
    names.output.weight = "input";
    names.final_modulation.weight = "final_zero";
    names.time_embedding = {{"input", "time_zero"}, {"input", "time_zero"}};
    names.layer.self_attention = {{"self.q", ""}, {"self.k", ""}, {"self.v", ""}, {"self.q", ""}, {}, {}, {}, {}};
    names.layer.cross_attention = {{"input", ""}, {"input", ""}, {"input", ""}, {"input", ""}, {}, {}, {}, {}};
    names.layer.feed_forward_in.weight = "up"; names.layer.feed_forward_out.weight = "down";
    const std::vector<float> tokens{.4f, -.3f, .8f, 1.1f, -.5f, .9f, .2f, .6f};
    const std::vector<float> first{.2f, .5f, -.1f, .7f, .6f, -.2f, .4f, 1.f, -.3f, .8f, .1f, .2f};
    auto changed = first;
    for (auto & value : changed) value = value * -1.7f + .15f;
    auto longer = changed; longer.insert(longer.end(), {.3f, -.7f, .6f, .9f});
    const auto rotate = [](std::vector<double> row, int64_t position) {
        const auto original = row;
        for (int i = 0; i < 2; ++i) {
            const double angle = position * std::pow(100., -double(i) / 2.);
            row[i] = original[i] * std::cos(angle) - original[i + 2] * std::sin(angle);
            row[i + 2] = original[i + 2] * std::cos(angle) + original[i] * std::sin(angle);
        }
        return row;
    };
    const std::vector<float> times{.2f};
    std::vector<float> sequence_reference;
    for (const bool rotary : {false, true}) {
        c.cross_rotary = rotary ? std::optional<modules::RoPEConfig>{c.cross_attention.rotary} : std::nullopt;
        modules::DitRuntime runtime(execution, source, config, names);
        // Changed values at the same shape, a longer context, then the original context.
        for (const auto & context : {first, changed, longer, first}) {
            const int64_t keys = static_cast<int64_t>(context.size() / 4);
            modules::DitConditioning condition;
            condition.frames = 2; condition.context_tokens = keys; condition.context = context;
            runtime.prepare_sequence_conditioning(std::move(condition));
            modules::DitSequenceRequest request{tokens}; request.frames = 2; request.timesteps = &times;
            const auto actual = runtime.predict_conditioned_sequence(request);
            for (int64_t q = 0; q < 2; ++q) {
                const auto query = rotate(std::vector<double>(tokens.begin() + q * 4, tokens.begin() + (q + 1) * 4), rotary ? q : 0);
                std::vector<double> probability(static_cast<size_t>(keys));
                double total = 0;
                for (int64_t k = 0; k < keys; ++k) {
                    const auto key = rotate(std::vector<double>(context.begin() + k * 4, context.begin() + (k + 1) * 4), rotary ? k : 0);
                    double score = 0; for (int j = 0; j < 4; ++j) score += query[j] * key[j] / 2.;
                    probability[static_cast<size_t>(k)] = std::exp(score); total += std::exp(score);
                }
                double row[4]{}, mean = 0, variance = 0;
                for (int j = 0; j < 4; ++j) {
                    row[j] = 2 * tokens[static_cast<size_t>(q * 4 + j)];
                    for (int64_t k = 0; k < keys; ++k)
                        row[j] += probability[static_cast<size_t>(k)] / total * context[static_cast<size_t>(k * 4 + j)];
                    mean += row[j] / 4.;
                }
                for (const auto value : row) variance += (value - mean) * (value - mean) / 4.;
                for (int j = 0; j < 4; ++j)
                    test::require_close(actual[static_cast<size_t>(q * 4 + j)],
                        static_cast<float>((row[j] - mean) / std::sqrt(variance + c.norm_eps)), 2e-5f,
                        "raw cross query, independent RoPE, stack residual and context lifecycle");
            }
            sequence_reference = actual;
        }
        modules::DitSequenceRequest request{tokens}; request.frames = 2; request.timesteps = &times;
        const auto repeat = runtime.predict_conditioned_sequence(request);
        require(repeat == sequence_reference, "same-shape sequence graph reuse");
        if (rotary) {
            // Two queries and three keys; query positions are offset and nonmonotonic.
            const std::vector<int32_t> positions{7, 2};
            request.positions = &positions;
            const auto cached = runtime.predict_conditioned_sequence(request);
            core::BackendWeightStore store(execution.backend(), execution.backend_type(), "test.cross_rope", 1024 * 1024);
            const auto weights = modules::load_dit_weights(store, source, c, names,
                assets::TensorStorageType::Native, execution.backend_type());
            store.upload();
            core::PreparedGraph graph(execution, {"test.cross_rope.uncached", 2 * 1024 * 1024, 2048});
            auto & ctx = graph.build_context();
            modules::DitForwardInputs in;
            in.latent = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({1, 2, 4}));
            in.context = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({1, 3, 4}));
            in.time = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({1, 4}));
            in.positions = core::make_tensor(ctx, GGML_TYPE_I32, core::TensorShape::from_dims({2}));
            for (auto * tensor : {in.latent.tensor, in.context.tensor, in.time.tensor, in.positions.tensor})
                ggml_set_input(tensor);
            const auto output = modules::DitModule(c).build(ctx, in, weights);
            ggml_set_output(output.tensor); ggml_build_forward_expand(graph.graph(), output.tensor);
            graph.allocate();
            core::write_tensor_f32(in.latent, tokens); core::write_tensor_f32(in.context, first);
            core::write_tensor_f32(in.time, {0, 0, 0, 0}); core::write_tensor_i32(in.positions, positions);
            graph.compute();
            const auto uncached = core::read_tensor_f32(output.tensor);
            for (int64_t q = 0; q < 2; ++q) {
                const auto query = rotate(std::vector<double>(tokens.begin() + q * 4, tokens.begin() + (q + 1) * 4), positions[q]);
                double probability[3]{}, total = 0;
                for (int64_t k = 0; k < 3; ++k) {
                    const auto key = rotate(std::vector<double>(first.begin() + k * 4, first.begin() + (k + 1) * 4), k);
                    double score = 0;
                    for (int j = 0; j < 4; ++j) score += query[j] * key[j] / 2.;
                    probability[k] = std::exp(score); total += probability[k];
                }
                double row[4]{}, mean = 0, variance = 0;
                for (int j = 0; j < 4; ++j) {
                    row[j] = 2 * tokens[q * 4 + j];
                    for (int k = 0; k < 3; ++k) row[j] += probability[k] / total * first[k * 4 + j];
                    mean += row[j] / 4.;
                }
                for (const auto value : row) variance += (value - mean) * (value - mean) / 4.;
                for (int j = 0; j < 4; ++j) {
                    const auto i = static_cast<size_t>(q * 4 + j);
                    test::require_close(cached[i], uncached[i], 2e-5f,
                        "cached/uncached cross RoPE with unequal lengths and custom query positions");
                    test::require_close(uncached[i], static_cast<float>((row[j] - mean) / std::sqrt(variance + c.norm_eps)),
                        2e-5f, "custom query positions and independent key positions against scalar reference");
                }
            }
            request.positions = nullptr;
            require(runtime.predict_conditioned_sequence(request) == repeat,
                "default query positions restored after custom positions on the reused graph");
        }
        bool wrong_method = false;
        try { runtime.predict_sequence(request); }
        catch (const std::logic_error &) { wrong_method = true; }
        require(wrong_method, "plain sequence must not consume explicitly prepared sequence conditioning");
        modules::DitConditioning condition;
        condition.frames = 2; condition.context_tokens = 3; condition.context = first;
        runtime.prepare_conditioning(condition);
        std::vector<float> latent(tokens.size());
        for (size_t t = 0; t < 2; ++t)
            for (size_t j = 0; j < 4; ++j) latent[j * 2 + t] = tokens[t * 4 + j];
        const auto latent_prediction = runtime.predict(latent, .2f);
        for (size_t t = 0; t < 2; ++t)
            for (size_t j = 0; j < 4; ++j)
                test::require_close(latent_prediction[j * 2 + t], sequence_reference[t * 4 + j], 2e-5f,
                    "switch from conditioned sequence to latent input");
        wrong_method = false;
        try { runtime.predict_conditioned_sequence(request); }
        catch (const std::invalid_argument &) { wrong_method = true; }
        require(wrong_method, "latent preparation must not satisfy the sequence contract");
        runtime.prepare_sequence_conditioning(std::move(condition));
        const auto restored = runtime.predict_conditioned_sequence(request);
        require(restored == sequence_reference, "sequence context must survive an input-contract round trip");
    }
    {
        auto sequence_config = config;
        sequence_config.model.output_channels = 2;
        auto sequence_names = names; sequence_names.output.weight = "output_two";
        modules::DitRuntime separate_widths(execution, source, sequence_config, sequence_names);
        modules::DitConditioning condition;
        condition.frames = 2; condition.context_tokens = 3; condition.context = first;
        bool rejected = false;
        try { separate_widths.prepare_conditioning(condition); }
        catch (const std::invalid_argument &) { rejected = true; }
        require(rejected, "legacy latent preparation must retain its original channel validation");
        separate_widths.prepare_sequence_conditioning(std::move(condition));
        modules::DitSequenceRequest request{tokens}; request.frames = 2; request.timesteps = &times;
        const auto actual = separate_widths.predict_conditioned_sequence(request);
        require(actual.size() == 4, "sequence input and output widths may differ");
        for (size_t t = 0; t < 2; ++t)
            for (size_t j = 0; j < 2; ++j)
                test::require_close(actual[t * 2 + j], sequence_reference[t * 4 + j], 2e-5f,
                    "separate sequence width against scalar-verified projection");
    }
    config.conditioning_cache = modules::DitConditioningCache::Unprojected;
    modules::DitRuntime unprojected(execution, source, config, names);
    modules::DitConditioning condition;
    condition.frames = 2; condition.context_tokens = 3; condition.context = first;
    unprojected.prepare_sequence_conditioning(std::move(condition));
    modules::DitSequenceRequest request{tokens}; request.frames = 2; request.timesteps = &times;
    bool rejected = false;
    try { unprojected.predict_conditioned_sequence(request); }
    catch (const std::invalid_argument & error) {
        rejected = std::string(error.what()).find("requires projected K/V caching") != std::string::npos;
    }
    require(rejected, "sequence cross-attention must reject unsupported unprojected conditioning");
    c.cross_attention.differential = true;
    rejected = false;
    try { modules::DitModule unsupported(c); }
    catch (const std::invalid_argument & error) {
        rejected = std::string(error.what()).find("does not support differential attention") != std::string::npos;
    }
    require(rejected, "explicit cross RoPE must reject unsupported differential attention");
    c.cross_attention.differential = false;

    // Existing SinCos does not change graph embeddings without the new explicit option.
    config.conditioning_cache = modules::DitConditioningCache::ProjectedKV;
    c.context_dim = 0;
    config.time_features = modules::DitTimeFeatures::SinCos;
    names.final_modulation.weight = "final";
    require(config.timestep_embedding_order == modules::TimestepEmbeddingOrder::CosSin,
        "graph timestep order defaults to the original cosine-first behavior");
    for (const auto order : {modules::TimestepEmbeddingOrder::CosSin, modules::TimestepEmbeddingOrder::SinCos}) {
        config.timestep_embedding_order = order;
        modules::DitRuntime graph_time(execution, source, config, names);
        modules::DitConditioning time_condition; time_condition.frames = request.frames;
        graph_time.prepare_sequence_conditioning(std::move(time_condition));
        const auto actual = graph_time.predict_conditioned_sequence(request);
        const double features[]{std::cos(.2), std::cos(.002), std::sin(.2), std::sin(.002)};
        for (size_t t = 0; t < 2; ++t) {
            double mean = 0, variance = 0;
            for (size_t j = 0; j < 4; ++j) mean += 2 * tokens[t * 4 + j] / 4.;
            for (size_t j = 0; j < 4; ++j) variance += std::pow(2 * tokens[t * 4 + j] - mean, 2) / 4.;
            for (size_t j = 0; j < 4; ++j) {
                auto feature = features[order == modules::TimestepEmbeddingOrder::SinCos ? (j + 2) % 4 : j];
                feature /= 1 + std::exp(-feature); // timestep MLP activation
                feature /= 1 + std::exp(-feature); // final modulation activation
                const double expected = (2 * tokens[t * 4 + j] - mean) / std::sqrt(variance + c.norm_eps) + .03 * feature;
                test::require_close(actual[t * 4 + j], static_cast<float>(expected), 2e-5f,
                    "explicit graph timestep order against scalar reference");
            }
        }
    }
}

} // namespace

int main(int argc, char **argv) {
    if (argc != 3 || std::string(argv[1]) != "--log")
        return 2;
    debug::configure_logging({true, argv[2]});
    const auto started = std::chrono::steady_clock::now();
    const auto path = std::filesystem::temp_directory_path() /
        ("audiocpp_dit_runtime_" + std::to_string(started.time_since_epoch().count()) + ".safetensors");
    try {
        check_solvers();
        // Small, model-independent weights exercise all conditioning channels.
        std::vector<io::SafeTensorWriteEntry> tensors;
        const auto add = [&](std::string name, int64_t rows, int64_t columns, const std::vector<float> & values) {
            io::SafeTensorWriteEntry entry{std::move(name), "F32", {rows, columns}, {}};
            require(values.size() == static_cast<size_t>(rows * columns), "fixture matrix shape");
            entry.data.resize(values.size() * sizeof(float));
            std::memcpy(entry.data.data(), values.data(), entry.data.size());
            tensors.push_back(std::move(entry));
        };
        const std::vector<float> eye{1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1}, zero(16, 0);
        for (const auto * name : {"input", "self.v", "self.out", "cross.v", "cross.out", "local"}) add(name, 4, 4, eye);
        for (const auto * name : {"self.q", "self.k", "cross.q", "cross.k", "up", "down"}) add(name, 4, 4, zero);
        add("output", 2, 4, {0,0,1,0, 0,0,0,1});
        add("modulation", 24, 4, std::vector<float>(96, 0));
        std::vector<float> gates(24, 0), final(32, 0);
        for (int i = 0; i < 4; ++i) { gates[8 + i] = 1; gates[20 + i] = 1; final[5 * i] = .03f; }
        add("gates", 1, 24, gates);
        // Bias is a vector in the checkpoint, unlike the matrix helper above.
        tensors.back().shape = {24};
        add("final", 8, 4, final);
        add("final_zero", 8, 4, std::vector<float>(32, 0));
        add("time_zero", 1, 4, std::vector<float>(4, 0));
        tensors.back().shape = {4};
        add("final_table", 2, 4, {.1f,.2f,.3f,.4f, .03f,.02f,.01f,.04f});
        tensors.back().shape = {1,2,4};
        add("input_two",4,2,{1,0,0,1,0,0,0,0});
        add("output_two",2,4,{1,0,0,0,0,1,0,0});
        add("learned_frequencies",2,1,{0,1});
        add("rotary_inv_frequencies",1,2,{.75f,.09375f});
        tensors.back().shape = {2};
        add("frame_two",4,2,{0,0,0,0,1,0,0,1});
        add("cross_bf16", 4, 4, eye);
        tensors.back().dtype = "BF16";
        tensors.back().data.resize(eye.size() * sizeof(ggml_bf16_t));
        std::vector<ggml_bf16_t> bf16_eye(eye.size());
        ggml_fp32_to_bf16_row(eye.data(), bf16_eye.data(), static_cast<int64_t>(eye.size()));
        std::memcpy(tensors.back().data.data(), bf16_eye.data(), tensors.back().data.size());
        add("cross_bias", 1, 4, std::vector<float>(4, .5f)); tensors.back().shape = {4};
        add("cross_scale", 1, 4, std::vector<float>(4, 2.f)); tensors.back().shape = {4};
        add("cross_shift", 1, 4, std::vector<float>(4, .25f)); tensors.back().shape = {4};
        io::write_safetensors_file(path, tensors);
        {
            const auto source = assets::open_tensor_source(path);
            core::ExecutionContext execution({core::BackendType::Cpu, 0, engine::test::cpu_threads(8)});
            check_cross_normalization_binding(execution, *source);
            check_cross_sequence(execution, *source);
            check_condition_prefix(execution, *source);
            check_checkpoint_rope(execution, *source);
            check_apg(execution);
            check_rescaled_cfg(execution);
            check_adaptive_prefix(execution,*source);
            modules::DitRuntimeConfig config;
            config.label = "test.dit";
            config.graph_metadata_bytes = 2 * 1024 * 1024;
            config.graph_nodes = 2048;
            auto & model = config.model;
            model.input_channels = 4; model.output_channels = 2; model.hidden_size = 4;
            model.intermediate_size = 4; model.layers = 1; model.time_features = 4;
            model.modulation = modules::DitModulation::PerLayer;
            model.context_dim = 4; model.global_dim = 4; model.local_condition_dim = 4;
            model.projection_precision = GGML_PREC_F32;
            model.self_attention = {1, 1, 4, modules::DitQKNorm::None, 1e-6f, {}, modules::ScaledDotProductAttentionLowering::Explicit};
            model.cross_attention = model.self_attention;
            modules::DitWeightNames names;
            names.input.weight = "input"; names.output.weight = "output";
            names.final_modulation.weight = "final";
            names.layer.modulation = {"modulation", "gates"};
            names.layer.feed_forward_in.weight = "up"; names.layer.feed_forward_out.weight = "down";
            names.layer.self_attention = {{"self.q", ""}, {"self.k", ""}, {"self.v", ""}, {"self.out", ""}, {}, {}, {}, {}};
            names.layer.cross_attention = {{"cross.q", ""}, {"cross.k", ""}, {"cross.v", ""}, {"cross.out", ""}, {}, {}, {}, {}};
            names.layer.local_embedding = {{"local", ""}};
            const auto values = [](size_t count, float scale) {
                std::vector<float> out(count);
                for (size_t i = 0; i < count; ++i) out[i] = scale * static_cast<float>(static_cast<int>(i % 17) - 8);
                return out;
            };
            const auto equal = [](const std::vector<float> & a, const std::vector<float> & b) {
                require(a.size() == b.size(), "prediction size");
                for (size_t i = 0; i < a.size(); ++i) {
                    require(std::isfinite(a[i]) && std::isfinite(b[i]), "non-finite prediction");
                    test::require_close(a[i], b[i], 1e-5f, "conditioning/guidance result");
                }
            };
            for (const auto cache : {modules::DitConditioningCache::ProjectedKV,
                     modules::DitConditioningCache::Unprojected}) {
                {
                    const auto guidance = modules::DitGuidance::Linear;
                    config.conditioning_cache = cache; config.guidance = guidance;
                    modules::DitRuntime runtime(execution, *source, config, names);
                    const auto latent = values(12, .03f);
                    for (int request = 0; request < 2; ++request) {
                        modules::DitConditioning conditions;
                        conditions.batch = 2; conditions.branches = 2; conditions.frames = 3; conditions.context_tokens = 2;
                        const float scale = .02f * (request + 1);
                        conditions.context = values(32, scale); conditions.global = values(16, scale);
                        conditions.local_condition = values(48, scale);
                        conditions.frame_channels = {1}; conditions.vector_channels = {1};
                        conditions.frame_features = {values(12, scale)}; conditions.vector_features = {values(4, scale)};
                        conditions.value_mask = {1,1,0, 1,0,1, 0,1,1, 1,1,1};
                        runtime.prepare_conditioning(conditions);
                        std::vector<std::vector<float>> expected;
                        for (int64_t branch = 0; branch < 2; ++branch) {
                            auto single = conditions; single.branches = 1;
                            for (auto * data : {&single.context, &single.global, &single.local_condition,
                                     &single.frame_features[0], &single.vector_features[0], &single.value_mask}) {
                                const auto width = data->size() / 2;
                                *data = std::vector<float>(data->begin() + branch * width, data->begin() + (branch + 1) * width);
                            }
                            modules::DitRuntime reference(execution, *source, config, names);
                            reference.prepare_conditioning(std::move(single));
                            expected.push_back(reference.predict(latent, .375f));
                        }
                        require(expected[0] != expected[1], "fixture must distinguish positive and negative conditions");
                        for (const int64_t branch : {int64_t{0}, int64_t{1}, int64_t{0}, int64_t{1}})
                            equal(runtime.predict(latent, .375f, branch), expected[static_cast<size_t>(branch)]);
                        modules::DitSamplingRequest sampling;
                        sampling.noise = latent; sampling.steps = 1; sampling.schedule = {.375f, .125f, .375f, .125f};
                        for (const float gain : {1.f, 1.5f}) {
                            sampling.guidance = gain;
                            auto target = latent;
                            for (size_t i = 0; i < target.size(); ++i) {
                                const float base = expected[1][i];
                                target[i] += -.25f * (base + gain * (expected[0][i] - expected[1][i]));
                            }
                            equal(runtime.sample(sampling), target);
                        }
                        sampling.steps = 3; sampling.schedule = {.75f,.5f,.25f,0, .75f,.5f,.25f,0};
                        sampling.guidance = 1.5f;
                        auto target = latent;
                        for (const float time : {.75f, .5f, .25f}) {
                            const auto positive = runtime.predict(target, time, 0);
                            const auto negative = runtime.predict(target, time, 1);
                            for (size_t i = 0; i < target.size(); ++i)
                                target[i] += -.25f * (negative[i] + 1.5f * (positive[i] - negative[i]));
                        }
                        equal(runtime.sample(sampling), target);
                        equal(runtime.sample(sampling), target);
                        runtime.prepare_conditioning(conditions);
                        equal(runtime.sample(sampling), target);
                    }
                }
            }
            // Exercise projected/table-based final modulation, B=1/2, and
            // singleton-scale layouts with guidance disabled.
            config.model.global_dim = 0;
            for (const bool table : {false, true}) for (const int64_t batch : {int64_t{1}, int64_t{2}}) {
                names.final_modulation.weight = table ? "" : "final";
                names.final_modulation_table = table ? "final_table" : "";
                modules::DitRuntime runtime(execution, *source, config, names);
                modules::DitConditioning conditions;
                conditions.batch = batch; conditions.branches = 2; conditions.frames = 3; conditions.context_tokens = 2;
                conditions.context = values(static_cast<size_t>(batch*16), .02f);
                conditions.local_condition = values(static_cast<size_t>(batch*24), .02f);
                conditions.frame_channels = {1}; conditions.vector_channels = {1};
                conditions.frame_features = {values(static_cast<size_t>(batch*6), .02f)};
                conditions.vector_features = {values(static_cast<size_t>(batch*2), .02f)};
                runtime.prepare_conditioning(conditions);
                modules::DitSamplingRequest sampling;
                sampling.noise = values(static_cast<size_t>(batch*6), .03f);
                sampling.steps = 3;
                for (const float gain : {1.f, 1.5f}) {
                    sampling.guidance = gain;
                    const auto first = runtime.sample(sampling);
                    equal(runtime.sample(sampling), first);
                }
            }
        }
        std::filesystem::remove(path);
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started));
        std::cout << "dit_runtime: PASS\n";
        return 0;
    } catch (const std::exception & error) {
        std::filesystem::remove(path);
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started));
        std::cerr << error.what() << '\n';
        return 1;
    }
}
