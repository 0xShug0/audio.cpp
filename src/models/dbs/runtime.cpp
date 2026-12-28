#include "engine/models/dbs/runtime.h"
#include "engine/models/dbs/graph.h"
#include "engine/framework/modules/weight_binding.h"
#include "engine/framework/audio/dsp.h"
#include "engine/framework/debug/profiler.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace engine::models::dbs {
namespace {
using core::TensorValue;
using core::TensorShape;
float sigmoid(float x) { return 1.0F / (1.0F + std::exp(-x)); }
struct RoutingGraph {
    core::PreparedGraph owner;
    std::vector<TensorValue> spectra, energy;
    std::vector<ggml_tensor *> vectors, scores;
    RoutingGraph(core::ExecutionContext & execution) : owner(execution, {"dbs.routing", 32 * 1024 * 1024, 65536, 0}) {}
};
struct SeparationGraph {
    core::ConstantTensorCache constants;
    core::PreparedGraph owner;
    std::vector<TensorValue> spectra, pooling, expansion;
    TensorValue token_mask;
    std::vector<ggml_tensor *> estimates;
    SeparationGraph(core::ExecutionContext & execution)
        : constants(execution.backend(), execution.config().threads, "dbs.pooling", 8 * 1024 * 1024),
          owner(execution, {"dbs.separation", 128 * 1024 * 1024, 262144, 0}) {}
};
}
struct Runtime::Impl {
    std::shared_ptr<const Assets> assets;
    core::ExecutionContext & execution;
    bool cudnn_lstm;
    core::BackendWeightStore store;
    std::unordered_map<std::string, TensorValue> weights;
    GraphBuilder::PointwiseWeights direct_weights;
    std::unique_ptr<RoutingGraph> routing;
    std::unique_ptr<SeparationGraph> separation;
    int64_t frames = 0;

    Impl(std::shared_ptr<const Assets> a, core::ExecutionContext & e, bool cudnn_lstm)
        : assets(std::move(a)), execution(e), cudnn_lstm(cudnn_lstm),
          store(e.backend(), e.backend_type(), "dbs.weights", 8 * 1024 * 1024) {
        for (const auto & t : assets->tensors->tensors())
            weights.emplace(t.name, store.load_tensor(*assets->tensors, t.name, assets::TensorStorageType::F32, t.shape));
        const auto direct_isa = modules::conv1d_direct::select(modules::conv1d_direct::Policy::Auto, e.backend_type());
        debug::trace_log_scalar("dbs.cpu.direct_conv_isa", std::string_view(modules::conv1d_direct::isa_name(direct_isa)));
        if (direct_isa != modules::conv1d_direct::Isa::Off) {
            for (const auto & t : assets->tensors->tensors()) {
                if (t.shape.size() < 2 || t.name.size() < 7 || t.name.compare(t.name.size() - 7, 7, ".weight") != 0) continue;
                if (!std::all_of(t.shape.begin() + 2, t.shape.end(), [](int64_t n) { return n == 1; })) continue;
                auto source = assets->tensors->require_f32(t.name, t.shape);
                auto & layer = direct_weights[t.name.substr(0, t.name.size() - 7)];
                layer.config = {t.shape[1], t.shape[0], 1};
                layer.config.impl = modules::Conv1dImpl::Direct;
                layer.config.direct_config.isa = direct_isa;
                layer.weights = modules::binding::conv1d_from_f32(store, source, layer.config);
            }
        }
        store.upload();
    }
    TensorValue input(core::PreparedGraph & graph, std::initializer_list<int64_t> shape) {
        auto x = core::make_tensor(graph.build_context(), GGML_TYPE_F32, TensorShape::from_dims(shape));
        ggml_set_input(x.tensor);
        return x;
    }
    void prepare(int64_t time) {
        if (frames == time) return;
        frames = 0;
        separation.reset();
        routing.reset();
        routing = std::make_unique<RoutingGraph>(execution);
        separation = std::make_unique<SeparationGraph>(execution);
        const auto & c = assets->config;
        const bool tiger = c.backbone == Backbone::Tiger;
        GraphBuilder route(routing->owner, weights, direct_weights, *assets, cudnn_lstm);
        GraphBuilder separate(separation->owner, weights, direct_weights, *assets, cudnn_lstm, &separation->constants);
        auto * g = route.g;
        std::vector<ggml_tensor *> tokens;
        int64_t slots = 0;
        for (size_t i = 0; i < c.regions.size(); ++i) {
            const auto & region = c.regions[i];
            const auto freq = region.end - region.start;
            const auto p = "chunkers." + std::to_string(i);
            auto spec = input(routing->owner, {1, 2, freq, time});
            auto energy = input(routing->owner, {freq, 3});
            routing->spectra.push_back(spec);
            routing->energy.push_back(energy);
            auto * vectors = route.routing_vectors(spec.tensor, energy.tensor, c, i);
            auto * feature = route.token_features(spec.tensor, p, tiger);
            auto * averages = ggml_reshape_3d(g, ggml_mean(g, feature), freq, c.dim, 1);
            auto * scores = route.pointwise(ggml_tanh(g, route.pointwise(averages, p + ".chunk_attn.0")),
                                             p + ".chunk_attn.2");
            for (auto * out : {vectors, scores}) {
                ggml_set_output(out);
                ggml_build_forward_expand(routing->owner.graph(), out);
            }
            routing->vectors.push_back(vectors);
            routing->scores.push_back(scores);

            auto input_spec = input(separation->owner, {1, 2, freq, time});
            auto pooling = input(separation->owner, {region.slots, freq});
            auto expansion = input(separation->owner, {freq, region.slots});
            separation->spectra.push_back(input_spec);
            separation->pooling.push_back(pooling);
            separation->expansion.push_back(expansion);
            // Put frequency first directly; swapping channel/frequency and then
            // transposing the flattened matrix would copy the same data twice.
            auto * encoded = separate.permute(separate.token_features(input_spec.tensor, p, tiger), 1, 0, 2);
            auto * matrix = ggml_reshape_2d(separate.g, encoded, freq, time * c.dim);
            auto * token = ggml_mul_mat(separate.g, matrix, pooling.tensor);
            tokens.push_back(ggml_reshape_3d(separate.g, token, time, c.dim, region.slots));
            slots += region.slots;
        }
        auto * x = tokens.front();
        for (size_t i = 1; i < tokens.size(); ++i) x = ggml_concat(separate.g, x, tokens[i], 2);
        separation->token_mask = input(separation->owner, {slots, 1, 1});
        x = tiger ? separate.separate_tiger(x, c, separation->token_mask.tensor)
                  : separate.separate_bsrnn(x, c, separation->token_mask.tensor);
        int64_t offset = 0;
        for (size_t i = 0; i < c.regions.size(); ++i) {
            const auto & region = c.regions[i];
            auto * part = ggml_cont(separate.g, separate.slice(x, 2, offset, region.slots));
            auto * matrix = ggml_reshape_2d(separate.g, separate.permute(part, 1, 2, 0),
                                           region.slots, time * c.dim);
            auto * expanded = ggml_mul_mat(separate.g, matrix, separation->expansion[i].tensor);
            expanded = ggml_reshape_3d(separate.g, expanded, time, c.dim, region.end - region.start);
            auto * parameters = separate.decode_masks(expanded, "dechunkers." + std::to_string(i), tiger);
            auto * context = separate.g;
            parameters = ggml_reshape_4d(context, parameters, time, 4, 3, region.end - region.start);
            auto * real = ggml_mul(context, separate.slice(parameters, 1, 0, 1),
                                   ggml_sigmoid(context, ggml_cont(context, separate.slice(parameters, 1, 1, 1))));
            auto * imag = ggml_mul(context, separate.slice(parameters, 1, 2, 1),
                                   ggml_sigmoid(context, ggml_cont(context, separate.slice(parameters, 1, 3, 1))));
            const auto stem_sum = [&](ggml_tensor * value) {
                return ggml_add(context, ggml_add(context, separate.slice(value, 2, 0, 1),
                    separate.slice(value, 2, 1, 1)), separate.slice(value, 2, 2, 1));
            };
            real = ggml_sub(context, real, ggml_scale(context, ggml_scale_bias(context, stem_sum(real), 1, -1), 1.0F / 3));
            imag = ggml_sub(context, imag, ggml_scale(context, stem_sum(imag), 1.0F / 3));
            auto * mixture = separation->spectra[i].tensor;
            auto * mixture_real = ggml_reshape_4d(context, ggml_cont(context, separate.slice(mixture, 2, 0, 1)),
                time, 1, 1, region.end - region.start);
            auto * mixture_imag = ggml_reshape_4d(context, ggml_cont(context, separate.slice(mixture, 2, 1, 1)),
                time, 1, 1, region.end - region.start);
            auto * output_real = ggml_sub(context, ggml_mul(context, real, mixture_real), ggml_mul(context, imag, mixture_imag));
            auto * output_imag = ggml_add(context, ggml_mul(context, imag, mixture_real), ggml_mul(context, real, mixture_imag));
            auto * output = separate.permute(ggml_concat(context, output_real, output_imag, 1), 1, 0, 3, 2);
            ggml_set_output(output);
            ggml_build_forward_expand(separation->owner.graph(), output);
            separation->estimates.push_back(output);
            offset += region.slots;
        }
        separation->constants.ensure_uploaded();
        routing->owner.allocate();
        separation->owner.allocate();
        for (auto * graph : {&routing->owner, &separation->owner}) {
            int direct = 0;
            for (int n = 0; n < ggml_graph_n_nodes(graph->graph()); ++n)
                direct += std::string(ggml_graph_node(graph->graph(), n)->name).find("dbs.direct1d.") == 0;
            debug::trace_log_scalar(graph == &routing->owner
                ? "dbs.routing.direct_conv_nodes" : "dbs.separation.direct_conv_nodes", direct);
        }
        frames = time;
        debug::timing_log_scalar("dbs.routing_workspace_bytes", static_cast<double>(routing->owner.workspace_bytes()));
        debug::timing_log_scalar("dbs.separation_workspace_bytes", static_cast<double>(separation->owner.workspace_bytes()));
    }

    std::vector<float> infer(const std::vector<float> & mono) {
        const auto & c = assets->config;
        const bool tiger = c.backbone == Backbone::Tiger;
        const audio::STFTConfig stft_config{2048, 512, 2048, true, audio::STFTPadMode::Reflect, audio::STFTFamily::PeriodicF32};
        auto phase_start = std::chrono::steady_clock::now();
        const auto spec = audio::STFT{}.compute_complex(mono, assets->window, 1, static_cast<int64_t>(mono.size()), stft_config, static_cast<size_t>(execution.config().threads));
        const int64_t time = spec.shape[2];
        debug::timing_log_scalar("dbs.stft_ms", debug::elapsed_ms(phase_start));
        phase_start = std::chrono::steady_clock::now();
        prepare(time);
        debug::timing_log_scalar("dbs.prepare_ms", debug::elapsed_ms(phase_start));
        phase_start = std::chrono::steady_clock::now();
        std::vector<std::vector<float>> energies, magnitudes, phases;
        for (size_t i = 0; i < c.regions.size(); ++i) {
            const auto & region = c.regions[i];
            const auto freq = region.end - region.start;
            std::vector<float> planar(static_cast<size_t>(2 * freq * time));
            std::vector<float> mag(static_cast<size_t>(freq * time)), phase(tiger ? mag.size() : 0), energy(static_cast<size_t>(freq * 3));
            #pragma omp parallel for if(freq * time >= 4096)
            for (int64_t f = 0; f < freq; ++f) {
                float sum = 0, peak = 0;
                for (int64_t t = 0; t < time; ++t) {
                    const auto src = static_cast<size_t>(((region.start + f) * time + t) * 2);
                    const float real = spec.values[src], imag = spec.values[src + 1];
                    planar[static_cast<size_t>(f * time + t)] = real;
                    planar[static_cast<size_t>((freq + f) * time + t)] = imag;
                    const float magnitude = std::sqrt(tiger ? real * real + imag * imag
                                                           : std::max(1e-8F, real * real + imag * imag));
                    mag[static_cast<size_t>(f * time + t)] = magnitude;
                    if (tiger) phase[static_cast<size_t>(f * time + t)] = std::atan2(imag, real);
                    sum += magnitude;
                    peak = std::max(peak, magnitude);
                }
                const auto mean = sum / time;
                float variance = 0;
                for (int64_t t = 0; t < time; ++t) {
                    const float delta = mag[static_cast<size_t>(f * time + t)] - mean;
                    variance += delta * delta;
                }
                energy[static_cast<size_t>(3 * f)] = std::log1p(mean);
                energy[static_cast<size_t>(3 * f + 1)] = std::log1p(peak / std::max(mean, 1e-6F));
                energy[static_cast<size_t>(3 * f + 2)] = std::log1p(std::sqrt(variance / time) / std::max(mean, 1e-6F));
            }
            core::write_tensor_f32(routing->spectra[i], planar);
            core::write_tensor_f32(separation->spectra[i], planar);
            if (region.energy) core::write_tensor_f32(routing->energy[i], energy);
            energies.push_back(std::move(energy));
            magnitudes.push_back(std::move(mag));
            phases.push_back(std::move(phase));
        }
        debug::timing_log_scalar("dbs.features_ms", debug::elapsed_ms(phase_start));
        phase_start = std::chrono::steady_clock::now();
        routing->owner.compute();
        debug::timing_log_scalar("dbs.routing_ms", debug::elapsed_ms(phase_start));
        phase_start = std::chrono::steady_clock::now();
        std::vector<float> token_mask;
        for (size_t i = 0; i < c.regions.size(); ++i) {
            const auto & region = c.regions[i];
            const auto freq = region.end - region.start;
            const auto vectors = core::read_tensor_f32(routing->vectors[i]);
            auto scores = core::read_tensor_f32(routing->scores[i]);
            auto probs = boundaries(i, time, vectors, energies[i], magnitudes[i], phases[i]);
            std::vector<int64_t> ranked(static_cast<size_t>(freq - 1));
            std::iota(ranked.begin(), ranked.end(), 1);
            std::partial_sort(ranked.begin(), ranked.begin() + region.tokens - 1, ranked.end(),
                              [&](int64_t a, int64_t b) { return probs[a] > probs[b]; });
            std::vector<int> hard(static_cast<size_t>(freq), 0), ids(static_cast<size_t>(freq));
            hard[0] = 1;
            for (int64_t t = 0; t < region.tokens - 1; ++t) hard[static_cast<size_t>(ranked[t])] = 1;
            std::vector<float> confidence(static_cast<size_t>(region.slots)), counts(confidence.size());
            int slot = -1;
            for (int64_t f = 0; f < freq; ++f) {
                slot += hard[static_cast<size_t>(f)];
                ids[static_cast<size_t>(f)] = slot;
                counts[slot] += 1;
                confidence[slot] += tiger ? (hard[f] ? probs[f] : 1 - probs[f]) : probs[f];
            }
            for (int64_t s = 0; s < region.slots; ++s) confidence[s] /= std::max(1.0F, counts[s]);
            if (tiger) for (int64_t f = 0; f < freq; ++f) if (hard[f]) confidence[ids[f]] = 0.5F * (confidence[ids[f]] + probs[f]);
            std::vector<float> pool(static_cast<size_t>(freq * region.slots), 0), expand(pool.size(), 0);
            const auto boundary_gain = assets->routing[i].boundary_gain;
            const auto interior_gain = assets->routing[i].interior_gain;
            for (int64_t f = 0; f < freq; ++f)
                if (tiger) scores[f] += std::log(std::max(1e-6F, 1 + (hard[f] ? boundary_gain : interior_gain) * probs[f]));
            for (int64_t s = 0; s < region.tokens; ++s) {
                float maximum = -INFINITY, sum = 0;
                for (int64_t f = 0; f < freq; ++f) if (ids[f] == s) maximum = std::max(maximum, scores[f]);
                for (int64_t f = 0; f < freq; ++f) if (ids[f] == s) { const auto e = std::exp(scores[f] - maximum); pool[s * freq + f] = e; sum += e; }
                for (int64_t f = 0; f < freq; ++f) pool[s * freq + f] /= std::max(sum, 1e-8F);
            }
            std::vector<float> smooth(static_cast<size_t>(region.slots * region.slots), 0);
            smooth[0] = 1;
            for (int64_t s = 1; s < region.tokens; ++s) {
                for (int64_t k = 0; k < s; ++k) smooth[s * region.slots + k] = (1 - confidence[s]) * smooth[(s - 1) * region.slots + k];
                smooth[s * region.slots + s] = confidence[s];
            }
            for (int64_t f = 0; f < freq; ++f)
                std::copy_n(smooth.begin() + ids[f] * region.slots, region.slots, expand.begin() + f * region.slots);
            core::write_tensor_f32(separation->pooling[i], pool);
            core::write_tensor_f32(separation->expansion[i], expand);
            for (int64_t s = 0; s < region.slots; ++s) token_mask.push_back(s < region.tokens ? 1 : 0);
        }
        core::write_tensor_f32(separation->token_mask, token_mask);
        debug::timing_log_scalar("dbs.boundaries_ms", debug::elapsed_ms(phase_start));
        phase_start = std::chrono::steady_clock::now();
        separation->owner.compute();
        std::vector<float> estimated(spec.values.size() * 3);
        for (size_t i = 0; i < c.regions.size(); ++i) {
            const auto & r = c.regions[i];
            const auto values = core::read_tensor_f32(separation->estimates[i]);
            const auto region_elements = static_cast<size_t>((r.end - r.start) * time * 2);
            for (size_t stem = 0; stem < 3; ++stem)
                std::copy_n(values.begin() + stem * region_elements, region_elements,
                    estimated.begin() + stem * spec.values.size() + static_cast<size_t>(r.start * time * 2));
        }
        debug::timing_log_scalar("dbs.separation_ms", debug::elapsed_ms(phase_start));
        phase_start = std::chrono::steady_clock::now();
        auto output = audio::ISTFT{}.compute(estimated, assets->window, 3, 1025, time,
            static_cast<int64_t>(mono.size()), stft_config, static_cast<size_t>(execution.config().threads)).values;
        debug::timing_log_scalar("dbs.istft_ms", debug::elapsed_ms(phase_start));
        return output;
    }
    std::vector<float> boundaries(size_t index, int64_t time, const std::vector<float> & vectors,
                                  const std::vector<float> & energy, const std::vector<float> & magnitude,
                                  const std::vector<float> & phase) const;
};
std::vector<float> Runtime::Impl::boundaries(size_t index, int64_t time, const std::vector<float> & vectors,
    const std::vector<float> & energy, const std::vector<float> & magnitude, const std::vector<float> & phase) const {
    const auto & c = assets->config;
    const bool tiger = c.backbone == Backbone::Tiger;
    const auto freq = c.regions[index].end - c.regions[index].start;
    const auto & params = assets->routing[index];
    const auto & bias = params.bias;
    const float temperature = params.temperature;
    const float alpha = params.alpha, beta = params.beta;
    const float gamma = params.gamma, residual = params.residual;
    const float strength = assets->energy_strength;
    std::vector<float> means(static_cast<size_t>(freq)), norms(means.size()), result(means.size());
    if (tiger) {
        #pragma omp parallel for if(freq * time >= 4096)
        for (int64_t f = 0; f < freq; ++f) {
            float sum = 0;
            for (int64_t t = 0; t < time; ++t) sum += magnitude[f * time + t] + 1e-6F;
            means[f] = sum / time;
            float square = 0;
            for (int64_t t = 0; t < time; ++t) { const auto delta = magnitude[f * time + t] + 1e-6F - means[f]; square += delta * delta; }
            norms[f] = std::max(std::sqrt(square), 1e-12F);
        }
    }
    result[0] = sigmoid(10.0F);
    #pragma omp parallel for if(freq * time >= 4096)
    for (int64_t f = 1; f < freq; ++f) {
        float similarity = 0, delta = 0;
        for (int64_t d = 0; d < c.dim; ++d)
            similarity += vectors[f * 2 * c.dim + d] * vectors[(f - 1) * 2 * c.dim + c.dim + d];
        for (int d = 0; d < 3; ++d) delta += std::abs(energy[f * 3 + d] - energy[(f - 1) * 3 + d]);
        delta /= 3;
        float score = 0.5F * (1 - similarity);
        if (!tiger) {
            score += c.energy_delta_bias * std::tanh(delta);
            result[f] = sigmoid(temperature * (score - 0.5F) + bias[f]);
            continue;
        }
        if (c.regions[index].energy) score = std::min(1.0F, score * (1 + strength * sigmoid(delta)));
        float corr = 0, phase_sum = 0, phase_square = 0;
        for (int64_t t = 0; t < time; ++t) {
            corr += (magnitude[f * time + t] + 1e-6F - means[f]) / norms[f] *
                    (magnitude[(f - 1) * time + t] + 1e-6F - means[f - 1]) / norms[f - 1];
            const auto difference = phase[f * time + t] - phase[(f - 1) * time + t];
            const auto wrapped = std::atan2(std::sin(difference), std::cos(difference));
            phase_sum += wrapped;
            phase_square += wrapped * wrapped;
        }
        const float phase_std = std::sqrt(std::max(0.0F, (phase_square - phase_sum * phase_sum / time) / (time - 1)));
        const float peak = std::max(0.0F, 2 * means[f] - means[f - 1] - means[std::min(f + 1, freq - 1)]);
        result[f] = sigmoid(alpha * (1 - corr) + beta * phase_std + gamma * peak + residual * score + bias[f]);
    }
    return result;
}
Runtime::Runtime(std::shared_ptr<const Assets> assets, core::ExecutionContext & execution, bool cudnn_lstm)
    : impl_(std::make_unique<Impl>(std::move(assets), execution, cudnn_lstm)) {}
Runtime::~Runtime() = default;
std::vector<float> Runtime::separate(const std::vector<float> & mono) { return impl_->infer(mono); }
}
