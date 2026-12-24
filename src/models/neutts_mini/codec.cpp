#include "engine/models/neutts_mini/codec.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/attention/scaled_dot_product_attention.h"
#include "engine/framework/modules/positional_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/runtime/errors.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace engine::models::neutts_mini {

namespace {

// Reference projections accumulate in double, including the affine correction.
template <size_t In, size_t Out>
void project(const std::vector<float> & matrix, const std::array<double, In> & input,
             std::array<double, Out> & output) {
    for (size_t j = 0; j < Out; ++j)
        output[j] = std::inner_product(input.begin(), input.end(), matrix.data() + j * In, 0.0);
}

} // namespace

std::vector<float> FrameSpace::encode(const std::vector<float> & voice) const {
    if (voice.size() % 512)
        throw std::invalid_argument("Incomplete Mini 1 voice frame");
    std::vector<float> result(voice.size() / 512 * 96);
    std::array<double, 512> centered;
    std::array<double, 96> projected;
    for (size_t i = 0; i < voice.size() / 512; ++i) {
        for (size_t j = 0; j < 512; ++j)
            centered[j] = voice[i * 512 + j] - mean_[j];
        project(down_, centered, projected);
        for (size_t j = 0; j < 96; ++j)
            result[i * 96 + j] = static_cast<float>(projected[j]) / scale_;
    }
    return result;
}

std::vector<float> FrameSpace::decode(const std::vector<float> & generated) const {
    if (generated.size() % 96)
        throw std::invalid_argument("Incomplete Mini 1 generated frame");
    std::vector<float> result(generated.size() / 96 * 512);
    std::array<double, 96> x;
    std::array<double, 512> y;
    for (size_t i = 0; i < generated.size() / 96; ++i) {
        auto * frame = result.data() + i * 512;
        // Keep upstream's intermediate float rounding for unfused frame decoding.
        // The production decoder uses the folded affine projection instead.
        for (size_t j = 0; j < 96; ++j)
            x[j] = generated[i * 96 + j] * scale_;
        project(up_, x, y);
        for (size_t j = 0; j < 512; ++j) {
            frame[j] = mean_[j] + static_cast<float>(y[j]);
            y[j] = frame[j] - mean_[j];
        }
        project(down_, y, x);
        for (size_t j = 0; j < 96; ++j) {
            const double value = static_cast<float>(x[j]);
            x[j] = gain_[j] * value + offset_[j] - value;
        }
        project(up_, x, y);
        for (size_t j = 0; j < 512; ++j)
            frame[j] = static_cast<float>(frame[j] + y[j]);
    }
    return result;
}

std::vector<float> prepare_reference(const std::vector<float> & samples) {
    if (samples.size() < 1920 || samples.size() > 24000 * 20)
        throw runtime::InvalidRequestError("NeuTTS Mini reference must be between 80 ms and 20 seconds");
    // Zero-phase fourth-order Butterworth at 80 Hz, with odd reflection at the edges.
    constexpr size_t pad = 15;
    std::vector<double> signal(samples.size() + 2 * pad);
    std::copy(samples.begin(), samples.end(), signal.begin() + pad);
    for (size_t j = 1; j <= pad; ++j) {
        signal[pad - j] = 2. * samples.front() - samples[j];
        signal[pad + samples.size() - 1 + j] = 2. * samples.back() - samples[samples.size() - 1 - j];
    }
    const double k = std::tan(std::acos(-1.) * 80 / 24000);
    for (int pass = 0; pass < 2; ++pass) {
        for (double damping : {1.8477590650225735, 0.7653668647301796}) {
            const double gain = 1 / (1 + k * damping + k * k);
            const double a = 2 * (k * k - 1) * gain, b = (1 - k * damping + k * k) * gain;
            double x1 = signal.front(), x2 = x1, y1 = 0, y2 = 0;
            for (double & sample : signal) {
                const double y = gain * (sample - 2 * x1 + x2) - a * y1 - b * y2;
                x2 = x1;
                x1 = sample;
                y2 = y1;
                y1 = y;
                sample = y;
            }
        }
        std::reverse(signal.begin(), signal.end());
    }
    const auto begin = signal.begin() + pad, end = signal.end() - pad;
    const double rms = std::sqrt(std::inner_product(begin, end, begin, 0.) / samples.size());
    if (!(rms > 1e-9))
        throw runtime::InvalidRequestError("NeuTTS Mini reference is silent");
    const auto bounds = std::minmax_element(begin, end);
    const double scale = std::min(std::pow(10., -25. / 20) / rms, .97 / std::max(-*bounds.first, *bounds.second));
    std::vector<float> result(samples.size());
    std::transform(begin, end, result.begin(), [&](double x) { return float(x * scale); });
    return result;
}

using core::TensorShape;
using core::TensorValue;

VoiceEncoder::VoiceEncoder(const core::ExecutionContext & execution, const assets::TensorSource & source)
    : weights_(execution, source), graph_(execution, {"neutts_mini.encoder", 8 << 20, 4096}) {}

void VoiceEncoder::prepare(int64_t frames) {
    // Padding to a previous reference's length changes the encoder boundary.
    if (prepared_frames_ == frames)
        return;
    graph_.reset();
    prepared_frames_ = 0;
    auto & ctx = graph_.build_context();
    ctx.elide_identity_reshapes = true;

    const auto steps = 2 * frames;
    input_ = core::make_tensor(ctx, GGML_TYPE_F32, TensorShape::from_dims({frames * 1920, 1}));
    positions_ = core::make_tensor(ctx, GGML_TYPE_I32, TensorShape::from_dims({steps}));
    mask_ = core::make_tensor(ctx, GGML_TYPE_F32, TensorShape::from_dims({1, 1, steps, steps}));
    for (auto t : {input_, positions_, mask_})
        ggml_set_input(t.tensor);

    // Overlapping, time-major windows are already in projection order.
    auto project = [&](TensorValue x, const modules::LinearWeights & w, int stride, bool replicate = false) {
        const auto width = x.shape.last_dim();
        const auto length = x.shape.at(0);
        const auto taps = w.weight.shape.last_dim();
        const auto padding = taps / width - stride;
        if (replicate) {
            auto first = modules::SliceModule({0, 0, 1}).build(ctx, x);
            x = modules::ConcatModule({0}).build(ctx, first, modules::ConcatModule({0}).build(ctx, first, x));
        } else if (padding) {
            auto image = core::reshape_tensor(ctx, x, TensorShape::from_dims({1, 1, 1, length * width}));
            x = modules::Pad2dModule({padding * width, 0, 0, 0}).build(ctx, image);
        }
        // Slice whole stride blocks. A raw overlapping ggml view would advertise
        // more elements than its backing tensor on the vendored backend.
        const auto rows = length / stride;
        const auto block = width * stride;
        const auto blocks = core::reshape_tensor(ctx, x, TensorShape::from_dims({rows + padding / stride, block}));
        auto data = modules::SliceModule({0, 0, rows}).build(ctx, blocks);
        for (int i = 1; i < taps / block; ++i) {
            auto next = modules::SliceModule({0, i, rows}).build(ctx, blocks);
            data = modules::ConcatModule({1}).build(ctx, data, next);
        }
        return modules::LinearModule({taps, w.weight.shape.at(0), w.bias.has_value(), GGML_PREC_F32})
            .build(ctx, core::ensure_backend_addressable_layout(ctx, data), w);
    };
    const modules::EluModule elu;
    auto x = project(input_, weights_.input, 1);
    for (const auto & stage : weights_.stages) {
        auto residual = project(elu.build(ctx, x), stage.first, 1);
        residual = project(elu.build(ctx, residual), stage.second, 1);
        x = modules::ResidualAddModule().build(ctx, x, residual);
        x = project(elu.build(ctx, x), stage.down, stage.stride);
    }
    x = project(elu.build(ctx, x), weights_.final, 1);
    x = core::reshape_tensor(ctx, x, TensorShape::from_dims({1, steps, 512}));
    const modules::StreamingTransformerStackModule stack({512, 8, 2048, 8, 1e-5f, false, GGML_PREC_F32, GGML_PREC_F32});
    x = stack.build(ctx, x, positions_, weights_.transformer, std::nullopt, mask_).output;
    x = core::reshape_tensor(ctx, x, TensorShape::from_dims({steps, 512}));
    output_ = project(x, weights_.downsample, 2, true);
    ggml_set_output(output_.tensor);
    ggml_build_forward_expand(graph_.graph(), output_.tensor);
    graph_.allocate();
    prepared_frames_ = frames;
}

std::vector<float> VoiceEncoder::encode(const std::vector<float> & mono) {
    if (mono.empty())
        throw std::invalid_argument("Empty NeuTTS Mini reference");
    const int64_t frames = (mono.size() + 1919) / 1920;
    prepare(frames);
    auto samples = mono;
    samples.resize(frames * 1920);
    const auto steps = 2 * frames;
    std::vector<int32_t> positions(steps);
    std::iota(positions.begin(), positions.end(), 0);
    std::vector<float> mask(steps * steps, -INFINITY);
    for (int64_t i = 0; i < steps; ++i)
        std::fill(mask.begin() + i * steps + std::max<int64_t>(0, i - 249), mask.begin() + i * steps + i + 1, 0.f);
    core::write_tensor_i32(positions_, positions);
    core::write_tensor_f32(mask_, mask);
    core::write_tensor_f32(input_, samples);
    graph_.compute();
    return core::read_tensor_f32(output_.tensor);
}

core::TensorValue DecoderInput::build(core::ModuleBuildContext & ctx, const core::TensorValue & frames) const {
    auto latent = modules::LinearModule({512, 512, false, GGML_PREC_F32}).build(ctx, frames, projection);
    latent.tensor = ggml_div(ctx.ggml, ggml_sub(ctx.ggml, latent.tensor, mean.tensor), stddev.tensor);
    return latent;
}

Decoder::Decoder(const core::ExecutionContext & execution, const assets::TensorSource & source, const FrameSpace & space)
    : weights_(execution, source, space), graph_(execution, {"mini.decoder", 16 << 20, 4096, 1 << 20}) {
    for (size_t i = 0; i < plans_.size(); ++i) {
        plans_[i].id = i == 0 ? 0 : graph_.add_graph("frames_" + std::to_string(1 << i));
        build(plans_[i], 1 << i, false);
        generated_plans_[i].id = graph_.add_graph("generated_" + std::to_string(1 << i));
        build(generated_plans_[i], 1 << i, true);
    }
    graph_.allocate_persistent();
    graph_.allocate();
    graph_.clear_persistent();
}

void Decoder::build(Plan & plan, int count, bool generated) {
    auto & ctx = graph_.build_context();
    ctx.elide_identity_reshapes = true;
    size_t history_index = 0;
    auto history = [&](TensorValue x, int64_t length) {
        const auto index = history_index++;
        if (index == state_.size()) {
            state_.push_back(core::make_tensor(graph_.persistent_build_context(), GGML_TYPE_F32,
                                              TensorShape::from_dims({length, x.shape.last_dim()})));
            ggml_set_input(state_.back().tensor);
        }
        auto all = modules::ConcatModule({0}).build(ctx, state_[index], x);
        auto update = modules::SliceModule({0, x.shape.at(0), length}).build(ctx, all);
        // Copy once its concatenation is ready. Deferring every copy until
        // the waveform is finished keeps all backing activations live.
        ggml_build_forward_expand(graph_.graph(plan.id), ggml_cpy(ctx.ggml, update.tensor, state_[index].tensor));
        return all;
    };
    auto & [id, input, output, positions, mask] = plan;
    const int length = 2 * count;
    auto * g = ctx.ggml;
    input = core::make_tensor(ctx, GGML_TYPE_F32, TensorShape::from_dims({count, generated ? 96 : 512}));
    positions = core::make_tensor(ctx, GGML_TYPE_I32, TensorShape::from_dims({length}));
    mask = core::make_tensor(ctx, GGML_TYPE_F32, TensorShape::from_dims({1, 1, length, 95 + length}));
    for (auto t : {input, positions, mask})
        ggml_set_input(t.tensor);
    auto x = generated ? modules::LinearModule({96, 512, true, GGML_PREC_F32})
        .build(ctx, input, weights_.generated_input) :
        modules::LinearModule({512, 512, true}).build(ctx, weights_.latent.build(ctx, input), weights_.input);
    auto values = ggml_reshape_3d(g, x.tensor, 512, 1, count);
    auto filters = ggml_repeat_4d(g, weights_.up.tensor, 512, 4, count, 1);
    auto expanded = core::wrap_tensor(ggml_reshape_2d(g, ggml_mul(g, filters, values), 2048, count),
                                      TensorShape::from_dims({count, 2048}), GGML_TYPE_F32);
    auto first = modules::SliceModule({1, 0, 1024}).build(ctx, expanded);
    auto tail = modules::SliceModule({1, 1024, 1024}).build(ctx, expanded);
    auto prior = modules::SliceModule({0, 0, count}).build(ctx, history(tail, 1));
    x = core::wrap_tensor(
        ggml_add(g, ggml_reshape_2d(g, ggml_add(g, first.tensor, prior.tensor), 512, length), weights_.bias.tensor),
        TensorShape::from_dims({length, 512}), GGML_TYPE_F32);

    const modules::RMSNormModule norm({512, 1e-6f, true, false});
    const modules::RoPEModule rope({64, GGML_ROPE_TYPE_NEOX});
    const modules::TransposeModule heads({{0, 2, 1, 3}, 4});
    for (const auto & layer : weights_.layers) {
        auto h = norm.build(ctx, x, {layer.n1, std::nullopt});
        auto qkv = modules::LinearModule({512, 1536, false}).build(ctx, h, layer.qkv);
        auto part = [&](int offset) {
            auto slice = modules::SliceModule({1, offset, 512}).build(ctx, qkv);
            return core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, slice),
                                        TensorShape::from_dims({1, length, 8, 64}));
        };
        auto q = heads.build(ctx, rope.build(ctx, part(0), positions));
        auto cached = [&](TensorValue values) {
            auto all = history(core::reshape_tensor(ctx, values, TensorShape::from_dims({length, 512})), 95);
            return heads.build(ctx,
                               core::reshape_tensor(ctx, all, TensorShape::from_dims({1, 95 + length, 8, 64})));
        };
        auto k = cached(rope.build(ctx, part(512), positions));
        auto v = cached(part(1024));
        auto a = modules::ScaledDotProductAttentionModule({64}).build(ctx, q, k, v, mask);
        a = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, a), x.shape);
        a = modules::LinearModule({512, 512, false}).build(ctx, a, layer.output);
        x.tensor = ggml_add(g, x.tensor, ggml_mul(g, a.tensor, layer.ls1.tensor));
        h = norm.build(ctx, x, {layer.n2, std::nullopt});
        h = modules::GatedFeedForwardModule({512, 1280, false, modules::GatedFeedForwardActivation::Silu})
                .build(ctx, h, layer.ffn);
        x.tensor = ggml_add(g, x.tensor, ggml_mul(g, h.tensor, layer.ls2.tensor));
    }
    x = norm.build(ctx, x, {weights_.norm, std::nullopt});
    // Mini's convolution kernels are stored tap-major [kernel, out, in].
    // Each tap reads the same causal history at its own dilation offset.
    auto convolve = [&](TensorValue signal, const modules::Conv1dWeights & kernel, int dilation) {
        const auto & w = kernel.weight;
        const auto & shape = w.shape;
        const auto taps = shape.at(0), channels = shape.at(1), width = shape.at(2);
        const auto steps = signal.shape.at(0);
        auto padded = history(signal, (taps - 1) * dilation);
        TensorValue sum;
        for (int j = 0; j < taps; ++j) {
            auto tap =
                core::wrap_tensor(ggml_view_2d(g, w.tensor, width, channels, w.tensor->nb[1], j * w.tensor->nb[2]),
                                  TensorShape::from_dims({channels, width}), GGML_TYPE_F32);
            auto chunk = modules::SliceModule({0, j * dilation, steps}).build(ctx, padded);
            bool accumulate = false;
#if defined(__x86_64__) || defined(_M_X64)
            accumulate = j > 0 && graph_.execution().backend_type() == core::BackendType::Cpu &&
                graph_.execution().config().impl == "optimized_v1" && width <= 256 && width % 16 == 0 &&
                channels % 16 == 0 && steps >= 32;
#endif
            if (accumulate) {
                sum.tensor = ggml_mul_mat_acc(g, tap.tensor, chunk.tensor, sum.tensor);
            } else {
                auto y = modules::LinearModule({width, channels, false, GGML_PREC_F32})
                    .build(ctx, chunk, {tap, std::nullopt});
                if (j == 0) sum = y;
                else sum.tensor = ggml_add(g, sum.tensor, y.tensor);
            }
        }
        sum.tensor = ggml_add(g, sum.tensor, kernel.bias->tensor);
        return sum;
    };
    auto snake = [&](TensorValue signal, const modules::Snake1dWeights & act) {
        const auto width = signal.shape.last_dim();
        auto flat = core::reshape_tensor(ctx, signal, TensorShape::from_dims({signal.shape.at(0), width, 1}));
        auto activated = modules::Snake1dModule({width}).build(ctx, flat, act);
        return core::reshape_tensor(ctx, activated, signal.shape);
    };
    x = convolve(x, weights_.initial, 1);
    for (const auto & stage : weights_.stages) {
        const auto steps = x.shape.at(0), width = x.shape.last_dim(), channels = width / 2;
        const auto block = channels * stage.stride;
        auto z = modules::LinearModule({width, 2 * block, false, GGML_PREC_F32})
                     .build(ctx, snake(x, stage.activation), stage.projection);
        auto left = modules::SliceModule({1, 0, block}).build(ctx, z);
        auto right = modules::SliceModule({1, block, block}).build(ctx, z);
        auto shifted = modules::SliceModule({0, 0, steps}).build(ctx, history(right, 1));
        auto joined = ggml_add(g, left.tensor, shifted.tensor);
        auto samples = steps * stage.stride;
        x = core::wrap_tensor(ggml_add(g, ggml_reshape_2d(g, joined, channels, samples), stage.bias.tensor),
                              TensorShape::from_dims({samples, channels}), GGML_TYPE_F32);
        for (int j = 0, dilation = 1; j < 3; ++j, dilation *= 3) {
            const auto & r = stage.residuals[j];
            auto h = convolve(snake(x, r.first), r.temporal, dilation);
            h = modules::LinearModule({channels / 2, channels, true, GGML_PREC_F32})
                    .build(ctx, snake(h, r.second), r.pointwise);
            x.tensor = ggml_add(g, x.tensor, h.tensor);
        }
    }
    x = convolve(snake(x, weights_.activation), weights_.final, 1);
    x.tensor = ggml_tanh(g, x.tensor);
    output = x;
    ggml_set_output(output.tensor);
    ggml_build_forward_expand(graph_.graph(id), output.tensor);
}

void Decoder::reset() {
    position_ = 0;
    graph_.clear_persistent();
}

void Decoder::prime(const std::vector<float> & frames, History & history) {
    // Restore only the reference state, never the preceding generated speech.
    if (!history.empty()) {
        for (size_t i = 0; i < state_.size(); ++i)
            core::write_tensor_f32(state_[i], history[i]);
        position_ = static_cast<int32_t>(2 * (frames.size() / 512));
        return;
    }
    reset();
    decode(frames.data(), nullptr, frames.size() / 512);
    history.resize(state_.size());
    for (size_t i = 0; i < state_.size(); ++i)
        core::read_tensor_f32_into(state_[i].tensor, history[i]);
}

void Decoder::decode(const float * frame, float * audio, int count) { decode(frame, audio, count, false); }
void Decoder::decode_generated(const float * frame, float * audio, int count) { decode(frame, audio, count, true); }

void Decoder::decode(const float * frame, float * audio, int count, bool generated) {
    const auto & entries = generated ? generated_plans_ : plans_;
    const int width = generated ? 96 : 512;
    while (count > 0) {
        size_t index = 0;
        while (index + 1 < entries.size() && (1 << (index + 1)) <= count) ++index;
        const int n = 1 << index;
        const auto & plan = entries[index];
        const int length = 2 * n, context = 95 + length;
        std::array<int32_t, 2 * block_frames> pos;
        std::array<float, 2 * block_frames *(95 + 2 * block_frames)> mask;
        for (int i = 0; i < length; ++i) {
            pos[i] = position_ + i;
            for (int j = 0; j < context; ++j)
                mask[i * context + j] = j >= 95 - position_ && j >= i && j <= i + 95 ? 0.f : -INFINITY;
        }
        core::write_tensor_i32(plan.positions, pos.data(), length);
        core::write_tensor_f32(plan.mask, mask.data(), length * context);
        core::write_tensor_f32(plan.input, frame, width * n);
        graph_.compute(plan.id);
        position_ += length;
        if (audio) {
            ggml_backend_tensor_get(plan.output.tensor, audio, 0, ggml_nbytes(plan.output.tensor));
            audio += 1920 * n;
        }
        count -= n;
        frame += width * n;
    }
}

} // namespace engine::models::neutts_mini
