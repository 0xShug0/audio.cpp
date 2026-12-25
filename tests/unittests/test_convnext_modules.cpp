#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/convnext_modules.h"
#include "engine/framework/modules/streaming_conv_modules.h"
#include "test_assert.h"

#include <chrono>
#include <cmath>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

using namespace engine;

void check_pointwise(modules::Conv1dLayout layout, modules::PointwiseConv1dImpl impl, bool squeezed, bool bias) {
    constexpr int frames = 7, channels = 2, out = 3;
    const bool last = layout == modules::Conv1dLayout::ChannelsLast;
    core::ExecutionContext execution({core::BackendType::Cpu, 0, 2});
    core::PreparedGraph graph(execution, {"test.pointwise", 1024 * 1024, 128});
    auto &ctx = graph.build_context();
    using Shape = core::TensorShape;
    auto x = core::make_tensor(ctx, GGML_TYPE_F32,
        last ? Shape::from_dims({1, frames, channels}) : Shape::from_dims({1, channels, frames}));
    auto w = core::make_tensor(ctx, GGML_TYPE_F32,
        squeezed ? Shape::from_dims({out, channels}) : Shape::from_dims({out, channels, 1}));
    ggml_set_input(x.tensor);
    ggml_set_input(w.tensor);
    modules::PointwiseConv1dWeights weights{w, std::nullopt};
    if (bias) {
        weights.bias = core::make_tensor(ctx, GGML_TYPE_F32, Shape::from_dims({out}));
        ggml_set_input(weights.bias->tensor);
    }
    auto y = modules::PointwiseConv1dModule({channels, out, bias, impl, layout}).build(ctx, x, weights);
    y = core::ensure_backend_addressable_layout(ctx, y);
    ggml_set_output(y.tensor);
    ggml_build_forward_expand(graph.graph(), y.tensor);
    if (last && impl == modules::PointwiseConv1dImpl::Linear) {
        for (int i = 0; i < ggml_graph_n_nodes(graph.graph()); ++i) {
            const auto op = ggml_graph_node(graph.graph(), i)->op;
            test::require(op != GGML_OP_IM2COL && op != GGML_OP_PERMUTE && op != GGML_OP_CONT,
                          "channels-last projection must not lower to convolution or copy activations");
        }
    }
    graph.allocate();
    std::vector<float> input(frames * channels);
    for (int t = 0; t < frames; ++t) {
        input[last ? 2 * t : t] = float(t);
        input[last ? 2 * t + 1 : frames + t] = float(2 * t - 1);
    }
    core::write_tensor_f32(x, input);
    core::write_tensor_f32(w, {1, 0, 0, 1, 1, -1});
    if (bias) core::write_tensor_f32(*weights.bias, {1, 2, 3});
    graph.compute();
    auto actual = core::read_tensor_f32(y.tensor);
    for (int t = 0; t < frames; ++t) {
        const int expected[] = {t, 2 * t - 1, 1 - t};
        for (int c = 0; c < out; ++c)
            test::require(actual[last ? t * out + c : c * frames + t] == expected[c] + (bias ? c + 1 : 0),
                          "pointwise channel projection");
    }
}

void check_single_frame_pointwise() {
    core::ExecutionContext execution({core::BackendType::Cpu, 0, 2});
    core::PreparedGraph graph(execution, {"test.pointwise.single_frame", 1024 * 1024, 128});
    auto &ctx = graph.build_context();
    const auto x = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({1, 1, 64}));
    const auto w = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({32, 64, 1}));
    ggml_set_input(x.tensor);
    ggml_set_input(w.tensor);
    const modules::PointwiseConv1dModule conv({64, 32, false, modules::PointwiseConv1dImpl::Conv1d,
                                               modules::Conv1dLayout::ChannelsLast});
    const auto y = conv.build(ctx, x, {w, std::nullopt});
    ggml_set_output(y.tensor);
    ggml_build_forward_expand(graph.graph(), y.tensor);
    graph.allocate();

    std::vector<float> input(64), kernel(32 * 64), expected(32);
    for (int i = 0; i < 64; ++i) input[i] = float(i);
    for (int c = 0; c < 32; ++c) {
        kernel[c * 64 + c] = 1;
        kernel[c * 64 + 63 - c] = -1;
        expected[c] = input[c] - input[63 - c];
    }
    core::write_tensor_f32(x, input);
    core::write_tensor_f32(w, kernel);
    graph.compute();
    test::require(core::read_tensor_f32(y.tensor) == expected, "single-frame channels-last convolution");
}

void check(bool grn, modules::ConvNeXtActivation activation = modules::ConvNeXtActivation::Gelu) {
    constexpr int batches = 2, frames = 5, channels = 2, hidden = 3;
    const std::vector<float> dw{.1f, .4f, -.1f, -.2f, .5f, .3f}, db{.05f, -.02f};
    const std::vector<float> nw{1.1f, .8f}, nb{.01f, -.03f};
    const std::vector<float> up{.2f, -.1f, .3f, .4f, -.2f, .25f}, ub{.05f, .1f, -.08f};
    const std::vector<float> down{.2f, .3f, -.4f, -.3f, .1f, .2f}, ob{.02f, -.01f};
    const std::vector<float> scale{.7f, .4f}, gamma{.2f, -.1f, .3f}, beta{.01f, -.02f, .05f};
    core::ExecutionContext execution({core::BackendType::Cpu, 0, 8});
    core::PreparedGraph graph(execution, {"test.convnext", 2 * 1024 * 1024, 512});
    auto &ctx = graph.build_context();
    std::vector<std::pair<core::TensorValue, std::vector<float>>> constants;
    const auto tensor = [&](core::TensorShape shape, const std::vector<float> &data) {
        auto value = core::make_tensor(ctx, GGML_TYPE_F32, shape);
        ggml_set_input(value.tensor);
        ggml_set_output(value.tensor);
        constants.emplace_back(value, data);
        return value;
    };
    auto input = core::make_tensor(ctx, GGML_TYPE_F32,
        core::TensorShape::from_dims({batches, frames, channels}));
    ggml_set_input(input.tensor);
    ggml_set_output(input.tensor);
    modules::ConvNeXt1dWeights weights;
    weights.depthwise = {tensor(core::TensorShape::from_dims({channels, 1, 3}), dw),
                         tensor(core::TensorShape::from_dims({channels}), db)};
    weights.norm = {tensor(core::TensorShape::from_dims({channels}), nw),
                    tensor(core::TensorShape::from_dims({channels}), nb)};
    weights.expansion = {tensor(core::TensorShape::from_dims({hidden, channels}), up),
                         tensor(core::TensorShape::from_dims({hidden}), ub)};
    weights.projection = {tensor(core::TensorShape::from_dims({channels, hidden}), down),
                          tensor(core::TensorShape::from_dims({channels}), ob)};
    if (grn) {
        weights.response_gamma = tensor(core::TensorShape::from_dims({hidden}), gamma);
        weights.response_beta = tensor(core::TensorShape::from_dims({hidden}), beta);
    } else {
        weights.gamma = tensor(core::TensorShape::from_dims({channels}), scale);
    }
    const auto output = modules::build_convnext1d(ctx, input, weights, false, activation);
    ggml_set_output(output.tensor);
    ggml_build_forward_expand(graph.graph(), output.tensor);
    graph.allocate();
    for (const auto &entry : constants) core::write_tensor_f32(entry.first, entry.second);
    for (int pass = 0; pass < 2; ++pass) {
        std::vector<float> x(batches * frames * channels);
        for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(float(i) * .37f + pass);
        core::write_tensor_f32(input, x);
        graph.compute();
        const auto actual = core::read_tensor_f32(output.tensor);
        for (int b = 0; b < batches; ++b) {
            double expanded[frames][hidden]{};
            for (int t = 0; t < frames; ++t) {
                double row[channels]{};
                for (int c = 0; c < channels; ++c) {
                    row[c] = db[c];
                    for (int k = 0; k < 3; ++k) {
                        const int position = t + k - 1;
                        if (position >= 0 && position < frames)
                            row[c] += x[(b * frames + position) * channels + c] * double(dw[c * 3 + k]);
                    }
                }
                const double mean = (row[0] + row[1]) / channels;
                const double variance = ((row[0] - mean) * (row[0] - mean) +
                    (row[1] - mean) * (row[1] - mean)) / channels;
                for (int c = 0; c < channels; ++c)
                    row[c] = (row[c] - mean) / std::sqrt(variance + 1e-6) * nw[c] + nb[c];
                for (int h = 0; h < hidden; ++h) {
                    double value = ub[h];
                    for (int c = 0; c < channels; ++c) value += row[c] * up[h * channels + c];
                    expanded[t][h] = activation == modules::ConvNeXtActivation::Silu
                        ? value / (1 + std::exp(-value)) : .5 * value * (1 + std::erf(value / std::sqrt(2.)));
                }
            }
            double response[hidden]{}, mean_response = 0;
            if (grn) {
                for (int h = 0; h < hidden; ++h) {
                    for (int t = 0; t < frames; ++t) response[h] += expanded[t][h] * expanded[t][h];
                    response[h] = std::sqrt(response[h]);
                    mean_response += response[h] / hidden;
                }
            }
            for (int t = 0; t < frames; ++t) for (int c = 0; c < channels; ++c) {
                double value = ob[c];
                for (int h = 0; h < hidden; ++h) {
                    double feature = expanded[t][h];
                    if (grn) feature += gamma[h] * feature * response[h] / (mean_response + 1e-6) + beta[h];
                    value += feature * down[c * hidden + h];
                }
                const auto index = (b * frames + t) * channels + c;
                const double expected = x[index] + value * (grn ? 1 : scale[c]);
                test::require_close(actual[index], float(expected), 3e-6f,
                    grn ? "ConvNeXtV2 independent scalar reference" : "ConvNeXt default independent scalar reference");
            }
        }
    }
}

int main(int argc, char **argv) {
    if (argc != 3 || std::string(argv[1]) != "--log") return 2;
    debug::configure_logging({true, argv[2]});
    const auto started = std::chrono::steady_clock::now();
    try {
        for (auto layout : {modules::Conv1dLayout::ChannelsFirst, modules::Conv1dLayout::ChannelsLast}) {
            check_pointwise(layout, modules::PointwiseConv1dImpl::Conv1d, false, true);
            check_pointwise(layout, modules::PointwiseConv1dImpl::Linear, false, true);
            check_pointwise(layout, modules::PointwiseConv1dImpl::Linear, true, false);
        }
        check_single_frame_pointwise();
        check(false);
        check(true);
        check(true, modules::ConvNeXtActivation::Silu);
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started));
        std::cout << "convnext_modules: PASS\n";
        return 0;
    } catch (const std::exception &error) {
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started));
        std::cerr << error.what() << '\n';
        return 1;
    }
}
