// The TinyASR encoder kernels against the ggml nodes they replace; no checkpoint needed.

#include "../../src/community_models/tinyasr/encoder_kernels.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/zipformer_modules.h"

#include <ggml-backend.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace core = engine::core;
namespace kernels = engine::community_models::tinyasr::kernels;
namespace modules = engine::modules;

namespace {

constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
constexpr float kInfinity = std::numeric_limits<float>::infinity();

void check(bool condition, const std::string & what) {
    if (!condition) throw std::runtime_error("TinyASR encoder kernel mismatch: " + what);
}

std::vector<float> random_values(int64_t count, float scale, uint32_t seed) {
    std::mt19937 generator(seed);
    std::normal_distribution<float> normal(0.0F, scale);
    std::vector<float> values(static_cast<size_t>(count));
    for (auto & value : values) value = normal(generator);
    return values;
}

// Same bits; the sign and payload of a NaN do not matter.
bool same(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0 && !(std::isnan(a[i]) && std::isnan(b[i]))) return false;
    }
    return true;
}

// Inputs with their values, and a graph built from them.
struct Case {
    std::vector<std::pair<core::TensorShape, std::vector<float>>> inputs;
    std::function<core::TensorValue(core::ModuleBuildContext &, const std::vector<core::TensorValue> &)> build;
};

std::vector<float> compute(const Case & test, int threads, const std::string & impl) {
    core::ExecutionContext execution({core::BackendType::Cpu, 0, threads, impl});
    core::PreparedGraph graph(execution, {"tinyasr.kernels", 1024 * 1024, 256});
    std::vector<core::TensorValue> inputs;
    for (const auto & input : test.inputs) {
        inputs.push_back(core::make_tensor(graph.build_context(), GGML_TYPE_F32, input.first));
        ggml_set_input(inputs.back().tensor);
    }
    const auto output = test.build(graph.build_context(), inputs);
    ggml_set_output(output.tensor);
    ggml_build_forward_expand(graph.graph(), output.tensor);
    graph.allocate();
    for (size_t i = 0; i < inputs.size(); ++i) {
        if (inputs[i].tensor->buffer == nullptr) continue;  // not used by this graph
        ggml_backend_tensor_set(inputs[i].tensor, test.inputs[i].second.data(), 0,
                                test.inputs[i].second.size() * sizeof(float));
    }
    graph.compute();
    std::vector<float> values(static_cast<size_t>(ggml_nelements(output.tensor)));
    ggml_backend_tensor_get(output.tensor, values.data(), 0, values.size() * sizeof(float));
    return values;
}

// Equal up to a relative error, NaN and infinity at the same places.
bool close(const std::vector<float> & a, const std::vector<float> & b, float tolerance) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            if (!(a[i] == b[i] || (std::isnan(a[i]) && std::isnan(b[i])))) return false;
        } else if (std::abs(a[i] - b[i]) > tolerance * std::max(1.0F, std::abs(b[i]))) {
            return false;
        }
    }
    return true;
}

// The kernel gives the bits of the ggml graph, or values close to them if a tolerance is given, and always the same bits
// with every number of threads.
void check_exact(const Case & graph, const Case & kernel, const std::string & name, float tolerance = 0.0F) {
    const auto expected = compute(graph, 1, "");
    const auto actual = compute(kernel, 1, "");
    check(tolerance > 0.0F ? close(actual, expected, tolerance) : same(actual, expected), name);
    for (const int threads : {3, 8}) {
        check(same(compute(kernel, threads, ""), actual), name + " with " + std::to_string(threads) + " threads");
    }
}

// ggml_mean sums in single precision with Apple's Accelerate, the kernel in double.
#ifdef __APPLE__
constexpr float kMeanTolerance = 1e-4F;
#else
constexpr float kMeanTolerance = 0.0F;
#endif

core::TensorShape shape(std::initializer_list<int64_t> dims) {
    return core::TensorShape::from_dims(dims);
}

const std::vector<float> kSpecialValues{0.0F, -0.0F,  kNan, kInfinity, -kInfinity, 1e-42F, -1e-42F, 24.0F,   24.000002F,
                                        21.0F, 21.000002F, 88.0F, 105.0F, -88.0F, -105.0F, 3e38F, -3e38F, 1000.0F};

void test_swoosh() {
    for (const auto kind : {kernels::Swoosh::Left, kernels::Swoosh::Right}) {
        const auto graph = [kind](core::ModuleBuildContext & ctx, const std::vector<core::TensorValue> & in) {
            const auto x = in.size() < 2 ? in[0]
                                         : core::wrap_tensor(ggml_add(ctx.ggml, in[0].tensor, in[1].tensor), in[0].shape,
                                                             GGML_TYPE_F32);
            return kind == kernels::Swoosh::Left ? modules::SwooshLModule().build(ctx, x)
                                                 : modules::SwooshRModule().build(ctx, x);
        };
        const auto kernel = [kind](core::ModuleBuildContext & ctx, const std::vector<core::TensorValue> & in) {
            auto * x = ggml_cont(ctx.ggml, in[0].tensor);
            return core::wrap_tensor(kernels::swoosh(ctx.ggml, x, in.size() < 2 ? nullptr : in[1].tensor, kind,
                                                     kernels::Isa::Exact),
                                     in[0].shape, GGML_TYPE_F32);
        };
        const std::vector<std::pair<int64_t, int64_t>> sizes{{1, 1},   {1, 7},   {5, 8},    {3, 15},    {16, 16},
                                                             {33, 17}, {4, 1000}, {5, 12345}};
        for (const auto & [rows, width] : sizes) {
            auto x = random_values(rows * width, 8.0F, static_cast<uint32_t>(width));
            for (size_t i = 0; i < std::min(x.size(), kSpecialValues.size()); ++i) x[x.size() - 1 - i] = kSpecialValues[i];
            const auto name = "swoosh " + std::to_string(rows) + "x" + std::to_string(width);
            Case a{{{shape({rows, width}), x}}, graph}, b{a.inputs, kernel};
            check_exact(a, b, name);
            a.inputs.emplace_back(shape({width}), random_values(width, 1.0F, 5));
            b.inputs = a.inputs;
            check_exact(a, b, name + " with bias");
        }
    }
}

bool has_avx2() {
    static const bool result = [] {
        try {
            kernels::select("avx2", core::BackendType::Cpu, "default");
            return true;
        } catch (const std::invalid_argument &) {
            std::cout << "avx2: not supported by this CPU or build, not tested\n";
            return false;
        }
    }();
    return result;
}

// The vector version: the error against a reference in double, special values as in the exact version, and the same bits
// for every split between threads and every position in the row.
void test_vector_swoosh() {
    if (!has_avx2()) return;
    constexpr int64_t kCount = (1 << 20) + 13;
    std::vector<float> x(kCount);
    for (int64_t i = 0; i < kCount; ++i) x[static_cast<size_t>(i)] = -40.0F + 80.0F * static_cast<float>(i) / kCount;
    std::copy(kSpecialValues.begin(), kSpecialValues.end(), x.begin());
    for (const auto kind : {kernels::Swoosh::Left, kernels::Swoosh::Right}) {
        const double offset = kind == kernels::Swoosh::Left ? 4.0 : 1.0;
        const double constant = kind == kernels::Swoosh::Left ? -0.035F : -0.313261687F;
        const auto run = [&](const std::vector<float> & values, kernels::Isa isa, int threads) {
            return compute({{{shape({static_cast<int64_t>(values.size())}), values}},
                            [=](core::ModuleBuildContext & ctx, const std::vector<core::TensorValue> & in) {
                                return core::wrap_tensor(kernels::swoosh(ctx.ggml, ggml_cont(ctx.ggml, in[0].tensor),
                                                                         nullptr, kind, isa),
                                                         in[0].shape, GGML_TYPE_F32);
                            }},
                           threads, "");
        };
        const auto exact = run(x, kernels::Isa::Exact, 8);
        const auto y = run(x, kernels::Isa::Avx2, 1);
        for (size_t i = 0; i < x.size(); ++i) {
            if (!std::isfinite(exact[i])) {
                check(std::isnan(exact[i]) ? std::isnan(y[i]) : y[i] == exact[i], "special value");
                continue;
            }
            const double u = static_cast<double>(x[i]) - offset;
            const double expected = std::max(u, 0.0) + std::log1p(std::exp(-std::abs(u))) +
                                    static_cast<double>(x[i]) * static_cast<double>(-0.08F) + constant;
            check(std::abs(y[i] - expected) <= std::ldexp(std::max(1.0, std::abs(expected)), -22),
                  "vector swoosh of " + std::to_string(x[i]));
        }
        for (const int threads : {2, 3, 8}) {
            check(same(run(x, kernels::Isa::Avx2, threads), y), "vector swoosh with threads");
        }
        for (int64_t length = 1; length < 40; ++length) {
            const std::vector<float> part(x.end() - length, x.end());
            check(same(run(part, kernels::Isa::Avx2, 1), {y.end() - length, y.end()}), "tail of the vector swoosh");
        }
    }
}

core::TensorValue wrap(ggml_tensor * tensor, const core::TensorShape & tensor_shape) {
    return core::wrap_tensor(tensor, tensor_shape, GGML_TYPE_F32);
}

using Inputs = std::vector<core::TensorValue>;
using Context = core::ModuleBuildContext;

const std::vector<int64_t> kWidths{1, 7, 8, 15, 16, 17, 192, 200, 1000};
const std::vector<int64_t> kFrames{1, 2, 7, 8, 15, 16, 31, 32, 33, 250, 1001};

void test_norm_and_bypass() {
    static const float log_scale = 0.37F;
    for (const int64_t width : kWidths) {
        for (const int64_t rows : kFrames) {
            const auto size = shape({rows, 1, width});
            const auto name = std::to_string(rows) + "x" + std::to_string(width);
            auto x = random_values(rows * width, 3.0F, 1);
            if (rows > 7) {
                x[0] = kNan;
                x[static_cast<size_t>(2 * width)] = kInfinity;
                x[static_cast<size_t>(3 * width)] = 3e30F;
                std::fill_n(x.begin() + 5 * width, width, 0.0F);
            }
            Case graph{{{size, x},
                        {shape({width}), random_values(width, 0.5F, 2)},
                        {size, random_values(rows * width, 3.0F, 3)},
                        {shape({width}), random_values(width, 0.5F, 4)}},
                       {}};
            auto kernel = graph;
            const auto norm = [width](Context & ctx, const Inputs & in) {
                return modules::BiasNormModule({width}).build(ctx, in[0], {in[1], log_scale});
            };
            graph.build = norm;
            kernel.build = [size](Context & ctx, const Inputs & in) {
                return wrap(kernels::bias_norm(ctx.ggml, in[0].tensor, in[1].tensor, &log_scale), size);
            };
            check_exact(graph, kernel, "bias norm " + name, kMeanTolerance);
            graph.build = [norm](Context & ctx, const Inputs & in) {
                return modules::ScaledBypassModule().build(ctx, in[2], norm(ctx, in), in[3]);
            };
            kernel.build = [size](Context & ctx, const Inputs & in) {
                return wrap(kernels::bias_norm(ctx.ggml, in[0].tensor, in[1].tensor, &log_scale, in[2].tensor,
                                               in[3].tensor),
                            size);
            };
            check_exact(graph, kernel, "bias norm with bypass " + name, kMeanTolerance);
            for (const int64_t factor : {1, 2, 4, 8}) {
                const int64_t groups = (rows + factor - 1) / factor;
                graph.inputs[0] = {shape({groups, 1, width}), {x.begin(), x.begin() + groups * width}};
                kernel.inputs = graph.inputs;
                graph.build = [=](Context & ctx, const Inputs & in) {
                    auto y = core::reshape_tensor(ctx, in[0], shape({groups, 1, width}));
                    y = modules::RepeatModule({shape({groups, factor, width})}).build(ctx, y);
                    y = core::reshape_tensor(ctx, y, shape({groups * factor, 1, width}));
                    y = modules::SliceModule({0, 0, rows}).build(ctx, y);
                    return modules::ScaledBypassModule().build(ctx, in[2], y, in[3]);
                };
                kernel.build = [=](Context & ctx, const Inputs & in) {
                    return wrap(kernels::bypass(ctx.ggml, in[2].tensor, in[0].tensor, in[3].tensor, factor), size);
                };
                check_exact(graph, kernel, "bypass " + name + " factor " + std::to_string(factor));
            }
        }
    }
}

// The factors [channels, frames] that ZipformerConvolutionModule multiplies the chunkwise convolution by.
std::vector<float> module_edge_scale(int64_t channels, int64_t kernel_size, int64_t frames,
                                     const std::vector<float> & edges) {
    const core::ExecutionContext execution({core::BackendType::Cpu, 0, 1});
    core::PreparedGraph graph(execution, {"tinyasr.edges", 1024 * 1024, 256});
    auto & ctx = graph.build_context();
    const auto tensor = [&](std::initializer_list<int64_t> dims) {
        return core::make_tensor(ctx, GGML_TYPE_F32, shape(dims));
    };
    std::vector<float> scale;
    modules::ZipformerConstantFactory constants = [&](const core::TensorShape & size, std::vector<float> values) {
        check(scale.empty() && size.dims[1] == channels && size.dims[2] == frames, "constants of the convolution module");
        scale = std::move(values);
        return core::make_tensor(ctx, GGML_TYPE_F32, size);
    };
    const auto middle = edges.begin() + static_cast<std::ptrdiff_t>(channels * kernel_size);
    modules::ZipformerConvolutionModule({kernel_size})
        .build(ctx, constants, tensor({frames, 1, channels}), tensor({1, channels, kernel_size / 2}),
               {{tensor({2 * channels, channels}), tensor({2 * channels})},
                {tensor({channels, 1, kernel_size / 2 + 1}), tensor({channels})},
                {tensor({channels, 1, kernel_size}), tensor({channels})},
                {edges.begin(), middle},
                {middle, edges.end()},
                {tensor({channels, channels}), tensor({channels})}});
    return scale;
}

// The nodes of ZipformerConvolutionModule after its two depthwise convolutions.
void test_convolution_output() {
    for (const int64_t channels : {2, 192, 200, 512}) {
        for (const int64_t kernel_size : {15, 31}) {
            const auto edges = random_values(2 * channels * kernel_size, 0.3F, 7);
            for (const int64_t frames : kFrames) {
                if (frames < 2) continue;  // ZipformerConvolutionModule accepts neither one frame nor one channel
                const auto size = shape({1, channels, frames});
                Case graph{{{size, random_values(channels * frames, 3.0F, 1)},
                            {shape({channels}), random_values(channels, 1.0F, 2)},
                            {size, random_values(channels * frames, 3.0F, 3)},
                            {shape({channels}), random_values(channels, 1.0F, 4)}},
                           {}};
                graph.inputs[0].second[0] = kNan;
                graph.inputs[2].second.back() = kInfinity;
                auto kernel = graph;
                graph.inputs.emplace_back(size, module_edge_scale(channels, kernel_size, frames, edges));
                graph.build = [=](Context & ctx, const Inputs & in) {
                    const auto biased = [&](size_t i) {
                        const auto bias = core::reshape_tensor(ctx, in[i + 1], shape({1, channels, 1}));
                        return modules::AddModule().build(ctx, in[i], modules::RepeatModule({size}).build(ctx, bias));
                    };
                    const auto y = modules::AddModule().build(ctx, biased(0),
                                                              modules::MulModule().build(ctx, biased(2), in[4]));
                    return modules::SwooshRModule().build(ctx,
                                                          modules::TransposeModule({{2, 0, 1, 3}, 3}).build(ctx, y));
                };
                auto isa = kernels::Isa::Exact;
                kernel.build = [&edges, &isa, channels, frames](Context & ctx, const Inputs & in) {
                    return wrap(kernels::convolution_output(ctx.ggml, in[0].tensor, in[1].tensor, in[2].tensor,
                                                            in[3].tensor, &edges, isa),
                                shape({frames, 1, channels}));
                };
                check_exact(graph, kernel,
                            "convolution output " + std::to_string(channels) + "x" + std::to_string(frames) +
                                " kernel " + std::to_string(kernel_size));
                if (has_avx2()) {
                    const auto exact = compute(kernel, 1, "");
                    isa = kernels::Isa::Avx2;
                    const auto y = compute(kernel, 1, "");
                    for (size_t i = 0; i < y.size(); ++i) {
                        check(std::isfinite(exact[i])
                                  ? std::abs(y[i] - exact[i]) <= std::ldexp(std::max(1.0F, std::abs(exact[i])), -21)
                                  : std::isnan(exact[i]) == std::isnan(y[i]),
                              "vector convolution output");
                    }
                    check(same(compute(kernel, 8, ""), y), "vector convolution output with threads");
                }
            }
        }
    }
}

void test_im2col() {
    static const std::vector<kernels::Im2col> kShapes{{3, 3, 1, 1, 1, 0}, {3, 3, 2, 2, 0, 0}, {3, 3, 2, 1, 0, 0}};
    for (const auto & im2col : kShapes) {
        for (const int64_t channels : {1, 8, 32}) {
            for (const int64_t height : {3, 4, 9, 101}) {
                const int64_t width = 39;
                Case graph{{{shape({1, channels, height, width}), random_values(channels * height * width, 1.0F, 1)},
                            {shape({1, channels, 3, 3}), random_values(channels * 9, 1.0F, 2)}},
                           {}};
                auto kernel = graph;
                const auto flat = [](ggml_tensor * y) {
                    return wrap(y, shape({y->ne[3], y->ne[2], y->ne[1], y->ne[0]}));
                };
                graph.build = [&im2col, flat](Context & ctx, const Inputs & in) {
                    return flat(ggml_im2col(ctx.ggml, in[1].tensor, in[0].tensor, static_cast<int>(im2col.stride_width),
                                            static_cast<int>(im2col.stride_height),
                                            static_cast<int>(im2col.padding_width),
                                            static_cast<int>(im2col.padding_height), 1, 1, true, GGML_TYPE_F32));
                };
                kernel.inputs.pop_back();
                kernel.build = [&im2col, flat](Context & ctx, const Inputs & in) {
                    return flat(kernels::im2col(ctx.ggml, in[0].tensor, &im2col));
                };
                check_exact(graph, kernel, "im2col " + std::to_string(channels) + " channels, height " +
                                               std::to_string(height));
            }
        }
    }
}

// The whole convolution against the path of Conv2dModule that the graph of the encoder takes.
void test_convolution2d() {
    std::vector<modules::Conv2dConfig> configs{
        {1, 8, 3, 3, 1, 1, 0, 1, 1, 1, false}, {8, 32, 3, 3, 2, 2, 0, 0, 1, 1, false}, {32, 128, 3, 3, 1, 2, 0, 0, 1, 1, false},
        {4, 5, 5, 3, 2, 1, 2, 1, 1, 1, false}};
    std::deque<kernels::Im2col> shapes;
    for (auto & config : configs) {
        config.impl = modules::Conv2dImpl::ChannelFast;
        for (const int64_t height : {5, 26, 101}) {
            const int64_t width = 39;
            const auto weight = shape({config.out_channels, config.in_channels, config.kernel_height, config.kernel_width});
            Case graph{{{shape({1, height, width, config.in_channels}),
                         random_values(height * width * config.in_channels, 1.0F, 1)},
                        {weight, random_values(weight.num_elements(), 1.0F, 2)}},
                       [&config](Context & ctx, const Inputs & in) {
                           return core::ensure_backend_addressable_layout(
                               ctx, modules::Conv2dModule(config).build(ctx, in[0], {in[1], std::nullopt},
                                                                        modules::Conv2dLayout::ChannelsLast));
                       }};
            auto kernel = graph;
            kernel.build = [&config, &shapes](Context & ctx, const Inputs & in) {
                return kernels::convolution2d(ctx, in[0], config, in[1], shapes);
            };
            check_exact(graph, kernel, "convolution of " + std::to_string(config.in_channels) + " channels, height " +
                                           std::to_string(height));
        }
    }
    auto dilated = configs.front();
    dilated.dilation_width = 2;
    bool rejected = false;
    try {
        compute({{{shape({1, 5, 39, 1}), random_values(5 * 39, 1.0F, 1)}, {shape({8, 1, 3, 3}), random_values(72, 1.0F, 2)}},
                 [&](Context & ctx, const Inputs & in) { return kernels::convolution2d(ctx, in[0], dilated, in[1], shapes); }},
                1, "");
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    check(rejected, "accepted a dilation");
}

void test_selection() {
    using core::BackendType;
    using kernels::Isa;
    const core::ExecutionContext execution({BackendType::Cpu, 0, 1});
#if defined(__x86_64__) && !defined(__APPLE__) && !defined(_MSC_VER)
    check(kernels::select("auto", execution) == Isa::Exact, "auto on the CPU");
    const auto fast = has_avx2() ? Isa::Avx2 : Isa::Exact;
#else
    check(kernels::select("auto", execution) == Isa::Off, "auto on another CPU");
    const auto fast = Isa::Off;
#endif
    check(kernels::select("auto", BackendType::Cpu, "optimized_v1") == fast, "auto with optimized_v1");
    const auto * implementations = ggml_backend_dev_get_impls(ggml_backend_get_device(execution.backend()));
    for (; *implementations != nullptr; ++implementations) {
        const core::ExecutionContext other({BackendType::Cpu, 0, 1, *implementations});
        check(kernels::select("auto", other) == kernels::select("auto", BackendType::Cpu, *implementations),
              std::string("implementation ") + *implementations);
    }
    check(kernels::select("off", execution) == Isa::Off, "off");
    check(kernels::select("exact", execution) == Isa::Exact, "exact");
    check(kernels::select("auto", BackendType::Cuda, "default") == Isa::Off, "auto on another backend");
    for (const auto & [policy, backend] :
         {std::pair{"exact", BackendType::Vulkan}, {"avx2", BackendType::Cuda}, {"fast", BackendType::Cpu}}) {
        bool rejected = false;
        try {
            kernels::select(policy, backend, "default");
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        check(rejected, std::string("accepted ") + policy);
    }
}

}  // namespace

int main() {
    try {
        test_selection();
        test_swoosh();
        test_vector_swoosh();
        test_norm_and_bypass();
        test_convolution_output();
        test_im2col();
        test_convolution2d();
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
