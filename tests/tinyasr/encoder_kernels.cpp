// The TinyASR encoder kernels against the ggml nodes they replace; no checkpoint needed.

#include "../../src/community_models/tinyasr/encoder_kernels.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/modules/activation_modules.h"

#include <cmath>
#include <cstdint>
#include <cstring>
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
        ggml_backend_tensor_set(inputs[i].tensor, test.inputs[i].second.data(), 0,
                                test.inputs[i].second.size() * sizeof(float));
    }
    graph.compute();
    std::vector<float> values(static_cast<size_t>(ggml_nelements(output.tensor)));
    ggml_backend_tensor_get(output.tensor, values.data(), 0, values.size() * sizeof(float));
    return values;
}

// The kernel gives the bits of the ggml graph with every number of threads.
void check_exact(const Case & graph, const Case & kernel, const std::string & name) {
    const auto expected = compute(graph, 1, "");
    for (const int threads : {1, 3, 8}) {
        check(same(compute(kernel, threads, ""), expected), name + " with " + std::to_string(threads) + " threads");
    }
}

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
            return core::wrap_tensor(kernels::swoosh(ctx.ggml, x, in.size() < 2 ? nullptr : in[1].tensor, kind),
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

void test_selection() {
    using core::BackendType;
    using kernels::Isa;
    const core::ExecutionContext execution({BackendType::Cpu, 0, 1});
#if defined(__x86_64__) && !defined(__APPLE__) && !defined(_MSC_VER)
    check(kernels::select("auto", execution) == Isa::Exact, "auto on the CPU");
#else
    check(kernels::select("auto", execution) == Isa::Off, "auto on another CPU");
#endif
    check(kernels::select("off", execution) == Isa::Off, "off");
    check(kernels::select("exact", execution) == Isa::Exact, "exact");
    bool rejected = false;
    try {
        kernels::select("fast", execution);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    check(rejected, "accepted fast");
}

}  // namespace

int main() {
    try {
        test_selection();
        test_swoosh();
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
