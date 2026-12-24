#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

#include "engine/framework/core/backend.h"
#include "engine/framework/core/module.h"
#include "engine/framework/modules/activation_modules.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Synthetic differential test for the generalized Metal GGML_OP_SNAKE_1D kernel
// and its Snake1dModule dispatch: i0/i1 channel broadcast, 4D batch dims, and
// bit-stable precise::fma rounding against the CPU reference.

namespace {

std::vector<float> make_values(size_t count, float scale, float phase) {
    std::vector<float> out(count);
    for (size_t i = 0; i < count; ++i) {
        out[i] = scale * std::sin(float(i) * 0.37f + phase);
    }
    return out;
}

void require(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void assert_close(const std::vector<float> & ref, const std::vector<float> & got, float tol, const std::string & label) {
    require(ref.size() == got.size(), label + ": size mismatch");
    for (size_t i = 0; i < ref.size(); ++i) {
        const float err = std::fabs(ref[i] - got[i]);
        const float limit = tol * std::max(1.0f, std::fabs(ref[i]));
        if (!(err <= limit)) {
            throw std::runtime_error(label + " index=" + std::to_string(i) +
                " ref=" + std::to_string(ref[i]) + " got=" + std::to_string(got[i]));
        }
    }
}

void assert_bitwise_equal(const std::vector<float> & ref, const std::vector<float> & got, const std::string & label) {
    require(ref.size() == got.size(), label + ": size mismatch");
    for (size_t i = 0; i < ref.size(); ++i) {
        uint32_t lhs = 0, rhs = 0;
        std::memcpy(&lhs, &ref[i], sizeof(lhs));
        std::memcpy(&rhs, &got[i], sizeof(rhs));
        if (lhs != rhs) {
            throw std::runtime_error(label + " index=" + std::to_string(i) +
                " bits=0x" + std::to_string(lhs) + " vs 0x" + std::to_string(rhs));
        }
    }
}

struct GraphRunner {
    ggml_context * ctx = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_gallocr_t alloc = nullptr;
    ggml_backend_t backend = nullptr;

    explicit GraphRunner(ggml_backend_t b, size_t mem = 8 * 1024 * 1024) : backend(b) {
        ctx = ggml_init({mem, nullptr, true});
        if (!ctx) {
            throw std::runtime_error("ggml_init failed");
        }
        graph = ggml_new_graph_custom(ctx, 256, false);
    }

    ~GraphRunner() {
        if (alloc) ggml_gallocr_free(alloc);
        if (ctx) ggml_free(ctx);
    }

    void allocate() {
        alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        if (!ggml_gallocr_alloc_graph(alloc, graph)) {
            throw std::runtime_error("ggml_gallocr_alloc_graph failed");
        }
    }

    void compute() {
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("ggml_backend_graph_compute failed");
        }
        ggml_backend_synchronize(backend);
    }
};

std::vector<float> run_snake_1d(
    ggml_backend_t backend,
    int64_t ne0,
    int64_t ne1,
    int64_t ne2,
    int64_t ne3,
    bool alpha_axis1,
    bool unfused = false) {
    GraphRunner gr(backend);
    ggml_tensor * x = ggml_new_tensor_4d(gr.ctx, GGML_TYPE_F32, ne0, ne1, ne2, ne3);
    ggml_tensor * alpha = alpha_axis1
        ? ggml_new_tensor_2d(gr.ctx, GGML_TYPE_F32, 1, ne1)
        : ggml_new_tensor_1d(gr.ctx, GGML_TYPE_F32, ne0);
    ggml_set_input(x);
    ggml_set_input(alpha);
    ggml_tensor * out = nullptr;
    if (unfused) {
        auto * ax = ggml_mul(gr.ctx, x, alpha);
        auto * s = ggml_sin(gr.ctx, ax);
        auto * s2 = ggml_mul(gr.ctx, s, s);
        auto * frac = ggml_div(gr.ctx, s2, alpha);
        out = ggml_add(gr.ctx, x, frac);
    } else {
        out = ggml_snake_1d(gr.ctx, x, alpha);
    }
    ggml_set_output(out);
    ggml_build_forward_expand(gr.graph, out);
    gr.allocate();

    auto vx = make_values(static_cast<size_t>(ne0 * ne1 * ne2 * ne3), 4.0f, 0.3f);
    auto va = make_values(static_cast<size_t>(alpha_axis1 ? ne1 : ne0), 1.5f, 0.8f);
    for (float & a : va) {
        a = std::fabs(a) + 0.25f;
    }
    ggml_backend_tensor_set(x, vx.data(), 0, vx.size() * sizeof(float));
    ggml_backend_tensor_set(alpha, va.data(), 0, va.size() * sizeof(float));
    gr.compute();
    std::vector<float> res(static_cast<size_t>(ggml_nelements(out)));
    ggml_backend_tensor_get(out, res.data(), 0, res.size() * sizeof(float));
    return res;
}

void test_snake_1d(ggml_backend_t metal, ggml_backend_t cpu) {
    struct Shape {
        int64_t ne0;
        int64_t ne1;
        int64_t ne2;
        int64_t ne3;
    };
    const Shape shapes[] = {
        {13, 7, 2, 2},
        {32, 16, 1, 3},
        {1, 9, 2, 1},
    };
    for (const auto & s : shapes) {
        for (bool axis1 : {false, true}) {
            const auto label = "snake_1d ne=" + std::to_string(s.ne0) + "x" + std::to_string(s.ne1) + "x" +
                std::to_string(s.ne2) + "x" + std::to_string(s.ne3) +
                " axis1=" + std::to_string(axis1);
            const auto ref = run_snake_1d(cpu, s.ne0, s.ne1, s.ne2, s.ne3, axis1);
            const auto got = run_snake_1d(metal, s.ne0, s.ne1, s.ne2, s.ne3, axis1);
            assert_close(ref, got, 1e-5f, label);
            // The fused kernel must round the division before the add exactly like
            // the unfused div and add kernels on the same backend.
            const auto unfused = run_snake_1d(metal, s.ne0, s.ne1, s.ne2, s.ne3, axis1, true);
            assert_bitwise_equal(unfused, got, label + " bitwise");
        }
    }
}

void test_snake_module_dispatch() {
    using engine::core::BackendType;
    using engine::core::TensorShape;
    using engine::modules::Conv1dLayout;
    const int64_t channels = 128;
    const int64_t frames = 7;
    const auto cf_shape = TensorShape::from_dims({1, channels, frames});
    const auto cl_shape = TensorShape::from_dims({1, frames, channels});
    const auto channel_shape = TensorShape::from_dims({channels});
    const auto legacy_shape = TensorShape::from_dims({1, channels, 1});
    enum class CallMode {
        DefaultThreeArg,
        LayoutDefaultFalse,
        LayoutOptInTrue,
    };
    struct Case {
        BackendType backend;
        Conv1dLayout layout;
        TensorShape input_shape;
        TensorShape alpha_shape;
        bool inverse_alpha;
        CallMode call_mode;
        bool expect_snake;
    };
    const Case cases[] = {
        // Default 3-arg build must stay unfused on every backend, including Metal.
        {BackendType::Metal, Conv1dLayout::ChannelsFirst, cf_shape, channel_shape, false, CallMode::DefaultThreeArg, false},
        {BackendType::Metal, Conv1dLayout::ChannelsFirst, cf_shape, channel_shape, false, CallMode::LayoutDefaultFalse, false},
        {BackendType::Metal, Conv1dLayout::ChannelsFirst, cf_shape, channel_shape, false, CallMode::LayoutOptInTrue, true},
        {BackendType::Metal, Conv1dLayout::ChannelsFirst, cf_shape, legacy_shape, false, CallMode::LayoutOptInTrue, true},
        {BackendType::Metal, Conv1dLayout::ChannelsLast, cl_shape, channel_shape, false, CallMode::LayoutDefaultFalse, false},
        {BackendType::Metal, Conv1dLayout::ChannelsLast, cl_shape, channel_shape, false, CallMode::LayoutOptInTrue, true},
        {BackendType::Metal, Conv1dLayout::ChannelsLast, cl_shape, legacy_shape, false, CallMode::LayoutOptInTrue, true},
        {BackendType::Cpu, Conv1dLayout::ChannelsFirst, cf_shape, channel_shape, false, CallMode::DefaultThreeArg, false},
        {BackendType::Cpu, Conv1dLayout::ChannelsFirst, cf_shape, channel_shape, false, CallMode::LayoutOptInTrue, false},
        {BackendType::Cpu, Conv1dLayout::ChannelsLast, cl_shape, channel_shape, false, CallMode::LayoutOptInTrue, false},
        {BackendType::Metal, Conv1dLayout::ChannelsFirst, cf_shape, legacy_shape, true, CallMode::LayoutOptInTrue, false},
        {BackendType::Metal, Conv1dLayout::ChannelsLast, cl_shape, legacy_shape, true, CallMode::LayoutOptInTrue, false},
        {BackendType::Cpu, Conv1dLayout::ChannelsLast, cl_shape, legacy_shape, true, CallMode::LayoutOptInTrue, false},
    };
    for (const auto & c : cases) {
        ggml_init_params params{4 * 1024 * 1024, nullptr, true};
        ggml_context * ggml = ggml_init(params);
        require(ggml != nullptr, "ggml_init failed");
        try {
            engine::core::ModuleBuildContext ctx{ggml, "snake1d_dispatch_test", c.backend};
            const auto input = engine::core::make_tensor(ctx, GGML_TYPE_F32, c.input_shape);
            engine::modules::Snake1dWeights weights;
            weights.alpha = engine::core::make_tensor(ctx, GGML_TYPE_F32, c.alpha_shape);
            if (c.inverse_alpha) {
                weights.inverse_alpha = engine::core::make_tensor(ctx, GGML_TYPE_F32, c.alpha_shape);
            }
            const engine::modules::Snake1dModule module(engine::modules::Snake1dConfig{channels});
            engine::core::TensorValue out;
            if (c.call_mode == CallMode::DefaultThreeArg) {
                out = module.build(ctx, input, weights);
            } else if (c.call_mode == CallMode::LayoutDefaultFalse) {
                out = module.build(ctx, input, weights, c.layout);
            } else {
                out = module.build(ctx, input, weights, c.layout, true);
            }
            require(out.shape.dims == c.input_shape.dims, "Snake1dModule output shape mismatch");
            ggml_cgraph * graph = ggml_new_graph(ggml);
            ggml_build_forward_expand(graph, out.tensor);
            int snake_nodes = 0;
            int cont_nodes = 0;
            for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
                const ggml_tensor * node = ggml_graph_node(graph, i);
                snake_nodes += node != nullptr && node->op == GGML_OP_SNAKE_1D ? 1 : 0;
                cont_nodes += node != nullptr && node->op == GGML_OP_CONT ? 1 : 0;
            }
            require(snake_nodes == (c.expect_snake ? 1 : 0),
                std::string("Snake1dModule dispatch mismatch: backend=") +
                (c.backend == BackendType::Metal ? "Metal" : "CPU") +
                " layout=" + (c.layout == Conv1dLayout::ChannelsLast ? "ChannelsLast" : "ChannelsFirst") +
                " inverse=" + (c.inverse_alpha ? "true" : "false") +
                " mode=" + std::to_string(static_cast<int>(c.call_mode)) +
                " snake_nodes=" + std::to_string(snake_nodes));
            require(cont_nodes == 0,
                "Snake1dModule must not add ggml_cont nodes for contiguous inputs");
        } catch (...) {
            ggml_free(ggml);
            throw;
        }
        ggml_free(ggml);
    }
}

}  // namespace

int main() {
    engine::core::ensure_backends_loaded();
    auto metal_reg = ggml_backend_reg_by_name("MTL");
    if (!metal_reg || ggml_backend_reg_dev_count(metal_reg) == 0) {
        return 77;
    }
    auto metal = ggml_backend_dev_init(ggml_backend_reg_dev_get(metal_reg, 0), nullptr);
    if (!metal) {
        return 1;
    }
    auto cpu_reg = ggml_backend_reg_by_name("CPU");
    ggml_backend_t cpu = nullptr;
    if (cpu_reg && ggml_backend_reg_dev_count(cpu_reg) > 0) {
        cpu = ggml_backend_dev_init(ggml_backend_reg_dev_get(cpu_reg, 0), nullptr);
    }

    try {
        require(cpu != nullptr, "CPU backend is required for the Snake1d reference");
        test_snake_module_dispatch();
        test_snake_1d(metal, cpu);
        std::cout << "snake1d_metal_test: ok\n";
    } catch (const std::exception & ex) {
        std::cerr << "snake1d_metal_test: failed: " << ex.what() << "\n";
        if (cpu) ggml_backend_free(cpu);
        ggml_backend_free(metal);
        return 1;
    }
    if (cpu) ggml_backend_free(cpu);
    ggml_backend_free(metal);
    return 0;
}
