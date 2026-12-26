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
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// Synthetic differential test for the generalized Metal GGML_OP_SNAKE_1D kernel
// and Snake1dModule dispatch/numerical parity (default unfused, inverse_alpha,
// and opt-in fused Metal paths across ChannelsFirst/ChannelsLast and 3D/4D).

namespace {

enum class ModuleCallMode {
    DefaultThreeArg,
    LayoutDefaultFalse,
    LayoutOptInTrue,
};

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
            std::ostringstream oss;
            oss << label << " index=" << i << " bits=0x" << std::hex << lhs << " vs 0x" << rhs;
            throw std::runtime_error(oss.str());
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

    GraphRunner(const GraphRunner &) = delete;
    GraphRunner & operator=(const GraphRunner &) = delete;
    GraphRunner(GraphRunner &&) = delete;
    GraphRunner & operator=(GraphRunner &&) = delete;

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

struct GraphOpCounts {
    int snake_nodes = 0;
    int cont_nodes = 0;
};

engine::core::TensorValue build_snake_module(
    engine::core::ModuleBuildContext & ctx,
    const engine::core::TensorValue & input,
    const engine::modules::Snake1dWeights & weights,
    int64_t channels,
    engine::modules::Conv1dLayout layout,
    ModuleCallMode call_mode) {
    const engine::modules::Snake1dModule module(engine::modules::Snake1dConfig{channels});
    if (call_mode == ModuleCallMode::DefaultThreeArg) {
        return module.build(ctx, input, weights);
    }
    if (call_mode == ModuleCallMode::LayoutDefaultFalse) {
        return module.build(ctx, input, weights, layout);
    }
    return module.build(ctx, input, weights, layout, true);
}

GraphOpCounts count_graph_ops(ggml_cgraph * graph) {
    GraphOpCounts counts;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        const ggml_tensor * node = ggml_graph_node(graph, i);
        counts.snake_nodes += node != nullptr && node->op == GGML_OP_SNAKE_1D ? 1 : 0;
        counts.cont_nodes += node != nullptr && node->op == GGML_OP_CONT ? 1 : 0;
    }
    return counts;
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
    struct Case {
        BackendType backend;
        Conv1dLayout layout;
        TensorShape input_shape;
        TensorShape alpha_shape;
        bool inverse_alpha;
        ModuleCallMode call_mode;
        bool expect_snake;
    };
    const Case cases[] = {
        // Default 3-arg build must stay unfused on every backend, including Metal.
        {BackendType::Metal, Conv1dLayout::ChannelsFirst, cf_shape, channel_shape, false, ModuleCallMode::DefaultThreeArg, false},
        {BackendType::Metal, Conv1dLayout::ChannelsFirst, cf_shape, channel_shape, false, ModuleCallMode::LayoutDefaultFalse, false},
        {BackendType::Metal, Conv1dLayout::ChannelsFirst, cf_shape, channel_shape, false, ModuleCallMode::LayoutOptInTrue, true},
        {BackendType::Metal, Conv1dLayout::ChannelsFirst, cf_shape, legacy_shape, false, ModuleCallMode::LayoutOptInTrue, true},
        {BackendType::Metal, Conv1dLayout::ChannelsLast, cl_shape, channel_shape, false, ModuleCallMode::LayoutDefaultFalse, false},
        {BackendType::Metal, Conv1dLayout::ChannelsLast, cl_shape, channel_shape, false, ModuleCallMode::LayoutOptInTrue, true},
        {BackendType::Metal, Conv1dLayout::ChannelsLast, cl_shape, legacy_shape, false, ModuleCallMode::LayoutOptInTrue, true},
        {BackendType::Cpu, Conv1dLayout::ChannelsFirst, cf_shape, channel_shape, false, ModuleCallMode::DefaultThreeArg, false},
        {BackendType::Cpu, Conv1dLayout::ChannelsFirst, cf_shape, channel_shape, false, ModuleCallMode::LayoutOptInTrue, false},
        {BackendType::Cpu, Conv1dLayout::ChannelsLast, cl_shape, channel_shape, false, ModuleCallMode::LayoutOptInTrue, false},
        {BackendType::Metal, Conv1dLayout::ChannelsFirst, cf_shape, legacy_shape, true, ModuleCallMode::LayoutOptInTrue, false},
        {BackendType::Metal, Conv1dLayout::ChannelsLast, cl_shape, legacy_shape, true, ModuleCallMode::LayoutOptInTrue, false},
        {BackendType::Cpu, Conv1dLayout::ChannelsLast, cl_shape, legacy_shape, true, ModuleCallMode::LayoutOptInTrue, false},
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
            const auto out = build_snake_module(ctx, input, weights, channels, c.layout, c.call_mode);
            require(out.shape.dims == c.input_shape.dims, "Snake1dModule output shape mismatch");
            ggml_cgraph * graph = ggml_new_graph(ggml);
            ggml_build_forward_expand(graph, out.tensor);
            const auto ops = count_graph_ops(graph);
            const std::string case_desc =
                std::string("backend=") + (c.backend == BackendType::Metal ? "Metal" : "CPU") +
                " layout=" + (c.layout == Conv1dLayout::ChannelsLast ? "ChannelsLast" : "ChannelsFirst") +
                " inverse=" + (c.inverse_alpha ? "true" : "false") +
                " mode=" + std::to_string(static_cast<int>(c.call_mode));
            require(ops.snake_nodes == (c.expect_snake ? 1 : 0),
                "Snake1dModule dispatch mismatch: " + case_desc +
                " snake_nodes=" + std::to_string(ops.snake_nodes));
            require(ops.cont_nodes == 0,
                "Snake1dModule added ggml_cont for contiguous input: " + case_desc +
                " cont_nodes=" + std::to_string(ops.cont_nodes));
        } catch (...) {
            ggml_free(ggml);
            throw;
        }
        ggml_free(ggml);
    }
}

struct ModuleRunResult {
    std::vector<float> output;
    int snake_nodes = 0;
    int cont_nodes = 0;
};

std::vector<float> expected_snake_module(
    const std::vector<float> & vx,
    const std::vector<float> & va,
    const std::vector<float> * vinv,
    int64_t channels,
    int64_t frames,
    engine::modules::Conv1dLayout layout,
    bool full_alpha) {
    std::vector<float> out(vx.size());
    for (size_t i = 0; i < vx.size(); ++i) {
        const size_t a_idx = full_alpha
            ? i
            : static_cast<size_t>(layout == engine::modules::Conv1dLayout::ChannelsLast
                  ? (static_cast<int64_t>(i) % channels)
                  : ((static_cast<int64_t>(i) / frames) % channels));
        const double x = static_cast<double>(vx[i]);
        const double a = static_cast<double>(va[a_idx]);
        const double s = std::sin(x * a);
        const double periodic = vinv != nullptr
            ? (s * s) * static_cast<double>((*vinv)[a_idx])
            : (s * s) / a;
        out[i] = static_cast<float>(x + periodic);
    }
    return out;
}

ModuleRunResult run_snake_module(
    ggml_backend_t backend,
    engine::core::BackendType backend_type,
    const engine::core::TensorShape & input_shape,
    const engine::core::TensorShape & alpha_shape,
    int64_t channels,
    engine::modules::Conv1dLayout layout,
    ModuleCallMode call_mode,
    const std::vector<float> & vx,
    const std::vector<float> & va,
    const std::vector<float> * vinv) {
    GraphRunner gr(backend);
    engine::core::ModuleBuildContext ctx{gr.ctx, "snake1d_module_num_test", backend_type};
    const auto input = engine::core::make_tensor(ctx, GGML_TYPE_F32, input_shape);
    engine::modules::Snake1dWeights weights;
    weights.alpha = engine::core::make_tensor(ctx, GGML_TYPE_F32, alpha_shape);
    ggml_set_input(input.tensor);
    ggml_set_input(weights.alpha.tensor);
    if (vinv != nullptr) {
        weights.inverse_alpha = engine::core::make_tensor(ctx, GGML_TYPE_F32, alpha_shape);
        ggml_set_input(weights.inverse_alpha->tensor);
    }

    const auto out = build_snake_module(ctx, input, weights, channels, layout, call_mode);
    require(out.shape.dims == input_shape.dims, "Snake1dModule numerical output shape mismatch");
    ggml_set_output(out.tensor);
    ggml_build_forward_expand(gr.graph, out.tensor);

    const auto ops = count_graph_ops(gr.graph);
    ModuleRunResult res;
    res.snake_nodes = ops.snake_nodes;
    res.cont_nodes = ops.cont_nodes;

    gr.allocate();
    ggml_backend_tensor_set(input.tensor, vx.data(), 0, vx.size() * sizeof(float));
    ggml_backend_tensor_set(weights.alpha.tensor, va.data(), 0, va.size() * sizeof(float));
    if (vinv != nullptr) {
        ggml_backend_tensor_set(weights.inverse_alpha->tensor, vinv->data(), 0, vinv->size() * sizeof(float));
    }
    gr.compute();
    res.output.resize(static_cast<size_t>(ggml_nelements(out.tensor)));
    ggml_backend_tensor_get(out.tensor, res.output.data(), 0, res.output.size() * sizeof(float));
    return res;
}

void test_snake_module_numerical(ggml_backend_t cpu, ggml_backend_t metal) {
    using engine::core::BackendType;
    using engine::core::TensorShape;
    using engine::modules::Conv1dLayout;

    struct ShapeCase {
        std::string name;
        Conv1dLayout layout;
        TensorShape input_shape;
        TensorShape alpha_shape;
        int64_t channels;
        int64_t frames;
        bool full_alpha;
        bool expect_metal_fused_when_opted_in;
    };

    const ShapeCase cases[] = {
        {"cf3d_1d", Conv1dLayout::ChannelsFirst, TensorShape::from_dims({2, 13, 7}), TensorShape::from_dims({13}), 13, 7, false, true},
        {"cf3d_bcast", Conv1dLayout::ChannelsFirst, TensorShape::from_dims({2, 13, 7}), TensorShape::from_dims({1, 13, 1}), 13, 7, false, true},
        {"cf3d_full", Conv1dLayout::ChannelsFirst, TensorShape::from_dims({2, 13, 7}), TensorShape::from_dims({2, 13, 7}), 13, 7, true, false},
        {"cl3d_1d", Conv1dLayout::ChannelsLast, TensorShape::from_dims({2, 7, 13}), TensorShape::from_dims({13}), 13, 7, false, true},
        {"cl3d_legacy", Conv1dLayout::ChannelsLast, TensorShape::from_dims({2, 7, 13}), TensorShape::from_dims({1, 13, 1}), 13, 7, false, true},
        {"cl3d_bcast", Conv1dLayout::ChannelsLast, TensorShape::from_dims({2, 7, 13}), TensorShape::from_dims({1, 1, 13}), 13, 7, false, true},
        {"cf4d_1d", Conv1dLayout::ChannelsFirst, TensorShape::from_dims({2, 2, 9, 5}), TensorShape::from_dims({9}), 9, 5, false, true},
        {"cf4d_bcast", Conv1dLayout::ChannelsFirst, TensorShape::from_dims({2, 2, 9, 5}), TensorShape::from_dims({1, 1, 9, 1}), 9, 5, false, true},
        {"cl4d_1d", Conv1dLayout::ChannelsLast, TensorShape::from_dims({2, 2, 5, 9}), TensorShape::from_dims({9}), 9, 5, false, true},
        {"cl4d_bcast", Conv1dLayout::ChannelsLast, TensorShape::from_dims({2, 2, 5, 9}), TensorShape::from_dims({1, 1, 1, 9}), 9, 5, false, true},
    };

    for (const auto & sc : cases) {
        const auto vx = make_values(static_cast<size_t>(sc.input_shape.num_elements()), 3.5f, 0.25f);
        auto va = make_values(static_cast<size_t>(sc.alpha_shape.num_elements()), 1.4f, 0.6f);
        for (float & a : va) {
            a = std::fabs(a) + 0.25f;
        }
        std::vector<float> vinv_exact(va.size());
        std::vector<float> vinv_scaled(va.size());
        for (size_t i = 0; i < va.size(); ++i) {
            vinv_exact[i] = 1.0f / va[i];
            // Distinct scale ensures inverse_alpha is actually consumed rather than recomputed from alpha.
            vinv_scaled[i] = 0.73f / va[i];
        }

        const auto ref_unfused = expected_snake_module(vx, va, nullptr, sc.channels, sc.frames, sc.layout, sc.full_alpha);
        const auto ref_inv_exact = expected_snake_module(vx, va, &vinv_exact, sc.channels, sc.frames, sc.layout, sc.full_alpha);
        const auto ref_inv_scaled = expected_snake_module(vx, va, &vinv_scaled, sc.channels, sc.frames, sc.layout, sc.full_alpha);

        // 1. Default unfused path (LayoutDefaultFalse, plus DefaultThreeArg for ChannelsFirst).
        const auto cpu_unfused = run_snake_module(
            cpu, BackendType::Cpu, sc.input_shape, sc.alpha_shape, sc.channels,
            sc.layout, ModuleCallMode::LayoutDefaultFalse, vx, va, nullptr);
        require(cpu_unfused.snake_nodes == 0 && cpu_unfused.cont_nodes == 0, sc.name + " cpu_unfused topology");
        assert_close(ref_unfused, cpu_unfused.output, 1e-5f, sc.name + " cpu_unfused vs ref");

        if (sc.layout == Conv1dLayout::ChannelsFirst) {
            const auto cpu_3arg = run_snake_module(
                cpu, BackendType::Cpu, sc.input_shape, sc.alpha_shape, sc.channels,
                sc.layout, ModuleCallMode::DefaultThreeArg, vx, va, nullptr);
            require(cpu_3arg.snake_nodes == 0 && cpu_3arg.cont_nodes == 0, sc.name + " cpu_3arg topology");
            assert_bitwise_equal(cpu_unfused.output, cpu_3arg.output, sc.name + " cpu_3arg vs cpu_unfused");
        }

        const auto cpu_optin = run_snake_module(
            cpu, BackendType::Cpu, sc.input_shape, sc.alpha_shape, sc.channels,
            sc.layout, ModuleCallMode::LayoutOptInTrue, vx, va, nullptr);
        require(cpu_optin.snake_nodes == 0 && cpu_optin.cont_nodes == 0, sc.name + " cpu_optin topology");
        assert_bitwise_equal(cpu_unfused.output, cpu_optin.output, sc.name + " cpu_optin vs cpu_unfused");

        // 2. inverse_alpha path (exact reciprocal and distinct scaled inverse_alpha).
        const auto cpu_inv_exact = run_snake_module(
            cpu, BackendType::Cpu, sc.input_shape, sc.alpha_shape, sc.channels,
            sc.layout, ModuleCallMode::LayoutDefaultFalse, vx, va, &vinv_exact);
        require(cpu_inv_exact.snake_nodes == 0 && cpu_inv_exact.cont_nodes == 0, sc.name + " cpu_inv_exact topology");
        assert_close(ref_inv_exact, cpu_inv_exact.output, 1e-5f, sc.name + " cpu_inv_exact vs ref");
        assert_close(cpu_unfused.output, cpu_inv_exact.output, 1e-5f, sc.name + " cpu_inv_exact vs unfused");

        const auto cpu_inv_scaled = run_snake_module(
            cpu, BackendType::Cpu, sc.input_shape, sc.alpha_shape, sc.channels,
            sc.layout, ModuleCallMode::LayoutOptInTrue, vx, va, &vinv_scaled);
        require(cpu_inv_scaled.snake_nodes == 0 && cpu_inv_scaled.cont_nodes == 0, sc.name + " cpu_inv_scaled topology");
        assert_close(ref_inv_scaled, cpu_inv_scaled.output, 1e-5f, sc.name + " cpu_inv_scaled vs ref");

        if (sc.layout == Conv1dLayout::ChannelsFirst) {
            const auto cpu_inv_3arg = run_snake_module(
                cpu, BackendType::Cpu, sc.input_shape, sc.alpha_shape, sc.channels,
                sc.layout, ModuleCallMode::DefaultThreeArg, vx, va, &vinv_scaled);
            require(cpu_inv_3arg.snake_nodes == 0 && cpu_inv_3arg.cont_nodes == 0, sc.name + " cpu_inv_3arg topology");
            assert_bitwise_equal(cpu_inv_scaled.output, cpu_inv_3arg.output, sc.name + " cpu_inv_3arg vs optin");
        }

        if (metal == nullptr) {
            continue;
        }

        // Metal: default unfused, 3-arg default, opt-in fused (or unfused fallback), and inverse_alpha.
        const auto mtl_unfused = run_snake_module(
            metal, BackendType::Metal, sc.input_shape, sc.alpha_shape, sc.channels,
            sc.layout, ModuleCallMode::LayoutDefaultFalse, vx, va, nullptr);
        require(mtl_unfused.snake_nodes == 0 && mtl_unfused.cont_nodes == 0, sc.name + " mtl_unfused topology");
        assert_close(ref_unfused, mtl_unfused.output, 1e-5f, sc.name + " mtl_unfused vs ref");
        assert_close(cpu_unfused.output, mtl_unfused.output, 1e-5f, sc.name + " mtl_unfused vs cpu");

        if (sc.layout == Conv1dLayout::ChannelsFirst) {
            const auto mtl_3arg = run_snake_module(
                metal, BackendType::Metal, sc.input_shape, sc.alpha_shape, sc.channels,
                sc.layout, ModuleCallMode::DefaultThreeArg, vx, va, nullptr);
            require(mtl_3arg.snake_nodes == 0 && mtl_3arg.cont_nodes == 0, sc.name + " mtl_3arg topology");
            assert_bitwise_equal(mtl_unfused.output, mtl_3arg.output, sc.name + " mtl_3arg vs mtl_unfused");
        }

        const auto mtl_optin = run_snake_module(
            metal, BackendType::Metal, sc.input_shape, sc.alpha_shape, sc.channels,
            sc.layout, ModuleCallMode::LayoutOptInTrue, vx, va, nullptr);
        require(mtl_optin.snake_nodes == (sc.expect_metal_fused_when_opted_in ? 1 : 0) && mtl_optin.cont_nodes == 0,
            sc.name + " mtl_optin topology");
        assert_close(cpu_unfused.output, mtl_optin.output, 1e-5f, sc.name + " mtl_optin vs cpu");
        assert_bitwise_equal(mtl_unfused.output, mtl_optin.output, sc.name + " mtl_optin vs mtl_unfused bitwise");

        const auto mtl_inv_exact = run_snake_module(
            metal, BackendType::Metal, sc.input_shape, sc.alpha_shape, sc.channels,
            sc.layout, ModuleCallMode::LayoutDefaultFalse, vx, va, &vinv_exact);
        require(mtl_inv_exact.snake_nodes == 0 && mtl_inv_exact.cont_nodes == 0, sc.name + " mtl_inv_exact topology");
        assert_close(ref_inv_exact, mtl_inv_exact.output, 1e-5f, sc.name + " mtl_inv_exact vs ref");
        assert_close(cpu_inv_exact.output, mtl_inv_exact.output, 1e-5f, sc.name + " mtl_inv_exact vs cpu");

        const auto mtl_inv_scaled_false = run_snake_module(
            metal, BackendType::Metal, sc.input_shape, sc.alpha_shape, sc.channels,
            sc.layout, ModuleCallMode::LayoutDefaultFalse, vx, va, &vinv_scaled);
        const auto mtl_inv_scaled_true = run_snake_module(
            metal, BackendType::Metal, sc.input_shape, sc.alpha_shape, sc.channels,
            sc.layout, ModuleCallMode::LayoutOptInTrue, vx, va, &vinv_scaled);
        require(mtl_inv_scaled_false.snake_nodes == 0 && mtl_inv_scaled_false.cont_nodes == 0,
            sc.name + " mtl_inv_scaled_false topology");
        require(mtl_inv_scaled_true.snake_nodes == 0 && mtl_inv_scaled_true.cont_nodes == 0,
            sc.name + " mtl_inv_scaled_true topology");
        assert_close(ref_inv_scaled, mtl_inv_scaled_true.output, 1e-5f, sc.name + " mtl_inv_scaled vs ref");
        assert_close(cpu_inv_scaled.output, mtl_inv_scaled_true.output, 1e-5f, sc.name + " mtl_inv_scaled vs cpu");
        assert_bitwise_equal(mtl_inv_scaled_false.output, mtl_inv_scaled_true.output,
            sc.name + " mtl_inv_scaled opt-in vs default");
    }
    // Verify non-F32 (F16) input/alpha/inverse_alpha cast parity through ensure_f32().
    {
        const auto shape = TensorShape::from_dims({2, 8, 5});
        const auto alpha_shape = TensorShape::from_dims({8});
        const auto vx_f32 = make_values(static_cast<size_t>(shape.num_elements()), 2.0f, 0.4f);
        auto va_f32 = make_values(8, 1.0f, 0.5f);
        for (float & a : va_f32) {
            a = std::fabs(a) + 0.5f;
        }
        std::vector<ggml_fp16_t> vx_f16(vx_f32.size());
        std::vector<ggml_fp16_t> va_f16(va_f32.size());
        std::vector<ggml_fp16_t> vinv_f16(va_f32.size());
        std::vector<float> vx_q(vx_f32.size());
        std::vector<float> va_q(va_f32.size());
        std::vector<float> vinv_q(va_f32.size());
        for (size_t i = 0; i < vx_f32.size(); ++i) {
            vx_f16[i] = ggml_fp32_to_fp16(vx_f32[i]);
            vx_q[i] = ggml_fp16_to_fp32(vx_f16[i]);
        }
        for (size_t i = 0; i < va_f32.size(); ++i) {
            va_f16[i] = ggml_fp32_to_fp16(va_f32[i]);
            va_q[i] = ggml_fp16_to_fp32(va_f16[i]);
            vinv_f16[i] = ggml_fp32_to_fp16(0.73f / va_q[i]);
            vinv_q[i] = ggml_fp16_to_fp32(vinv_f16[i]);
        }
        for (bool use_inv : {false, true}) {
            const auto ref = expected_snake_module(
                vx_q, va_q, use_inv ? &vinv_q : nullptr, 8, 5, Conv1dLayout::ChannelsFirst, false);
            struct Target {
                ggml_backend_t backend;
                BackendType type;
            };
            const Target targets[] = {{cpu, BackendType::Cpu}, {metal, BackendType::Metal}};
            for (const auto & target : targets) {
                if (target.backend == nullptr) {
                    continue;
                }
                GraphRunner gr(target.backend);
                engine::core::ModuleBuildContext ctx{gr.ctx, "snake1d_f16_test", target.type};
                const auto input = engine::core::make_tensor(ctx, GGML_TYPE_F16, shape);
                engine::modules::Snake1dWeights weights;
                weights.alpha = engine::core::make_tensor(ctx, GGML_TYPE_F16, alpha_shape);
                ggml_set_input(input.tensor);
                ggml_set_input(weights.alpha.tensor);
                if (use_inv) {
                    weights.inverse_alpha = engine::core::make_tensor(ctx, GGML_TYPE_F16, alpha_shape);
                    ggml_set_input(weights.inverse_alpha->tensor);
                }
                const auto out = build_snake_module(
                    ctx, input, weights, 8, Conv1dLayout::ChannelsFirst, ModuleCallMode::DefaultThreeArg);
                require(out.type == GGML_TYPE_F32, "Snake1dModule F16 input must output F32");
                ggml_set_output(out.tensor);
                ggml_build_forward_expand(gr.graph, out.tensor);
                const auto ops = count_graph_ops(gr.graph);
                require(ops.snake_nodes == 0, "Snake1dModule F16 default build must remain unfused");
                gr.allocate();
                ggml_backend_tensor_set(input.tensor, vx_f16.data(), 0, vx_f16.size() * sizeof(ggml_fp16_t));
                ggml_backend_tensor_set(weights.alpha.tensor, va_f16.data(), 0, va_f16.size() * sizeof(ggml_fp16_t));
                if (use_inv) {
                    ggml_backend_tensor_set(
                        weights.inverse_alpha->tensor, vinv_f16.data(), 0, vinv_f16.size() * sizeof(ggml_fp16_t));
                }
                gr.compute();
                std::vector<float> got(static_cast<size_t>(ggml_nelements(out.tensor)));
                ggml_backend_tensor_get(out.tensor, got.data(), 0, got.size() * sizeof(float));
                assert_close(ref, got, 1e-5f,
                    std::string("f16_") + (use_inv ? "inv_" : "unfused_") +
                    (target.type == BackendType::Metal ? "metal" : "cpu"));
            }
        }
    }
}

}  // namespace

int main() {
    engine::core::ensure_backends_loaded();
    auto cpu_reg = ggml_backend_reg_by_name("CPU");
    ggml_backend_t cpu = nullptr;
    if (cpu_reg && ggml_backend_reg_dev_count(cpu_reg) > 0) {
        cpu = ggml_backend_dev_init(ggml_backend_reg_dev_get(cpu_reg, 0), nullptr);
    }
    auto metal_reg = ggml_backend_reg_by_name("MTL");
    ggml_backend_t metal = nullptr;
    if (metal_reg && ggml_backend_reg_dev_count(metal_reg) > 0) {
        metal = ggml_backend_dev_init(ggml_backend_reg_dev_get(metal_reg, 0), nullptr);
    }

    int status = 0;
    try {
        require(cpu != nullptr, "CPU backend is required for the Snake1d reference");
        test_snake_module_dispatch();
        test_snake_module_numerical(cpu, metal);
        if (metal != nullptr) {
            test_snake_1d(metal, cpu);
            std::cout << "snake1d_metal_test: ok\n";
        } else {
#ifdef ENGINE_TEST_EXPECT_METAL
            std::cout << "snake1d_metal_test: cpu ok, metal unavailable (skipping metal checks)\n";
            status = 77;
#else
            std::cout << "snake1d_metal_test: ok (cpu only)\n";
#endif
        }
    } catch (const std::exception & ex) {
        std::cerr << "snake1d_metal_test: failed: " << ex.what() << "\n";
        status = 1;
    }
    if (cpu) ggml_backend_free(cpu);
    if (metal) ggml_backend_free(metal);
    return status;
}
