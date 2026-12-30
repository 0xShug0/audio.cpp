#include "test_cpu_threads.h"
#include "engine/framework/modules/asr_helpers.h"
#include "engine/framework/modules/speech_encoders/conformer_encoder_runtime.h"
#include "engine/framework/core/backend.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/attention_modules.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/conditioning_modules.h"
#include "engine/framework/modules/conformer_modules.h"
#include "engine/framework/modules/convnext_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/positional_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/weight_binding.h"
#include "engine/framework/runtime/graph_optimizer.h"

#include <ggml-alloc.h>
#include "vulkan_q4_f32_tiles_test_util.h"

#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <unordered_map>

namespace {

constexpr size_t kTestGraphBytes = 128 * 1024 * 1024;
constexpr size_t kTestGraphNodes = 4096;

void require(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void require_allclose(
    const std::vector<float> & actual,
    const std::vector<float> & expected,
    float atol,
    const std::string & label) {
    if (actual.size() != expected.size()) {
        throw std::runtime_error(label + " size mismatch");
    }
    for (size_t i = 0; i < actual.size(); ++i) {
        const float diff = std::fabs(actual[i] - expected[i]);
        if (!std::isfinite(diff) || diff > atol) {
            std::ostringstream oss;
            oss << label << " mismatch at " << i << ": expected " << expected[i] << ", got " << actual[i]
                << ", diff=" << diff;
            throw std::runtime_error(oss.str());
        }
    }
}

void require_max_abs_diff_below(
    const std::vector<float> & actual,
    const std::vector<float> & expected,
    float max_allowed,
    double mean_allowed,
    const std::string & label) {
    if (actual.size() != expected.size()) {
        throw std::runtime_error(label + " size mismatch");
    }
    float max_diff = 0.0f;
    size_t max_index = 0;
    double mean_diff = 0.0;
    for (size_t i = 0; i < actual.size(); ++i) {
        const float diff = std::fabs(actual[i] - expected[i]);
        mean_diff += diff;
        if (diff > max_diff) {
            max_diff = diff;
            max_index = i;
        }
    }
    mean_diff /= static_cast<double>(actual.size());
    if (max_diff > max_allowed || mean_diff > mean_allowed) {
        std::ostringstream oss;
        oss << label << " drift exceeds bounds: max diff " << max_diff << " (limit " << max_allowed << ")"
            << ", mean diff=" << mean_diff << " (limit " << mean_allowed << ")"
            << " at " << max_index << " (expected " << expected[max_index]
            << ", got " << actual[max_index] << ")";
        throw std::runtime_error(oss.str());
    }
}

std::vector<float> project_sequence(
    const std::vector<float> & input,
    int64_t rows,
    int64_t in_features,
    const std::vector<float> & weight,
    int64_t out_features) {
    std::vector<float> output(static_cast<size_t>(rows * out_features), 0.0f);
    for (int64_t row = 0; row < rows; ++row) {
        for (int64_t out = 0; out < out_features; ++out) {
            float sum = 0.0f;
            for (int64_t in = 0; in < in_features; ++in) {
                sum += input[static_cast<size_t>(row * in_features + in)] *
                    weight[static_cast<size_t>(out * in_features + in)];
            }
            output[static_cast<size_t>(row * out_features + out)] = sum;
        }
    }
    return output;
}

struct CpuModuleRunner {
    engine::core::BackendConfig backend_config{engine::core::BackendType::Cpu, 0, engine::test::cpu_threads(4)};
    ggml_backend_t backend = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    ggml_context * ggml = nullptr;
    engine::core::ModuleBuildContext ctx{};

    CpuModuleRunner() {
        backend = engine::core::init_backend(backend_config);
        ggml_init_params params{};
        params.mem_size = kTestGraphBytes;
        params.mem_buffer = nullptr;
        params.no_alloc = true;
        ggml = ggml_init(params);
        if (ggml == nullptr) {
            throw std::runtime_error("failed to init test ggml context");
        }
        ctx.ggml = ggml;
        ctx.module_instance_name = "encoder_module_test";
    }

    ~CpuModuleRunner() {
        if (buffer != nullptr) {
            ggml_backend_buffer_free(buffer);
        }
        if (ggml != nullptr) {
            ggml_free(ggml);
        }
        if (backend != nullptr) {
            ggml_backend_free(backend);
        }
    }

    engine::core::TensorValue make_f32(const engine::core::TensorShape & shape) {
        return engine::core::make_tensor(ctx, GGML_TYPE_F32, shape);
    }

    engine::core::TensorValue make_i32(const engine::core::TensorShape & shape) {
        return engine::core::make_tensor(ctx, GGML_TYPE_I32, shape);
    }

    void allocate_tensors() {
        if (buffer != nullptr) {
            return;
        }
        buffer = ggml_backend_alloc_ctx_tensors(ggml, backend);
        if (buffer == nullptr) {
            throw std::runtime_error("failed to allocate test backend tensors");
        }
    }

    std::vector<float> run_f32(const engine::core::TensorValue & output) {
        allocate_tensors();
        ggml_cgraph * graph = ggml_new_graph_custom(ggml, kTestGraphNodes, false);
        ggml_build_forward_expand(graph, output.tensor);
        ggml_backend_graph_compute(backend, graph);
        std::vector<float> values;
        engine::core::read_tensor_f32_into(output.tensor, values);
        return values;
    }
};

using ModuleRunner = CpuModuleRunner;

void test_batched_linear_projection() {
    using namespace engine;
    using core::TensorShape;
    const std::vector<float> weights{2, -1, 1, 1, 0, 2};
    const std::vector<float> bias{0.5f, -1};
    std::vector<float> values(12 * 3);
    for (size_t i = 0; i < values.size(); ++i) values[i] = static_cast<float>(i) - 17;

    for (const auto shape : {TensorShape::from_dims({3, 4, 3}), TensorShape::from_dims({2, 3, 2, 3})}) {
        CpuModuleRunner runner;
        const auto input = runner.make_f32(shape);
        const auto weight = runner.make_f32(TensorShape::from_dims({2, 3}));
        const auto offset = runner.make_f32(TensorShape::from_dims({2}));
        modules::LinearConfig config{3, 2, shape.rank == 4};
        const modules::LinearWeights params{weight, offset};
        const auto flat = modules::LinearModule(config).build(runner.ctx, input, params);
        config.preserve_batch_dims = true;
        const auto batched = modules::LinearModule(config).build(runner.ctx, input, params);
        core::validate_shape(batched, shape.with_last_dim(2), "batched projection");
        // Output shape alone cannot distinguish a batched matmul from a reshaped flat one.
        for (const auto & output : {flat, batched}) {
            const auto * op = output.tensor;
            while (op->op == GGML_OP_RESHAPE || op->op == GGML_OP_ADD) op = op->src[0];
            require(op->op == GGML_OP_MUL_MAT, "expected a projection");
            if (output.tensor == flat.tensor) {
                require(op->ne[1] == 12, "default projection flattens rows");
            } else {
                require(op->ne[1] == input.tensor->ne[1] && op->ne[2] == input.tensor->ne[2] &&
                    op->ne[3] == input.tensor->ne[3], "batched projection preserves leading dimensions");
            }
        }
        runner.allocate_tensors();
        core::write_tensor_f32(input, values);
        core::write_tensor_f32(weight, weights);
        core::write_tensor_f32(offset, bias);
        auto expected = project_sequence(values, 12, 3, weights, 2);
        if (config.use_bias)
            for (size_t i = 0; i < expected.size(); ++i) expected[i] += bias[i % 2];
        require_allclose(runner.run_f32(flat), expected, 0, "flat projection");
        require_allclose(runner.run_f32(batched), expected, 0, "batched projection");
    }
}

void test_factorized_linear_projection() {
    using engine::core::TensorShape;
    using engine::core::write_tensor_f32;
    CpuModuleRunner runner;
    const auto input = runner.make_f32(TensorShape::from_dims({1, 2, 3}));
    const auto first = runner.make_f32(TensorShape::from_dims({2, 3}));
    const auto last = runner.make_f32(TensorShape::from_dims({3, 2}));
    const auto bias = runner.make_f32(TensorShape::from_dims({3}));
    const auto output = engine::modules::LinearModule({3, 3, true})
        .build(runner.ctx, input, {last, bias, first});
    require(output.shape.rank == input.shape.rank && output.shape.dims == input.shape.dims, "factorized projection preserves leading dimensions");
    runner.allocate_tensors();
    write_tensor_f32(input, {1, 2, 3, -1, 1, 2});
    write_tensor_f32(first, {2, -1, 1, 1, 0, 2});
    write_tensor_f32(last, {1, 2, -1, 1, 3, -2});
    write_tensor_f32(bias, {0.5F, -1, 2});
    require_allclose(runner.run_f32(output), {17.5F, 3, -3, 5.5F, 3, -7}, 1e-6F,
        "factorized projection with output bias");
}

void test_factorized_linear_cuda_f16_graph() {
    using namespace engine;
    using core::TensorShape;
    CpuModuleRunner runner;
    auto ctx = runner.ctx;
    // Exercise CUDA graph construction on hosts without a CUDA device.
    ctx.backend_type = core::BackendType::Cuda;
    const auto input = core::make_tensor(ctx, GGML_TYPE_F16, TensorShape::from_dims({4, 8}));
    const auto first = core::make_tensor(ctx, GGML_TYPE_F16, TensorShape::from_dims({6, 8}));
    const auto last = core::make_tensor(ctx, GGML_TYPE_F16, TensorShape::from_dims({10, 6}));
    const auto bias = runner.make_f32(TensorShape::from_dims({10}));
    modules::LinearConfig config{8, 10, true};
    config.cuda_f16_output = true;

    const auto output = modules::LinearModule(config).build(ctx, input, {last, bias, first});
    core::validate_shape(output, TensorShape::from_dims({4, 10}), "factorized FP16 output");
    require(output.tensor->type == GGML_TYPE_F16, "factorized CUDA projection must preserve FP16 output");
}

void test_linear_vulkan_q4_0_f32_lowering_opt_in() {
    using namespace engine;
    using core::TensorShape;
    require(!modules::LinearConfig{}.vulkan_q4_0_f32_activation_lowering,
            "Vulkan Q4_0 F32 activation lowering must be opt-in");

    const auto find_mul_mat = [](ggml_tensor * node) -> ggml_tensor * {
        while (node != nullptr && node->op != GGML_OP_MUL_MAT) {
            node = node->src[0];
        }
        return node;
    };

    CpuModuleRunner runner;
    auto ctx = runner.ctx;
    ctx.backend_type = core::BackendType::Vulkan;
    const auto input = core::make_tensor(ctx, GGML_TYPE_F32, TensorShape::from_dims({4, 32}));
    const auto weight = core::make_tensor(ctx, GGML_TYPE_Q4_0, TensorShape::from_dims({10, 32}));

    {
        modules::LinearConfig config{32, 10, false};
        const auto out = modules::LinearModule(config).build(ctx, input, {weight, std::nullopt});
        ggml_tensor * mm = find_mul_mat(out.tensor);
        require(mm != nullptr && mm->op_params[1] == GGML_MUL_MAT_LOWERING_DEFAULT,
                "default LinearConfig must keep default matmul lowering");
    }
    {
        modules::LinearConfig config{32, 10, false};
        config.vulkan_f32_activation_lowering = true;
        const auto out = modules::LinearModule(config).build(ctx, input, {weight, std::nullopt});
        ggml_tensor * mm = find_mul_mat(out.tensor);
        require(mm != nullptr && mm->op_params[1] == GGML_MUL_MAT_LOWERING_VULKAN_F32_INPUTS,
                "vulkan_f32_activation_lowering must keep VULKAN_F32_INPUTS lowering");
    }
    {
        modules::LinearConfig config{32, 10, false};
        config.vulkan_q4_0_f32_activation_lowering = true;
        const auto out = modules::LinearModule(config).build(ctx, input, {weight, std::nullopt});
        ggml_tensor * mm = find_mul_mat(out.tensor);
        require(mm != nullptr && mm->op_params[1] == GGML_MUL_MAT_LOWERING_VULKAN_Q4_0_F32_INPUTS,
                "vulkan_q4_0_f32_activation_lowering must set VULKAN_Q4_0_F32_INPUTS lowering");
    }
    const auto expect_throws = [&](modules::LinearConfig config, const char * label) {
        bool threw = false;
        try {
            (void) modules::LinearModule(config).build(ctx, input, {weight, std::nullopt});
        } catch (const std::runtime_error &) {
            threw = true;
        }
        require(threw, label);
    };
    {
        modules::LinearConfig config{32, 10, false};
        config.vulkan_f32_activation_lowering = true;
        config.vulkan_q4_0_f32_activation_lowering = true;
        expect_throws(config, "combining Vulkan F32 and Q4_0 F32 activation lowerings must throw");
    }
    {
        modules::LinearConfig config{32, 10, false};
        config.vulkan_q4_0_f32_activation_lowering = true;
        config.metal_f32_activation_lowering = true;
        expect_throws(config, "combining Vulkan Q4_0 F32 and Metal F32 activation lowerings must throw");
    }
    {
        modules::LinearConfig config{32, 10, false};
        config.vulkan_q4_0_f32_activation_lowering = true;
        config.cuda_nvfp4_f16_activation_lowering = true;
        expect_throws(config, "combining Vulkan Q4_0 F32 and CUDA NVFP4 activation lowerings must throw");
    }
}

void test_linear_metal_q8_0_pair_lowering_opt_in() {
    using namespace engine;
    using core::TensorShape;
    require(!modules::LinearConfig{}.metal_q8_0_pair_lowering,
            "Metal Q8_0 pair lowering must be opt-in");
    {
        const modules::LinearConfig positional{
            32, 10, false, GGML_PREC_DEFAULT, false, false, false, false, true, true};
        require(positional.vulkan_q4_0_f32_activation_lowering &&
                positional.preserve_batch_dims &&
                !positional.metal_q8_0_pair_lowering,
                "metal_q8_0_pair_lowering must be appended to preserve positional LinearConfig init");
    }

    const auto find_mul_mat = [](ggml_tensor * node) -> ggml_tensor * {
        while (node != nullptr && node->op != GGML_OP_MUL_MAT) {
            node = node->src[0];
        }
        return node;
    };

    CpuModuleRunner runner;
    auto ctx = runner.ctx;
    ctx.backend_type = core::BackendType::Metal;
    const auto input = core::make_tensor(ctx, GGML_TYPE_F32, TensorShape::from_dims({2, 32}));
    const auto weight = core::make_tensor(ctx, GGML_TYPE_Q8_0, TensorShape::from_dims({10, 32}));

    {
        modules::LinearConfig config{32, 10, false};
        const auto out = modules::LinearModule(config).build(ctx, input, {weight, std::nullopt});
        ggml_tensor * mm = find_mul_mat(out.tensor);
        require(mm != nullptr && mm->op_params[1] == GGML_MUL_MAT_LOWERING_DEFAULT,
                "default LinearConfig must keep default matmul lowering");
    }
    {
        modules::LinearConfig config{32, 10, false};
        config.metal_q8_0_pair_lowering = true;
        const auto out = modules::LinearModule(config).build(ctx, input, {weight, std::nullopt});
        ggml_tensor * mm = find_mul_mat(out.tensor);
        require(mm != nullptr && mm->op_params[1] == GGML_MUL_MAT_LOWERING_METAL_Q8_0_PAIR,
                "metal_q8_0_pair_lowering must set METAL_Q8_0_PAIR lowering");
    }
    const auto expect_throws = [&](modules::LinearConfig config, const char * label) {
        bool threw = false;
        try {
            (void) modules::LinearModule(config).build(ctx, input, {weight, std::nullopt});
        } catch (const std::runtime_error &) {
            threw = true;
        }
        require(threw, label);
    };
    {
        modules::LinearConfig config{32, 10, false};
        config.metal_q8_0_pair_lowering = true;
        config.metal_f32_activation_lowering = true;
        expect_throws(config, "combining Metal Q8_0 pair and Metal F32 activation lowerings must throw");
    }
    {
        modules::LinearConfig config{32, 10, false};
        config.metal_q8_0_pair_lowering = true;
        config.vulkan_q4_0_f32_activation_lowering = true;
        expect_throws(config, "combining Metal Q8_0 pair and Vulkan Q4_0 F32 activation lowerings must throw");
    }
}

void test_vulkan_q4_0_f32_tile_configurations() {
    std::string error;
    require(check_vulkan_q4_0_f32_tile_configurations(error), error);
}

std::vector<float> make_patterned_f32(size_t count, float phase, float scale) {
    std::vector<float> values(count, 0.0f);
    for (size_t i = 0; i < count; ++i) {
        const float x = static_cast<float>(i);
        values[i] = scale * (std::sin(phase + 0.173f * x) + 0.5f * std::cos(phase * 0.7f + 0.097f * x));
    }
    return values;
}

std::vector<float> make_global_attention_bias_for_test(int64_t frames, int64_t valid_frames) {
    std::vector<float> mask(static_cast<size_t>(frames * frames), -std::numeric_limits<float>::infinity());
    for (int64_t q = 0; q < valid_frames; ++q) {
        for (int64_t k = 0; k < valid_frames; ++k) {
            mask[static_cast<size_t>(q * frames + k)] = 0.0f;
        }
    }
    for (int64_t q = valid_frames; q < frames; ++q) {
        mask[static_cast<size_t>(q * frames + q)] = 0.0f;
    }
    return mask;
}

std::vector<int32_t> make_keep_mask_for_test(int64_t frames, int64_t valid_frames) {
    std::vector<int32_t> mask(static_cast<size_t>(frames), 0);
    for (int64_t i = 0; i < valid_frames; ++i) {
        mask[static_cast<size_t>(i)] = 1;
    }
    return mask;
}

bool backend_is_available(engine::core::BackendType type) {
    try {
        ModuleRunner runner;
        runner.backend_config.type = type;
        if (runner.backend != nullptr) {
            ggml_backend_free(runner.backend);
            runner.backend = nullptr;
        }
        runner.backend = engine::core::init_backend(runner.backend_config);
        return true;
    } catch (...) {
        return false;
    }
}

engine::runtime::GraphOptimizationBackend graph_optimizer_backend_for_test(engine::core::BackendType type) {
    switch (type) {
        case engine::core::BackendType::Cpu:
            return engine::runtime::GraphOptimizationBackend::Cpu;
        case engine::core::BackendType::Cuda:
        case engine::core::BackendType::Hip:
            return engine::runtime::GraphOptimizationBackend::Gpu;
        case engine::core::BackendType::Vulkan:
        case engine::core::BackendType::Metal:
        case engine::core::BackendType::WebGPU:
        case engine::core::BackendType::Sycl:
        case engine::core::BackendType::BestAvailable:
            return engine::runtime::GraphOptimizationBackend::Other;
    }
    return engine::runtime::GraphOptimizationBackend::Other;
}

void set_runner_backend(ModuleRunner & runner, engine::core::BackendType type) {
    runner.backend_config.type = type;
    if (runner.backend != nullptr) {
        ggml_backend_free(runner.backend);
        runner.backend = nullptr;
    }
    runner.backend = engine::core::init_backend(runner.backend_config);
}

void test_cuda_f16_lowerings_default_off() {
    using namespace engine;
    require(!modules::LinearConfig{}.cuda_f16_output, "FP16 Linear must be opt-in");
    require(!modules::NormConfig{}.cuda_f16_output, "FP16 LayerNorm must be opt-in");
    require(!modules::GroupNormConfig{}.cuda_f16_output, "FP16 GroupNorm must be opt-in");
    require(!modules::Conv2dConfig{}.cuda_cudnn && !modules::Conv2dConfig{}.cuda_f16_output,
        "cuDNN Conv2D and FP16 output must be opt-in");
    static_assert(static_cast<int>(modules::ScaledDotProductAttentionLowering::ExplicitCpuPerHead) == 3);
    (void) []() -> modules::SiluModule { return {}; }();
    (void) []() -> modules::AddModule { return {}; }();
    (void) []() -> modules::MulModule { return {}; }();
}

void test_mul_optional_broadcasting() {
    using namespace engine;
    using core::TensorShape;
    struct Case {
        TensorShape shape, rhs_shape;
        std::vector<float> input, rhs, expected;
    };
    const std::vector<Case> cases = {
        {TensorShape::from_dims({2, 3}), TensorShape::from_dims({2, 3}),
         {1, -2, 3, 4, -5, 6}, {2, -1, .5F, 4, 2, -.5F}, {2, 2, 1.5F, 16, -10, -3}},
        {TensorShape::from_dims({2, 3}), TensorShape::from_dims({1}),
         {1, -2, 3, 4, -5, 6}, {-2}, {-2, 4, -6, -8, 10, -12}},
        {TensorShape::from_dims({2, 3}), TensorShape::from_dims({1, 3}),
         {1, -2, 3, 4, -5, 6}, {2, -1, .5F}, {2, 2, 1.5F, 8, 5, 3}},
        {TensorShape::from_dims({2, 3}), TensorShape::from_dims({2, 1}),
         {1, -2, 3, 4, -5, 6}, {2, -1}, {2, -4, 6, -4, 5, -6}},
        {TensorShape::from_dims({2, 2, 3}), TensorShape::from_dims({1, 2, 1}),
         {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, {2, -1},
         {2, 4, 6, -4, -5, -6, 14, 16, 18, -10, -11, -12}},
        {TensorShape::from_dims({4, 2}), TensorShape::from_dims({2, 2}),
         {1, 2, 3, 4, 5, 6, 7, 8}, {2, -1, 3, .5F}, {2, -2, 9, 2, 10, -6, 21, 4}},
    };
    for (size_t i = 0; i < cases.size(); ++i) {
        const auto & c = cases[i];
        CpuModuleRunner runner;
        const auto input = runner.make_f32(c.shape), rhs = runner.make_f32(c.rhs_shape);
        std::optional<core::TensorValue> strict;
        bool rejected = false;
        try {
            strict = modules::MulModule().build(runner.ctx, input, rhs);
        } catch (const std::runtime_error &) {
            rejected = true;
        }
        require(rejected == (i != 0), "Mul default shape validation changed");
        const auto output = modules::MulModule(true).build(runner.ctx, input, rhs);
        core::validate_shape(output, c.shape, "Mul broadcast output");
        require(output.type == GGML_TYPE_F32, "Mul output type changed");
        auto * graph = ggml_new_graph_custom(runner.ggml, kTestGraphNodes, false);
        ggml_build_forward_expand(graph, output.tensor);
        for (int node = 0; node < ggml_graph_n_nodes(graph); ++node)
            require(ggml_graph_node(graph, node)->op != GGML_OP_REPEAT, "Mul materialized a broadcast");
        runner.allocate_tensors();
        core::write_tensor_f32(input, c.input);
        core::write_tensor_f32(rhs, c.rhs);
        require_allclose(runner.run_f32(output), c.expected, 0, "Mul optional broadcast");
        if (strict) require_allclose(runner.run_f32(*strict), c.expected, 0, "Mul unchanged default");
    }
    CpuModuleRunner runner;
    const auto input = runner.make_f32(TensorShape::from_dims({2, 3}));
    for (const auto & shape : {TensorShape::from_dims({4, 3}), TensorShape::from_dims({1, 2})}) {
        bool rejected = false;
        try {
            (void)modules::MulModule(true).build(runner.ctx, input, runner.make_f32(shape));
        } catch (const std::runtime_error &) {
            rejected = true;
        }
        require(rejected, "Mul accepted incompatible RHS broadcasting");
    }
}


void test_mul_preserved_views() {
    using namespace engine;
    CpuModuleRunner runner;
    const auto packed = runner.make_f32(core::TensorShape::from_dims({2, 6}));
    const auto lhs = modules::SliceModule({1, 0, 3}).build(runner.ctx, packed);
    const auto rhs = modules::SliceModule({1, 3, 3}).build(runner.ctx, packed);
    const auto output = modules::MulModule(false, true).build(runner.ctx, lhs, rhs);
    require(output.tensor->src[0] == lhs.tensor && output.tensor->src[1] == rhs.tensor,
            "Mul preserved views were materialized");
    const auto broadcast_rhs = modules::SliceModule({0, 1, 1}).build(runner.ctx, rhs);
    const auto broadcast = modules::MulModule(true, true).build(runner.ctx, lhs, broadcast_rhs);
    const auto original = modules::MulModule().build(runner.ctx, lhs, rhs);
    runner.allocate_tensors();
    core::write_tensor_f32(packed, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
    require_allclose(runner.run_f32(output), {4, 10, 18, 70, 88, 108}, 0, "Mul strided views");
    require_allclose(runner.run_f32(original), {4, 10, 18, 70, 88, 108}, 0, "Mul default view handling");
    require_allclose(runner.run_f32(broadcast), {10, 22, 36, 70, 88, 108}, 0, "Mul strided broadcast");
}

void test_graph_optimizer_elides_metadata_nodes_without_changing_output() {
    CpuModuleRunner runner;
    auto input = runner.make_f32(engine::core::TensorShape::from_dims({2, 2}));
    auto reshaped = engine::core::reshape_tensor(runner.ctx, input, engine::core::TensorShape::from_dims({4}));
    auto output = engine::core::wrap_tensor(
        ggml_add(runner.ctx.ggml, reshaped.tensor, reshaped.tensor),
        reshaped.shape,
        GGML_TYPE_F32);

    ggml_cgraph * graph = ggml_new_graph_custom(runner.ggml, kTestGraphNodes, false);
    ggml_build_forward_expand(graph, output.tensor);

    // Safe here because the tensors are allocated without ggml_gallocr.
    engine::runtime::GraphOptimizationOptions options;
    options.enabled = true;
    options.elide_metadata_only_ops = true;
    const auto report = engine::runtime::optimize_graph(*graph, options);
    require(report.nodes_before > report.nodes_after, "graph optimizer should reduce node count");
    require(report.metadata_only_nodes_elided == 1, "graph optimizer should elide one reshape node");

    runner.allocate_tensors();
    engine::core::write_tensor_f32(input, {1.0f, -2.0f, 3.0f, -4.0f});
    ggml_backend_graph_compute(runner.backend, graph);

    std::vector<float> values;
    engine::core::read_tensor_f32_into(output.tensor, values);
    require_allclose(values, {2.0f, -4.0f, 6.0f, -8.0f}, 1.0e-6f, "graph optimizer output");
}

void test_graph_optimizer_two_sided_broadcast_binary_matches_repeat() {
    auto run_case = [](engine::core::BackendType backend_type, const std::string & backend_label) {
        ModuleRunner runner;
        set_runner_backend(runner, backend_type);

        auto full_shape = engine::core::TensorShape::from_dims({3, 4});
        auto full_like = runner.make_f32(full_shape);
        auto row = runner.make_f32(engine::core::TensorShape::from_dims({1, 4}));
        auto col = runner.make_f32(engine::core::TensorShape::from_dims({3, 1}));
        auto row_repeat = engine::core::wrap_tensor(
            ggml_repeat(runner.ctx.ggml, row.tensor, full_like.tensor),
            full_shape,
            GGML_TYPE_F32);
        auto output = engine::core::wrap_tensor(
            ggml_add(runner.ctx.ggml, row_repeat.tensor, col.tensor),
            full_shape,
            GGML_TYPE_F32);

        ggml_cgraph * graph = ggml_new_graph_custom(runner.ggml, kTestGraphNodes, false);
        ggml_build_forward_expand(graph, output.tensor);
        auto options = engine::runtime::graph_optimization_options_for_backend(
            graph_optimizer_backend_for_test(backend_type),
            true);
        const auto report = engine::runtime::optimize_graph(*graph, options);
        require(report.two_sided_broadcast_repeats_folded == 1,
                "graph optimizer should fold one two-sided broadcast repeat on " + backend_label);
        require(report.candidate_two_sided_broadcast_repeats == 0,
                "two-sided broadcast candidate should be consumed on " + backend_label);

        runner.allocate_tensors();
        engine::core::write_tensor_f32(row, {10.0f, 20.0f, 30.0f, 40.0f});
        engine::core::write_tensor_f32(col, {1.0f, 2.0f, 3.0f});
        ggml_backend_graph_compute(runner.backend, graph);

        std::vector<float> values;
        engine::core::read_tensor_f32_into(output.tensor, values);
        require_allclose(
            values,
            {
                11.0f, 21.0f, 31.0f, 41.0f,
                12.0f, 22.0f, 32.0f, 42.0f,
                13.0f, 23.0f, 33.0f, 43.0f,
            },
            1.0e-6f,
            "two-sided broadcast binary " + backend_label);
    };

    run_case(engine::core::BackendType::Cpu, "cpu");
    if (backend_is_available(engine::core::BackendType::Cuda)) {
        run_case(engine::core::BackendType::Cuda, "cuda");
    } else {
        std::cout << "encoder_module_test: skipping cuda two-sided broadcast\n";
    }
}

void test_graph_optimizer_unary_broadcast_scale_matches_repeat() {
    auto run_case = [](engine::core::BackendType backend_type, const std::string & backend_label) {
        ModuleRunner runner;
        set_runner_backend(runner, backend_type);

        auto full_shape = engine::core::TensorShape::from_dims({3, 4});
        auto full_like = runner.make_f32(full_shape);
        auto scalar = runner.make_f32(engine::core::TensorShape::from_dims({1}));
        auto scalar_repeat = engine::core::wrap_tensor(
            ggml_repeat(runner.ctx.ggml, scalar.tensor, full_like.tensor),
            full_shape,
            GGML_TYPE_F32);
        auto output = engine::core::wrap_tensor(
            ggml_scale(runner.ctx.ggml, scalar_repeat.tensor, 2.5f),
            full_shape,
            GGML_TYPE_F32);

        ggml_cgraph * graph = ggml_new_graph_custom(runner.ggml, kTestGraphNodes, false);
        ggml_build_forward_expand(graph, output.tensor);
        auto options = engine::runtime::graph_optimization_options_for_backend(
            graph_optimizer_backend_for_test(backend_type),
            true);
        const auto report = engine::runtime::optimize_graph(*graph, options);
        require(report.unary_broadcast_repeats_folded == 1,
                "graph optimizer should fold one unary broadcast repeat on " + backend_label);

        runner.allocate_tensors();
        engine::core::write_tensor_f32(scalar, {4.0f});
        ggml_backend_graph_compute(runner.backend, graph);

        std::vector<float> values;
        engine::core::read_tensor_f32_into(output.tensor, values);
        require_allclose(
            values,
            {10.0f, 10.0f, 10.0f, 10.0f, 10.0f, 10.0f, 10.0f, 10.0f, 10.0f, 10.0f, 10.0f, 10.0f},
            1.0e-6f,
            "unary broadcast scale " + backend_label);
    };

    run_case(engine::core::BackendType::Cpu, "cpu");
    if (backend_is_available(engine::core::BackendType::Cuda)) {
        run_case(engine::core::BackendType::Cuda, "cuda");
    } else {
        std::cout << "encoder_module_test: skipping cuda unary broadcast scale\n";
    }
}

void test_graph_optimizer_keeps_view_lifetimes() {
    // Each step reads one buffer twice, directly and through a view. ggml_gallocr has to see the view, or it gives
    // the buffer to the first reader while the view still needs it.
    auto run_case = [](engine::runtime::GraphOptimizationBackend optimizer_backend, const std::string & label) {
        ModuleRunner runner;
        set_runner_backend(runner, engine::core::BackendType::Cpu);
        ggml_context * g = runner.ctx.ggml;

        auto input = runner.make_f32(engine::core::TensorShape::from_dims({8}));
        ggml_set_input(input.tensor);
        ggml_tensor * x = ggml_scale(g, input.tensor, 1.0f);
        for (int step = 0; step < 3; ++step) {
            ggml_tensor * doubled = ggml_add(g, x, x);
            x = ggml_add(g, ggml_scale(g, doubled, 3.0f), ggml_view_1d(g, doubled, 8, 0));
        }
        ggml_set_output(x);

        ggml_cgraph * graph = ggml_new_graph_custom(runner.ggml, kTestGraphNodes, false);
        ggml_build_forward_expand(graph, x);
        engine::runtime::optimize_graph(*graph, optimizer_backend, true);
        std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> allocator(
            ggml_gallocr_new(ggml_backend_get_default_buffer_type(runner.backend)), ggml_gallocr_free);
        require(ggml_gallocr_alloc_graph(allocator.get(), graph), "allocate view lifetime graph with " + label);

        const std::vector<float> values = make_patterned_f32(8, 0.3f, 1.0f);
        engine::core::write_tensor_f32(input, values);
        ggml_backend_graph_compute(runner.backend, graph);
        std::vector<float> expected = values;
        for (float & value : expected) {
            value *= 512.0f;
        }
        std::vector<float> actual;
        engine::core::read_tensor_f32_into(x, actual);
        require_allclose(actual, expected, 1.0e-3f, "view lifetime graph with " + label);
    };
    run_case(engine::runtime::GraphOptimizationBackend::Cpu, "cpu options");
    run_case(engine::runtime::GraphOptimizationBackend::Gpu, "gpu options");
}

void test_graph_optimizer_keeps_copies_that_back_views() {
    // reshape(cont(x)) with x already contiguous, then strided even/odd views (rotary-style pairs). The views keep
    // the CONT as view_src, so folding it must not leave them without storage under ggml_gallocr.
    auto run_case = [](engine::core::BackendType backend_type,
                       engine::runtime::GraphOptimizationBackend optimizer_backend,
                       const std::string & label) {
        ModuleRunner runner;
        set_runner_backend(runner, backend_type);
        ggml_context * g = runner.ctx.ggml;

        auto input = runner.make_f32(engine::core::TensorShape::from_dims({3, 8}));
        ggml_set_input(input.tensor);
        ggml_tensor * x = ggml_scale(g, input.tensor, 1.0f);
        ggml_tensor * pairs = ggml_reshape_3d(g, ggml_cont(g, x), 2, 4, 3);
        ggml_tensor * even = ggml_view_3d(g, pairs, 1, 4, 3, pairs->nb[1], pairs->nb[2], 0);
        ggml_tensor * odd = ggml_view_3d(g, pairs, 1, 4, 3, pairs->nb[1], pairs->nb[2], ggml_element_size(pairs));
        ggml_tensor * output = ggml_mul(g, even, odd);
        ggml_set_output(output);

        ggml_cgraph * graph = ggml_new_graph_custom(runner.ggml, kTestGraphNodes, false);
        ggml_build_forward_expand(graph, output);
        auto options = engine::runtime::graph_optimization_options_for_backend(optimizer_backend, true);
        // Runtimes that allocate with ggml_gallocr keep views in the schedule.
        options.elide_metadata_only_ops = false;
        engine::runtime::optimize_graph(*graph, options);

        std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> allocator(
            ggml_gallocr_new(ggml_backend_get_default_buffer_type(runner.backend)), ggml_gallocr_free);
        require(ggml_gallocr_alloc_graph(allocator.get(), graph), "allocate view-of-copy graph on " + label);
        for (const ggml_tensor * view : {pairs, even, odd}) {
            require(view->view_src->buffer != nullptr && view->data != nullptr,
                    "graph optimizer left a view of a folded copy without storage on " + label);
        }

        const std::vector<float> values = make_patterned_f32(24, 0.3f, 1.0f);
        engine::core::write_tensor_f32(input, values);
        ggml_backend_graph_compute(runner.backend, graph);

        std::vector<float> expected(12);
        for (size_t i = 0; i < expected.size(); ++i) {
            expected[i] = values[2 * i] * values[2 * i + 1];
        }
        std::vector<float> actual;
        engine::core::read_tensor_f32_into(output, actual);
        require_allclose(actual, expected, 0.0f, "view of folded copy " + label);
    };

    run_case(engine::core::BackendType::Cpu, engine::runtime::GraphOptimizationBackend::Cpu, "cpu");
    run_case(engine::core::BackendType::Cpu, engine::runtime::GraphOptimizationBackend::Gpu, "cpu with gpu options");
    if (backend_is_available(engine::core::BackendType::Cuda)) {
        run_case(engine::core::BackendType::Cuda, engine::runtime::GraphOptimizationBackend::Gpu, "cuda");
    } else {
        std::cout << "encoder_module_test: skipping cuda view of folded copy\n";
    }

    // A copy that no view aliases is still folded.
    ModuleRunner runner;
    auto input = runner.make_f32(engine::core::TensorShape::from_dims({4}));
    ggml_tensor * x = ggml_scale(runner.ctx.ggml, input.tensor, 2.0f);
    ggml_tensor * output = ggml_mul(runner.ctx.ggml, ggml_cont(runner.ctx.ggml, x), x);
    ggml_cgraph * graph = ggml_new_graph_custom(runner.ggml, kTestGraphNodes, false);
    ggml_build_forward_expand(graph, output);
    const auto report = engine::runtime::optimize_graph(*graph, engine::runtime::GraphOptimizationBackend::Cpu, true);
    require(report.identity_materializations_elided == 1, "graph optimizer should still fold an unaliased copy");
}

void test_relative_attention_fused_qkv_matches_split_and_cached_pos() {
    const int64_t batch = 1;
    const int64_t frames = 3;
    const int64_t hidden = 4;
    const int64_t heads = 2;
    const int64_t pos_frames = 2 * frames - 1;

    const std::vector<float> input_values = {
        0.10f, 0.20f, -0.30f, 0.40f,
        0.25f, -0.15f, 0.05f, 0.30f,
        -0.10f, 0.35f, 0.45f, -0.20f,
    };
    const std::vector<float> pos_values = {
        0.05f, 0.10f, -0.05f, 0.15f,
        0.20f, -0.10f, 0.30f, -0.25f,
        -0.15f, 0.05f, 0.25f, 0.10f,
        0.12f, -0.08f, 0.18f, 0.04f,
        -0.07f, 0.16f, -0.11f, 0.09f,
    };

    const std::vector<float> q_weight = {
        0.20f, -0.10f, 0.05f, 0.30f,
        -0.25f, 0.15f, 0.40f, -0.05f,
        0.35f, 0.10f, -0.20f, 0.25f,
        0.05f, 0.30f, 0.15f, -0.10f,
    };
    const std::vector<float> k_weight = {
        -0.10f, 0.25f, 0.15f, 0.05f,
        0.20f, 0.05f, -0.30f, 0.10f,
        0.12f, -0.22f, 0.18f, 0.28f,
        0.08f, 0.14f, -0.12f, 0.32f,
    };
    const std::vector<float> v_weight = {
        0.30f, 0.05f, -0.10f, 0.20f,
        -0.05f, 0.18f, 0.22f, -0.15f,
        0.11f, -0.09f, 0.27f, 0.13f,
        0.07f, 0.26f, -0.04f, 0.19f,
    };
    std::vector<float> qkv_weight;
    qkv_weight.reserve(q_weight.size() + k_weight.size() + v_weight.size());
    qkv_weight.insert(qkv_weight.end(), q_weight.begin(), q_weight.end());
    qkv_weight.insert(qkv_weight.end(), k_weight.begin(), k_weight.end());
    qkv_weight.insert(qkv_weight.end(), v_weight.begin(), v_weight.end());
    const std::vector<float> out_weight = {
        0.15f, 0.05f, -0.20f, 0.25f,
        -0.12f, 0.18f, 0.22f, 0.08f,
        0.30f, -0.05f, 0.12f, 0.14f,
        0.10f, 0.16f, -0.08f, 0.20f,
    };
    const std::vector<float> pos_weight = {
        0.14f, -0.09f, 0.21f, 0.04f,
        0.07f, 0.25f, -0.11f, 0.16f,
        -0.13f, 0.18f, 0.09f, 0.22f,
        0.05f, 0.12f, 0.17f, -0.07f,
    };
    const std::vector<float> pos_bias_u = {
        0.10f, -0.20f,
        0.05f, 0.15f,
    };
    const std::vector<float> pos_bias_v = {
        -0.08f, 0.12f,
        0.07f, -0.03f,
    };

    auto make_relative_weights = [](CpuModuleRunner & runner, int64_t hidden_size, int64_t num_heads, bool fused, bool provide_projected_pos, int64_t batch_size, int64_t pos_frame_count) {
        engine::modules::RelativeAttentionWeights weights{
            {
                runner.make_f32(engine::core::TensorShape::from_dims({hidden_size, hidden_size})),
                std::nullopt,
                runner.make_f32(engine::core::TensorShape::from_dims({hidden_size, hidden_size})),
                std::nullopt,
                runner.make_f32(engine::core::TensorShape::from_dims({hidden_size, hidden_size})),
                std::nullopt,
                fused ? std::optional<engine::core::TensorValue>(runner.make_f32(engine::core::TensorShape::from_dims({hidden_size * 3, hidden_size}))) : std::nullopt,
                std::nullopt,
                runner.make_f32(engine::core::TensorShape::from_dims({hidden_size, hidden_size})),
                std::nullopt,
            },
            runner.make_f32(engine::core::TensorShape::from_dims({hidden_size, hidden_size})),
            runner.make_f32(engine::core::TensorShape::from_dims({num_heads, hidden_size / num_heads})),
            runner.make_f32(engine::core::TensorShape::from_dims({num_heads, hidden_size / num_heads})),
        };
        std::optional<engine::core::TensorValue> projected_pos;
        if (provide_projected_pos) {
            projected_pos = runner.make_f32(engine::core::TensorShape::from_dims({batch_size, pos_frame_count, hidden_size}));
        }
        return std::pair{weights, projected_pos};
    };

    auto write_relative_weights = [&](const engine::modules::RelativeAttentionWeights & weights,
                                      const std::optional<engine::core::TensorValue> & projected_pos) {
        engine::core::write_tensor_f32(weights.attention.q_weight, q_weight);
        engine::core::write_tensor_f32(weights.attention.k_weight, k_weight);
        engine::core::write_tensor_f32(weights.attention.v_weight, v_weight);
        if (weights.attention.qkv_weight.has_value()) {
            engine::core::write_tensor_f32(*weights.attention.qkv_weight, qkv_weight);
        }
        engine::core::write_tensor_f32(weights.attention.out_weight, out_weight);
        engine::core::write_tensor_f32(weights.pos_weight, pos_weight);
        engine::core::write_tensor_f32(weights.pos_bias_u, pos_bias_u);
        engine::core::write_tensor_f32(weights.pos_bias_v, pos_bias_v);
        if (projected_pos.has_value()) {
            engine::core::write_tensor_f32(*projected_pos, project_sequence(pos_values, pos_frames, hidden, pos_weight, hidden));
        }
    };

    CpuModuleRunner fused_runner;
    auto fused_input = fused_runner.make_f32(engine::core::TensorShape::from_dims({batch, frames, hidden}));
    auto fused_pos_emb = fused_runner.make_f32(engine::core::TensorShape::from_dims({batch, pos_frames, hidden}));
    auto [fused_weights, fused_projected_pos] = make_relative_weights(fused_runner, hidden, heads, true, false, batch, pos_frames);
    auto fused_output = engine::modules::RelativeSelfAttentionModule({hidden, heads, false, -1, -1, 0}).build(
        fused_runner.ctx,
        fused_input,
        fused_pos_emb,
        fused_weights,
        std::nullopt,
        std::nullopt,
        fused_projected_pos);
    fused_runner.allocate_tensors();
    engine::core::write_tensor_f32(fused_input, input_values);
    engine::core::write_tensor_f32(fused_pos_emb, pos_values);
    write_relative_weights(fused_weights, fused_projected_pos);
    const auto fused_values = fused_runner.run_f32(fused_output);
    const std::vector<float> expected_fused_values = {
        0.0190383f, 0.00988977f, 0.0295977f, 0.0188725f,
        0.0186866f, 0.00997738f, 0.0296115f, 0.0186434f,
        0.0197160f, 0.00805918f, 0.0315093f, 0.0185213f,
    };
    require_allclose(
        fused_values,
        expected_fused_values,
        1.0e-6f,
        "relative attention fused qkv golden output");

    CpuModuleRunner split_runner;
    auto split_input = split_runner.make_f32(engine::core::TensorShape::from_dims({batch, frames, hidden}));
    auto split_pos_emb = split_runner.make_f32(engine::core::TensorShape::from_dims({batch, pos_frames, hidden}));
    auto [split_weights, split_projected_pos] = make_relative_weights(split_runner, hidden, heads, false, false, batch, pos_frames);
    auto split_output = engine::modules::RelativeSelfAttentionModule({hidden, heads, false, -1, -1, 0}).build(
        split_runner.ctx,
        split_input,
        split_pos_emb,
        split_weights,
        std::nullopt,
        std::nullopt,
        split_projected_pos);
    split_runner.allocate_tensors();
    engine::core::write_tensor_f32(split_input, input_values);
    engine::core::write_tensor_f32(split_pos_emb, pos_values);
    write_relative_weights(split_weights, split_projected_pos);
    const auto split_values = split_runner.run_f32(split_output);
    require_allclose(fused_values, split_values, 1.0e-5f, "relative attention fused qkv vs split");

    CpuModuleRunner cached_runner;
    auto cached_input = cached_runner.make_f32(engine::core::TensorShape::from_dims({batch, frames, hidden}));
    auto cached_pos_emb = cached_runner.make_f32(engine::core::TensorShape::from_dims({batch, pos_frames, hidden}));
    auto [cached_weights, cached_projected_pos] = make_relative_weights(cached_runner, hidden, heads, true, true, batch, pos_frames);
    auto cached_output = engine::modules::RelativeSelfAttentionModule({hidden, heads, false, -1, -1, 0}).build(
        cached_runner.ctx,
        cached_input,
        cached_pos_emb,
        cached_weights,
        std::nullopt,
        std::nullopt,
        cached_projected_pos);
    cached_runner.allocate_tensors();
    engine::core::write_tensor_f32(cached_input, input_values);
    engine::core::write_tensor_f32(cached_pos_emb, pos_values);
    write_relative_weights(cached_weights, cached_projected_pos);
    const auto cached_values = cached_runner.run_f32(cached_output);
    require_allclose(fused_values, cached_values, 1.0e-5f, "relative attention cached projected pos");
}

void test_legacy_relative_position_layout() {
    CpuModuleRunner runner;
    const auto shape = engine::core::TensorShape::from_dims({1, 2, 2});
    auto input = runner.make_f32(shape), position = runner.make_f32(shape);
    engine::modules::RelativeAttentionWeights w;
    const auto matrix = engine::core::TensorShape::from_dims({2, 2});
    w.attention.q_weight = runner.make_f32(matrix);
    w.attention.k_weight = runner.make_f32(matrix);
    w.attention.v_weight = runner.make_f32(matrix);
    w.attention.out_weight = runner.make_f32(matrix);
    w.pos_weight = runner.make_f32(matrix);
    w.pos_bias_u = runner.make_f32(engine::core::TensorShape::from_dims({1, 2}));
    w.pos_bias_v = runner.make_f32(engine::core::TensorShape::from_dims({1, 2}));
    engine::modules::RelativeAttentionConfig config{2, 1, false};
    bool rejected = false;
    try { engine::modules::RelativeSelfAttentionModule(config).build(runner.ctx, input, position, w); }
    catch (const std::runtime_error &) { rejected = true; }
    require(rejected, "Default relative attention must retain its 2*T-1 position contract");
    config.legacy_position_layout = true;
    auto output = engine::modules::RelativeSelfAttentionModule(config).build(runner.ctx, input, position, w);
    runner.allocate_tensors();
    const std::vector<float> identity{1, 0, 0, 1};
    for (const auto & value : {w.attention.q_weight, w.attention.k_weight, w.attention.v_weight, w.attention.out_weight, w.pos_weight})
        engine::core::write_tensor_f32(value, identity);
    engine::core::write_tensor_f32(w.pos_bias_u, {0, 0});
    engine::core::write_tensor_f32(w.pos_bias_v, {0, 0});
    engine::core::write_tensor_f32(input, {1, 2, 3, 4});
    engine::core::write_tensor_f32(position, {0.2f, 0.4f, 0.6f, 0.8f});
    // Independent two-row reference. QK^T=[[5,11],[11,25]]. The original
    // ESPnet shift maps QP^T to [[2.2,0],[2.2,5]]. Q,K,V and output are identity.
    const double p0 = 1.0 / (1.0 + std::exp((11.0 - 7.2) / std::sqrt(2.0)));
    const double p1 = 1.0 / (1.0 + std::exp((30.0 - 13.2) / std::sqrt(2.0)));
    require_allclose(runner.run_f32(output),
        {float(3-2*p0), float(4-2*p0), float(3-2*p1), float(4-2*p1)}, 1e-6f,
        "Legacy relative position independent reference");
}

void test_relative_conformer_ffn_activation_reference() {
    using namespace engine;
    for (const bool relu : {false, true}) {
        CpuModuleRunner runner;
        std::vector<std::pair<core::TensorValue, std::vector<float>>> tensors;
        auto make = [&](core::TensorShape shape, std::vector<float> data) {
            auto value = runner.make_f32(shape);
            tensors.emplace_back(value, std::move(data));
            return value;
        };
        const std::vector<float> input_values{-1.2f, 0.3f, 1.1f, 2.4f, 0.8f, -0.5f, 1.7f, -1.1f};
        auto input = make(core::TensorShape::from_dims({1, 2, 4}), input_values);
        auto position = make(core::TensorShape::from_dims({1, relu ? 2 : 3, 4}), std::vector<float>((relu ? 2 : 3) * 4, 0));
        const auto matrix = core::TensorShape::from_dims({4, 4});
        auto zero = make(matrix, std::vector<float>(16, 0));
        auto identity = make(matrix, {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1});
        auto projection = make(matrix, {0.5f,0,0,0, 0,1,0,0, 0,0,-0.5f,0, 0,0,0,1.5f});
        auto scale = make(core::TensorShape::from_dims({4}), {1,1,1,1});
        auto bias = make(core::TensorShape::from_dims({4}), {0,0,0,0});
        modules::RelativeConformerBlockWeights w;
        w.ffn1_norm = w.norm1 = w.conv.norm = w.norm2 = w.final_norm = {scale, bias};
        w.ffn1_fc1 = w.ffn2_fc1 = {identity, std::nullopt};
        w.ffn1_fc2 = w.ffn2_fc2 = {projection, std::nullopt};
        w.self_attention.attention.q_weight = w.self_attention.attention.k_weight =
            w.self_attention.attention.v_weight = w.self_attention.attention.out_weight = zero;
        w.self_attention.pos_weight = zero;
        w.self_attention.pos_bias_u = w.self_attention.pos_bias_v =
            core::reshape_tensor(runner.ctx, bias, core::TensorShape::from_dims({1,4}));
        w.conv.pointwise_in = {make(core::TensorShape::from_dims({8,4}), std::vector<float>(32, 0)), std::nullopt};
        w.conv.depthwise = {make(core::TensorShape::from_dims({4,1,3}), std::vector<float>(12, 0)), std::nullopt};
        w.conv.depthwise_norm = {scale, bias};
        w.conv.pointwise_out = {zero, std::nullopt};
        modules::ConformerBlockConfig config{4, 1, 4, 3};
        config.use_bias = false;
        config.legacy_position_layout = relu;
        if (relu) config.ffn_activation = modules::FeedForwardActivation::Relu;
        auto output = modules::RelativeConformerBlockModule(config).build(runner.ctx, input, position, w);
        runner.allocate_tensors();
        for (const auto & entry : tensors) core::write_tensor_f32(entry.first, entry.second);

        // Scalar oracle: attention and convolution projections are zero, so the
        // block is two normalized FFN residuals followed by final layer norm.
        std::vector<float> expected;
        const double diagonal[] = {0.5, 1, -0.5, 1.5};
        for (size_t row = 0; row < 2; ++row) {
            double x[4];
            for (size_t c = 0; c < 4; ++c) x[c] = input_values[row * 4 + c];
            for (int phase = 0; phase < 3; ++phase) {
                double mean = 0, variance = 0;
                for (double value : x) mean += value / 4;
                for (double value : x) variance += (value - mean) * (value - mean) / 4;
                for (size_t c = 0; c < 4; ++c) {
                    const double n = (x[c] - mean) / std::sqrt(variance + 1e-5);
                    if (phase == 2) expected.push_back(static_cast<float>(n));
                    else x[c] += 0.5 * diagonal[c] * (relu ? std::max(0.0, n) : n / (1 + std::exp(-n)));
                }
            }
        }
        require_allclose(runner.run_f32(output), expected, 2e-6f,
            relu ? "relative Conformer ReLU and T positions" : "relative Conformer default SiLU and 2T-1 positions");
    }
}

void test_conformer_conv_pad_mask_ignores_dirty_padded_frames() {
    const int64_t batch = 1;
    const int64_t frames = 5;
    const int64_t hidden = 4;
    const int64_t valid_frames = 3;

    const std::vector<float> clean_input = {
        0.10f, -0.20f, 0.30f, 0.40f,
        0.05f, 0.12f, -0.18f, 0.22f,
        -0.11f, 0.07f, 0.15f, -0.09f,
        0.00f, 0.00f, 0.00f, 0.00f,
        0.00f, 0.00f, 0.00f, 0.00f,
    };
    std::vector<float> dirty_input = clean_input;
    dirty_input[12] = 2.5f; dirty_input[13] = -1.7f; dirty_input[14] = 0.9f; dirty_input[15] = 3.1f;
    dirty_input[16] = -2.2f; dirty_input[17] = 1.4f; dirty_input[18] = -0.6f; dirty_input[19] = 2.8f;
    const auto keep_mask = make_keep_mask_for_test(frames, valid_frames);

    auto make_weights = [](CpuModuleRunner & runner) {
        engine::modules::ConformerConvModuleWeights weights{
            {
                runner.make_f32(engine::core::TensorShape::from_dims({hidden})),
                runner.make_f32(engine::core::TensorShape::from_dims({hidden})),
            },
            {
                runner.make_f32(engine::core::TensorShape::from_dims({hidden * 2, hidden})),
                std::nullopt,
            },
            {
                runner.make_f32(engine::core::TensorShape::from_dims({hidden, 1, 3})),
                std::nullopt,
            },
            {
                runner.make_f32(engine::core::TensorShape::from_dims({hidden})),
                runner.make_f32(engine::core::TensorShape::from_dims({hidden})),
            },
            {
                runner.make_f32(engine::core::TensorShape::from_dims({hidden, hidden})),
                std::nullopt,
            },
        };
        return weights;
    };

    auto write_weights = [](const engine::modules::ConformerConvModuleWeights & weights) {
        engine::core::write_tensor_f32(*weights.norm.weight, {1.0f, 0.9f, 1.1f, 0.95f});
        engine::core::write_tensor_f32(*weights.norm.bias, {0.02f, -0.03f, 0.01f, 0.04f});
        engine::core::write_tensor_f32(weights.pointwise_in.weight, {
            0.20f, -0.10f, 0.05f, 0.30f,
            -0.12f, 0.14f, 0.08f, -0.20f,
            0.09f, 0.18f, -0.15f, 0.07f,
            0.04f, -0.05f, 0.16f, 0.11f,
            -0.03f, 0.17f, 0.06f, 0.12f,
            0.10f, -0.08f, 0.13f, -0.04f,
            0.07f, 0.15f, -0.02f, 0.09f,
            0.05f, 0.01f, 0.14f, -0.06f,
        });
        engine::core::write_tensor_f32(weights.depthwise.weight, {
            0.20f, 0.50f, -0.10f,
            -0.05f, 0.40f, 0.15f,
            0.10f, -0.20f, 0.30f,
            0.25f, 0.05f, -0.12f,
        });
        engine::core::write_tensor_f32(weights.depthwise_norm.scale, {0.95f, 1.05f, 0.90f, 1.10f});
        engine::core::write_tensor_f32(weights.depthwise_norm.bias, {0.01f, -0.02f, 0.03f, 0.00f});
        engine::core::write_tensor_f32(weights.pointwise_out.weight, {
            0.18f, -0.04f, 0.11f, 0.05f,
            -0.09f, 0.16f, 0.07f, 0.12f,
            0.13f, 0.02f, -0.06f, 0.14f,
            0.04f, 0.15f, 0.08f, -0.10f,
        });
    };

    CpuModuleRunner clean_runner;
    auto clean_tensor = clean_runner.make_f32(engine::core::TensorShape::from_dims({batch, frames, hidden}));
    auto pad_tensor_clean = clean_runner.make_i32(engine::core::TensorShape::from_dims({batch, frames}));
    auto clean_weights = make_weights(clean_runner);
    auto clean_output = engine::modules::ConformerConvModule({hidden, 3, false, 1.0e-5f, 0}).build(
        clean_runner.ctx,
        clean_tensor,
        clean_weights,
        pad_tensor_clean);
    clean_runner.allocate_tensors();
    engine::core::write_tensor_f32(clean_tensor, clean_input);
    engine::core::write_tensor_i32(pad_tensor_clean, keep_mask);
    write_weights(clean_weights);
    const auto clean_values = clean_runner.run_f32(clean_output);
    const std::vector<float> expected_clean_values = {
        0.0193402f,  -0.00830123f, 0.00372567f,  -0.00191416f,
        0.0102899f,  -0.00829928f, 0.0123794f,   -0.00320417f,
        -0.00452878f, 0.0123428f,  -0.00722798f,  0.00952792f,
        -0.000882533f, 0.000231944f, -0.00204736f, -0.00295283f,
        0.00297525f, -0.000970502f, -0.000458249f, -6.6002e-05f,
    };
    require_allclose(
        clean_values,
        expected_clean_values,
        1.0e-6f,
        "conformer conv golden output");

    CpuModuleRunner dirty_runner;
    auto dirty_tensor = dirty_runner.make_f32(engine::core::TensorShape::from_dims({batch, frames, hidden}));
    auto pad_tensor_dirty = dirty_runner.make_i32(engine::core::TensorShape::from_dims({batch, frames}));
    auto dirty_weights = make_weights(dirty_runner);
    auto dirty_output = engine::modules::ConformerConvModule({hidden, 3, false, 1.0e-5f, 0}).build(
        dirty_runner.ctx,
        dirty_tensor,
        dirty_weights,
        pad_tensor_dirty);
    dirty_runner.allocate_tensors();
    engine::core::write_tensor_f32(dirty_tensor, dirty_input);
    engine::core::write_tensor_i32(pad_tensor_dirty, keep_mask);
    write_weights(dirty_weights);
    const auto dirty_values = dirty_runner.run_f32(dirty_output);

    require_allclose(clean_values, dirty_values, 1.0e-5f, "conformer conv pad mask invariance");
}

void test_relative_attention_specialized_flash_matches_reference_on_realistic_shapes() {
    const int64_t batch = 1;
    const int64_t frames = 63;
    const int64_t valid_frames = 61;
    const int64_t hidden = 512;
    const int64_t heads = 8;
    const int64_t pos_frames = 2 * frames - 1;

    const auto input_values = make_patterned_f32(static_cast<size_t>(batch * frames * hidden), 0.13f, 0.08f);
    const auto pos_values = make_patterned_f32(static_cast<size_t>(batch * pos_frames * hidden), -0.21f, 0.08f);
    const auto q_weight = make_patterned_f32(static_cast<size_t>(hidden * hidden), 0.07f, 0.020f);
    const auto k_weight = make_patterned_f32(static_cast<size_t>(hidden * hidden), -0.11f, 0.020f);
    const auto v_weight = make_patterned_f32(static_cast<size_t>(hidden * hidden), 0.19f, 0.022f);
    const auto out_weight = make_patterned_f32(static_cast<size_t>(hidden * hidden), -0.17f, 0.018f);
    const auto pos_weight = make_patterned_f32(static_cast<size_t>(hidden * hidden), 0.23f, 0.018f);
    const auto pos_bias_u = make_patterned_f32(static_cast<size_t>(heads * (hidden / heads)), 0.31f, 0.010f);
    const auto pos_bias_v = make_patterned_f32(static_cast<size_t>(heads * (hidden / heads)), -0.29f, 0.010f);
    const auto attention_bias = make_global_attention_bias_for_test(frames, valid_frames);
    const auto keep_mask = make_keep_mask_for_test(frames, valid_frames);
    const auto projected_pos_values = project_sequence(pos_values, pos_frames, hidden, pos_weight, hidden);

    auto run_case = [&](engine::core::BackendType backend_type, const std::string & backend_label) {
        ModuleRunner reference_runner;
        reference_runner.backend_config.type = backend_type;
        if (reference_runner.backend != nullptr) {
            ggml_backend_free(reference_runner.backend);
            reference_runner.backend = nullptr;
        }
        reference_runner.backend = engine::core::init_backend(reference_runner.backend_config);

        auto ref_input = reference_runner.make_f32(engine::core::TensorShape::from_dims({batch, frames, hidden}));
        auto ref_pos = reference_runner.make_f32(engine::core::TensorShape::from_dims({batch, pos_frames, hidden}));
        auto ref_mask = reference_runner.make_f32(engine::core::TensorShape::from_dims({frames, frames}));
        auto ref_keep = reference_runner.make_i32(engine::core::TensorShape::from_dims({batch, frames}));
        engine::modules::RelativeAttentionWeights ref_weights{
            {
                reference_runner.make_f32(engine::core::TensorShape::from_dims({hidden, hidden})),
                std::nullopt,
                reference_runner.make_f32(engine::core::TensorShape::from_dims({hidden, hidden})),
                std::nullopt,
                reference_runner.make_f32(engine::core::TensorShape::from_dims({hidden, hidden})),
                std::nullopt,
                std::nullopt,
                std::nullopt,
                reference_runner.make_f32(engine::core::TensorShape::from_dims({hidden, hidden})),
                std::nullopt,
            },
            reference_runner.make_f32(engine::core::TensorShape::from_dims({hidden, hidden})),
            reference_runner.make_f32(engine::core::TensorShape::from_dims({heads, hidden / heads})),
            reference_runner.make_f32(engine::core::TensorShape::from_dims({heads, hidden / heads})),
        };
        auto ref_output = engine::modules::RelativeSelfAttentionModule({hidden, heads, false, -1, -1, 0, false}).build(
            reference_runner.ctx,
            ref_input,
            ref_pos,
            ref_weights,
            ref_mask,
            ref_keep,
            std::nullopt);
        reference_runner.allocate_tensors();
        engine::core::write_tensor_f32(ref_input, input_values);
        engine::core::write_tensor_f32(ref_pos, pos_values);
        engine::core::write_tensor_f32(ref_mask, attention_bias);
        engine::core::write_tensor_i32(ref_keep, keep_mask);
        engine::core::write_tensor_f32(ref_weights.attention.q_weight, q_weight);
        engine::core::write_tensor_f32(ref_weights.attention.k_weight, k_weight);
        engine::core::write_tensor_f32(ref_weights.attention.v_weight, v_weight);
        engine::core::write_tensor_f32(ref_weights.attention.out_weight, out_weight);
        engine::core::write_tensor_f32(ref_weights.pos_weight, pos_weight);
        engine::core::write_tensor_f32(ref_weights.pos_bias_u, pos_bias_u);
        engine::core::write_tensor_f32(ref_weights.pos_bias_v, pos_bias_v);
        const auto reference_values = reference_runner.run_f32(ref_output);

        ModuleRunner flash_runner;
        flash_runner.backend_config.type = backend_type;
        if (flash_runner.backend != nullptr) {
            ggml_backend_free(flash_runner.backend);
            flash_runner.backend = nullptr;
        }
        flash_runner.backend = engine::core::init_backend(flash_runner.backend_config);

        auto flash_input = flash_runner.make_f32(engine::core::TensorShape::from_dims({batch, frames, hidden}));
        auto flash_pos = flash_runner.make_f32(engine::core::TensorShape::from_dims({batch, pos_frames, hidden}));
        auto flash_mask = flash_runner.make_f32(engine::core::TensorShape::from_dims({frames, frames}));
        auto flash_keep = flash_runner.make_i32(engine::core::TensorShape::from_dims({batch, frames}));
        engine::modules::RelativeAttentionWeights flash_weights{
            {
                flash_runner.make_f32(engine::core::TensorShape::from_dims({hidden, hidden})),
                std::nullopt,
                flash_runner.make_f32(engine::core::TensorShape::from_dims({hidden, hidden})),
                std::nullopt,
                flash_runner.make_f32(engine::core::TensorShape::from_dims({hidden, hidden})),
                std::nullopt,
                std::nullopt,
                std::nullopt,
                flash_runner.make_f32(engine::core::TensorShape::from_dims({hidden, hidden})),
                std::nullopt,
            },
            flash_runner.make_f32(engine::core::TensorShape::from_dims({hidden, hidden})),
            flash_runner.make_f32(engine::core::TensorShape::from_dims({heads, hidden / heads})),
            flash_runner.make_f32(engine::core::TensorShape::from_dims({heads, hidden / heads})),
        };
        auto flash_projected_pos = flash_runner.make_f32(engine::core::TensorShape::from_dims({batch, pos_frames, hidden}));
        auto flash_output = engine::modules::RelativeSelfAttentionModule({hidden, heads, false, -1, -1, 0, true}).build(
            flash_runner.ctx,
            flash_input,
            flash_pos,
            flash_weights,
            flash_mask,
            flash_keep,
            flash_projected_pos);
        flash_runner.allocate_tensors();
        engine::core::write_tensor_f32(flash_input, input_values);
        engine::core::write_tensor_f32(flash_pos, pos_values);
        engine::core::write_tensor_f32(flash_mask, attention_bias);
        engine::core::write_tensor_i32(flash_keep, keep_mask);
        engine::core::write_tensor_f32(flash_projected_pos, projected_pos_values);
        engine::core::write_tensor_f32(flash_weights.attention.q_weight, q_weight);
        engine::core::write_tensor_f32(flash_weights.attention.k_weight, k_weight);
        engine::core::write_tensor_f32(flash_weights.attention.v_weight, v_weight);
        engine::core::write_tensor_f32(flash_weights.attention.out_weight, out_weight);
        engine::core::write_tensor_f32(flash_weights.pos_weight, pos_weight);
        engine::core::write_tensor_f32(flash_weights.pos_bias_u, pos_bias_u);
        engine::core::write_tensor_f32(flash_weights.pos_bias_v, pos_bias_v);
        const auto flash_values = flash_runner.run_f32(flash_output);

        const float max_abs_tol = backend_type == engine::core::BackendType::Cuda ? 4.0e-3f : 4.0e-3f;
        const double mean_abs_tol = backend_type == engine::core::BackendType::Cuda ? 7.5e-4 : 6.0e-4;
        require_max_abs_diff_below(
            flash_values,
            reference_values,
            max_abs_tol,
            mean_abs_tol,
            "relative attention flash parity " + backend_label);
    };

    run_case(engine::core::BackendType::Cpu, "cpu");
    if (backend_is_available(engine::core::BackendType::Cuda)) {
        run_case(engine::core::BackendType::Cuda, "cuda");
    } else {
        std::cout << "encoder_module_test: skipping cuda flash parity\n";
    }
}

void test_glu_contiguous_gate_opt_in() {
    using namespace engine;
    modules::GLUModule legacy = {};
    legacy = []() -> modules::GLUModule { return {}; }();
    const std::vector<float> data{1, -2, 3, 4, 0, 1, -1, 2, -3, 2, 1, -1, -2, 0, 2, 1};
    std::vector<float> expected;
    for (size_t row = 0; row < 2; ++row) {
        for (size_t col = 0; col < 4; ++col) {
            expected.push_back(data[row * 8 + col] / (1.0f + std::exp(-data[row * 8 + col + 4])));
        }
    }
    require(!modules::GLUConfig{}.contiguous_gate, "GLU layout change must be opt-in");
    require(!modules::ConformerBlockConfig{}.contiguous_glu_gate, "Conformer layout change must be opt-in");
    for (const auto type : {core::BackendType::Cpu, core::BackendType::Cuda}) {
        if (type == core::BackendType::Cuda && !backend_is_available(type)) {
            continue;
        }
        for (const bool opt_in : {false, true}) {
            if (type == core::BackendType::Cuda && !opt_in) {
                continue;  // Legacy strided sigmoid is not supported on CUDA.
            }
            ModuleRunner runner;
            set_runner_backend(runner, type);
            runner.ctx.backend_type = type;
            auto input = runner.make_f32(core::TensorShape::from_dims({1, 2, 8}));
            const auto module = opt_in ? modules::GLUModule(modules::GLUConfig{true}) : legacy;
            auto output = module.build(runner.ctx, input);
            auto graph = ggml_new_graph_custom(runner.ggml, kTestGraphNodes, false);
            ggml_build_forward_expand(graph, output.tensor);
            bool found_sigmoid = false;
            for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
                auto node = ggml_graph_node(graph, i);
                if (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID) {
                    require(ggml_is_contiguous(node->src[0]) == opt_in, "GLU gate layout opt-in");
                    found_sigmoid = true;
                }
            }
            require(found_sigmoid, "GLU sigmoid node");
            runner.allocate_tensors();
            core::write_tensor_f32(input, data);
            require_allclose(runner.run_f32(output), expected, 1e-5f, "GLU output");
        }
    }
}

void test_conformer_position_reuse() {
    std::vector<float> bias;
    engine::modules::fill_asr_key_padding_bias(bias, 2, 1, -10000.f);
    require_allclose(bias, {0, -10000, 0, -10000}, 0.f, "key-only padding");
    engine::modules::fill_asr_key_padding_bias(bias, 2, 2, -10000.f);
    require_allclose(bias, {0, 0, 0, 0}, 0.f, "clear key padding");
    using namespace engine;
    core::ExecutionContext execution({core::BackendType::Cpu, 0, engine::test::cpu_threads(4)});
    core::BackendWeightStore store(execution.backend(), execution.backend_type(), "position projections", 1 << 20);
    const auto shape = core::TensorShape::from_dims({2, 2});
    const auto a = store.make_f32(shape, {1, 0, 0, 1});
    const auto b = store.make_f32(shape, {2, 0, 0, 2});
    store.upload();
    modules::ConformerEncoderRuntime encoder(execution, {"conformer_test", 2u << 20, 128});
    for (int64_t frames : {3, 17, 1, 3}) {
        const auto table = modules::conformer_relative_positions(2, frames, 17);
        require_allclose(modules::conformer_relative_positions(2, frames, 17,
            modules::ConformerPositionMethod::Recurrent), table, 1e-6f, "position recurrence");
        const auto left = encoder.project_positions(a, frames);
        const auto right = encoder.project_positions(b, frames);
        auto input = core::make_tensor(encoder.context(), GGML_TYPE_F32, left.shape);
        ggml_set_input(input.tensor);
        const auto sum = modules::AddModule().build(encoder.context(), left, right);
        const auto output = modules::AddModule().build(encoder.context(), input, sum);
        encoder.prepare(output);
        encoder.initialize_positions(table);
        for (float offset : {0.f, 2.f, 0.f}) {
            std::vector<float> expected(table.size(), offset);
            core::write_tensor_f32(input, expected);
            for (size_t i = 0; i < table.size(); ++i) expected[i] += 3.f * table[i];
            encoder.compute();
            require_allclose(core::read_tensor_f32(output.tensor), expected, 1e-6f, "retained position projections");
        }
        encoder.reset();
    }
}

void test_depthwise_subsampling_stage_masks() {
    using namespace engine;
    ModuleRunner runner;
    auto input = runner.make_f32(core::TensorShape::from_dims({1, 8, 4}));
    auto first_mask = runner.make_i32(core::TensorShape::from_dims({1, 4}));
    auto second_mask = runner.make_i32(core::TensorShape::from_dims({1, 2}));
    auto kernel = runner.make_f32(core::TensorShape::from_dims({1, 1, 1, 1}));
    auto bias = runner.make_f32(core::TensorShape::from_dims({1}));
    auto depth_bias = runner.make_f32(core::TensorShape::from_dims({1}));
    auto point_kernel = runner.make_f32(core::TensorShape::from_dims({1, 1, 1, 1}));
    auto point_bias = runner.make_f32(core::TensorShape::from_dims({1}));
    auto proj = runner.make_f32(core::TensorShape::from_dims({1, 1}));
    auto proj_bias = runner.make_f32(core::TensorShape::from_dims({1}));
    modules::DepthwiseConvSubsamplingWeights weights{
        {kernel, bias}, {{{kernel, depth_bias}, {point_kernel, point_bias}}}, {proj, proj_bias}};
    const modules::DepthwiseConvSubsamplingModule module({4, 1, 1, 1, 2, 0, true});
    auto masked = module.build(runner.ctx, input, weights, {first_mask, second_mask});
    auto unmasked = module.build(runner.ctx, input, weights);
    const auto between = modules::DepthwiseConvSubsamplingModule({4, 1, 1, 1, 2, 0, true,
        modules::SubsamplingMaskPlacement::BetweenStages, 1}).build(runner.ctx, input, weights, {first_mask});
    require(masked.shape.dims[1] == 2, "two-stage subsampling output length");
    bool rejected = false;
    try {
        module.build(runner.ctx, input, weights, {first_mask});
    } catch (const std::runtime_error &) {
        rejected = true;
    }
    require(rejected, "subsampling rejects missing stage masks");
    runner.allocate_tensors();
    std::vector<float> data(32);
    for (size_t i = 0; i < data.size(); ++i) data[i] = static_cast<float>(i + 1);
    core::write_tensor_f32(input, data);
    core::write_tensor_f32(kernel, {1});
    core::write_tensor_f32(bias, {1});
    core::write_tensor_f32(depth_bias, {2});
    core::write_tensor_f32(point_kernel, {3});
    core::write_tensor_f32(point_bias, {5});
    core::write_tensor_f32(proj, {2});
    core::write_tensor_f32(proj_bias, {7});
    core::write_tensor_i32(first_mask, {1, 1, 1, 0});
    core::write_tensor_i32(second_mask, {1, 0});
    require_allclose(runner.run_f32(masked), {41, 7}, 1e-6f, "subsampling tail mask");
    require_allclose(runner.run_f32(between), {41}, 1e-6f, "subsampling trimmed output");
    require_allclose(runner.run_f32(unmasked), {41, 137}, 1e-6f, "subsampling unmasked");
    core::write_tensor_i32(first_mask, {1, 1, 0, 0});
    core::write_tensor_i32(second_mask, {1, 1});
    require_allclose(runner.run_f32(masked), {41, 29}, 1e-6f, "subsampling earlier stage mask");
}

class BindingTestSource final : public engine::assets::TensorSource {
public:
    std::unordered_map<std::string, std::vector<float>> values;
    std::unordered_map<std::string, std::vector<int64_t>> shapes;
    const std::filesystem::path & source_path() const noexcept override { return path_; }
    bool has_tensor(std::string_view name) const noexcept override { return values.count(std::string(name)) != 0; }
    engine::assets::TensorMetadata require_metadata(std::string_view name) const override {
        const auto it = shapes.find(std::string(name));
        if (it != shapes.end()) return {it->first, "f32", it->second};
        return {std::string(name), "f32", {static_cast<int64_t>(values.at(std::string(name)).size())}};
    }
    std::vector<engine::assets::TensorMetadata> tensors() const override {
        std::vector<engine::assets::TensorMetadata> result;
        for (const auto & entry : values) result.push_back(require_metadata(entry.first));
        return result;
    }
    engine::assets::RawTensorData require_tensor_data(std::string_view name) const override {
        engine::assets::RawTensorData result;
        result.metadata = require_metadata(name);
        const auto & data = values.at(std::string(name));
        result.bytes.resize(data.size() * sizeof(float));
        std::memcpy(result.bytes.data(), data.data(), result.bytes.size());
        return result;
    }
    std::vector<float> require_f32(std::string_view name,
        const std::optional<std::vector<int64_t>> & shape) const override {
        require(!shape || *shape == require_metadata(name).shape, "affine source shape");
        return values.at(std::string(name));
    }
    std::optional<std::vector<float>> optional_f32(std::string_view name,
        const std::optional<std::vector<int64_t>> & shape) const override {
        return has_tensor(name) ? std::optional<std::vector<float>>(require_f32(name, shape)) : std::nullopt;
    }
    int64_t require_i64_scalar(std::string_view) const override { throw std::runtime_error("not an integer tensor"); }
private:
    std::filesystem::path path_{"affine-test"};
};

void test_mixed_storage_binding() {
    using namespace engine;
    using T = assets::TensorStorageType;
    ModuleRunner runner;
    core::BackendWeightStore store(runner.backend, core::BackendType::Cpu, "mixed-binding", 1024 * 1024);
    BindingTestSource source;
    source.values = {{"proj.weight", {1, 2}}, {"proj.bias", {1.0001f}}};
    source.shapes["proj.weight"] = {1, 2};
    const auto proj = modules::binding::linear_from_source(store, source, "proj", T::F16, T::F32, {2, 1, true});
    for (const std::string suffix : {"_l0", "_l0_reverse"}) {
        source.values["r.weight_ih" + suffix] = std::vector<float>(8, 1);
        source.shapes["r.weight_ih" + suffix] = {4, 2};
        source.values["r.weight_hh" + suffix] = std::vector<float>(4, 2);
        source.shapes["r.weight_hh" + suffix] = {4, 1};
        // Rounding each term to F16 first would erase the residual.
        source.values["r.bias_ih" + suffix] = {1.000244140625f, 2, 3, 4};
        source.values["r.bias_hh" + suffix] = {-1, 0, 0, suffix == "_l0" ? 1.f : -1.f};
    }
    const auto lstm = modules::binding::bidirectional_lstm_with_combined_bias_from_source(
        store, source, "r", 2, 1, T::F32, T::F16);
    store.upload();
    require(proj.weight.type == GGML_TYPE_F16 && proj.bias->type == GGML_TYPE_F32 &&
            core::read_tensor_float(proj.bias->tensor).at(0) == 1.0001f, "independent linear bias storage");
    require(lstm.cells.forward.weight_ih.type == GGML_TYPE_F32 && lstm.forward_bias.type == GGML_TYPE_F16,
            "independent LSTM bias storage");
    require(core::read_tensor_float(lstm.forward_bias.tensor) == std::vector<float>{0.000244140625f, 2, 3, 5},
            "forward bias sum before conversion");
    require(core::read_tensor_float(lstm.reverse_bias.tensor) == std::vector<float>{0.000244140625f, 2, 3, 3},
            "reverse bias sum before conversion");
}

void test_weight_norm_binding() {
    using namespace engine;
    namespace binding = modules::binding;
    ModuleRunner runner;
    core::BackendWeightStore store(runner.backend, core::BackendType::Cpu, "weight-norm", 1024 * 1024);
    BindingTestSource source;
    source.values = {{"conv.weight_v", {0.1f, 0.6f}}, {"conv.weight_g", {1}}};
    source.shapes = {{"conv.weight_v", {1, 1, 2}}, {"conv.weight_g", {1, 1, 1}}};
    constexpr auto type = assets::TensorStorageType::F32;
    constexpr binding::WeightNormOptions strict{binding::WeightNormScale::Double, 0, true, true};
    constexpr binding::WeightNormOptions clamped{binding::WeightNormScale::FloatSquaredNorm, 1e-24, false, true, /*fold_in_place=*/true};
    const auto additive = binding::fold_conv1d_weight_norm_from_source(source, "conv", 1, 1, 2, 0.63f);
    require(additive == std::vector<float>{0.1f, 0.6f}, "additive epsilon must not clamp the squared norm");
    const auto normal = binding::weight_norm_conv1d_from_source(store, source, "conv", type, 1, 1, 2, false);
    const auto precise = binding::weight_norm_conv1d_from_source(store, source, "conv", type, 1, 1, 2, false, strict);
    const auto rounded = binding::conv_transpose1d_from_source_resolving_weight_norm(
        store, source, "conv", type, 1, 1, 2, false, clamped);
    source.values["conv.weight_v"] = {0, 0};
    const auto zero = binding::weight_norm_conv1d_from_source(store, source, "conv", type, 1, 1, 2, false, clamped);
    for (const auto & reason : {"zero norm", "g shape mismatch"}) {
        bool rejected = false;
        try {
            binding::weight_norm_conv1d_from_source(store, source, "conv", type, 1, 1, 2, false, strict);
        } catch (const std::runtime_error & error) {
            rejected = std::string(error.what()).find(reason) != std::string::npos;
        }
        require(rejected, reason);
        source.shapes["conv.weight_g"] = {1};
    }
    store.upload();
    // The first coefficient distinguishes all three rounding points by one ULP.
    std::vector<float> values;
    core::read_tensor_f32_into(normal.weight.tensor, values);
    require(values.at(0) == 0.16439899802207947f, "default weight norm rounding");
    core::read_tensor_f32_into(precise.weight.tensor, values);
    require(values.at(0) == 0.16439898312091827f, "double scale rounding");
    core::read_tensor_f32_into(rounded.weight.tensor, values);
    require(values.at(0) == 0.16439896821975708f, "float squared norm rounding");
    core::read_tensor_f32_into(zero.weight.tensor, values);
    require_allclose(values, {0, 0}, 0, "clamped zero norm");
}

void test_projection_binding() {
    using namespace engine;
    ModuleRunner runner;
    core::BackendWeightStore store(runner.backend, core::BackendType::Cpu, "projection", 1024 * 1024);
    BindingTestSource source;
    source.values = {{"q.weight", {1, 2, 3, 4, 5, 6}}, {"q.bias", {7, 8, 9}},
                     {"k.weight", {10, 11}}, {"k.bias", {12}}, {"v.weight", {13, 14}}, {"v.bias", {15}},
                     {"out.weight", {16, 17, 18, 19, 20, 21}}};
    source.shapes = {{"q.weight", {3, 2}}, {"k.weight", {1, 2}}, {"v.weight", {1, 2}}, {"out.weight", {2, 3}}};
    const auto attn = modules::binding::attention_from_source(
        store, source, "q", "k", "v", "out", assets::TensorStorageType::F32, 2, 3, 1, true, false);
    const auto ff = modules::binding::feed_forward_from_source(
        store, source, "q", "out", assets::TensorStorageType::F32, 2, 3, false);
    store.upload();
    require(!attn.out_bias && !attn.qkv_weight && !ff.fc1_bias && !ff.fc2_bias, "unexpected projection bias or packed QKV");
    std::vector<float> values;
    core::read_tensor_f32_into(attn.q_bias.value().tensor, values);
    require_allclose(values, {7, 8, 9}, 0, "query bias");
    core::read_tensor_f32_into(attn.k_weight.tensor, values);
    require_allclose(values, {10, 11}, 0, "key weight");
    core::read_tensor_f32_into(attn.v_weight.tensor, values);
    require_allclose(values, {13, 14}, 0, "value weight");
    core::read_tensor_f32_into(ff.fc2_weight.tensor, values);
    require_allclose(values, {16, 17, 18, 19, 20, 21}, 0, "FFN output weight");
}

void test_packed_gated_and_gru_bindings() {
    using namespace engine;
    namespace binding = modules::binding;
    constexpr auto f32 = assets::TensorStorageType::F32;
    ModuleRunner runner;
    core::BackendWeightStore store(runner.backend, core::BackendType::Cpu, "binding", 1024 * 1024);
    BindingTestSource source;
    source.values = {
        {"a.qkv.weight", {1, 2, 3}}, {"a.qkv.bias", {4, 5, 6}}, {"a.proj.weight", {7}}, {"a.proj.bias", {8}},
        {"b.in_proj_weight", {9, 10, 11}}, {"b.out_proj.weight", {12}},
        {"m.gate_proj.weight", {13, 14}}, {"m.up_proj.weight", {15, 16}}, {"m.down_proj.weight", {17, 18}},
        {"g.weight_ih_l1", {19, 20, 21, 22, 23, 24}}, {"g.bias_ih_l1", {25, 26, 27}},
        {"g.weight_hh_l1", {28, 29, 30}}, {"g.bias_hh_l1", {31, 32, 33}},
    };
    source.shapes = {
        {"a.qkv.weight", {3, 1}}, {"a.proj.weight", {1, 1}}, {"b.in_proj_weight", {3, 1}},
        {"b.out_proj.weight", {1, 1}}, {"m.gate_proj.weight", {2, 1}}, {"m.up_proj.weight", {2, 1}},
        {"m.down_proj.weight", {1, 2}}, {"g.weight_ih_l1", {3, 2}}, {"g.weight_hh_l1", {3, 1}},
    };
    const auto a = binding::packed_attention_from_source(
        store, source, "a", binding::PackedAttentionNames::QkvProj, f32, 1, true);
    const auto b = binding::packed_attention_from_source(
        store, source, "b", binding::PackedAttentionNames::InProjOutProj, f32, 1, false);
    const auto mlp = binding::gated_feed_forward_from_source(store, source, "m", f32, 1, 2, false);
    const auto gru = binding::gru_cell_from_source(store, source, "g", 1, 2, 1);
    store.upload();
    const auto check = [](const core::TensorValue & value, const std::vector<float> & expected) {
        std::vector<float> actual;
        core::read_tensor_f32_into(value.tensor, actual);
        require_allclose(actual, expected, 0, "bound projection values");
    };
    check(a.qkv_weight.value(), {1, 2, 3});
    check(a.qkv_bias.value(), {4, 5, 6});
    check(a.out_weight, {7});
    check(a.out_bias.value(), {8});
    require(!b.qkv_bias && !b.out_bias, "unexpected packed projection biases");
    check(b.qkv_weight.value(), {9, 10, 11});
    check(b.out_weight, {12});
    check(mlp.gate_proj.weight, {13, 14});
    check(mlp.up_proj.weight, {15, 16});
    check(mlp.down_proj.weight, {17, 18});
    require(gru.input_size == 2 && gru.hidden_size == 1, "wrong GRU dimensions");
    check(gru.input.weight, {19, 20, 21, 22, 23, 24});
    check(gru.input.bias.value(), {25, 26, 27});
    check(gru.recurrent.weight, {28, 29, 30});
    check(gru.recurrent.bias.value(), {31, 32, 33});
}

void test_batch_norm_eval_binding() {
    using namespace engine;
    ModuleRunner runner;
    core::BackendWeightStore store(runner.backend, core::BackendType::Cpu, "affine-test", 1024 * 1024);
    BindingTestSource source;
    source.values = {{"bn.weight", {2, -3}}, {"bn.bias", {1, 2}},
        {"bn.running_mean", {4, -2}}, {"bn.running_var", {3, 8}}};
    auto weights = modules::binding::batch_norm_eval_from_source(store, source, "bn", 2, 1.0f);
    store.upload();
    std::vector<float> scale, bias;
    core::read_tensor_f32_into(weights.scale.tensor, scale);
    core::read_tensor_f32_into(weights.bias.tensor, bias);
    require_allclose(scale, {1, -1}, 1e-6f, "batch norm eval scale");
    require_allclose(bias, {-3, 0}, 1e-6f, "batch norm eval bias");
}

void test_timestep_embedding_norm_opt_in() {
    using namespace engine;
    ModuleRunner runner;
    auto timestep = runner.make_f32(core::TensorShape::from_dims({1, 1}));
    auto freqs = runner.make_f32(core::TensorShape::from_dims({2}));
    auto identity = runner.make_f32(core::TensorShape::from_dims({4, 4}));
    auto zeros = runner.make_f32(core::TensorShape::from_dims({4}));
    auto alpha = runner.make_f32(core::TensorShape::from_dims({4}));
    modules::TimestepEmbeddingWeights weights{freqs, {identity, zeros}, {identity, zeros}, alpha};
    modules::TimestepEmbeddingConfig config{4, 4, 1e-5f};
    require(config.norm == modules::TimestepEmbeddingNorm::VarianceRms, "default norm remains the variance RMS");
    auto legacy = modules::TimestepEmbeddingModule(config).build(runner.ctx, timestep, weights);
    config.norm = modules::TimestepEmbeddingNorm::Rms;
    auto rms = modules::TimestepEmbeddingModule(config).build(runner.ctx, timestep, weights);
    config.norm = modules::TimestepEmbeddingNorm::None;
    auto plain = modules::TimestepEmbeddingModule(config).build(runner.ctx, timestep, weights);
    config.order = modules::TimestepEmbeddingOrder::SinCos;
    auto sine_first = modules::TimestepEmbeddingModule(config).build(runner.ctx, timestep, weights);
    runner.allocate_tensors();
    const float t = 0.7f;
    const std::vector<float> freq_values{1.0f, 0.25f};
    const std::vector<float> alpha_values{1.0f, 2.0f, 0.5f, -1.0f};
    core::write_tensor_f32(timestep, {t});
    core::write_tensor_f32(freqs, freq_values);
    core::write_tensor_f32(identity, {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1});
    core::write_tensor_f32(zeros, {0, 0, 0, 0});
    core::write_tensor_f32(alpha, alpha_values);
    std::vector<float> x;
    for (float f : freq_values) x.push_back(std::cos(t * f));
    for (float f : freq_values) x.push_back(std::sin(t * f));
    for (float & v : x) v = v / (1.0f + std::exp(-v));
    float mean = 0.0f, mean_square = 0.0f;
    for (float v : x) {
        mean += v / 4.0f;
        mean_square += v * v / 4.0f;
    }
    float variance = 0.0f;
    for (float v : x) variance += (v - mean) * (v - mean) / 3.0f;
    std::vector<float> expected_legacy, expected_rms;
    for (size_t i = 0; i < x.size(); ++i) {
        expected_legacy.push_back(x[i] * alpha_values[i] / std::sqrt(variance + 1e-5f));
        expected_rms.push_back(x[i] * alpha_values[i] / std::sqrt(mean_square + 1e-5f));
    }
    require_allclose(runner.run_f32(plain), x, 1e-6f, "unnormalized time embedding");
    require_allclose(runner.run_f32(sine_first), {x[2], x[3], x[0], x[1]}, 1e-6f,
        "opt-in sine-first time embedding");
    require_allclose(runner.run_f32(legacy), expected_legacy, 1e-4f, "legacy variance RMS time embedding");
    require_allclose(runner.run_f32(rms), expected_rms, 1e-5f, "opt-in plain RMS time embedding");
}

void test_feed_forward_activation_opt_in() {
    using namespace engine;
    ModuleRunner runner;
    auto input = runner.make_f32(core::TensorShape::from_dims({1, 1, 4}));
    auto identity = runner.make_f32(core::TensorShape::from_dims({4, 4}));
    modules::FeedForwardWeights weights{identity, std::nullopt, identity, std::nullopt};
    modules::FeedForwardConfig config{4, 4, false};
    require(config.activation == modules::FeedForwardActivation::Gelu, "default activation remains GELU");
    auto legacy = modules::FeedForwardModule(config).build(runner.ctx, input, weights);
    config.activation = modules::FeedForwardActivation::Relu;
    auto relu = modules::FeedForwardModule(config).build(runner.ctx, input, weights);
    runner.allocate_tensors();
    const std::vector<float> data{-2, -1, 1, 2};
    core::write_tensor_f32(input, data);
    core::write_tensor_f32(identity, {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1});
    std::vector<float> expected;
    for (float v : data) expected.push_back(0.5f * v * (1.0f + std::erf(v / std::sqrt(2.0f))));
    require_allclose(runner.run_f32(legacy), expected, 1e-6f, "legacy GELU");
    require_allclose(runner.run_f32(relu), {0,0,1,2}, 1e-6f, "opt-in ReLU");
}

void test_feed_forward_precision_and_packing() {
    using namespace engine;
    using core::TensorShape;
    {
        ModuleRunner runner;
        const auto input = runner.make_f32(TensorShape::from_dims({2, 4}));
        const auto identity = runner.make_f32(TensorShape::from_dims({4, 4}));
        modules::FeedForwardConfig config{4, 4, false, modules::GeluApproximation::Tanh};
        require(config.precision_policy == modules::FeedForwardPrecisionPolicy::Native, "default FFN precision remains native");
        config.precision_policy = modules::FeedForwardPrecisionPolicy::Bf16Autocast;
        const auto output = modules::FeedForwardModule(config).build(runner.ctx, input,
            {identity, std::nullopt, identity, std::nullopt});
        runner.allocate_tensors();
        const std::vector<float> values{-.731f, .239f, 1.417f, -2.137f, .617f, -.331f, 2.117f, -1.217f};
        core::write_tensor_f32(input, values);
        core::write_tensor_f32(identity, {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1});
        auto expected = values;
        core::round_f32_to_bf16_in_place(expected);
        for (auto & x : expected) x = .5f * x * (1.f + std::tanh(.7978845608028654f * x * (1.f + .044715f * x * x)));
        core::round_f32_to_bf16_in_place(expected);
        require_allclose(runner.run_f32(output), expected, 1e-5f, "autocast FFN rounding boundaries");
    }
    for (const bool bias : {false, true}) {
        ModuleRunner runner;
        const auto input = runner.make_f32(TensorShape::from_dims({2, 3, 4}));
        const auto up = runner.make_f32(TensorShape::from_dims({6, 4}));
        const auto gate = runner.make_f32(TensorShape::from_dims({6, 4}));
        const auto down = runner.make_f32(TensorShape::from_dims({4, 6}));
        const auto up_bias = runner.make_f32(TensorShape::from_dims({6}));
        const auto gate_bias = runner.make_f32(TensorShape::from_dims({6}));
        const auto down_bias = runner.make_f32(TensorShape::from_dims({4}));
        const auto packed = modules::ConcatModule({0}).build(runner.ctx, up, gate);
        const auto packed_bias = modules::ConcatModule({0}).build(runner.ctx, up_bias, gate_bias);
        modules::GatedFeedForwardConfig config{4, 6, bias, modules::GatedFeedForwardActivation::Silu};
        const modules::GatedFeedForwardWeights separate{{gate, gate_bias}, {up, up_bias}, {down, down_bias}};
        const auto reference = modules::GatedFeedForwardModule(config).build(runner.ctx, input, separate);
        const auto output = modules::GatedFeedForwardModule(config).build(runner.ctx, input,
            {{}, {}, {down, down_bias}, {packed, packed_bias}});
        runner.allocate_tensors();
        core::write_tensor_f32(input, make_patterned_f32(24, .27f, .6f));
        core::write_tensor_f32(up, make_patterned_f32(24, .4f, .3f));
        core::write_tensor_f32(gate, make_patterned_f32(24, -.7f, .5f));
        core::write_tensor_f32(down, make_patterned_f32(24, .1f, .4f));
        core::write_tensor_f32(up_bias, make_patterned_f32(6, .2f, .3f));
        core::write_tensor_f32(gate_bias, make_patterned_f32(6, -.3f, .4f));
        core::write_tensor_f32(down_bias, make_patterned_f32(4, .6f, .2f));
        require_allclose(runner.run_f32(output), runner.run_f32(reference), 1e-6f, "packed up/gate matches separate FFN");
    }
}

void test_cached_decoder_block_matches_composition(bool flash_cross) {
    using namespace engine;
    using core::TensorShape;
    constexpr int64_t hidden = 32;
    ModuleRunner runner;
    std::vector<std::pair<core::TensorValue, std::vector<float>>> initializers;
    auto param = [&](const TensorShape & shape) {
        auto tensor = runner.make_f32(shape);
        initializers.emplace_back(tensor, make_patterned_f32(shape.num_elements(), 0.37f, 0.07f));
        return tensor;
    };
    auto norm = [&]() -> modules::NormWeights {
        auto weight = param(TensorShape::from_dims({hidden}));
        initializers.back().second.assign(hidden, 1.0f);
        return {weight, param(TensorShape::from_dims({hidden}))};
    };
    modules::TransformerDecoderBlockWeights w;
    w.norm1 = norm(); w.norm2 = norm(); w.norm3 = norm();
    w.self_attention.qkv_weight = param(TensorShape::from_dims({3 * hidden, hidden}));
    w.self_attention.qkv_bias = param(TensorShape::from_dims({3 * hidden}));
    w.self_attention.out_weight = param(TensorShape::from_dims({hidden, hidden}));
    w.self_attention.out_bias = param(TensorShape::from_dims({hidden}));
    w.cross_attention.q_weight = param(TensorShape::from_dims({hidden, hidden}));
    w.cross_attention.q_bias = param(TensorShape::from_dims({hidden}));
    w.cross_attention.out_weight = param(TensorShape::from_dims({hidden, hidden}));
    w.cross_attention.out_bias = param(TensorShape::from_dims({hidden}));
    w.feed_forward = {param(TensorShape::from_dims({64, hidden})), param(TensorShape::from_dims({64})),
        param(TensorShape::from_dims({hidden, 64})), param(TensorShape::from_dims({hidden}))};
    auto input = runner.make_f32(TensorShape::from_dims({1, 1, hidden}));
    auto slot = runner.make_i32(TensorShape::from_dims({1}));
    auto mask = core::make_tensor(runner.ctx, GGML_TYPE_F16, TensorShape::from_dims({1, 8}));
    auto memory_mask = runner.make_i32(TensorShape::from_dims({1, 3}));
    auto flash_mask = core::make_tensor(runner.ctx, GGML_TYPE_F16, TensorShape::from_dims({1, 1, 1, 3}));
    modules::CrossAttentionKeyValue memory{param(TensorShape::from_dims({1, 1, 3, hidden})),
        param(TensorShape::from_dims({1, 1, 3, hidden}))};
    std::vector<core::TensorValue> caches;
    for (int i = 0; i < 4; ++i) caches.push_back(core::make_tensor(runner.ctx, GGML_TYPE_F16,
        TensorShape::from_dims({1, 8, 1, hidden})));
    modules::TransformerDecoderBlockConfig config{hidden, 1, 64};
    require(!config.use_flash_cross_attention, "cached cross flash remains opt-in");
    config.use_flash_cross_attention = flash_cross;
    config.activation = modules::FeedForwardActivation::Relu;
    config.use_packed_qkv = true;
    config.use_packed_kv = true;
    auto actual = modules::TransformerDecoderBlockModule(config).build_cached_tail(runner.ctx, input, w,
        caches[0], caches[1], slot, mask, memory, flash_cross ? flash_mask : memory_mask);
    modules::AttentionConfig attention{hidden, 1, true};
    attention.causal = true;
    attention.use_packed_qkv = true;
    auto y = modules::LayerNormModule({hidden}).build(runner.ctx, input, w.norm1);
    y = modules::SelfAttentionModule(attention).build_cached_tail(runner.ctx, y, w.self_attention,
        caches[2], caches[3], slot, mask).output;
    auto expected = modules::AddModule().build(runner.ctx, input, y);
    y = modules::LayerNormModule({hidden}).build(runner.ctx, expected, w.norm2);
    modules::AttentionConfig cross_attention{hidden, 1, true};
    cross_attention.use_packed_kv = true;
    y = modules::CrossAttentionModule(cross_attention).build_cached(runner.ctx, y, memory, w.cross_attention, memory_mask);
    expected = modules::AddModule().build(runner.ctx, expected, y);
    y = modules::LayerNormModule({hidden}).build(runner.ctx, expected, w.norm3);
    y = modules::LinearModule({hidden, 64, true}).build(runner.ctx, y, {w.feed_forward.fc1_weight, w.feed_forward.fc1_bias});
    y = modules::ReluModule().build(runner.ctx, y);
    y = modules::LinearModule({64, hidden, true}).build(runner.ctx, y, {w.feed_forward.fc2_weight, w.feed_forward.fc2_bias});
    expected = modules::AddModule().build(runner.ctx, expected, y);
    runner.allocate_tensors();
    for (const auto & item : initializers) core::write_tensor_f32(item.first, item.second);
    for (const auto & cache : caches) core::write_tensor_f16(cache, std::vector<float>(8 * hidden, 0));
    core::write_tensor_i32(memory_mask, {1, 1, 0});
    core::write_tensor_f16(flash_mask, {0, 0, -std::numeric_limits<float>::infinity()});
    for (int32_t step = 0; step < 3; ++step) {
        core::write_tensor_f32(input, make_patterned_f32(hidden, 0.4f + step, 0.3f));
        core::write_tensor_i32(slot, &step, 1);
        std::vector<float> causal(8, -std::numeric_limits<float>::infinity());
        std::fill_n(causal.begin(), step + 1, 0.0f);
        core::write_tensor_f16(mask, causal);
        require_allclose(runner.run_f32(actual), runner.run_f32(expected), 1e-5f, "cached decoder composition");
    }
}

void test_cached_cross_flash_masks() {
    using namespace engine;
    using core::TensorShape;
    ModuleRunner runner;
    modules::AttentionConfig config{64, 2, false};
    config.use_packed_kv = true;
    const modules::CrossAttentionModule module(config);
    auto query = runner.make_f32(TensorShape::from_dims({2, 2, 64}));
    auto weight = runner.make_f32(TensorShape::from_dims({64, 64}));
    modules::AttentionWeights weights;
    weights.q_weight = weight;
    weights.out_weight = weight;
    modules::CrossAttentionKeyValue kv{
        runner.make_f32(TensorShape::from_dims({2, 2, 3, 32})),
        runner.make_f32(TensorShape::from_dims({2, 2, 3, 32}))};
    auto keep = runner.make_i32(TensorShape::from_dims({2, 3}));
    auto mask = core::make_tensor(runner.ctx, GGML_TYPE_F16, TensorShape::from_dims({2, 1, 2, 3}));
    auto shared_mask = core::make_tensor(runner.ctx, GGML_TYPE_F16, TensorShape::from_dims({1, 1, 2, 3}));
    auto per_head_mask = core::make_tensor(runner.ctx, GGML_TYPE_F16, TensorShape::from_dims({2, 2, 2, 3}));
    auto expected = module.build_cached(runner.ctx, query, kv, weights, keep);
    auto actual = module.build_cached_flash(runner.ctx, query, kv, weights, mask);
    auto shared = module.build_cached_flash(runner.ctx, query, kv, weights, shared_mask);
    auto per_head = module.build_cached_flash(runner.ctx, query, kv, weights, per_head_mask);
    for (const auto & invalid : {keep,
        runner.make_f32(TensorShape::from_dims({2, 1, 2, 3})),
        core::make_tensor(runner.ctx, GGML_TYPE_F16, TensorShape::from_dims({2, 1, 1, 3})),
        core::make_tensor(runner.ctx, GGML_TYPE_F16, TensorShape::from_dims({2, 1, 2, 4}))}) {
        bool rejected = false;
        try { module.build_cached_flash(runner.ctx, query, kv, weights, invalid); }
        catch (const std::runtime_error &) { rejected = true; }
        require(rejected, "cached flash rejects invalid mask contracts");
    }
    runner.allocate_tensors();
    std::vector<float> identity(64 * 64, 0);
    for (size_t i = 0; i < 64; ++i) identity[i * 64 + i] = 1;
    core::write_tensor_f32(weight, identity);
    core::write_tensor_f32(query, make_patterned_f32(256, 0.2f, 0.3f));
    core::write_tensor_f32(kv.key, make_patterned_f32(384, 0.4f, 0.2f));
    core::write_tensor_f32(kv.value, make_patterned_f32(384, 0.7f, 0.1f));
    const float excluded = -std::numeric_limits<float>::infinity();
    core::write_tensor_i32(keep, {1, 1, 0, 1, 0, 1});
    core::write_tensor_f16(mask, {0, 0, excluded, 0, 0, excluded, 0, excluded, 0, 0, excluded, 0});
    require_allclose(runner.run_f32(actual), runner.run_f32(expected), 1e-5f, "batched cached flash padding");
    core::write_tensor_i32(keep, {1, 1, 0, 1, 1, 0});
    core::write_tensor_f16(shared_mask, {0, 0, excluded, 0, 0, excluded});
    std::vector<float> per_head_values(24);
    for (size_t i = 0; i < per_head_values.size(); ++i) per_head_values[i] = i % 3 == 2 ? excluded : 0;
    core::write_tensor_f16(per_head_mask, per_head_values);
    require_allclose(runner.run_f32(shared), runner.run_f32(expected), 1e-5f, "shared cached flash mask");
    require_allclose(runner.run_f32(per_head), runner.run_f32(expected), 1e-5f, "per-head cached flash mask");
}

void test_weighted_statistics_and_scale_bias() {
    using namespace engine;
    CpuModuleRunner runner;
    const auto shape = core::TensorShape::from_dims({1, 2, 3});
    const auto input = runner.make_f32(shape);
    const auto weights = runner.make_f32(shape);
    const auto moments = modules::WeightedStatisticsModule({2, 1e-4f, 1e4f}).build(runner.ctx, input, weights);
    const auto affine = modules::ScaleBiasModule({2.0f, -1.0f}).build(runner.ctx, input);
    runner.allocate_tensors();
    core::write_tensor_f32(input, {1, 2, 3, 2, 2, 2});
    core::write_tensor_f32(weights, {0.25f, 0.5f, 0.25f, 0.25f, 0.5f, 0.25f});
    require_allclose(runner.run_f32(moments.mean), {2, 2}, 0, "weighted mean");
    require_allclose(runner.run_f32(moments.stddev), {std::sqrt(0.5f), 0.01f}, 1e-7f, "weighted stddev and floor");
    require_allclose(runner.run_f32(affine), {1, 3, 5, 3, 3, 3}, 0, "scalar affine");
}

void test_convnext_default_matches_composition() {
    using namespace engine;
    using core::TensorShape;
    CpuModuleRunner runner;
    std::vector<std::pair<core::TensorValue, std::vector<float>>> parameters;
    const auto parameter = [&](const TensorShape & shape) {
        const auto tensor = runner.make_f32(shape);
        parameters.emplace_back(tensor, make_patterned_f32(shape.num_elements(), 0.4f, 0.2f));
        return tensor;
    };
    const auto input = parameter(TensorShape::from_dims({1, 7, 4}));
    modules::ConvNeXt1dWeights weights;
    weights.depthwise = {parameter(TensorShape::from_dims({4, 1, 3})), parameter(TensorShape::from_dims({4}))};
    weights.norm = {parameter(TensorShape::from_dims({4})), parameter(TensorShape::from_dims({4}))};
    weights.expansion = {parameter(TensorShape::from_dims({8, 4})), parameter(TensorShape::from_dims({8}))};
    weights.projection = {parameter(TensorShape::from_dims({4, 8})), parameter(TensorShape::from_dims({4}))};
    weights.gamma = parameter(TensorShape::from_dims({4}));
    const auto actual = modules::build_convnext1d(runner.ctx, input, weights);
    auto expected = modules::TransposeModule({{0, 2, 1, 3}, 3}).build(runner.ctx, input);
    expected = modules::DepthwiseConv1dModule({4, 3, 1, 1, 1, true}).build(runner.ctx, expected, weights.depthwise);
    expected = modules::TransposeModule({{0, 2, 1, 3}, 3}).build(runner.ctx, expected);
    expected = modules::LayerNormModule({4, 1e-6f, true, true}).build(runner.ctx, expected, weights.norm);
    expected = modules::LinearModule({4, 8, true}).build(runner.ctx, expected, weights.expansion);
    expected = modules::GeluModule({modules::GeluApproximation::ExactErf}).build(runner.ctx, expected);
    expected = modules::LinearModule({8, 4, true}).build(runner.ctx, expected, weights.projection);
    const auto gamma = core::reshape_tensor(runner.ctx, weights.gamma, TensorShape::from_dims({1, 1, 4}));
    expected = modules::MulModule().build(runner.ctx, expected, modules::RepeatModule({expected.shape}).build(runner.ctx, gamma));
    expected = modules::AddModule().build(runner.ctx, input, expected);
    runner.allocate_tensors();
    for (const auto & parameter : parameters) core::write_tensor_f32(parameter.first, parameter.second);
    require_allclose(runner.run_f32(actual), runner.run_f32(expected), 0, "ConvNeXt default composition");
}

void test_gelu_approx_erf_tracks_exact_erf() {
    using namespace engine;
    // The lane count leaves a scalar tail on both the AVX2 and AVX-512 paths.
    std::vector<float> values = {0.0f, -0.0f, 1.0e-40f, -1.0e-40f, 1.0e-6f, -1.0e-6f,
        1.3119779f, 1.3119781f, -1.3119779f, -1.3119781f, 5.0f, -5.0f, 9.0f, -9.0f, 150.0f, -150.0f};
    for (int i = -4000; i <= 4000; ++i) values.push_back(static_cast<float>(i) * 0.002f + 0.00037f);
    values.resize(values.size() / 16 * 16 + 5, 0.75f);
    CpuModuleRunner runner;
    const auto input = runner.make_f32(core::TensorShape::from_dims({static_cast<int64_t>(values.size())}));
    const auto approx = modules::GeluModule({modules::GeluApproximation::ApproxErf}).build(runner.ctx, input);
    const auto exact = modules::GeluModule({modules::GeluApproximation::ExactErf}).build(runner.ctx, input);
    runner.allocate_tensors();
    core::write_tensor_f32(input, values);
    const auto actual = runner.run_f32(approx);
    const auto expected = runner.run_f32(exact);
    for (size_t i = 0; i < values.size(); ++i) {
        const float reference = 0.5f * values[i] * (1.0f + std::erf(values[i] * 0.70710678f));
        if (expected[i] != reference) {
            throw std::runtime_error("exact GELU erf changed at x=" + std::to_string(values[i]));
        }
        const float diff = std::fabs(actual[i] - expected[i]);
        if (!(diff <= 1.0e-6f * std::max(1.0f, std::fabs(values[i])))) {
            throw std::runtime_error("approximate GELU erf at x=" + std::to_string(values[i]) +
                " differs from exact by " + std::to_string(diff));
        }
    }
}

void test_prelu_broadcasting() {
    using namespace engine;
    for (size_t axis = 0; axis < 3; ++axis) {
        for (bool scalar : {false, true}) {
            CpuModuleRunner runner;
            const auto shape = core::TensorShape::from_dims({2, 3, 4});
            const auto input = runner.make_f32(shape);
            const auto count = scalar ? 1 : shape.dims[axis];
            const auto slope = runner.make_f32(core::TensorShape::from_dims({count}));
            const auto output = modules::PReluModule({axis}).build(runner.ctx, input, slope);
            runner.allocate_tensors();
            std::vector<float> values(24), slopes(count), expected(24);
            for (int64_t c = 0; c < count; ++c) slopes[c] = (c - 1) * 0.25f;
            int64_t stride = 1;
            for (size_t dim = axis + 1; dim < 3; ++dim) stride *= shape.dims[dim];
            for (size_t i = 0; i < values.size(); ++i) {
                values[i] = static_cast<float>(i % 9) - 4.0f;
                const auto channel = scalar ? 0 : (i / stride) % count;
                expected[i] = values[i] < 0 ? values[i] * slopes[channel] : values[i];
            }
            core::write_tensor_f32(input, values);
            core::write_tensor_f32(slope, slopes);
            require_allclose(runner.run_f32(output), expected, 0.0f, "PReLU scalar/channel broadcasting");
        }
    }
}

void test_interpolate_align_corners() {
    using namespace engine;
    CpuModuleRunner runner;
    const auto input=runner.make_f32(core::TensorShape::from_dims({1,1,3}));
    const auto legacy=modules::Interpolate1dModule({5,modules::Interpolate1dMode::Linear}).build(runner.ctx,input);
    const auto aligned=modules::Interpolate1dModule({5,modules::Interpolate1dMode::Linear,true}).build(runner.ctx,input);
    const auto single=modules::Interpolate1dModule({1,modules::Interpolate1dMode::Linear,true}).build(runner.ctx,input);
    runner.allocate_tensors();
    core::write_tensor_f32(input,{0,1,4});
    require_allclose(runner.run_f32(legacy),{0,.4F,1,2.8F,4},1.e-6F,"interpolation unchanged default");
    require_allclose(runner.run_f32(aligned),{0,.5F,1,2.5F,4},1.e-6F,"interpolation aligned corners");
    require_allclose(runner.run_f32(single),{0},1.e-6F,"interpolation aligned singleton");
}

void test_batched_rope_matches_independent_rows() {
    using namespace engine;
    for (const int64_t batch : {1, 2, 5}) {
        for (const int64_t steps : {1, 3}) {
            for (const int mode : {GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX}) {
                for (const bool half : {false, true}) {
                    for (const bool use_factors : {false, true}) {
                        CpuModuleRunner runner;
                        const auto shape = core::TensorShape::from_dims({batch, steps, 3, 8});
                        const auto source = runner.make_f32(shape);
                        const auto input = half ? core::wrap_tensor(ggml_cast(runner.ggml, source.tensor, GGML_TYPE_F16),
                            shape, GGML_TYPE_F16) : source;
                        const auto positions = runner.make_i32(core::TensorShape::from_dims({batch, steps}));
                        const auto factors = runner.make_f32(core::TensorShape::from_dims({4}));
                        const modules::RoPEModule rope({8, mode, 10000.0F});
                        const auto actual = rope.build_batched(runner.ctx, input, positions, use_factors ? &factors : nullptr);
                        std::vector<core::TensorValue> independent;
                        for (int64_t row = 0; row < batch; ++row) {
                            const auto x = modules::SliceModule({0, row, 1}).build(runner.ctx, input);
                            auto p = modules::SliceModule({0, row, 1}).build(runner.ctx, positions);
                            p = core::reshape_tensor(runner.ctx, p, core::TensorShape::from_dims({steps}));
                            independent.push_back(rope.build(runner.ctx, x, p, use_factors ? &factors : nullptr));
                        }
                        auto expected = independent.front();
                        for (size_t row = 1; row < independent.size(); ++row)
                            expected = modules::ConcatModule({0}).build(runner.ctx, expected, independent[row]);
                        const auto actual_f32 = core::wrap_tensor(ggml_cast(runner.ggml, actual.tensor, GGML_TYPE_F32), shape, GGML_TYPE_F32);
                        const auto expected_f32 = core::wrap_tensor(ggml_cast(runner.ggml, expected.tensor, GGML_TYPE_F32), shape, GGML_TYPE_F32);
                        runner.allocate_tensors();
                        core::write_tensor_f32(source, make_patterned_f32(shape.num_elements(), 0.3F, 0.8F));
                        core::write_tensor_f32(factors, {1.0F, 1.5F, 2.0F, 0.5F});
                        for (int round = 0; round < 2; ++round) {
                            std::vector<int32_t> ids(batch * steps);
                            for (int64_t row = 0; row < batch; ++row)
                                for (int64_t t = 0; t < steps; ++t) ids[row * steps + t] = row * 137 + t * 3 + round * 4096;
                            core::write_tensor_i32(positions, ids);
                            require_allclose(runner.run_f32(actual_f32), runner.run_f32(expected_f32), 0.0F, "Independent batched RoPE");
                        }
                    }
                }
            }
        }
    }
}

void test_selu_reference(engine::core::BackendType backend) {
    using namespace engine;
    core::ExecutionContext execution({backend, 0, engine::test::cpu_threads(8)});
    core::PreparedGraph graph(execution, {"selu_test", 2u << 20, 128, 0});
    auto & ctx = graph.build_context();
    const auto input = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({8,512}));
    ggml_set_input(input.tensor);
    const auto strided = modules::SliceModule({1,1,510}).build(ctx,input);
    const auto output = modules::SeluModule().build(ctx,input);
    const auto sliced_output = modules::SeluModule().build(ctx,strided);
    ggml_set_output(output.tensor);
    ggml_set_output(sliced_output.tensor);
    ggml_build_forward_expand(graph.graph(),output.tensor);
    ggml_build_forward_expand(graph.graph(),sliced_output.tensor);
    bool has_elu = false, has_expm1 = false;
    for (int i = 0; i < ggml_graph_n_nodes(graph.graph()); ++i) {
        const auto * node = ggml_graph_node(graph.graph(),i);
        if (node->op != GGML_OP_UNARY) continue;
        has_elu |= ggml_get_unary_op(node) == GGML_UNARY_OP_ELU;
        has_expm1 |= ggml_get_unary_op(node) == GGML_UNARY_OP_EXPM1;
    }
    const bool vulkan = backend == core::BackendType::Vulkan;
    require(has_elu == vulkan && has_expm1 != vulkan, "SELU backend lowering");
    graph.allocate();
    double max_error = 0;
    for (int round = 0; round < 3; ++round) {
        std::vector<float> values(8 * 512), expected(values.size()), sliced_expected;
        const std::vector<float> boundary{-1000,-80,-1,-0.01F,-1e-4F,-1e-6F,-1e-8F,-1e-12F,
                                        -0.0F,0.0F,1e-12F,1e-8F,1e-6F,0.01F,80,1000};
        for (size_t i = 0; i < values.size(); ++i) {
            values[i] = 0.125F * static_cast<float>(static_cast<int>((i + round * 37) % 257) - 128);
            if (i < boundary.size()) values[i] = boundary[i];
            // Independent scalar SELU oracle; match the existing F32 constants
            // and multiplication boundaries, not a second GGML graph.
            constexpr float alpha = 1.6732632423543772848170429916717F;
            constexpr float scale = 1.0507009873554804934193349852946F;
            expected[i] = scale * (values[i] > 0 ? values[i]
                : alpha * static_cast<float>(std::expm1(static_cast<double>(values[i]))));
            if (i % 512 > 0 && i % 512 < 511) sliced_expected.push_back(expected[i]);
        }
        core::write_tensor_f32(input,values);
        graph.compute();
        const auto actual = core::read_tensor_f32(output.tensor);
        require_allclose(actual,expected,1e-6F,"SELU scalar reference");
        require_allclose(core::read_tensor_f32(sliced_output.tensor),sliced_expected,1e-6F,"SELU strided scalar reference");
        for (size_t i = 0; i < actual.size(); ++i)
            max_error = std::max(max_error,std::abs(static_cast<double>(actual[i]) - expected[i]));
    }
    debug::timing_log_scalar("validation.selu.max_abs_error",max_error);
}

}  // namespace

int main(int argc, char ** argv) {
    const auto started = std::chrono::steady_clock::now();
    try {
        std::optional<engine::core::BackendType> selu_backend;
        for (int i = 1; i < argc; i += 2) {
            if (i + 1 == argc) throw std::runtime_error("Missing test option value");
            const std::string flag = argv[i], value = argv[i + 1];
            if (flag == "--log") engine::debug::configure_logging({true,value});
            else if (flag == "--selu-backend") {
                if (value == "cpu") selu_backend = engine::core::BackendType::Cpu;
                else if (value == "cuda") selu_backend = engine::core::BackendType::Cuda;
                else if (value == "vulkan") selu_backend = engine::core::BackendType::Vulkan;
                else throw std::runtime_error("Unsupported SELU test backend: " + value);
            } else throw std::runtime_error("Usage: encoder_module_test [--log FILE] [--selu-backend cpu|cuda|vulkan]");
        }
        test_selu_reference(selu_backend.value_or(engine::core::BackendType::Cpu));
        if (selu_backend) {
            engine::debug::timing_log_scalar("session.wall_ms",engine::debug::elapsed_ms(started));
            std::cout << "SELU reference and backend lowering: passed\n";
            return 0;
        }
        test_batched_linear_projection();
        test_factorized_linear_projection();
        test_factorized_linear_cuda_f16_graph();
        test_linear_vulkan_q4_0_f32_lowering_opt_in();
        test_linear_metal_q8_0_pair_lowering_opt_in();
        test_vulkan_q4_0_f32_tile_configurations();
        test_batched_rope_matches_independent_rows();
        test_cuda_f16_lowerings_default_off();
        test_mul_optional_broadcasting();
        test_mul_preserved_views();
        test_weighted_statistics_and_scale_bias();
        test_convnext_default_matches_composition();
        test_gelu_approx_erf_tracks_exact_erf();
        test_prelu_broadcasting();
        test_interpolate_align_corners();
        test_glu_contiguous_gate_opt_in();
        test_conformer_position_reuse();
        test_depthwise_subsampling_stage_masks();
        test_mixed_storage_binding();
        test_weight_norm_binding();
        test_projection_binding();
        test_packed_gated_and_gru_bindings();
        test_batch_norm_eval_binding();
        test_feed_forward_activation_opt_in();
        test_feed_forward_precision_and_packing();
        test_timestep_embedding_norm_opt_in();
        test_cached_decoder_block_matches_composition(false);
        test_cached_decoder_block_matches_composition(true);
        test_cached_cross_flash_masks();
        test_graph_optimizer_elides_metadata_nodes_without_changing_output();
        test_graph_optimizer_two_sided_broadcast_binary_matches_repeat();
        test_graph_optimizer_unary_broadcast_scale_matches_repeat();
        test_graph_optimizer_keeps_view_lifetimes();
        test_graph_optimizer_keeps_copies_that_back_views();
        test_relative_attention_fused_qkv_matches_split_and_cached_pos();
        test_legacy_relative_position_layout();
        test_relative_attention_specialized_flash_matches_reference_on_realistic_shapes();
        test_relative_conformer_ffn_activation_reference();
        test_conformer_conv_pad_mask_ignores_dirty_padded_frames();
        std::cout << "encoder_module_test: ok\n";
        engine::debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(started));
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "encoder_module_test: failed: " << ex.what() << "\n";
        engine::debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(started));
        return 1;
    }
}
