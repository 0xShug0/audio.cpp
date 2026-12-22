#include "engine/framework/core/backend.h"
#include "engine/framework/modules/conv_modules.h"
#include "test_assert.h"

#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using engine::core::BackendType;
using engine::core::ModuleBuildContext;
using engine::core::TensorShape;
using engine::core::TensorValue;
using engine::modules::Conv1dLayout;
using engine::test::require;

constexpr size_t kTestGraphBytes = 128 * 1024 * 1024;
constexpr int kTestGraphNodes = 4096;

std::vector<float> patterned(size_t count, float phase, float scale) {
    std::vector<float> values(count);
    for (size_t i = 0; i < count; ++i) {
        const float x = static_cast<float>(i);
        values[i] = scale * (std::sin(phase + 0.131f * x) + 0.45f * std::cos(phase * 0.7f + 0.083f * x));
    }
    return values;
}

std::vector<std::byte> encode_values(ggml_type type, const std::vector<float> & values) {
    std::vector<std::byte> bytes(values.size() * ggml_type_size(type));
    switch (type) {
        case GGML_TYPE_F32:
            std::memcpy(bytes.data(), values.data(), bytes.size());
            break;
        case GGML_TYPE_F16: {
            auto * out = reinterpret_cast<ggml_fp16_t *>(bytes.data());
            for (size_t i = 0; i < values.size(); ++i) out[i] = ggml_fp32_to_fp16(values[i]);
            break;
        }
        case GGML_TYPE_BF16: {
            auto * out = reinterpret_cast<ggml_bf16_t *>(bytes.data());
            for (size_t i = 0; i < values.size(); ++i) out[i] = ggml_fp32_to_bf16(values[i]);
            break;
        }
        default:
            throw std::runtime_error("encode_values: unsupported type");
    }
    return bytes;
}

struct Col2imCase {
    const char * name;
    ggml_type type;
    int64_t kernel;
    int64_t out_channels;
    int64_t t_in;
    int stride;
    int padding;
};

struct GraphRun {
    std::vector<std::byte> ref;
    std::vector<std::byte> channels_first;
    std::vector<std::byte> channels_last;
    int64_t t_out = 0;
};

GraphRun run_col2im_case(ggml_backend_t backend, const Col2imCase & tc) {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> gctx(
        ggml_init({kTestGraphBytes, nullptr, true}), ggml_free);
    require(gctx != nullptr, "ggml_init failed");
    ModuleBuildContext ctx{gctx.get(), "col2im_channel_fast", BackendType::Metal};

    const int64_t k_oc = tc.kernel * tc.out_channels;
    const auto input = engine::core::make_tensor(ctx, tc.type, TensorShape::from_dims({tc.t_in, k_oc}));
    auto * ref = ggml_col2im_1d(gctx.get(), input.tensor, tc.stride, static_cast<int>(tc.out_channels), tc.padding);
    auto * channels_first = ggml_col2im_1d_ext(
        gctx.get(), input.tensor, tc.stride, static_cast<int>(tc.out_channels), tc.padding,
        GGML_COL2IM_1D_LAYOUT_CHANNELS_FIRST);
    auto * channels_last = ggml_col2im_1d_ext(
        gctx.get(), input.tensor, tc.stride, static_cast<int>(tc.out_channels), tc.padding,
        GGML_COL2IM_1D_LAYOUT_CHANNELS_LAST);

    require(ref->ne[0] == channels_first->ne[0] && ref->ne[1] == channels_first->ne[1],
        std::string(tc.name) + ": channels-first ext output shape mismatch");
    require(channels_last->ne[0] == ref->ne[1] && channels_last->ne[1] == ref->ne[0],
        std::string(tc.name) + ": channels-last ext output shape mismatch");

    auto * graph = ggml_new_graph_custom(gctx.get(), kTestGraphNodes, false);
    ggml_build_forward_expand(graph, ref);
    ggml_build_forward_expand(graph, channels_first);
    ggml_build_forward_expand(graph, channels_last);

    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
        ggml_backend_alloc_ctx_tensors(gctx.get(), backend), ggml_backend_buffer_free);
    require(buffer != nullptr, "backend alloc failed");

    const auto bytes = encode_values(tc.type, patterned(static_cast<size_t>(k_oc * tc.t_in), 0.37f, 1.0f));
    ggml_backend_tensor_set(input.tensor, bytes.data(), 0, bytes.size());

    require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS,
        std::string(tc.name) + ": col2im graph execution failed");

    const size_t elem = ggml_type_size(tc.type);
    GraphRun out;
    out.t_out = ref->ne[0];
    out.ref.resize(static_cast<size_t>(ref->ne[0] * ref->ne[1]) * elem);
    out.channels_first.resize(out.ref.size());
    out.channels_last.resize(out.ref.size());
    ggml_backend_tensor_get(ref, out.ref.data(), 0, out.ref.size());
    ggml_backend_tensor_get(channels_first, out.channels_first.data(), 0, out.channels_first.size());
    ggml_backend_tensor_get(channels_last, out.channels_last.data(), 0, out.channels_last.size());
    return out;
}

void test_col2im_1d_layouts(ggml_backend_t backend) {
    const Col2imCase cases[] = {
        {"fish-upsample-s8-f32", GGML_TYPE_F32, 16, 32, 7, 8, 0},
        {"fish-upsample-s4-f32", GGML_TYPE_F32, 8, 24, 9, 4, 0},
        {"fish-upsample-s2-f32", GGML_TYPE_F32, 4, 16, 11, 2, 0},
        {"audio8-upsample-s8-f32", GGML_TYPE_F32, 16, 48, 5, 8, 0},
        {"stride2-pad2-f32", GGML_TYPE_F32, 5, 12, 6, 2, 2},
        {"stride3-pad1-f32", GGML_TYPE_F32, 7, 8, 8, 3, 1},
        {"fish-upsample-s8-f16", GGML_TYPE_F16, 16, 32, 6, 8, 0},
        {"fish-upsample-s4-f16", GGML_TYPE_F16, 8, 24, 7, 4, 0},
        {"stride2-pad1-f16", GGML_TYPE_F16, 3, 10, 8, 2, 1},
        {"fish-upsample-s8-bf16", GGML_TYPE_BF16, 16, 32, 6, 8, 0},
        {"fish-upsample-s4-bf16", GGML_TYPE_BF16, 8, 24, 7, 4, 0},
        {"stride2-pad1-bf16", GGML_TYPE_BF16, 3, 10, 8, 2, 1},
    };

    for (const auto & tc : cases) {
        const auto result = run_col2im_case(backend, tc);
        require(result.ref == result.channels_first,
            std::string(tc.name) + ": ggml_col2im_1d no longer matches channels-first ext bit-for-bit");
        const size_t elem = ggml_type_size(tc.type);
        for (int64_t t = 0; t < result.t_out; ++t) {
            for (int64_t c = 0; c < tc.out_channels; ++c) {
                const size_t ref_offset = static_cast<size_t>(t + c * result.t_out) * elem;
                const size_t cf_offset = static_cast<size_t>(c + t * tc.out_channels) * elem;
                require(std::memcmp(result.ref.data() + ref_offset, result.channels_last.data() + cf_offset, elem) == 0,
                    std::string(tc.name) + ": channels-last ext output is not the exact transpose");
            }
        }
    }
    std::cout << "ok: col2im_1d layout tests passed for F32, F16 and BF16\n";
}

struct ModuleRunner {
    BackendType backend_type = BackendType::Metal;
    ggml_backend_t backend = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    ggml_context * ggml = nullptr;
    ModuleBuildContext ctx{};

    explicit ModuleRunner(const char * name) {
        backend = engine::core::init_backend({BackendType::Metal, 0, 1});
        require(backend != nullptr, "failed to init Metal backend");
        ggml = ggml_init({kTestGraphBytes, nullptr, true});
        require(ggml != nullptr, "failed to init test ggml context");
        ctx.ggml = ggml;
        ctx.module_instance_name = name;
        ctx.backend_type = BackendType::Metal;
    }

    ~ModuleRunner() {
        if (buffer != nullptr) ggml_backend_buffer_free(buffer);
        if (ggml != nullptr) ggml_free(ggml);
        if (backend != nullptr) ggml_backend_free(backend);
    }

    void allocate() {
        if (buffer == nullptr) {
            buffer = ggml_backend_alloc_ctx_tensors(ggml, backend);
            require(buffer != nullptr, "failed to allocate test backend tensors");
        }
    }

    std::vector<float> run_f32(const TensorValue & output) {
        allocate();
        auto * graph = ggml_new_graph_custom(ggml, kTestGraphNodes, false);
        ggml_build_forward_expand(graph, output.tensor);
        require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS,
            "conv transpose graph execution failed");
        std::vector<float> values;
        engine::core::read_tensor_f32_into(output.tensor, values);
        return values;
    }
};

void require_no_post_col2im_layout_copy(ggml_context * gctx, ggml_tensor * output, const char * label) {
    auto * graph = ggml_new_graph_custom(gctx, kTestGraphNodes, false);
    ggml_build_forward_expand(graph, output);
    const int n = ggml_graph_n_nodes(graph);
    std::vector<char> tainted(static_cast<size_t>(n), 0);
    int col2im_nodes = 0;
    for (int i = 0; i < n; ++i) {
        ggml_tensor * node = ggml_graph_node(graph, i);
        bool from_col2im = node->op == GGML_OP_COL2IM_1D;
        if (from_col2im) ++col2im_nodes;
        for (int s = 0; s < GGML_MAX_SRC && !from_col2im; ++s) {
            ggml_tensor * src = node->src[s];
            if (src == nullptr) continue;
            for (int j = 0; j < i; ++j) {
                if (ggml_graph_node(graph, j) == src && tainted[static_cast<size_t>(j)]) {
                    from_col2im = true;
                    break;
                }
            }
        }
        tainted[static_cast<size_t>(i)] = from_col2im;
        if (from_col2im &&
            (node->op == GGML_OP_PERMUTE || node->op == GGML_OP_CONT || node->op == GGML_OP_TRANSPOSE)) {
            throw std::runtime_error(std::string(label) + ": found a layout copy after COL2IM_1D");
        }
    }
    require(col2im_nodes > 0, std::string(label) + ": expected the conv transpose to use COL2IM_1D");
}

struct ConvTransposeCase {
    const char * name;
    int64_t batch;
    int64_t in_channels;
    int64_t out_channels;
    int64_t frames;
    int stride;
    bool use_bias;
};

void test_conv_transpose1d_direct_channel_fast() {
    const ConvTransposeCase cases[] = {
        {"s8-batch1-bias", 1, 32, 16, 7, 8, true},
        {"s8-batch2-no-bias", 2, 24, 12, 5, 8, false},
        {"s4-batch1-bias", 1, 16, 8, 9, 4, true},
        {"s4-batch2-bias", 2, 16, 8, 6, 4, true},
        {"s2-batch1-no-bias", 1, 12, 8, 11, 2, false},
        {"s2-batch2-bias", 2, 12, 8, 7, 2, true},
    };

    for (const auto & tc : cases) {
        const engine::modules::ConvTranspose1dConfig config{
            tc.in_channels, tc.out_channels, 2 * tc.stride, tc.stride, 0, 1, tc.use_bias};
        const auto input_shape = TensorShape::from_dims({tc.batch, tc.in_channels, tc.frames});
        const auto weight_shape = TensorShape::from_dims({tc.in_channels, tc.out_channels, config.kernel_size});
        const auto bias_shape = TensorShape::from_dims({tc.out_channels});
        const int64_t out_frames = (tc.frames - 1) * tc.stride + config.kernel_size;

        const auto input_values = patterned(static_cast<size_t>(input_shape.num_elements()), 0.19f, 0.5f);
        const auto weight_values = patterned(static_cast<size_t>(weight_shape.num_elements()), 0.47f, 0.05f);
        const auto bias_values = patterned(static_cast<size_t>(bias_shape.num_elements()), 0.83f, 0.03f);

        std::vector<float> reference_values;
        {
            ModuleRunner runner("conv_transpose_channel_fast_reference");
            const auto input = engine::core::make_tensor(runner.ctx, GGML_TYPE_F32, input_shape);
            const auto weight = engine::core::make_tensor(runner.ctx, GGML_TYPE_F32, weight_shape);
            std::optional<TensorValue> bias;
            if (tc.use_bias) bias = engine::core::make_tensor(runner.ctx, GGML_TYPE_F32, bias_shape);
            const auto output = engine::modules::ConvTranspose1dModule(config)
                .build(runner.ctx, input, {weight, bias}, Conv1dLayout::ChannelsFirst);
            engine::core::validate_shape(output,
                TensorShape::from_dims({tc.batch, tc.out_channels, out_frames}), "channels-first output");
            runner.allocate();
            ggml_backend_tensor_set(input.tensor, input_values.data(), 0, input_values.size() * sizeof(float));
            ggml_backend_tensor_set(weight.tensor, weight_values.data(), 0, weight_values.size() * sizeof(float));
            if (bias) ggml_backend_tensor_set(bias->tensor, bias_values.data(), 0, bias_values.size() * sizeof(float));
            reference_values = runner.run_f32(output);
        }

        ModuleRunner runner("conv_transpose_channel_fast");
        const auto input_cf_shape = TensorShape::from_dims({tc.batch, tc.frames, tc.in_channels});
        const auto input = engine::core::make_tensor(runner.ctx, GGML_TYPE_F32, input_cf_shape);
        const auto weight = engine::core::make_tensor(runner.ctx, GGML_TYPE_F32, weight_shape);
        std::optional<TensorValue> bias;
        if (tc.use_bias) bias = engine::core::make_tensor(runner.ctx, GGML_TYPE_F32, bias_shape);
        const auto output = engine::modules::ConvTranspose1dModule(config)
            .build(runner.ctx, input, {weight, bias}, Conv1dLayout::ChannelsLast);
        engine::core::validate_shape(output,
            TensorShape::from_dims({tc.batch, out_frames, tc.out_channels}), "channels-last output");
        require_no_post_col2im_layout_copy(runner.ggml, output.tensor, tc.name);
        runner.allocate();

        std::vector<float> channels_last_input(input_values.size());
        for (int64_t b = 0; b < tc.batch; ++b) {
            for (int64_t c = 0; c < tc.in_channels; ++c) {
                for (int64_t t = 0; t < tc.frames; ++t) {
                    channels_last_input[static_cast<size_t>((b * tc.frames + t) * tc.in_channels + c)] =
                        input_values[static_cast<size_t>((b * tc.in_channels + c) * tc.frames + t)];
                }
            }
        }
        ggml_backend_tensor_set(input.tensor, channels_last_input.data(), 0, channels_last_input.size() * sizeof(float));
        ggml_backend_tensor_set(weight.tensor, weight_values.data(), 0, weight_values.size() * sizeof(float));
        if (bias) ggml_backend_tensor_set(bias->tensor, bias_values.data(), 0, bias_values.size() * sizeof(float));
        const auto values = runner.run_f32(output);

        float scale = 1.0f;
        for (const float value : reference_values) scale = std::max(scale, std::fabs(value));
        float max_diff = 0.0f;
        for (int64_t b = 0; b < tc.batch; ++b) {
            for (int64_t t = 0; t < out_frames; ++t) {
                for (int64_t c = 0; c < tc.out_channels; ++c) {
                    const float expected = reference_values[static_cast<size_t>((b * tc.out_channels + c) * out_frames + t)];
                    const float actual = values[static_cast<size_t>((b * out_frames + t) * tc.out_channels + c)];
                    require(std::isfinite(actual), std::string(tc.name) + ": non-finite channels-last output");
                    max_diff = std::max(max_diff, std::fabs(actual - expected));
                }
            }
        }
        require(max_diff <= 1e-4f * scale,
            std::string(tc.name) + ": channels-last output differs from channels-first reference");
    }
    std::cout << "ok: ConvTranspose1dModule direct channel-fast output passed\n";
}

}  // namespace

int main() {
    ggml_backend_t backend = nullptr;
    try {
        backend = engine::core::init_backend({BackendType::Metal, 0, 1});
    } catch (...) {
        backend = nullptr;
    }
    if (backend == nullptr) {
        std::cout << "SKIP: Metal backend unavailable\n";
        return 77;
    }
    try {
        test_col2im_1d_layouts(backend);
        ggml_backend_free(backend);
        backend = nullptr;
        test_conv_transpose1d_direct_channel_fast();
    } catch (const std::exception & error) {
        if (backend != nullptr) ggml_backend_free(backend);
        std::cerr << "col2im_channel_fast_test failed: " << error.what() << "\n";
        return 1;
    }
    std::cout << "col2im_channel_fast_test passed\n";
    return 0;
}
