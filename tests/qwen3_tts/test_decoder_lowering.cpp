#include "../../src/framework/codecs/qwen3_decoder_lowering.h"
#include "test_assert.h"

#include <memory>

int main() {
    using engine::codecs::apply_qwen3_decoder_lowering;
    using engine::core::BackendType;
    using engine::test::require;

    // Only tensor metadata is needed, even for the real decoder convolution shape.
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({1024 * 1024, nullptr, true}), ggml_free);
    auto * graph = ggml_new_graph(ctx.get());
    auto matmul = [&](int64_t m, ggml_type type = GGML_TYPE_F32, int64_t batch = 1) {
        auto * a = ggml_new_tensor_3d(ctx.get(), type, 1024, m, batch);
        auto * b = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 1024, 512, batch);
        auto * out = ggml_mul_mat(ctx.get(), a, b);
        ggml_build_forward_expand(graph, out);
        return out;
    };
    auto * upsample = matmul(2048);
    auto * waveform_input = ggml_dup(ctx.get(), upsample);
    ggml_build_forward_expand(graph, waveform_input);
    auto * boundary = matmul(1024);
    auto * small = matmul(1023);
    auto * mixed = matmul(1024, GGML_TYPE_F16);
    auto * batched = matmul(1024, GGML_TYPE_F32, 2);
    auto * hinted = matmul(1024);
    ggml_mul_mat_set_hint(hinted, GGML_HINT_SRC0_IS_HADAMARD);

    auto * kernel = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 7, 384, 384);
    auto * input = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 16480, 384, 1);
    auto * conv = ggml_conv_1d(ctx.get(), kernel, input, 1, 3, 1);
    ggml_build_forward_expand(graph, conv);
    auto * projection = conv->src[0];
    require(projection->op == GGML_OP_MUL_MAT, "expected a convolution matmul");

    apply_qwen3_decoder_lowering(graph, waveform_input, BackendType::Hip, "", false);
    apply_qwen3_decoder_lowering(graph, waveform_input, BackendType::Cuda, "", true);
    apply_qwen3_decoder_lowering(graph, waveform_input, BackendType::Hip, "gfx1151_v1", true);
    require(boundary->op_params[1] == GGML_MUL_MAT_LOWERING_DEFAULT, "expected opt-in HIP only");
    apply_qwen3_decoder_lowering(graph, waveform_input, BackendType::Hip, "default", true);
    for (auto * op : {boundary, projection}) {
        require(op->op_params[1] == GGML_MUL_MAT_LOWERING_HIP_F32_SGEMM, "missing HIP SGEMM hint");
    }
    for (auto * op : {upsample, small, mixed, batched}) {
        require(op->op_params[1] == GGML_MUL_MAT_LOWERING_DEFAULT, "unexpected HIP SGEMM hint");
    }
    require(hinted->op_params[1] == GGML_HINT_SRC0_IS_HADAMARD, "overwrote existing matmul hint");
}
