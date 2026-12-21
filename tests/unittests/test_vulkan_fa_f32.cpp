#include <ggml-backend.h>
#include <ggml-cpp.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

struct Case {
    const char * name;
    int n_head_q;
    int n_head_kv;
    int n_tokens;
    int kv_len;
    int visible_len;  // 0 = unmasked
    float v_magnitude;
};

bool run_case(ggml_backend_t backend, const Case & tc) {
    constexpr int d = 128;
    constexpr float rel_tol = 1e-3f;

    ggml_context_ptr ctx(ggml_init({4 * 1024 * 1024, nullptr, true}));
    require(ctx != nullptr, "ggml_init failed");

    auto * q = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, d, tc.n_tokens, tc.n_head_q);
    auto * k = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, d, tc.kv_len, tc.n_head_kv);
    auto * v = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, d, tc.kv_len, tc.n_head_kv);
    ggml_tensor * mask = tc.visible_len > 0
        ? ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, tc.kv_len, tc.n_tokens)
        : nullptr;

    const float scale = 1.0f / std::sqrt(static_cast<float>(d));
    auto * out = ggml_flash_attn_ext(ctx.get(), q, k, v, mask, scale, 0.0f, 0.0f);
    ggml_flash_attn_ext_set_prec(out, GGML_PREC_F32);

    if (!ggml_backend_supports_op(backend, out)) {
        return false;
    }

    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, out);

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    require(buf != nullptr, std::string(tc.name) + ": buffer allocation failed");

    const std::vector<float> q_data(static_cast<size_t>(d) * tc.n_tokens * tc.n_head_q, 0.0f);
    const std::vector<ggml_fp16_t> k_data(static_cast<size_t>(d) * tc.kv_len * tc.n_head_kv, ggml_fp32_to_fp16(0.0f));
    std::vector<ggml_fp16_t> v_data(static_cast<size_t>(d) * tc.kv_len * tc.n_head_kv);

    const ggml_fp16_t v_pos = ggml_fp32_to_fp16(tc.v_magnitude);
    const ggml_fp16_t v_neg = ggml_fp32_to_fp16(-tc.v_magnitude);
    const float exp_pos = ggml_fp16_to_fp32(v_pos);
    const float exp_neg = ggml_fp16_to_fp32(v_neg);

    // First half of channels is +V, second half is -V so both signs and multi-tile
    // HSV scratch reuse are exercised simultaneously.
    for (int h = 0; h < tc.n_head_kv; ++h) {
        for (int pos = 0; pos < tc.kv_len; ++pos) {
            const size_t base = (static_cast<size_t>(h) * tc.kv_len + pos) * d;
            for (int c = 0; c < d / 2; ++c) {
                v_data[base + c] = v_pos;
                v_data[base + d / 2 + c] = v_neg;
            }
        }
    }

    ggml_backend_tensor_set(q, q_data.data(), 0, ggml_nbytes(q));
    ggml_backend_tensor_set(k, k_data.data(), 0, ggml_nbytes(k));
    ggml_backend_tensor_set(v, v_data.data(), 0, ggml_nbytes(v));

    if (mask != nullptr) {
        const ggml_fp16_t m_vis = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t m_hid = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
        std::vector<ggml_fp16_t> m_data(static_cast<size_t>(tc.kv_len) * tc.n_tokens, m_hid);
        for (int r = 0; r < tc.n_tokens; ++r) {
            for (int c = 0; c < tc.visible_len; ++c) {
                m_data[static_cast<size_t>(r) * tc.kv_len + c] = m_vis;
            }
        }
        ggml_backend_tensor_set(mask, m_data.data(), 0, ggml_nbytes(mask));
    }

    require(
        ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS,
        std::string(tc.name) + ": ggml_backend_graph_compute failed");

    // ggml_flash_attn_ext outputs [d, n_head_q, n_tokens] in F32.
    std::vector<float> result(static_cast<size_t>(d) * tc.n_head_q * tc.n_tokens);
    ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));

    for (int t = 0; t < tc.n_tokens; ++t) {
        for (int h = 0; h < tc.n_head_q; ++h) {
            for (int c = 0; c < d; ++c) {
                const size_t idx = (static_cast<size_t>(t) * tc.n_head_q + h) * d + c;
                const float got = result[idx];
                const float expected = (c < d / 2) ? exp_pos : exp_neg;
                const float abs_err = std::fabs(got - expected);
                if (!std::isfinite(got) || abs_err > std::fabs(expected) * rel_tol) {
                    char buf_msg[256];
                    std::snprintf(
                        buf_msg,
                        sizeof(buf_msg),
                        "%s mismatch at (t=%d, h=%d, c=%d): expected %.6g, got %.6g",
                        tc.name,
                        t,
                        h,
                        c,
                        expected,
                        got);
                    throw std::runtime_error(buf_msg);
                }
            }
        }
    }
    return true;
}

}  // namespace

int main() {
    try {
        if (ggml_backend_reg_count() == 0) {
            ggml_backend_load_all();
        }
        auto * reg = ggml_backend_reg_by_name("Vulkan");
        if (!reg || ggml_backend_reg_dev_count(reg) == 0) {
            std::cout << "Skipping vulkan_fa_f32_test: no Vulkan device\n";
            return 77;
        }
        ggml_backend_ptr backend(ggml_backend_dev_init(ggml_backend_reg_dev_get(reg, 0), nullptr));
        require(backend != nullptr, "Vulkan backend initialization failed");

        const Case cases[] = {
            // Single-tile GQA (CM1 on coopmat GPUs): 64 * 32768 = 2,097,152 overflows FP16
            // numerator and exceeds CM2's FATTN_KQ_MAX_OFFSET headroom.
            {"gqa_cm1_single_tile", 16, 8, 1, 64, 0, 32768.0f},
            // Single-tile MHA (scalar path + cross-thread reduction).
            {"mha_scalar_single_tile", 8, 8, 1, 64, 0, 32768.0f},
            // Split-K GQA: first split accumulates 320 * 224 = 71,680 on 16-CU devices,
            // triggering +/-FLT_MAX in flash_attn_split_k_reduce without FP32 numerator accumulation.
            {"gqa_cm1_split_k", 16, 8, 1, 1152, 492, 224.0f},
        };

        for (const auto & tc : cases) {
            if (!run_case(backend.get(), tc)) {
                std::cout << "Skipping vulkan_fa_f32_test: device does not support " << tc.name << '\n';
                return 77;
            }
        }

        std::cout << "vulkan_fa_f32_test passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
