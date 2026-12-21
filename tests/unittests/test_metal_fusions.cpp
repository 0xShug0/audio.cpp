#include <ggml.h>
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include "engine/framework/core/backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

// Synthetic differential tests for Metal-specific ops and graph fusions:
//   - BF16 rounding fusions: ADD, SwiGLU, RMS_NORM(+MUL), dual-output ADD+RMS_NORM+MUL,
//     Q8_0 MUL_MAT (single & paired NC=2), ROPE (+PERMUTE+CONT / +SET_ROWS F16),
//     FLASH_ATTN_EXT vec (nwg==1 and nwg>1 reduce)
//   - Generalized SNAKE_1D (i0 and i1 channel broadcast, 4D batch)
//   - Channel-fast COL2IM_1D (and unchanged default COL2IM_1D)
//   - Row-axis PAD_LEFT float4 fast path and unaligned/odd-width fallbacks
//   - Metal-only FISH_FAST_SAMPLE top-k/top-p/temperature discrete sampler
//
// Fused patterns are checked bit-identically against the unfused evaluation on
// the same Metal backend by marking an intermediate tensor as a graph output.

namespace {

std::vector<float> make_values(size_t count, float scale, float phase, bool exceptional) {
    std::vector<float> out(count);
    for (size_t i = 0; i < count; ++i) {
        out[i] = std::sin(float(i) * 0.37f + phase) * scale;
    }
    if (exceptional && count >= 10) {
        out[0] = 0.0f;
        out[1] = -0.0f;
        out[2] = std::numeric_limits<float>::infinity();
        out[3] = -std::numeric_limits<float>::infinity();
        out[4] = std::numeric_limits<float>::quiet_NaN();
        out[5] = std::numeric_limits<float>::denorm_min();
        out[6] = 1.0e-30f;
        out[7] = 3.0e38f;
        out[8] = 1.00390625f;   // exact midpoint between two bf16 values
        out[9] = -65504.5f;
    }
    return out;
}

void assert_bit_exact_f32(const std::vector<float> & ref, const std::vector<float> & got, const std::string & label) {
    if (ref.size() != got.size()) {
        throw std::runtime_error(label + ": size mismatch");
    }
    for (size_t i = 0; i < ref.size(); ++i) {
        if (std::isnan(ref[i]) && std::isnan(got[i])) {
            continue;
        }
        if (std::memcmp(&ref[i], &got[i], sizeof(float)) != 0) {
            std::cerr << label << " index=" << i << " ref=" << std::hexfloat << ref[i]
                      << " got=" << got[i] << std::defaultfloat << '\n';
            throw std::runtime_error(label + ": bit mismatch");
        }
    }
}

void assert_bit_exact_u16(const std::vector<uint16_t> & ref, const std::vector<uint16_t> & got, const std::string & label) {
    if (ref.size() != got.size()) {
        throw std::runtime_error(label + ": size mismatch");
    }
    for (size_t i = 0; i < ref.size(); ++i) {
        if (ref[i] != got[i]) {
            std::cerr << label << " index=" << i << " ref=0x" << std::hex << ref[i]
                      << " got=0x" << got[i] << std::dec << '\n';
            throw std::runtime_error(label + ": uint16 bit mismatch");
        }
    }
}

void assert_close_f32(const std::vector<float> & ref, const std::vector<float> & got, float tol, const std::string & label) {
    if (ref.size() != got.size()) {
        throw std::runtime_error(label + ": size mismatch");
    }
    for (size_t i = 0; i < ref.size(); ++i) {
        if (std::isnan(ref[i]) && std::isnan(got[i])) {
            continue;
        }
        const float err = std::fabs(ref[i] - got[i]);
        const float limit = tol * std::max(1.0f, std::fabs(ref[i]));
        if (!(err <= limit)) {
            std::cerr << label << " index=" << i << " ref=" << ref[i] << " got=" << got[i]
                      << " err=" << err << '\n';
            throw std::runtime_error(label + ": tolerance exceeded");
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
        if (!ctx) throw std::runtime_error("ggml_init failed");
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

// 1. ADD -> ROUND_BF16 (regular, exceptional, unaligned view offset, padded stride)
void test_add_round(ggml_backend_t metal) {
    for (int width : {4, 17, 64, 256}) {
        for (int rows : {1, 4}) {
            auto run = [&](bool reference, bool unaligned_view) {
                GraphRunner gr(metal);
                ggml_tensor * a_store = ggml_new_tensor_2d(gr.ctx, GGML_TYPE_F32, unaligned_view ? width + 3 : width, rows);
                ggml_tensor * b_store = ggml_new_tensor_2d(gr.ctx, GGML_TYPE_F32, unaligned_view ? width + 3 : width, rows);
                ggml_set_input(a_store);
                ggml_set_input(b_store);
                ggml_tensor * a = unaligned_view
                    ? ggml_view_2d(gr.ctx, a_store, width, rows, a_store->nb[1], sizeof(float))
                    : a_store;
                ggml_tensor * b = unaligned_view
                    ? ggml_view_2d(gr.ctx, b_store, width, rows, b_store->nb[1], sizeof(float))
                    : b_store;
                ggml_tensor * sum = ggml_add(gr.ctx, a, b);
                if (reference) ggml_set_output(sum);
                ggml_tensor * out = ggml_round_bf16(gr.ctx, sum);
                ggml_set_output(out);
                ggml_build_forward_expand(gr.graph, out);
                gr.allocate();
                auto va = make_values(ggml_nelements(a_store), 9.0f, 0.2f, true);
                auto vb = make_values(ggml_nelements(b_store), 3.0f, 1.3f, true);
                ggml_backend_tensor_set(a_store, va.data(), 0, va.size() * sizeof(float));
                ggml_backend_tensor_set(b_store, vb.data(), 0, vb.size() * sizeof(float));
                gr.compute();
                std::vector<float> res(ggml_nelements(out));
                ggml_backend_tensor_get(out, res.data(), 0, res.size() * sizeof(float));
                return res;
            };
            for (bool unaligned : {false, true}) {
                assert_bit_exact_f32(run(true, unaligned), run(false, unaligned),
                    "add_round w=" + std::to_string(width) + " r=" + std::to_string(rows) +
                    " unaligned=" + std::to_string(unaligned));
            }
        }
    }
}

// 2. Round-BF16 SwiGLU (kernel_round_swiglu_f32_4 + unaligned view fallback)
void test_round_swiglu(ggml_backend_t metal) {
    for (int width : {4, 16, 128}) {
        for (int rows : {1, 3}) {
            auto run = [&](bool reference, bool unaligned_view) {
                GraphRunner gr(metal);
                const int stride_elems = unaligned_view ? (2 * width + 3) : (2 * width);
                ggml_tensor * packed = ggml_new_tensor_2d(gr.ctx, GGML_TYPE_F32, stride_elems, rows);
                ggml_set_input(packed);
                const size_t base = unaligned_view ? sizeof(float) : 0;
                ggml_tensor * gate = ggml_view_2d(gr.ctx, packed, width, rows, packed->nb[1], base);
                ggml_tensor * up   = ggml_view_2d(gr.ctx, packed, width, rows, packed->nb[1], base + width * sizeof(float));
                ggml_tensor * silu = ggml_round_bf16(gr.ctx, ggml_silu(gr.ctx, ggml_round_bf16(gr.ctx, gate)));
                if (reference) ggml_set_output(silu);
                ggml_tensor * out = ggml_round_bf16(gr.ctx, ggml_mul(gr.ctx, silu, ggml_round_bf16(gr.ctx, up)));
                ggml_set_output(out);
                ggml_build_forward_expand(gr.graph, out);
                gr.allocate();
                auto vp = make_values(ggml_nelements(packed), 6.0f, 0.4f, true);
                ggml_backend_tensor_set(packed, vp.data(), 0, vp.size() * sizeof(float));
                gr.compute();
                std::vector<float> res(ggml_nelements(out));
                ggml_backend_tensor_get(out, res.data(), 0, res.size() * sizeof(float));
                return res;
            };
            for (bool unaligned : {false, true}) {
                assert_bit_exact_f32(run(true, unaligned), run(false, unaligned),
                    "round_swiglu w=" + std::to_string(width) + " r=" + std::to_string(rows) +
                    " unaligned=" + std::to_string(unaligned));
            }
        }
    }
}

// 3. RMS_NORM(+MUL) -> ROUND_BF16
void test_rms_norm_round(ggml_backend_t metal) {
    for (int width : {17, 64, 256, 1024}) {
        for (int rows : {1, 4}) {
            for (bool with_mul : {false, true}) {
                auto run = [&](bool reference) {
                    GraphRunner gr(metal);
                    ggml_tensor * x = ggml_new_tensor_2d(gr.ctx, GGML_TYPE_F32, width, rows);
                    ggml_tensor * w = with_mul ? ggml_new_tensor_1d(gr.ctx, GGML_TYPE_F32, width) : nullptr;
                    ggml_set_input(x);
                    if (w) ggml_set_input(w);
                    ggml_tensor * norm = ggml_rms_norm(gr.ctx, x, 1e-6f);
                    ggml_tensor * mid = with_mul ? ggml_mul(gr.ctx, norm, w) : norm;
                    if (reference) ggml_set_output(mid);
                    ggml_tensor * out = ggml_round_bf16(gr.ctx, mid);
                    ggml_set_output(out);
                    ggml_build_forward_expand(gr.graph, out);
                    gr.allocate();
                    auto vx = make_values(ggml_nelements(x), 4.0f, 0.1f, false);
                    ggml_backend_tensor_set(x, vx.data(), 0, vx.size() * sizeof(float));
                    if (w) {
                        auto vw = make_values(ggml_nelements(w), 1.5f, 0.7f, false);
                        ggml_backend_tensor_set(w, vw.data(), 0, vw.size() * sizeof(float));
                    }
                    gr.compute();
                    std::vector<float> res(ggml_nelements(out));
                    ggml_backend_tensor_get(out, res.data(), 0, res.size() * sizeof(float));
                    return res;
                };
                assert_bit_exact_f32(run(true), run(false),
                    "rms_norm_round mul=" + std::to_string(with_mul) + " w=" + std::to_string(width));
            }
        }
    }
}

// 4. Dual-output ADD(+ROUND_BF16) -> RMS_NORM -> MUL(+ROUND_BF16)
void test_add_rms_norm_mul_round(ggml_backend_t metal) {
    for (int width : {64, 256, 1024}) {
        for (int rows : {1, 3}) {
            for (int w_rows : {1, rows}) {
                for (bool unaligned : {false, true}) {
                    auto run = [&](bool reference) {
                        GraphRunner gr(metal);
                        const int s = unaligned ? width + 3 : width;
                        ggml_tensor * a_s = ggml_new_tensor_2d(gr.ctx, GGML_TYPE_F32, s, rows);
                        ggml_tensor * b_s = ggml_new_tensor_2d(gr.ctx, GGML_TYPE_F32, s, rows);
                        ggml_tensor * w   = ggml_new_tensor_2d(gr.ctx, GGML_TYPE_F32, width, w_rows);
                        ggml_set_input(a_s);
                        ggml_set_input(b_s);
                        ggml_set_input(w);
                        if (!unaligned) {
                            // Keep inputs distinct from norm_out so ggml_gallocr does not alias
                            // f4 onto src0/src1 and the dual-output fused kernel exercises.
                            ggml_set_output(a_s);
                            ggml_set_output(b_s);
                        }
                        ggml_tensor * a = unaligned ? ggml_view_2d(gr.ctx, a_s, width, rows, a_s->nb[1], sizeof(float)) : a_s;
                        ggml_tensor * b = unaligned ? ggml_view_2d(gr.ctx, b_s, width, rows, b_s->nb[1], sizeof(float)) : b_s;
                        ggml_tensor * add = ggml_add(gr.ctx, a, b);
                        ggml_tensor * skip = ggml_round_bf16(gr.ctx, add);
                        ggml_tensor * rms  = ggml_rms_norm(gr.ctx, skip, 1e-6f);
                        ggml_tensor * mul  = ggml_mul(gr.ctx, rms, w);
                        if (reference) {
                            ggml_set_output(add);
                            ggml_set_output(mul);
                        }
                        ggml_tensor * norm_out = ggml_round_bf16(gr.ctx, mul);
                        // Both skip residual and normalized output are live graph outputs.
                        ggml_set_output(skip);
                        ggml_set_output(norm_out);
                        ggml_build_forward_expand(gr.graph, skip);
                        ggml_build_forward_expand(gr.graph, norm_out);
                        gr.allocate();
                        auto va = make_values(ggml_nelements(a_s), 3.5f, 0.2f, false);
                        auto vb = make_values(ggml_nelements(b_s), 2.5f, 1.1f, false);
                        auto vw = make_values(ggml_nelements(w), 1.25f, 0.5f, false);
                        ggml_backend_tensor_set(a_s, va.data(), 0, va.size() * sizeof(float));
                        ggml_backend_tensor_set(b_s, vb.data(), 0, vb.size() * sizeof(float));
                        ggml_backend_tensor_set(w, vw.data(), 0, vw.size() * sizeof(float));
                        gr.compute();
                        std::vector<float> o_skip(ggml_nelements(skip));
                        std::vector<float> o_norm(ggml_nelements(norm_out));
                        ggml_backend_tensor_get(skip, o_skip.data(), 0, o_skip.size() * sizeof(float));
                        ggml_backend_tensor_get(norm_out, o_norm.data(), 0, o_norm.size() * sizeof(float));
                        return std::make_pair(o_skip, o_norm);
                    };
                    auto ref = run(true);
                    auto got = run(false);
                    const std::string tag = "add_rms_norm_mul_round w=" + std::to_string(width) +
                        " r=" + std::to_string(rows) + " wr=" + std::to_string(w_rows) +
                        " unaligned=" + std::to_string(unaligned);
                    assert_bit_exact_f32(ref.first,  got.first,  tag + " (skip)");
                    assert_bit_exact_f32(ref.second, got.second, tag + " (norm)");
                }
            }
        }
    }
}

// 5. Q8_0 MUL_MAT -> ROUND_BF16 and GGML_MUL_MAT_LOWERING_METAL_Q8_0_PAIR (NC=2)
void test_q8_mul_mat_and_pair(ggml_backend_t metal) {
    for (int k : {32, 96, 160}) {
        const int n_out = 64;
        auto wf = make_values(size_t(k) * n_out, 1.8f, 0.3f, false);
        std::vector<uint8_t> wq(ggml_row_size(GGML_TYPE_Q8_0, k) * n_out);
        ggml_quantize_chunk(GGML_TYPE_Q8_0, wf.data(), wq.data(), 0, n_out, k, nullptr);

        auto x0 = make_values(k, 2.2f, 0.6f, false);
        auto x1 = make_values(k, 1.9f, 1.7f, false);
        std::vector<float> x_pair(2 * k);
        std::copy(x0.begin(), x0.end(), x_pair.begin());
        std::copy(x1.begin(), x1.end(), x_pair.begin() + k);

        auto run_single = [&](const std::vector<float> & x_vec, bool round_bf16, bool reference) {
            GraphRunner gr(metal);
            ggml_tensor * w = ggml_new_tensor_2d(gr.ctx, GGML_TYPE_Q8_0, k, n_out);
            ggml_tensor * x = ggml_new_tensor_2d(gr.ctx, GGML_TYPE_F32, k, 1);
            ggml_set_input(w);
            ggml_set_input(x);
            ggml_tensor * mm = ggml_mul_mat(gr.ctx, w, x);
            ggml_tensor * out = mm;
            if (round_bf16) {
                if (reference) ggml_set_output(mm);
                out = ggml_round_bf16(gr.ctx, mm);
            }
            ggml_set_output(out);
            ggml_build_forward_expand(gr.graph, out);
            gr.allocate();
            ggml_backend_tensor_set(w, wq.data(), 0, wq.size());
            ggml_backend_tensor_set(x, x_vec.data(), 0, x_vec.size() * sizeof(float));
            gr.compute();
            std::vector<float> res(ggml_nelements(out));
            ggml_backend_tensor_get(out, res.data(), 0, res.size() * sizeof(float));
            return res;
        };

        auto run_pair = [&](bool round_bf16, bool reference) {
            GraphRunner gr(metal);
            ggml_tensor * w = ggml_new_tensor_2d(gr.ctx, GGML_TYPE_Q8_0, k, n_out);
            ggml_tensor * x = ggml_new_tensor_2d(gr.ctx, GGML_TYPE_F32, k, 2);
            ggml_set_input(w);
            ggml_set_input(x);
            ggml_tensor * mm = ggml_mul_mat(gr.ctx, w, x);
            ggml_mul_mat_set_lowering(mm, GGML_MUL_MAT_LOWERING_METAL_Q8_0_PAIR);
            ggml_tensor * out = mm;
            if (round_bf16) {
                if (reference) ggml_set_output(mm);
                out = ggml_round_bf16(gr.ctx, mm);
            }
            ggml_set_output(out);
            ggml_build_forward_expand(gr.graph, out);
            gr.allocate();
            ggml_backend_tensor_set(w, wq.data(), 0, wq.size());
            ggml_backend_tensor_set(x, x_pair.data(), 0, x_pair.size() * sizeof(float));
            gr.compute();
            std::vector<float> res(ggml_nelements(out));
            ggml_backend_tensor_get(out, res.data(), 0, res.size() * sizeof(float));
            return res;
        };

        // Single-row Q8_0 matvec + BF16 round fusion
        assert_bit_exact_f32(run_single(x0, true, true), run_single(x0, true, false),
            "q8_mul_mv_round k=" + std::to_string(k));

        // Paired NC=2 Q8_0 lowering vs two independent NC=1 calls (both plain and fused BF16 round)
        for (bool rb : {false, true}) {
            auto r0 = run_single(x0, rb, true);
            auto r1 = run_single(x1, rb, true);
            std::vector<float> expected(2 * n_out);
            std::copy(r0.begin(), r0.end(), expected.begin());
            std::copy(r1.begin(), r1.end(), expected.begin() + n_out);
            assert_bit_exact_f32(expected, run_pair(rb, false),
                "q8_mul_mv_pair k=" + std::to_string(k) + " round=" + std::to_string(rb));
        }
    }
}

// 6. ROPE + ROUND_BF16, ROPE + ROUND + PERMUTE(0,2,1,3) + CONT, and ROPE + ROUND + SET_ROWS(F16)
void test_rope_fusions(ggml_backend_t metal) {
    const int head_dim = 64;
    const int n_heads = 4;
    const int n_tokens = 3;
    const int32_t positions[3] = {0, 17, 4096};

    for (int n_dims : {32, 64}) {
        // 6a: ROPE -> ROUND_BF16 -> PERMUTE(0,2,1,3) -> CONT
        auto run_perm = [&](bool reference) {
            GraphRunner gr(metal);
            ggml_tensor * x   = ggml_new_tensor_3d(gr.ctx, GGML_TYPE_F32, head_dim, n_heads, n_tokens);
            ggml_tensor * pos = ggml_new_tensor_1d(gr.ctx, GGML_TYPE_I32, n_tokens);
            ggml_set_input(x);
            ggml_set_input(pos);
            ggml_tensor * rope = ggml_rope_ext(gr.ctx, x, pos, nullptr, n_dims, GGML_ROPE_TYPE_NORMAL,
                0, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            if (reference) ggml_set_output(rope);
            ggml_tensor * r = ggml_round_bf16(gr.ctx, rope);
            if (reference) ggml_set_output(r);
            ggml_tensor * p = ggml_permute(gr.ctx, r, 0, 2, 1, 3);
            ggml_tensor * out = ggml_cont(gr.ctx, p);
            ggml_set_output(out);
            ggml_build_forward_expand(gr.graph, out);
            gr.allocate();
            auto vx = make_values(ggml_nelements(x), 3.0f, 0.25f, false);
            ggml_backend_tensor_set(x, vx.data(), 0, vx.size() * sizeof(float));
            ggml_backend_tensor_set(pos, positions, 0, sizeof(positions));
            gr.compute();
            std::vector<float> res(ggml_nelements(out));
            ggml_backend_tensor_get(out, res.data(), 0, res.size() * sizeof(float));
            return res;
        };
        assert_bit_exact_f32(run_perm(true), run_perm(false),
            "rope_round_perm_cont n_dims=" + std::to_string(n_dims));

        // 6b: ROPE -> ROUND_BF16 -> RESHAPE -> SET_ROWS(F16) with I32 indices
        auto run_set_rows = [&](bool reference) {
            GraphRunner gr(metal);
            const int kv_cap = 16;
            const int32_t row_ids[3] = {2, 7, 13};
            ggml_tensor * x   = ggml_new_tensor_3d(gr.ctx, GGML_TYPE_F32, head_dim, n_heads, n_tokens);
            ggml_tensor * pos = ggml_new_tensor_1d(gr.ctx, GGML_TYPE_I32, n_tokens);
            ggml_tensor * kv  = ggml_new_tensor_2d(gr.ctx, GGML_TYPE_F16, head_dim * n_heads, kv_cap);
            ggml_tensor * idx = ggml_new_tensor_1d(gr.ctx, GGML_TYPE_I32, n_tokens);
            ggml_set_input(x);
            ggml_set_input(pos);
            ggml_set_input(kv);
            ggml_set_input(idx);
            ggml_tensor * rope = ggml_rope_ext(gr.ctx, x, pos, nullptr, n_dims, GGML_ROPE_TYPE_NORMAL,
                0, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            if (reference) ggml_set_output(rope);
            ggml_tensor * r = ggml_round_bf16(gr.ctx, rope);
            if (reference) ggml_set_output(r);
            ggml_tensor * flat = ggml_reshape_2d(gr.ctx, r, head_dim * n_heads, n_tokens);
            ggml_tensor * out  = ggml_set_rows(gr.ctx, kv, flat, idx);
            ggml_set_output(out);
            ggml_build_forward_expand(gr.graph, out);
            gr.allocate();
            auto vx = make_values(ggml_nelements(x), 3.0f, 0.4f, false);
            std::vector<uint16_t> kv_init(ggml_nelements(kv), 0x3c00u);
            ggml_backend_tensor_set(x, vx.data(), 0, vx.size() * sizeof(float));
            ggml_backend_tensor_set(pos, positions, 0, sizeof(positions));
            ggml_backend_tensor_set(kv, kv_init.data(), 0, kv_init.size() * sizeof(uint16_t));
            ggml_backend_tensor_set(idx, row_ids, 0, sizeof(row_ids));
            gr.compute();
            std::vector<uint16_t> res(ggml_nelements(kv));
            ggml_backend_tensor_get(kv, res.data(), 0, res.size() * sizeof(uint16_t));
            return res;
        };
        assert_bit_exact_u16(run_set_rows(true), run_set_rows(false),
            "rope_round_set_rows_f16 n_dims=" + std::to_string(n_dims));
    }
}

// 7. FLASH_ATTN_EXT(vec / vec_reduce) -> ROUND_BF16
void test_flash_attn_vec_round(ggml_backend_t metal) {
    const int head_dim = 64;
    const int n_heads = 4;
    const int n_kv_heads = 2;
    for (int n_kv : {16, 1024}) {
        auto run = [&](bool reference) {
            GraphRunner gr(metal, 16 * 1024 * 1024);
            ggml_tensor * q = ggml_new_tensor_4d(gr.ctx, GGML_TYPE_F32, head_dim, 1, n_heads, 1);
            ggml_tensor * k = ggml_new_tensor_4d(gr.ctx, GGML_TYPE_F16, head_dim, n_kv, n_kv_heads, 1);
            ggml_tensor * v = ggml_new_tensor_4d(gr.ctx, GGML_TYPE_F16, head_dim, n_kv, n_kv_heads, 1);
            ggml_set_input(q);
            ggml_set_input(k);
            ggml_set_input(v);
            ggml_tensor * fa = ggml_flash_attn_ext(gr.ctx, q, k, v, nullptr, 1.0f / std::sqrt(float(head_dim)), 0.0f, 0.0f);
            if (reference) ggml_set_output(fa);
            // Keep fa distinct from out in ggml_gallocr so the fused epilogue path triggers.
            ggml_tensor * out = ggml_round_bf16(gr.ctx, fa);
            ggml_tensor * tail = ggml_scale(gr.ctx, out, 1.0f);
            ggml_set_output(tail);
            ggml_build_forward_expand(gr.graph, tail);
            gr.allocate();
            auto vq = make_values(ggml_nelements(q), 1.5f, 0.1f, false);
            auto vk_f = make_values(ggml_nelements(k), 1.2f, 0.5f, false);
            auto vv_f = make_values(ggml_nelements(v), 1.3f, 0.9f, false);
            std::vector<ggml_fp16_t> vk(vk_f.size()), vv(vv_f.size());
            ggml_fp32_to_fp16_row(vk_f.data(), vk.data(), int64_t(vk_f.size()));
            ggml_fp32_to_fp16_row(vv_f.data(), vv.data(), int64_t(vv_f.size()));
            ggml_backend_tensor_set(q, vq.data(), 0, vq.size() * sizeof(float));
            ggml_backend_tensor_set(k, vk.data(), 0, vk.size() * sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(v, vv.data(), 0, vv.size() * sizeof(ggml_fp16_t));
            gr.compute();
            std::vector<float> res(ggml_nelements(tail));
            ggml_backend_tensor_get(tail, res.data(), 0, res.size() * sizeof(float));
            return res;
        };
        assert_bit_exact_f32(run(true), run(false),
            "flash_attn_vec_round n_kv=" + std::to_string(n_kv));
    }
}

// 8. Generalized GGML_OP_SNAKE_1D (i0 and i1 channel broadcast, 4D batch, Metal vs CPU)
void test_snake_1d(ggml_backend_t metal, ggml_backend_t cpu) {
    for (bool axis1 : {false, true}) {
        const int ne0 = 13, ne1 = 7, ne2 = 2, ne3 = 2;
        auto vx = make_values(size_t(ne0) * ne1 * ne2 * ne3, 4.0f, 0.3f, false);
        auto va = make_values(axis1 ? ne1 : ne0, 1.5f, 0.8f, false);
        for (float & a : va) a = std::fabs(a) + 0.25f;

        auto run = [&](ggml_backend_t b) {
            GraphRunner gr(b);
            ggml_tensor * x = ggml_new_tensor_4d(gr.ctx, GGML_TYPE_F32, ne0, ne1, ne2, ne3);
            ggml_tensor * alpha = axis1
                ? ggml_new_tensor_2d(gr.ctx, GGML_TYPE_F32, 1, ne1)
                : ggml_new_tensor_1d(gr.ctx, GGML_TYPE_F32, ne0);
            ggml_set_input(x);
            ggml_set_input(alpha);
            ggml_tensor * out = ggml_snake_1d(gr.ctx, x, alpha);
            ggml_set_output(out);
            ggml_build_forward_expand(gr.graph, out);
            gr.allocate();
            ggml_backend_tensor_set(x, vx.data(), 0, vx.size() * sizeof(float));
            ggml_backend_tensor_set(alpha, va.data(), 0, va.size() * sizeof(float));
            gr.compute();
            std::vector<float> res(ggml_nelements(out));
            ggml_backend_tensor_get(out, res.data(), 0, res.size() * sizeof(float));
            return res;
        };
        assert_close_f32(run(cpu), run(metal), 1e-5f,
            "snake_1d axis1=" + std::to_string(axis1));
    }
}

// 9. ggml_col2im_1d_channel_fast (and unchanged default ggml_col2im_1d)
void test_col2im_1d(ggml_backend_t metal, ggml_backend_dev_t cpu_dev) {
    const int K = 4, OC = 8, T_in = 7, s0 = 2, p0 = 1;
    const int T_out = (T_in - 1) * s0 + K - 2 * p0;
    auto col_data = make_values(size_t(K * OC) * T_in, 2.0f, 0.2f, false);

    // Independent reference: out[oc, t_out]
    std::vector<float> ref_cf(size_t(OC) * T_out, 0.0f);
    std::vector<float> ref_tf(size_t(T_out) * OC, 0.0f);
    for (int t_in = 0; t_in < T_in; ++t_in) {
        for (int oc = 0; oc < OC; ++oc) {
            for (int k = 0; k < K; ++k) {
                const int t_out = t_in * s0 + k - p0;
                if (t_out >= 0 && t_out < T_out) {
                    const float v = col_data[size_t(t_in) * (K * OC) + size_t(oc) * K + k];
                    ref_cf[size_t(t_out) * OC + oc] += v;
                    ref_tf[size_t(oc) * T_out + t_out] += v;
                }
            }
        }
    }

    for (bool channel_fast : {false, true}) {
        GraphRunner gr(metal);
        ggml_tensor * cols = ggml_new_tensor_2d(gr.ctx, GGML_TYPE_F32, K * OC, T_in);
        ggml_set_input(cols);
        ggml_tensor * out = channel_fast
            ? ggml_col2im_1d_channel_fast(gr.ctx, cols, s0, OC, p0)
            : ggml_col2im_1d(gr.ctx, cols, s0, OC, p0);
        if (channel_fast && cpu_dev && ggml_backend_dev_supports_op(cpu_dev, out)) {
            throw std::runtime_error("CPU backend must reject channel-fast col2im_1d");
        }
        ggml_set_output(out);
        ggml_build_forward_expand(gr.graph, out);
        gr.allocate();
        ggml_backend_tensor_set(cols, col_data.data(), 0, col_data.size() * sizeof(float));
        gr.compute();
        std::vector<float> got(ggml_nelements(out));
        ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));
        assert_close_f32(channel_fast ? ref_cf : ref_tf, got, 1e-5f,
            "col2im_1d channel_fast=" + std::to_string(channel_fast));
    }
}

// 10. Row-axis PAD_LEFT float4 fast path + unaligned and non-4-multiple fallbacks
void test_pad_left(ggml_backend_t metal) {
    for (int width : {5, 8, 12}) {
        for (bool unaligned : {false, true}) {
            const int rows = 4, lp1 = 3, rp1 = 2;
            const int out_rows = rows + lp1 + rp1;
            GraphRunner gr(metal);
            ggml_tensor * store = ggml_new_tensor_2d(gr.ctx, GGML_TYPE_F32, unaligned ? width + 1 : width, rows);
            ggml_set_input(store);
            ggml_tensor * x = unaligned
                ? ggml_view_2d(gr.ctx, store, width, rows, store->nb[1], sizeof(float))
                : store;
            ggml_tensor * out = ggml_pad_ext(gr.ctx, x, 0, 0, lp1, rp1, 0, 0, 0, 0);
            ggml_set_output(out);
            ggml_build_forward_expand(gr.graph, out);
            gr.allocate();
            auto vs = make_values(ggml_nelements(store), 5.0f, 0.7f, false);
            ggml_backend_tensor_set(store, vs.data(), 0, vs.size() * sizeof(float));
            gr.compute();
            std::vector<float> got(ggml_nelements(out));
            ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));

            std::vector<float> ref(size_t(width) * out_rows, 0.0f);
            const int stride = unaligned ? width + 1 : width;
            const int base = unaligned ? 1 : 0;
            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < width; ++c) {
                    ref[size_t(r + lp1) * width + c] = vs[size_t(r) * stride + base + c];
                }
            }
            assert_bit_exact_f32(ref, got,
                "pad_left w=" + std::to_string(width) + " unaligned=" + std::to_string(unaligned));
        }
    }
}

// Independent IEEE double reference for GGML_OP_FISH_FAST_SAMPLE
int32_t fish_sample_cpu_ref(const std::vector<float> & logits, int top_k, float temperature, float top_p, double u) {
    struct Item { float logit; int idx; };
    std::vector<Item> finite;
    finite.reserve(logits.size());
    float gmax = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < int(logits.size()); ++i) {
        if (std::isfinite(logits[i])) {
            finite.push_back({logits[i], i});
            gmax = std::max(gmax, logits[i]);
        }
    }
    if (finite.empty()) return 0;

    double denom = 0.0;
    for (const auto & it : finite) {
        const float diff = it.logit - gmax;
        denom += (diff < -87.0f) ? 0.0 : double(std::exp(diff));
    }
    std::sort(finite.begin(), finite.end(), [](const Item & a, const Item & b) {
        return a.logit != b.logit ? a.logit > b.logit : a.idx < b.idx;
    });
    const int cand = std::min(int(finite.size()), std::min(std::max(top_k, 1), 256));
    double cum = 0.0;
    int kept = 0;
    for (int i = 0; i < cand; ++i) {
        const float diff = finite[i].logit - gmax;
        const float e = (diff < -87.0f) ? 0.0f : std::exp(diff);
        const float p = float(double(e) / denom);
        cum += double(p);
        if (!(cum > double(top_p) && i != 0)) {
            kept = i + 1;
        }
    }
    const float temp = std::max(temperature, 1.0e-5f);
    const float fmax = finite[0].logit / temp;
    std::vector<float> w(kept);
    double fdenom = 0.0;
    for (int i = 0; i < kept; ++i) {
        const float arg = finite[i].logit / temp - fmax;
        w[i] = (arg < -87.0f) ? 0.0f : std::exp(arg);
        fdenom += double(w[i]);
    }
    double total = 0.0;
    for (int i = 0; i < kept; ++i) {
        w[i] = float(double(w[i]) / fdenom);
        total += double(w[i]);
    }
    double prefix = 0.0;
    for (int i = 0; i + 1 < kept; ++i) {
        prefix += double(w[i]) / total;
        if (u < prefix) {
            return finite[i].idx;
        }
    }
    return finite[kept - 1].idx;
}

// 11. Metal-only GGML_OP_FISH_FAST_SAMPLE
void test_fish_fast_sample(ggml_backend_t metal, ggml_backend_dev_t cpu_dev) {
    auto run_sample = [&](const std::vector<float> & logits, int top_k, float temp, float top_p, double u, int step) {
        GraphRunner gr(metal);
        ggml_tensor * tl = ggml_new_tensor_1d(gr.ctx, GGML_TYPE_F32, int64_t(logits.size()));
        ggml_tensor * tp = ggml_new_tensor_1d(gr.ctx, GGML_TYPE_F32, 3 + 2 * (step + 1));
        ggml_set_input(tl);
        ggml_set_input(tp);
        ggml_tensor * out = ggml_fish_fast_sample(gr.ctx, tl, tp, step);
        if (cpu_dev && ggml_backend_dev_supports_op(cpu_dev, out)) {
            throw std::runtime_error("CPU backend must reject GGML_OP_FISH_FAST_SAMPLE");
        }
        ggml_set_output(out);
        ggml_build_forward_expand(gr.graph, out);
        gr.allocate();
        std::vector<float> pbuf(size_t(3 + 2 * (step + 1)), 0.0f);
        const int32_t tk_i32 = top_k;
        std::memcpy(&pbuf[0], &tk_i32, sizeof(tk_i32));
        pbuf[1] = temp;
        pbuf[2] = top_p;
        const float u_hi = float(u);
        const float u_lo = float(u - double(u_hi));
        pbuf[3 + 2 * step] = u_hi;
        pbuf[4 + 2 * step] = u_lo;
        ggml_backend_tensor_set(tl, logits.data(), 0, logits.size() * sizeof(float));
        ggml_backend_tensor_set(tp, pbuf.data(), 0, pbuf.size() * sizeof(float));
        gr.compute();
        int32_t tok = -1;
        ggml_backend_tensor_get(out, &tok, 0, sizeof(tok));
        return tok;
    };

    // Edge cases: all non-finite -> token 0; equal-logit ties -> lowest index
    {
        std::vector<float> all_bad(64, -std::numeric_limits<float>::infinity());
        all_bad[5] = std::numeric_limits<float>::quiet_NaN();
        if (run_sample(all_bad, 30, 0.8f, 0.8f, 0.5, 0) != 0) {
            throw std::runtime_error("fish_fast_sample: all-non-finite must return 0");
        }
        std::vector<float> ties(300, -10.0f);
        ties[260] = 2.5f;
        ties[42]  = 2.5f;
        ties[199] = 2.5f;
        if (run_sample(ties, 1, 0.8f, 0.8f, 0.0, 2) != 42) {
            throw std::runtime_error("fish_fast_sample: equal-logit tie must pick lowest index");
        }
    }

    // Vocab sizes + uniform boundaries + 40 seeded differential checks
    std::mt19937 rng(20261221u);
    std::uniform_real_distribution<double> udist(0.0, 1.0);
    for (int vocab : {1, 17, 256, 1024, 4096}) {
        std::vector<float> logits(vocab);
        for (int i = 0; i < vocab; ++i) {
            logits[i] = std::sin(float(i) * 0.19f + float(vocab) * 0.01f) * 4.5f;
        }
        const double boundaries[] = {0.0, std::nextafter(1.0, 0.0), udist(rng), udist(rng), udist(rng)};
        for (int s = 0; s < 5; ++s) {
            const int tk = (vocab >= 256) ? 30 : vocab;
            const int32_t ref = fish_sample_cpu_ref(logits, tk, 0.8f, 0.8f, boundaries[s]);
            const int32_t got = run_sample(logits, tk, 0.8f, 0.8f, boundaries[s], s);
            if (ref != got) {
                std::cerr << "fish_fast_sample vocab=" << vocab << " s=" << s
                          << " ref=" << ref << " got=" << got << '\n';
                throw std::runtime_error("fish_fast_sample mismatch vs CPU reference");
            }
        }
    }
}

} // namespace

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
    ggml_backend_dev_t cpu_dev = (cpu_reg && ggml_backend_reg_dev_count(cpu_reg) > 0)
        ? ggml_backend_reg_dev_get(cpu_reg, 0) : nullptr;
    ggml_backend_t cpu = cpu_dev ? ggml_backend_dev_init(cpu_dev, nullptr) : nullptr;

    try {
        test_add_round(metal);
        test_round_swiglu(metal);
        test_rms_norm_round(metal);
        test_add_rms_norm_mul_round(metal);
        test_q8_mul_mat_and_pair(metal);
        test_rope_fusions(metal);
        test_flash_attn_vec_round(metal);
        if (cpu) {
            test_snake_1d(metal, cpu);
        }
        test_col2im_1d(metal, cpu_dev);
        test_pad_left(metal);
        test_fish_fast_sample(metal, cpu_dev);
        std::cout << "PASS: Metal BF16 rounding fusions, Q8_0 pair lowering, RoPE/FlashAttn fusions, "
                     "generalized Snake1d, channel-fast col2im_1d, pad_left, and fish_fast_sample\n";
    } catch (const std::exception & e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        if (cpu) ggml_backend_free(cpu);
        ggml_backend_free(metal);
        return 1;
    }

    if (cpu) ggml_backend_free(cpu);
    ggml_backend_free(metal);
    return 0;
}
