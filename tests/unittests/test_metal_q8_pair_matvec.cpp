#include <ggml.h>
#include <ggml-alloc.h>
#include <ggml-backend.h>

#include "engine/framework/core/backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

// Synthetic differential tests for the opt-in Metal Q8_0 two-row matvec lowering
// (GGML_MUL_MAT_LOWERING_METAL_Q8_0_PAIR):
//   - bit-exact match against two standard single-row GGML_OP_MUL_MAT calls
//     across Fish Audio fast-AR projection shapes and 2-row inputs
//   - clean rejection of shapes/types that the pair kernel cannot represent
//   - default lowering (0) and non-Metal backends remain untouched

namespace {

std::vector<float> make_values(size_t count, float scale, float phase) {
    std::vector<float> out(count);
    for (size_t i = 0; i < count; ++i) {
        out[i] = std::sin(float(i) * 0.37f + phase) * scale;
    }
    return out;
}

void assert_bit_exact_f32(
    const std::vector<float> & ref,
    const std::vector<float> & got,
    const std::string & label) {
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

struct GraphRunner {
    ggml_context * ctx = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_gallocr_t alloc = nullptr;
    ggml_backend_t backend = nullptr;

    explicit GraphRunner(ggml_backend_t b, size_t mem = 16 * 1024 * 1024) : backend(b) {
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

void run_pair_vs_single(ggml_backend_t backend, int k, int n_out) {
    auto wf = make_values(size_t(k) * n_out, 1.8f, 0.3f);
    std::vector<uint8_t> wq(ggml_row_size(GGML_TYPE_Q8_0, k) * n_out);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, wf.data(), wq.data(), 0, n_out, k, nullptr);

    auto x0 = make_values(k, 2.2f, 0.6f);
    auto x1 = make_values(k, 1.9f, 1.7f);
    std::vector<float> x_pair(2 * k);
    std::copy(x0.begin(), x0.end(), x_pair.begin());
    std::copy(x1.begin(), x1.end(), x_pair.begin() + k);

    auto run_single = [&](const std::vector<float> & x_vec) {
        GraphRunner gr(backend);
        ggml_tensor * w = ggml_new_tensor_2d(gr.ctx, GGML_TYPE_Q8_0, k, n_out);
        ggml_tensor * x = ggml_new_tensor_2d(gr.ctx, GGML_TYPE_F32, k, 1);
        ggml_set_input(w);
        ggml_set_input(x);
        ggml_tensor * out = ggml_mul_mat(gr.ctx, w, x);
        if (!ggml_backend_supports_op(backend, out)) {
            throw std::runtime_error("standard GGML_OP_MUL_MAT rejected");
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

    auto run_pair = [&]() {
        GraphRunner gr(backend);
        ggml_tensor * w = ggml_new_tensor_2d(gr.ctx, GGML_TYPE_Q8_0, k, n_out);
        ggml_tensor * x = ggml_new_tensor_2d(gr.ctx, GGML_TYPE_F32, k, 2);
        ggml_set_input(w);
        ggml_set_input(x);
        ggml_tensor * out = ggml_mul_mat(gr.ctx, w, x);
        ggml_mul_mat_set_lowering(out, GGML_MUL_MAT_LOWERING_METAL_Q8_0_PAIR);
        if (!ggml_backend_supports_op(backend, out)) {
            throw std::runtime_error("pair lowering rejected for valid shape");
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

    auto r0 = run_single(x0);
    auto r1 = run_single(x1);
    std::vector<float> expected(2 * n_out);
    std::copy(r0.begin(), r0.end(), expected.begin());
    std::copy(r1.begin(), r1.end(), expected.begin() + n_out);
    assert_bit_exact_f32(
        expected, run_pair(), "q8_mul_mv_pair k=" + std::to_string(k) + " n_out=" + std::to_string(n_out));
}

// Non-Metal (CPU) backends ignore the Metal-only lowering hint and must keep
// computing the standard Q8_0 x F32 matmul, never misrouting the op.
void check_cpu_ignores_hint(ggml_backend_t cpu) {
    const int k = 256;
    const int n_out = 64;
    auto wf = make_values(size_t(k) * n_out, 1.5f, 0.2f);
    std::vector<uint8_t> wq(ggml_row_size(GGML_TYPE_Q8_0, k) * n_out);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, wf.data(), wq.data(), 0, n_out, k, nullptr);
    std::vector<float> x = make_values(2 * k, 1.3f, 0.9f);

    auto run = [&](ggml_mul_mat_lowering lowering) {
        GraphRunner gr(cpu);
        ggml_tensor * w = ggml_new_tensor_2d(gr.ctx, GGML_TYPE_Q8_0, k, n_out);
        ggml_tensor * in = ggml_new_tensor_2d(gr.ctx, GGML_TYPE_F32, k, 2);
        ggml_set_input(w);
        ggml_set_input(in);
        ggml_tensor * out = ggml_mul_mat(gr.ctx, w, in);
        ggml_mul_mat_set_lowering(out, lowering);
        ggml_set_output(out);
        ggml_build_forward_expand(gr.graph, out);
        gr.allocate();
        ggml_backend_tensor_set(w, wq.data(), 0, wq.size());
        ggml_backend_tensor_set(in, x.data(), 0, x.size() * sizeof(float));
        gr.compute();
        std::vector<float> res(ggml_nelements(out));
        ggml_backend_tensor_get(out, res.data(), 0, res.size() * sizeof(float));
        return res;
    };

    assert_bit_exact_f32(run(GGML_MUL_MAT_LOWERING_DEFAULT), run(GGML_MUL_MAT_LOWERING_METAL_Q8_0_PAIR), "cpu pair hint");
}

void check_rejections(ggml_backend_t metal) {
    auto require_rejected = [&](const char * label, auto build) {
        GraphRunner gr(metal);
        ggml_tensor * op = build(gr.ctx);
        if (ggml_backend_supports_op(metal, op)) {
            throw std::runtime_error(std::string("pair lowering unexpectedly supported: ") + label);
        }
    };

    // Odd number of weight rows: cannot form complete row groups.
    require_rejected("odd n_out", [](ggml_context * ctx) {
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 1024, 65);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1024, 2);
        ggml_tensor * out = ggml_mul_mat(ctx, w, x);
        ggml_mul_mat_set_lowering(out, GGML_MUL_MAT_LOWERING_METAL_Q8_0_PAIR);
        return out;
    });
    // Single-row input is the standard matvec path, not the pair kernel.
    require_rejected("ne11 == 1", [](ggml_context * ctx) {
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 1024, 64);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1024, 1);
        ggml_tensor * out = ggml_mul_mat(ctx, w, x);
        ggml_mul_mat_set_lowering(out, GGML_MUL_MAT_LOWERING_METAL_Q8_0_PAIR);
        return out;
    });
    // Three-row input is not the two-row pair kernel.
    require_rejected("ne11 == 3", [](ggml_context * ctx) {
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 1024, 64);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1024, 3);
        ggml_tensor * out = ggml_mul_mat(ctx, w, x);
        ggml_mul_mat_set_lowering(out, GGML_MUL_MAT_LOWERING_METAL_Q8_0_PAIR);
        return out;
    });
    // Non-Q8_0 weights.
    require_rejected("F32 weights", [](ggml_context * ctx) {
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1024, 64);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1024, 2);
        ggml_tensor * out = ggml_mul_mat(ctx, w, x);
        ggml_mul_mat_set_lowering(out, GGML_MUL_MAT_LOWERING_METAL_Q8_0_PAIR);
        return out;
    });
    // Non-F32 activations.
    require_rejected("F16 input", [](ggml_context * ctx) {
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 1024, 64);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 1024, 2);
        ggml_tensor * out = ggml_mul_mat(ctx, w, x);
        ggml_mul_mat_set_lowering(out, GGML_MUL_MAT_LOWERING_METAL_Q8_0_PAIR);
        return out;
    });
    // Batched activation (ne[2] > 1) is outside the pair lowering contract.
    require_rejected("batched input", [](ggml_context * ctx) {
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 1024, 64);
        ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1024, 2, 2);
        ggml_tensor * out = ggml_mul_mat(ctx, w, x);
        ggml_mul_mat_set_lowering(out, GGML_MUL_MAT_LOWERING_METAL_Q8_0_PAIR);
        return out;
    });
    // Batched activation on dim 3 (ne[3] > 1).
    require_rejected("batched input ne3", [](ggml_context * ctx) {
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 1024, 64);
        ggml_tensor * x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1024, 2, 1, 2);
        ggml_tensor * out = ggml_mul_mat(ctx, w, x);
        ggml_mul_mat_set_lowering(out, GGML_MUL_MAT_LOWERING_METAL_Q8_0_PAIR);
        return out;
    });
    // Non-contiguous 2-row activation view.
    require_rejected("non-contiguous input", [](ggml_context * ctx) {
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 1024, 64);
        ggml_tensor * storage = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1028, 2);
        ggml_tensor * x = ggml_view_2d(ctx, storage, 1024, 2, storage->nb[1], 0);
        ggml_tensor * out = ggml_mul_mat(ctx, w, x);
        ggml_mul_mat_set_lowering(out, GGML_MUL_MAT_LOWERING_METAL_Q8_0_PAIR);
        return out;
    });
    // Transposed 2-row activation view.
    require_rejected("transposed input", [](ggml_context * ctx) {
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 1024, 64);
        ggml_tensor * storage = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, 1024);
        ggml_tensor * x = ggml_transpose(ctx, storage);
        ggml_tensor * out = ggml_mul_mat(ctx, w, x);
        ggml_mul_mat_set_lowering(out, GGML_MUL_MAT_LOWERING_METAL_Q8_0_PAIR);
        return out;
    });
    // Default lowering on the same odd shape stays supported so the default
    // MUL_MAT path is untouched.
    GraphRunner gr(metal);
    ggml_tensor * w = ggml_new_tensor_2d(gr.ctx, GGML_TYPE_Q8_0, 1024, 65);
    ggml_tensor * x = ggml_new_tensor_2d(gr.ctx, GGML_TYPE_F32, 1024, 2);
    ggml_tensor * out = ggml_mul_mat(gr.ctx, w, x);
    if (!ggml_backend_supports_op(metal, out)) {
        throw std::runtime_error("default lowering unexpectedly rejected");
    }
}

} // namespace

int main() {
    engine::core::ensure_backends_loaded();
    ggml_backend_t metal = nullptr;
    try {
        metal = engine::core::init_backend({engine::core::BackendType::Metal, 0, 1});
    } catch (...) {
        metal = nullptr;
    }
    if (metal == nullptr) {
        std::cout << "SKIP: Metal backend unavailable\n";
        return 77;
    }
    try {
        for (int k : {32, 96, 160}) {
            run_pair_vs_single(metal, k, 64);
        }
        for (int n_out : {66, 68, 1024, 3072, 4096}) {
            run_pair_vs_single(metal, 1024, n_out);
        }
        check_rejections(metal);

        ggml_backend_t cpu = nullptr;
        try {
            cpu = engine::core::init_backend({engine::core::BackendType::Cpu, 0, 1});
        } catch (...) {
            cpu = nullptr;
        }
        if (cpu != nullptr) {
            check_cpu_ignores_hint(cpu);
            ggml_backend_free(cpu);
        }
        ggml_backend_free(metal);
    } catch (const std::exception & error) {
        std::cerr << "metal_q8_pair_matvec_test failed: " << error.what() << '\n';
        ggml_backend_free(metal);
        return 1;
    }
    std::cout << "metal_q8_pair_matvec_test passed\n";
    return 0;
}
