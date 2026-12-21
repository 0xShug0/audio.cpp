#include "test_assert.h"
#include "ggml-cpp.h"
#include "ggml-quants.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

using engine::test::require;

enum class Layout { dense, strided, batch_gap, singleton };
enum class Input  { mixed, spike, sum_overflow };
enum class Batch  { single, distinct, broadcast2 };

std::vector<float> upload_weights(ggml_tensor * storage, ggml_tensor * w, uint32_t seed, bool spike_first = false) {
    std::mt19937 rng(seed);
    std::vector<float> weights(ggml_nelements(storage), 0.0f);
    constexpr float scales[][2] = {{1.0f, 0.125f}, {0.0f, 0.5f}, {0.25f, 0.0f}, {0.375f, 0.75f}};
    for (size_t block = 0; block < weights.size() / 256; ++block) {
        for (int i = 0; i < 256; ++i) {
            // Kitten layer 27: a zero 32-weight slice inside a nonzero 128-weight group.
            const int q = i / 32 == 2 ? 0 : static_cast<int>(rng() % 3) - 1;
            weights[block * 256 + i] = q * scales[block % 4][i / 128];
        }
    }
    const size_t elem_off = (w->view_offs / sizeof(block_tq2_1)) * 256;
    if (spike_first) std::fill_n(weights.begin() + elem_off, 32, 1.0f);
    std::vector<block_tq2_1> packed(weights.size() / 256);
    quantize_row_tq2_1_ref(weights.data(), packed.data(), static_cast<int64_t>(weights.size()));
    ggml_backend_tensor_set(storage, packed.data(), 0, ggml_nbytes(storage));
    return {weights.begin() + elem_off, weights.begin() + elem_off + ggml_nelements(w)};
}

std::vector<float> upload_input(ggml_tensor * storage, ggml_tensor * x, Input mode, uint32_t seed) {
    const int k = x->ne[0], n = x->ne[1], b2 = x->ne[2], b3 = x->ne[3];
    const int cols = n * b2 * b3;
    std::mt19937 rng(seed);
    std::vector<float> logical(static_cast<size_t>(k) * cols, 0.0f);
    for (int col = 0; col < cols; ++col) {
        float * row = logical.data() + static_cast<size_t>(col) * k;
        if (mode == Input::spike) {
            row[0] = 125404.875f;
        } else if (mode == Input::sum_overflow) {
            std::fill_n(row, 32, 2048.0f);
        } else {
            // Dyadic 1/128 inputs × 1/8 weights fit in 24-bit FP32 in any reduction order.
            for (int i = 0; i < k; ++i) row[i] = (static_cast<int>(rng() % 255) - 127) / 128.0f;
        }
    }
    if (storage == x && x->view_offs == 0 && ggml_is_contiguous(x)) {
        ggml_backend_tensor_set(storage, logical.data(), 0, ggml_nbytes(storage));
        return logical;
    }
    std::vector<float> raw(ggml_nelements(storage), std::numeric_limits<float>::quiet_NaN());
    for (int i3 = 0; i3 < b3; ++i3) {
        for (int i2 = 0; i2 < b2; ++i2) {
            for (int i1 = 0; i1 < n; ++i1) {
                const size_t logical_base = (static_cast<size_t>((i3 * b2 + i2) * n + i1)) * k;
                const size_t base_bytes = x->view_offs + i3 * x->nb[3] + i2 * x->nb[2] + i1 * x->nb[1];
                for (int i0 = 0; i0 < k; ++i0) {
                    raw[(base_bytes + i0 * x->nb[0]) / sizeof(float)] = logical[logical_base + i0];
                }
            }
        }
    }
    ggml_backend_tensor_set(storage, raw.data(), 0, ggml_nbytes(storage));
    return logical;
}

void check_output(ggml_tensor * out, const ggml_tensor * w, const ggml_tensor * x,
                  const std::vector<float> & weights, const std::vector<float> & values,
                  const std::vector<float> * bias, const std::string & label) {
    std::vector<float> actual(ggml_nelements(out));
    ggml_backend_tensor_get(out, actual.data(), 0, ggml_nbytes(out));
    const int k = w->ne[0], m = w->ne[1], wb2 = w->ne[2], wb3 = w->ne[3];
    const int n = x->ne[1], b2 = x->ne[2], b3 = x->ne[3];
    const int cols = n * b2 * b3;
    for (int col = 0; col < cols; ++col) {
        const int i2 = (col / n) % b2;
        const int i3 = (col / n) / b2;
        const int wb = (i3 / (b3 / wb3)) * wb2 + i2 / (b2 / wb2);
        for (int r = 0; r < m; ++r) {
            const float * wrow = weights.data() + static_cast<size_t>(wb * m + r) * k;
            const float * xcol = values.data() + static_cast<size_t>(col) * k;
            double expected = bias ? (*bias)[r] : 0.0;
            for (int i = 0; i < k; ++i) expected += static_cast<double>(wrow[i]) * xcol[i];
            const float result = actual[static_cast<size_t>(col) * m + r];
            if (!std::isfinite(result) || result != expected) {
                throw std::runtime_error(label + " batch=" + std::to_string(col / n)
                    + " col=" + std::to_string(col % n) + " row=" + std::to_string(r)
                    + ": expected=" + std::to_string(expected) + " actual=" + std::to_string(result));
            }
        }
    }
}

void test_support(ggml_backend_dev_t device) {
    ggml_context_ptr ctx(ggml_init({1024 * 1024, nullptr, true}));
    require(ctx != nullptr, "context allocation failed");
    auto reject = [&](ggml_tensor * op, const char * msg) {
        require(!ggml_backend_dev_supports_op(device, op), std::string("unexpected Vulkan support for ") + msg);
    };
    auto * w = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_TQ2_1, 256, 8);
    auto * x = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 256);
    auto * ids = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 1);
    auto * bad_k_w = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_TQ2_1, 256, 1);
    bad_k_w->ne[0] = 384;
    bad_k_w->nb[1] = 102;
    auto * bad_k_op = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
    bad_k_op->op = GGML_OP_MUL_MAT;
    bad_k_op->src[0] = bad_k_w;
    bad_k_op->src[1] = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 384);

    reject(ggml_mul_mat(ctx.get(), w, ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F16, 256)), "MUL_MAT(TQ2_1, F16)");
    reject(ggml_mul_mat_id(ctx.get(), w, x, ids), "MUL_MAT_ID(TQ2_1)");
    reject(ggml_get_rows(ctx.get(), w, ids), "GET_ROWS(TQ2_1)");
    reject(ggml_cpy(ctx.get(), w, ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 256, 8)), "CPY(TQ2_1, F32)");
    reject(ggml_mul_mat(ctx.get(), ggml_view_2d(ctx.get(), w, 256, 4, 2 * w->nb[1], 0), x), "strided TQ2_1 weights");
    reject(ggml_mul_mat(ctx.get(), ggml_view_3d(ctx.get(), w, 256, 3, 2, w->nb[1], 4 * w->nb[1], 0),
                        ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 256, 1, 2)), "strided TQ2_1 batches");
    reject(ggml_mul_mat(ctx.get(), w, ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 256, 1, 1, 2)), "ne3 broadcast");
    reject(ggml_mul_mat(ctx.get(), ggml_new_tensor_2d(ctx.get(), GGML_TYPE_TQ2_1, 65536, 65537),
                        ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 65536)), ">UINT32_MAX elements");
    reject(bad_k_op, "non-block-aligned K");

    const size_t align = ggml_backend_buft_get_alignment(ggml_backend_dev_buffer_type(device));
    auto * unaligned_w = ggml_view_2d(ctx.get(), w, 256, 4, w->nb[1], w->nb[1]);
    auto * unaligned_x = ggml_view_1d(ctx.get(), ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 260), 256, sizeof(float));
    require(ggml_backend_dev_supports_op(device, ggml_mul_mat(ctx.get(), unaligned_w, x))
                == (unaligned_w->view_offs % align == 0), "weight view alignment mismatch");
    require(ggml_backend_dev_supports_op(device, ggml_mul_mat(ctx.get(), w, unaligned_x))
                == (unaligned_x->view_offs % align == 0), "activation view alignment mismatch");
}

void test_matrix(ggml_backend_t backend, int k, int m, int n, Layout layout = Layout::dense,
                 Input input = Input::mixed, Batch batch = Batch::single, bool with_bias = false) {
    const int b2 = (batch == Batch::single && layout != Layout::batch_gap && layout != Layout::singleton) ? 1 : 2;
    const int b3 = batch == Batch::single ? 1 : 2;
    const int wb2 = (batch == Batch::distinct || layout == Layout::singleton) ? b2 : 1;
    const int wb3 = b3;
    const std::string label = "K=" + std::to_string(k) + " M=" + std::to_string(m) + " N=" + std::to_string(n)
        + " layout=" + std::to_string(static_cast<int>(layout)) + " input=" + std::to_string(static_cast<int>(input))
        + " batch=" + std::to_string(static_cast<int>(batch)) + (with_bias ? " bias" : "");

    ggml_context_ptr ctx(ggml_init({1024 * 1024, nullptr, true}));
    require(ctx != nullptr, "context allocation failed");

    ggml_tensor * w_storage = nullptr;
    ggml_tensor * w = nullptr;
    if (layout == Layout::batch_gap) {
        // 64 rows * 68 B = 4352 B = 256 * 17 (aligned nonzero view offset on all GPUs).
        w_storage = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_TQ2_1, k, 64 + m * wb2 * wb3);
        w = ggml_view_4d(ctx.get(), w_storage, k, m, wb2, wb3,
                         w_storage->nb[1], m * w_storage->nb[1], m * wb2 * w_storage->nb[1], 64 * w_storage->nb[1]);
    } else {
        w_storage = w = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_TQ2_1, k, m, wb2, wb3);
    }

    ggml_tensor * x_storage = nullptr;
    ggml_tensor * x = nullptr;
    constexpr int pad = 13;
    if (layout == Layout::strided && n == 1) {
        x_storage = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 2, k, b2, b3);
        x = ggml_transpose(ctx.get(), ggml_view_4d(ctx.get(), x_storage, 1, k, b2, b3,
                                                   x_storage->nb[1], x_storage->nb[2], x_storage->nb[3], 0));
    } else if (layout == Layout::strided) {
        x_storage = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, k + pad, n, b2, b3);
        x = ggml_view_4d(ctx.get(), x_storage, k, n, b2, b3, x_storage->nb[1], x_storage->nb[2], x_storage->nb[3], 0);
    } else if (layout == Layout::batch_gap) {
        const size_t batch_elems = static_cast<size_t>(k) * n + pad;
        x_storage = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 64 + batch_elems * b2 * b3);
        x = ggml_view_4d(ctx.get(), x_storage, k, n, b2, b3, k * sizeof(float),
                         batch_elems * sizeof(float), batch_elems * b2 * sizeof(float), 64 * sizeof(float));
    } else if (layout == Layout::singleton) {
        // Singleton ne[1]==1: ggml_is_contiguous() is true, while dim01 check catches nb[1] != nb[0]*ne[0].
        x_storage = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, k, b2);
        x = ggml_view_3d(ctx.get(), x_storage, k, 1, b2, 2 * k * sizeof(float), k * sizeof(float), 0);
        require(ggml_is_contiguous(x), label + ": expected singleton view to report contiguous");
    } else {
        x_storage = x = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, k, n, b2, b3);
    }

    auto * mm = ggml_mul_mat(ctx.get(), w, x);
    require(ggml_backend_dev_supports_op(ggml_backend_get_device(backend), mm), label + ": unsupported MUL_MAT");
    ggml_tensor * bias_t = with_bias ? ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, m) : nullptr;
    ggml_tensor * out = with_bias ? ggml_add(ctx.get(), mm, bias_t) : mm;

    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    require(buf != nullptr, label + ": Vulkan allocation failed");

    const auto weights = upload_weights(w_storage, w, 42, input != Input::mixed);
    const auto values = upload_input(x_storage, x, input, 99);
    std::vector<float> bias_vals;
    if (with_bias) {
        bias_vals.resize(m);
        for (int r = 0; r < m; ++r) bias_vals[r] = ((r * 7) % 31 - 15) / 16.0f;
        ggml_backend_tensor_set(bias_t, bias_vals.data(), 0, ggml_nbytes(bias_t));
    }

    require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, label + ": Vulkan graph failed");
    check_output(out, w, x, weights, values, with_bias ? &bias_vals : nullptr, label);
}

void test_copy(ggml_backend_t backend) {
    // Contiguous same-type CPY(TQ2_1, TQ2_1) stays supported and byte-exact.
    ggml_context_ptr ctx(ggml_init({1024 * 1024, nullptr, true}));
    auto * src = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_TQ2_1, 512, 4);
    auto * dst = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_TQ2_1, 512, 4);
    auto * op = ggml_cpy(ctx.get(), src, dst);
    require(ggml_backend_dev_supports_op(ggml_backend_get_device(backend), op), "CPY(TQ2_1, TQ2_1) unsupported");
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, op);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    std::vector<uint8_t> raw(ggml_nbytes(src)), out(ggml_nbytes(src));
    for (size_t i = 0; i < raw.size(); ++i) raw[i] = static_cast<uint8_t>((i * 37 + 11) & 0xFF);
    ggml_backend_tensor_set(src, raw.data(), 0, raw.size());
    require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "CPY(TQ2_1, TQ2_1) failed");
    ggml_backend_tensor_get(dst, out.data(), 0, out.size());
    require(out == raw, "CPY(TQ2_1, TQ2_1) byte mismatch");
}

} // namespace

int main() {
    try {
        if (ggml_backend_reg_count() == 0) ggml_backend_load_all();
        auto * reg = ggml_backend_reg_by_name("Vulkan");
        if (!reg || ggml_backend_reg_dev_count(reg) == 0) {
            std::cout << "Skipping vulkan_tq2_1_test: no Vulkan device\n";
            return 77;
        }
        ggml_backend_ptr backend(ggml_backend_dev_init(ggml_backend_reg_dev_get(reg, 0), nullptr));
        require(backend != nullptr, "Vulkan backend initialization failed");
        test_support(ggml_backend_get_device(backend.get()));

        // All eight matvec column specializations (strided) + long dense reductions.
        for (int n = 1; n <= 8; ++n) test_matrix(backend.get(), 768, 17, n, Layout::strided);
        for (int n : {1, 8}) test_matrix(backend.get(), 6144, 129, n);
        // Bias addition: N=1 (fusion-eligible matvec) and N=4 (broadcast add).
        for (int n : {1, 4}) test_matrix(backend.get(), 512, 9, n, Layout::dense, Input::mixed, Batch::single, true);

        // Prefill matmul: unaligned, aligned S/M/L tiles, and full/partial split-K shapes.
        test_matrix(backend.get(), 256, 7, 9);
        test_matrix(backend.get(), 512, 17, 16);
        test_matrix(backend.get(), 768, 65, 33);
        test_matrix(backend.get(), 768, 65, 129);
        test_matrix(backend.get(), 6144, 64, 32);
        test_matrix(backend.get(), 6144, 65, 32);

        // Batches, batch-gap views with nonzero offsets, and singleton-dim stride.
        for (Batch batch : {Batch::distinct, Batch::broadcast2}) {
            for (int n : {1, 16}) test_matrix(backend.get(), 768, 17, n, Layout::dense, Input::mixed, batch);
            for (int n : {1, 16}) test_matrix(backend.get(), 256, 9, n, Layout::batch_gap, Input::mixed, batch);
        }
        test_matrix(backend.get(), 256, 5, 1, Layout::singleton);

        // Activation overflow probes across decode/prefill and dense/strided inputs.
        for (int n : {1, 17}) {
            for (Layout layout : {Layout::dense, Layout::strided}) {
                test_matrix(backend.get(), 6144, 17, n, layout, Input::spike);
                test_matrix(backend.get(), 6144, 17, n, layout, Input::sum_overflow);
            }
        }
        test_copy(backend.get());

        std::cout << "vulkan_tq2_1_test passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
