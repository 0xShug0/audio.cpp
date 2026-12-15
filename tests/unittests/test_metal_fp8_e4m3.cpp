// Every Metal path that can receive FP8 E4M3 weights, checked against a
// double-precision scalar result. Input row counts 2..8 matter: most types use
// mul_mv_ext there, which has no FP8 kernels, so FP8 must not be dispatched to it.
#include <ggml.h>
#include <ggml-backend.h>
#include <ggml-metal.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int64_t kBlock = 128;
constexpr size_t kBlockBytes = kBlock + sizeof(float);

void require(bool condition, const std::string & message) {
    if (!condition) throw std::runtime_error(message);
}

struct Graph {
    ggml_context * ctx = ggml_init({1024 * 1024, nullptr, true});
    ggml_backend_buffer_t buffer = nullptr;
    ~Graph() {
        if (buffer) ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    }
};

struct Weights {
    std::vector<uint8_t> bytes;
    std::vector<float> values;
};

// Cycles through all 254 finite codes, with a different scale for each block.
Weights make_weights(int64_t count) {
    Weights out;
    const int64_t blocks = count / kBlock;
    out.bytes.resize(static_cast<size_t>(blocks) * kBlockBytes);
    out.values.resize(static_cast<size_t>(count));
    for (int64_t b = 0; b < blocks; ++b) {
        auto * block = out.bytes.data() + b * kBlockBytes;
        const float scale = 0.0005F * static_cast<float>(1 + b % 7);
        std::memcpy(block + kBlock, &scale, sizeof(scale));
        for (int64_t i = 0; i < kBlock; ++i) {
            auto code = static_cast<uint8_t>((b * kBlock + i) * 37 + b);
            if ((code & 0x7F) == 0x7F) code ^= 1;
            block[i] = code;
            const int exponent = (code >> 3) & 15;
            const int mantissa = code & 7;
            const float magnitude = exponent == 0 ? std::ldexp(static_cast<float>(mantissa), -9)
                                                  : std::ldexp(1.0F + mantissa / 8.0F, exponent - 7);
            out.values[b * kBlock + i] = ((code & 0x80) ? -magnitude : magnitude) * scale;
        }
    }
    return out;
}

std::vector<float> make_input(int64_t count) {
    std::vector<float> out(static_cast<size_t>(count));
    for (int64_t i = 0; i < count; ++i) out[i] = static_cast<float>((i * 29) % 127 - 63) * 0.03125F;
    return out;
}

void compute(ggml_backend_t backend, Graph & g, ggml_tensor * op) {
    require(op->buffer != nullptr, "allocation failed");
    auto * graph = ggml_new_graph(g.ctx);
    ggml_build_forward_expand(graph, op);
    require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "compute failed");
}

void check_row(const float * actual, const float * weights, const float * input, int64_t columns, int64_t rows,
               const std::string & label) {
    for (int64_t r = 0; r < rows; ++r) {
        double expected = 0;
        double magnitude = 0;
        for (int64_t c = 0; c < columns; ++c) {
            const double term = static_cast<double>(weights[r * columns + c]) * input[c];
            expected += term;
            magnitude += std::abs(term);
        }
        // mul_mm kernels may hold weights in half precision (2^-11 relative rounding).
        require(std::abs(actual[r] - expected) <= 1e-6 + magnitude * 6e-4, label + ": wrong result");
    }
}

void test_mul_mat(ggml_backend_t backend, int64_t columns, int64_t rows, int64_t batch) {
    const auto label = "mul_mat K=" + std::to_string(columns) + " M=" + std::to_string(rows)
        + " N=" + std::to_string(batch);
    Graph g;
    auto * w = ggml_new_tensor_2d(g.ctx, GGML_TYPE_FP8_E4M3, columns, rows);
    auto * x = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, columns, batch);
    auto * op = ggml_mul_mat(g.ctx, w, x);
    require(ggml_backend_supports_op(backend, op), label + ": unsupported");
    g.buffer = ggml_backend_alloc_ctx_tensors(g.ctx, backend);
    const auto weights = make_weights(columns * rows);
    const auto input = make_input(columns * batch);
    ggml_backend_tensor_set(w, weights.bytes.data(), 0, weights.bytes.size());
    ggml_backend_tensor_set(x, input.data(), 0, input.size() * sizeof(float));
    compute(backend, g, op);
    std::vector<float> output(static_cast<size_t>(rows * batch));
    ggml_backend_tensor_get(op, output.data(), 0, output.size() * sizeof(float));
    for (int64_t b = 0; b < batch; ++b) {
        check_row(output.data() + b * rows, weights.values.data(), input.data() + b * columns, columns, rows, label);
    }
    std::cout << "PASS " << label << '\n';
}

void test_mul_mat_id(ggml_backend_t backend, int64_t columns, int64_t rows, int64_t batch) {
    const int64_t experts = 4;
    const int64_t used = 2;
    const auto label = "mul_mat_id K=" + std::to_string(columns) + " M=" + std::to_string(rows)
        + " N=" + std::to_string(batch);
    Graph g;
    auto * w = ggml_new_tensor_3d(g.ctx, GGML_TYPE_FP8_E4M3, columns, rows, experts);
    auto * x = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F32, columns, used, batch);
    auto * ids = ggml_new_tensor_2d(g.ctx, GGML_TYPE_I32, used, batch);
    auto * op = ggml_mul_mat_id(g.ctx, w, x, ids);
    require(ggml_backend_supports_op(backend, op), label + ": unsupported");
    g.buffer = ggml_backend_alloc_ctx_tensors(g.ctx, backend);
    const auto weights = make_weights(columns * rows * experts);
    const auto input = make_input(columns * used * batch);
    std::vector<int32_t> selected(static_cast<size_t>(used * batch));
    for (int64_t b = 0; b < batch; ++b) {
        selected[b * used] = static_cast<int32_t>(b % experts);
        selected[b * used + 1] = static_cast<int32_t>((b + 1) % experts);
    }
    ggml_backend_tensor_set(w, weights.bytes.data(), 0, weights.bytes.size());
    ggml_backend_tensor_set(x, input.data(), 0, input.size() * sizeof(float));
    ggml_backend_tensor_set(ids, selected.data(), 0, selected.size() * sizeof(int32_t));
    compute(backend, g, op);
    std::vector<float> output(static_cast<size_t>(rows * used * batch));
    ggml_backend_tensor_get(op, output.data(), 0, output.size() * sizeof(float));
    for (int64_t i = 0; i < used * batch; ++i) {
        check_row(output.data() + i * rows, weights.values.data() + selected[i] * columns * rows,
                  input.data() + i * columns, columns, rows, label);
    }
    std::cout << "PASS " << label << '\n';
}

void test_get_rows(ggml_backend_t backend, int64_t columns) {
    const int64_t rows = 6;
    const std::vector<int32_t> selected = {5, 0, 3};
    const auto label = "get_rows K=" + std::to_string(columns);
    Graph g;
    auto * w = ggml_new_tensor_2d(g.ctx, GGML_TYPE_FP8_E4M3, columns, rows);
    auto * ids = ggml_new_tensor_1d(g.ctx, GGML_TYPE_I32, static_cast<int64_t>(selected.size()));
    auto * op = ggml_get_rows(g.ctx, w, ids);
    require(ggml_backend_supports_op(backend, op), label + ": unsupported");
    g.buffer = ggml_backend_alloc_ctx_tensors(g.ctx, backend);
    const auto weights = make_weights(columns * rows);
    ggml_backend_tensor_set(w, weights.bytes.data(), 0, weights.bytes.size());
    ggml_backend_tensor_set(ids, selected.data(), 0, selected.size() * sizeof(int32_t));
    compute(backend, g, op);
    std::vector<float> output(selected.size() * static_cast<size_t>(columns));
    ggml_backend_tensor_get(op, output.data(), 0, output.size() * sizeof(float));
    for (size_t i = 0; i < selected.size(); ++i) {
        for (int64_t c = 0; c < columns; ++c) {
            require(output[i * columns + c] == weights.values[selected[i] * columns + c], label + ": inexact decode");
        }
    }
    std::cout << "PASS " << label << '\n';
}

}  // namespace

int main(int argc, char ** argv) {
    const std::string only = argc > 1 ? argv[1] : "";
    auto * backend = ggml_backend_metal_init();
    if (!backend) return 77;
    int status = 0;
    try {
        if (only.empty() || only == "mul_mat") {
            for (const int64_t columns : {128, 256, 1536})
                for (const int64_t rows : {1, 7, 128})
                    for (const int64_t batch : {1, 2, 3, 4, 5, 8, 9, 33}) test_mul_mat(backend, columns, rows, batch);
        }
        if (only.empty() || only == "mul_mat_id") {
            for (const int64_t columns : {128, 1536})
                for (const int64_t rows : {7, 128})
                    for (const int64_t batch : {1, 4, 40}) test_mul_mat_id(backend, columns, rows, batch);
        }
        if (only.empty() || only == "get_rows") {
            for (const int64_t columns : {128, 1536}) test_get_rows(backend, columns);
        }
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        status = 1;
    }
    ggml_backend_free(backend);
    return status;
}
