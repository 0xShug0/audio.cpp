#include "test_assert.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-quants.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <vector>

namespace {

using engine::test::require;
using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;

Context make_context() {
    Context context(ggml_init({16 * 1024 * 1024, nullptr, false}), ggml_free);
    require(context != nullptr, "context allocation failed");
    return context;
}

// Straight from the E4M3 definition, independent of the bit tricks under test.
float reference_decode(uint8_t code) {
    const int exponent = (code >> 3) & 15;
    const int mantissa = code & 7;
    const float magnitude = exponent == 0
        ? std::ldexp(static_cast<float>(mantissa), -9)
        : std::ldexp(1.0f + static_cast<float>(mantissa) / 8.0f, exponent - 7);
    return (code & 0x80) ? -magnitude : magnitude;
}

bool is_nan_code(uint8_t code) { return (code & 0x7f) == 0x7f; }

bool valid(const std::vector<block_fp8> & blocks) {
    return ggml_validate_row_data(GGML_TYPE_FP8_E4M3, blocks.data(), blocks.size() * sizeof(block_fp8));
}

void test_every_code() {
    std::vector<block_fp8> blocks(2);
    for (int code = 0; code < 256; ++code) {
        blocks[code / 128].qs[code % 128] = static_cast<uint8_t>(code);
    }
    blocks[0].d = 1.0f;
    blocks[1].d = 0.375f;
    std::vector<float> values(256);
    dequantize_row_fp8_e4m3(blocks.data(), values.data(), 256);
    for (int code = 0; code < 256; ++code) {
        if (is_nan_code(static_cast<uint8_t>(code))) {
            require(std::isnan(values[code]), "NaN code did not decode to NaN");
        } else {
            require(values[code] == reference_decode(static_cast<uint8_t>(code)) * blocks[code / 128].d,
                    "finite code decoded incorrectly");
        }
    }
}

void test_validation() {
    std::vector<block_fp8> blocks(2);
    std::memset(blocks.data(), 0, blocks.size() * sizeof(block_fp8));
    blocks[0].d = blocks[1].d = 1.0f;
    blocks[1].qs[5] = 0x7e;
    blocks[1].qs[6] = 0xfe;
    require(valid(blocks), "finite blocks rejected");
    for (const uint8_t code : {uint8_t{0x7f}, uint8_t{0xff}}) {
        auto invalid = blocks;
        invalid[1].qs[127] = code;
        require(!valid(invalid), "NaN code accepted");
    }
    for (const float scale : {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        auto invalid = blocks;
        invalid[1].d = scale;
        require(!valid(invalid), "nonfinite scale accepted");
    }
}

void test_quantizer() {
    std::vector<float> values(128);
    std::vector<float> restored(128);
    std::vector<block_fp8> block(1);

    // The largest magnitude maps to the largest code, so these round-trip exactly.
    for (int i = 0; i < 128; ++i) values[i] = reference_decode(static_cast<uint8_t>(i == 127 ? 0xfe : i));
    quantize_row_fp8_e4m3_ref(values.data(), block.data(), 128);
    dequantize_row_fp8_e4m3(block.data(), restored.data(), 128);
    require(block[0].d == 1.0f && restored == values, "representable values did not round-trip");

    for (int i = 0; i < 128; ++i) values[i] = std::sin(static_cast<float>(i) * 0.7f) * 0.03f;
    quantize_row_fp8_e4m3_ref(values.data(), block.data(), 128);
    dequantize_row_fp8_e4m3(block.data(), restored.data(), 128);
    for (int i = 0; i < 128; ++i) {
        // Half a mantissa step, or half the subnormal step near zero.
        const float tolerance = std::max(std::abs(values[i]) / 15.9f, block[0].d / 1023.0f);
        engine::test::require_close(restored[i], values[i], tolerance, "quantization error");
    }

    // All-zero and tiny blocks must stay finite: 1/scale overflows for the latter.
    for (const float magnitude : {0.0f, 1e-37f, 1e-44f}) {
        for (int i = 0; i < 128; ++i) values[i] = i % 2 ? magnitude : 0.0f;
        quantize_row_fp8_e4m3_ref(values.data(), block.data(), 128);
        require(valid(block), "quantizer produced an invalid block for tiny weights");
        dequantize_row_fp8_e4m3(block.data(), restored.data(), 128);
        for (int i = 0; i < 128; ++i) {
            require(std::abs(restored[i] - values[i]) <= 1e-38f, "tiny weights were not preserved");
        }
    }
}

std::vector<block_fp8> make_blocks(int64_t count) {
    std::vector<block_fp8> blocks(static_cast<size_t>(count));
    uint32_t state = 1;
    for (size_t b = 0; b < blocks.size(); ++b) {
        blocks[b].d = 0.0005f * static_cast<float>(1 + b % 7);
        for (auto & code : blocks[b].qs) {
            state = state * 1664525u + 1013904223u;
            code = static_cast<uint8_t>(state >> 24);
            if (is_nan_code(code)) code ^= 1;
        }
    }
    return blocks;
}

void test_graph(int64_t columns, int64_t batch) {
    const int64_t rows = 5;
    const auto blocks = make_blocks(columns / 128 * rows);
    std::vector<float> weights(static_cast<size_t>(columns * rows));
    dequantize_row_fp8_e4m3(blocks.data(), weights.data(), columns * rows);

    auto context = make_context();
    auto * w = ggml_new_tensor_2d(context.get(), GGML_TYPE_FP8_E4M3, columns, rows);
    auto * x = ggml_new_tensor_2d(context.get(), GGML_TYPE_F32, columns, batch);
    auto * ids = ggml_new_tensor_1d(context.get(), GGML_TYPE_I32, 2);
    std::memcpy(w->data, blocks.data(), blocks.size() * sizeof(block_fp8));
    auto * input = static_cast<float *>(x->data);
    for (int64_t i = 0; i < columns * batch; ++i) input[i] = static_cast<float>((i * 17) % 129 - 64) * 0.125f;
    static_cast<int32_t *>(ids->data)[0] = 3;
    static_cast<int32_t *>(ids->data)[1] = 0;

    auto * product = ggml_mul_mat(context.get(), w, x);
    auto * selected = ggml_get_rows(context.get(), w, ids);
    auto * graph = ggml_new_graph(context.get());
    ggml_build_forward_expand(graph, product);
    ggml_build_forward_expand(graph, selected);
    require(ggml_graph_compute_with_ctx(context.get(), graph, 2) == GGML_STATUS_SUCCESS, "CPU graph failed");

    for (int64_t b = 0; b < batch; ++b) {
        for (int64_t r = 0; r < rows; ++r) {
            double expected = 0.0;
            double magnitude = 0.0;
            for (int64_t c = 0; c < columns; ++c) {
                const double term = static_cast<double>(weights[r * columns + c]) * input[b * columns + c];
                expected += term;
                magnitude += std::abs(term);
            }
            engine::test::require_close(static_cast<const float *>(product->data)[b * rows + r],
                static_cast<float>(expected), static_cast<float>(1e-6 + 1e-5 * magnitude), "FP8 matrix multiplication");
        }
    }
    for (int64_t c = 0; c < columns; ++c) {
        require(static_cast<const float *>(selected->data)[c] == weights[3 * columns + c]
                && static_cast<const float *>(selected->data)[columns + c] == weights[c], "FP8 row lookup");
    }
}

}  // namespace

int main() {
    try {
        require(GGML_TYPE_TQ2_1 == 44 && GGML_TYPE_FP8_E4M3 == 45, "GGUF type IDs changed");
        require(ggml_row_size(GGML_TYPE_FP8_E4M3, 256) == 264, "incorrect FP8 block size");
        test_every_code();
        test_validation();
        test_quantizer();
        for (const int64_t columns : {128, 256, 1536}) {
            for (const int64_t batch : {1, 3, 32}) test_graph(columns, batch);
        }
        std::cout << "fp8_e4m3_test passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
