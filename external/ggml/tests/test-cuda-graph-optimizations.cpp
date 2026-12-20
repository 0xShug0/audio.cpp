#include <ggml-cpp.h>

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void compare(const std::vector<float> & reference, const std::vector<float> & actual,
             const std::string & name, float tolerance = 0) {
    if (reference.size() != actual.size()) throw std::runtime_error(name + ": size mismatch");
    for (size_t i = 0; i < reference.size(); ++i) {
        if (!std::isfinite(actual[i]) || !std::isfinite(reference[i]) ||
            std::abs(actual[i] - reference[i]) > tolerance)
            throw std::runtime_error(name + " mismatch at " + std::to_string(i) + " expected " +
                std::to_string(reference[i]) + " got " + std::to_string(actual[i]));
    }
}

struct Graph {
    ggml_backend_t backend;
    ggml_context_ptr ctx{ggml_init({1024 * 1024, nullptr, true})};
    ggml_cgraph * graph = ggml_new_graph_custom(ctx.get(), 32, false);
    ggml_backend_buffer_ptr buffer;
    ggml_backend_set_graph_fusions_t set;
    void (*clear)(ggml_backend_t, const ggml_cgraph *);

    explicit Graph(ggml_backend_t backend) : backend(backend) {
        auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
        set = reinterpret_cast<decltype(set)>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_graph_fusions"));
        clear = reinterpret_cast<decltype(clear)>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_clear_graph"));
        if (!set || !clear) throw std::runtime_error("missing CUDA graph API");
    }

    ~Graph() {
        set(backend, graph, 0);
        clear(backend, graph);
    }

    void allocate(ggml_tensor * output, uint32_t mask = 0) {
        ggml_build_forward_expand(graph, output);
        if (mask && set(backend, graph, mask) != mask) throw std::runtime_error("fusion registration failed");
        buffer.reset(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
        if (!buffer) throw std::runtime_error("CUDA allocation failed");
    }

    std::vector<float> run(ggml_tensor * output) {
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("CUDA graph failed");
        std::vector<float> result(ggml_nelements(output));
        ggml_backend_tensor_get(output, result.data(), 0, ggml_nbytes(output));
        return result;
    }
};

void fill(ggml_tensor * tensor, int seed) {
    std::vector<float> data(ggml_nelements(tensor));
    for (size_t i = 0; i < data.size(); ++i)
        data[i] = std::sin(float(i * 37 % 4093) * 0.17f + seed) + 0.25f * std::cos(float(i) * 0.03f);
    if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> half(data.size());
        ggml_fp32_to_fp16_row(data.data(), half.data(), data.size());
        ggml_backend_tensor_set(tensor, half.data(), 0, ggml_nbytes(tensor));
    } else {
        ggml_backend_tensor_set(tensor, data.data(), 0, ggml_nbytes(tensor));
    }
}

void check_fusion(ggml_backend_t backend, bool vision, int width, bool live) {
    Graph g(backend);
    auto * ctx = g.ctx.get();
    constexpr int length = 137;
    auto * x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, width, 3, length, 2);
    auto * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, width);
    auto * intermediate = vision ? ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-5f), w) : ggml_add(ctx, x, w);
    if (live) ggml_set_output(intermediate);
    auto * pos = vision ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4 * length) : nullptr;
    int sections[GGML_MROPE_SECTIONS] = {width / 4, width / 4, 0, 0};
    auto * output = vision ? ggml_rope_multi(ctx, intermediate, pos, nullptr, width / 2, sections,
        GGML_ROPE_TYPE_VISION, 0, 10000.f, 1.f, 0.f, 1.f, 0.f, 0.f) : ggml_gelu_erf(ctx, intermediate);
    const auto mask = vision ? GGML_BACKEND_GRAPH_FUSION_RMS_NORM_VISION_ROPE : GGML_BACKEND_GRAPH_FUSION_BIAS_GELU_ERF;
    g.allocate(output, mask);
    if (vision) {
        std::vector<int32_t> positions(4 * length);
        for (int i = 0; i < length; ++i) {
            positions[i] = i / 13;
            positions[length + i] = i % 13;
        }
        ggml_backend_tensor_set(pos, positions.data(), 0, ggml_nbytes(pos));
    }
    fill(w, 3);
    const std::string name = std::string(vision ? "Vision RoPE " : "bias GELU_ERF ") +
        std::to_string(width) + (live ? " live" : "");
    // Use separate tensor storage so an elided intermediate cannot alias the final output.
    for (int seed : {1, 2}) {
        fill(x, seed);
        if (g.set(backend, g.graph, mask) != mask) throw std::runtime_error("re-registration failed");
        if (live) ggml_backend_tensor_memset(intermediate, 0xff, 0, ggml_nbytes(intermediate));
        auto optimized = g.run(output);
        std::vector<float> saved(ggml_nelements(intermediate));
        if (live) ggml_backend_tensor_get(intermediate, saved.data(), 0, ggml_nbytes(intermediate));
        if (g.set(backend, g.graph, 0) != 0) throw std::runtime_error("unregistration failed");
        auto reference = g.run(output);
        compare(reference, optimized, name);
        if (live) {
            std::vector<float> actual(saved.size());
            ggml_backend_tensor_get(intermediate, actual.data(), 0, ggml_nbytes(intermediate));
            compare(actual, saved, name + " intermediate");
        }
        compare(reference, g.run(output), name + " reuse");
    }
    std::cout << "PASS " << name << '\n';
}

void check_attention(ggml_backend_t backend, int queries, int keys) {
    Graph g(backend);
    auto * ctx = g.ctx.get();
    auto * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 64, queries, 3, 2);
    auto * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 64, keys, 3, 2);
    auto * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 64, keys, 3, 2);
    auto * output = ggml_flash_attn_ext(ctx, q, k, v, nullptr, 0.125f, 0, 0);
    if (!ggml_backend_supports_op(backend, output)) {
        std::cout << "SKIP unsupported CUDA Flash Attention\n";
        return;
    }
    g.allocate(output);
    fill(q, 1);
    fill(k, 2);
    fill(v, 3);
    const auto reference = g.run(output);
    const auto name = "attention " + std::to_string(queries) + "x" + std::to_string(keys);
    g.clear(backend, g.graph);
    ggml_flash_attn_ext_set_lowering(output, GGML_FLASH_ATTN_EXT_LOWERING_CUDA_TILE_128);
    // Different tile sizes change the reduction order. Cross attention must stay on the same kernel.
    compare(reference, g.run(output), name, queries == keys ? 0.001f : 0.f);
    g.clear(backend, g.graph);
    ggml_flash_attn_ext_set_lowering(output, GGML_FLASH_ATTN_EXT_LOWERING_DEFAULT);
    compare(reference, g.run(output), name + " restored");
    std::cout << "PASS " << name << '\n';
}

} // namespace

int main() {
    ggml_backend_load_all();
    auto reg = ggml_backend_reg_by_name("CUDA");
    if (!reg || !ggml_backend_reg_dev_count(reg)) return 77;
    ggml_backend_ptr backend(ggml_backend_dev_init(ggml_backend_reg_dev_get(reg, 0), nullptr));
    if (!backend) return 1;
    try {
        check_fusion(backend.get(), true, 64, false);
        check_fusion(backend.get(), true, 64, true);
        check_fusion(backend.get(), true, 128, false);
        check_fusion(backend.get(), false, 257, false);
        check_fusion(backend.get(), false, 257, true);
        check_attention(backend.get(), 512, 512);
        check_attention(backend.get(), 257, 257);
        check_attention(backend.get(), 257, 512);
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
