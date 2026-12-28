#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/backend.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/io/safetensors.h"
#include "engine/models/sam_audio/vision.h"
#include "test_assert.h"

#include <ggml-alloc.h>
#include <ggml.h>

#include <chrono>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace engine;

std::vector<unsigned char> encode(const std::vector<float> & values, const std::string & dtype) {
    const auto count = static_cast<int64_t>(values.size());
    std::vector<unsigned char> bytes(values.size() * (dtype == "F32" ? sizeof(float) : sizeof(ggml_fp16_t)));
    if (dtype == "F16") {
        std::vector<ggml_fp16_t> half(values.size());
        ggml_fp32_to_fp16_row(values.data(), half.data(), count);
        std::memcpy(bytes.data(), half.data(), bytes.size());
    } else if (dtype == "BF16") {
        std::vector<ggml_bf16_t> half(values.size());
        ggml_fp32_to_bf16_row(values.data(), half.data(), count);
        std::memcpy(bytes.data(), half.data(), bytes.size());
    } else {
        std::memcpy(bytes.data(), values.data(), bytes.size());
    }
    return bytes;
}

// The tokens after ln_pre, with both embeddings stored as dtype and a zero image.
std::vector<float> run(const std::filesystem::path & path, const std::string & dtype) {
    constexpr int64_t dim = 1024, tokens = 577;
    // Multiples of 1/8 below 8 are exact in F16 and BF16.
    const auto pattern = [](int64_t count, int64_t step) {
        std::vector<float> values(static_cast<size_t>(count));
        for (int64_t i = 0; i < count; ++i) values[static_cast<size_t>(i)] = static_cast<float>(i * step % 127 - 63) / 8.0F;
        return values;
    };
    const std::string prefix = "vision_encoder.model.visual.";
    io::write_safetensors_file(path, {
        {prefix + "conv1.weight", "F32", {dim, 3, 14, 14}, encode(std::vector<float>(dim * 3 * 14 * 14, 0.0F), "F32")},
        {prefix + "class_embedding", dtype, {dim}, encode(pattern(dim, 5), dtype)},
        {prefix + "positional_embedding", dtype, {tokens, dim}, encode(pattern(tokens * dim, 11), dtype)},
        {prefix + "ln_pre.weight", "F32", {dim}, encode(std::vector<float>(dim, 1.0F), "F32")},
        {prefix + "ln_pre.bias", "F32", {dim}, encode(std::vector<float>(dim, 0.0F), "F32")},
    });

    core::BackendConfig config;
    config.type = core::BackendType::Cpu;
    core::ExecutionContext execution(config);
    const auto source = assets::open_tensor_source(path);
    const models::sam_audio::PECoreVisionEncoderModule encoder(*source, execution);

    const std::unique_ptr<ggml_context, decltype(&ggml_free)> context(
        ggml_init({4 * 1024 * 1024, nullptr, true}), ggml_free);
    core::ModuleBuildContext build{context.get(), "sam_audio.vision.test", core::BackendType::Cpu};
    const auto pixels = core::make_tensor(build, GGML_TYPE_F32, core::TensorShape::from_dims({1, 3, 336, 336}));
    ggml_set_input(pixels.tensor);
    std::map<std::string, core::TensorValue> boundaries;
    try {
        encoder.build(build, pixels, &boundaries);
    } catch (const std::out_of_range &) {
        // Expected: the package has no transformer layers. ln_pre is recorded before them.
    }
    auto * output = boundaries.at("ln_pre").tensor;
    ggml_set_output(output);
    auto * graph = ggml_new_graph(context.get());
    ggml_build_forward_expand(graph, output);
    const std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> allocator(
        ggml_gallocr_new(ggml_backend_get_default_buffer_type(execution.backend())), ggml_gallocr_free);
    test::require(ggml_gallocr_alloc_graph(allocator.get(), graph), "allocate the embedding graph");
    core::write_tensor_f32(pixels, std::vector<float>(3 * 336 * 336, 0.0F));
    test::require(core::compute_backend_graph(execution.backend(), graph) == GGML_STATUS_SUCCESS, "run the embedding graph");
    return core::read_tensor_f32(output);
}
}  // namespace

int main() {
    const auto path = std::filesystem::temp_directory_path() /
        ("sam-audio-vision-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".safetensors");
    int result = 0;
    try {
        const auto expected = run(path, "F32");
        test::require(expected.front() != expected.back(), "the embeddings reach the output");
        for (const std::string dtype : {"F16", "BF16"}) {
            test::require(run(path, dtype) == expected, dtype + " embeddings match F32");
        }
        std::cout << "sam_audio_vision_embedding_test passed\n";
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        result = 1;
    }
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
    return result;
}
