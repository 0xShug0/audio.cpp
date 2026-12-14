#include "../../src/community_models/fish_drama3/unitts_lora.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/io/safetensors.h"
#include "test_assert.h"

#include <ggml-alloc.h>

#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace core = engine::core;
namespace io = engine::io;
using engine::models::fish_drama3::LoraProjection;
using engine::models::fish_drama3::LoraUpdate;
using engine::test::require;

struct TemporaryDirectory {
    fs::path path = fs::temp_directory_path() /
        ("audiocpp-drama3-lora-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));

    TemporaryDirectory() { require(fs::create_directory(path), "could not create adapter test directory"); }
    ~TemporaryDirectory() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

std::string digest(const std::string & bytes) {
    io::Sha256 hash;
    hash.update(bytes);
    return hash.hex();
}

std::vector<unsigned char> bytes(const std::vector<float> & values) {
    std::vector<unsigned char> data(values.size() * sizeof(float));
    std::memcpy(data.data(), values.data(), data.size());
    return data;
}

std::string write_adapter(const fs::path & root, bool invalid_shape) {
    // The invalid adapter changes A too, so a partial upload would change the result.
    const auto encoded = io::encode_safetensors({
        {"proj.lora_a", "F32", {3, 2}, bytes({invalid_shape ? 0.0F : 1.0F, 2, 3, 0, 2, -1})},
        {"proj.lora_b", "F32", {invalid_shape ? 4 : 2, invalid_shape ? 2 : 4}, bytes({2, -1, 5, 0, 0, 1, 1, 2})},
    });
    const std::string weights(encoded.begin(), encoded.end());
    const std::string descriptor =
        R"({"format":"drama3-tower-qkv-o-v1","rank":2,"alpha":3,"sha256":")" + digest(weights) + R"("})";
    const auto id = digest(descriptor);
    const auto folder = root / id;
    require(fs::create_directory(folder), "could not create adapter fixture");
    std::ofstream(folder / "adapter.safetensors", std::ios::binary) << weights;
    std::ofstream(folder / "adapter.json", std::ios::binary) << descriptor;
    return id;
}

void test_adapter_integrity() {
    TemporaryDirectory root;
    const auto id = write_adapter(root.path, false);
    const auto reject = [&](const std::string & key) {
        try {
            const LoraUpdate update(root.path, key);
        } catch (const std::runtime_error &) {
            return;
        }
        throw std::runtime_error("accepted an invalid adapter");
    };

    reject("../" + id);
    // A valid descriptor copied under the wrong digest is also invalid.
    const auto other = digest("other");
    fs::create_directory(root.path / other);
    fs::copy_file(root.path / id / "adapter.json", root.path / other / "adapter.json");
    fs::copy_file(root.path / id / "adapter.safetensors", root.path / other / "adapter.safetensors");
    reject(other);
    std::ofstream(root.path / id / "adapter.safetensors", std::ios::binary | std::ios::app) << 'x';
    reject(id);
}

void test_projection_switch() {
    TemporaryDirectory root;
    core::ExecutionContext execution({core::BackendType::Cpu, 0, 1});
    core::BackendWeightStore store(execution.backend(), execution.backend_type(), "test.drama3.lora", 1 << 20);
    auto * weight = store.make_f32(core::TensorShape::from_dims({4, 3}), {1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1}).tensor;
    auto * input = store.make_f32(core::TensorShape::from_dims({1, 3}), {2, -1, 3}).tensor;
    LoraProjection projection;
    projection.allocate(store, weight);
    store.upload();

    // Build once: changing the adapter must leave the captured buffers usable.
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init({1 << 20, nullptr, true}), ggml_free);
    require(ctx != nullptr, "graph context allocation failed");
    auto * output = projection.apply(ctx.get(), weight, input);
    ggml_set_output(output);
    auto * graph = ggml_new_graph_custom(ctx.get(), 32, false);
    ggml_build_forward_expand(graph, output);
    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> allocator(
        ggml_gallocr_new(ggml_backend_get_default_buffer_type(execution.backend())), ggml_gallocr_free);
    require(ggml_gallocr_alloc_graph(allocator.get(), graph), "graph allocation failed");
    const auto run = [&] {
        require(ggml_backend_graph_compute(execution.backend(), graph) == GGML_STATUS_SUCCESS, "projection failed");
        return core::read_tensor_f32(output);
    };

    const std::vector<float> base = {2, -1, 3, 4};
    // x A = [5, 1], so (alpha / rank) x A B = [15, -6, 39, 3].
    const std::vector<float> adapted = {17, -7, 42, 7};
    LoraUpdate update(root.path, write_adapter(root.path, false));
    update.prepare(projection, "proj");
    require(run() == base, "prepare changed the live projection");
    update.commit();
    require(run() == adapted, "incorrect LoRA transpose or alpha/rank scaling");

    LoraUpdate invalid(root.path, write_adapter(root.path, true));
    bool rejected = false;
    try {
        invalid.prepare(projection, "proj");
        invalid.commit();
    } catch (const std::runtime_error &) {
        rejected = true;
    }
    require(rejected, "accepted a transposed B matrix with the same element count");
    require(run() == adapted, "failed replacement corrupted the active projection");

    LoraUpdate reset(root.path, "");
    reset.prepare(projection, "proj");
    reset.commit();
    require(run() == base, "empty adapter did not restore the base projection");
}

}  // namespace

int main() {
    try {
        test_adapter_integrity();
        test_projection_switch();
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "Drama 3 LoRA test failed: " << error.what() << '\n';
        return 1;
    }
}
