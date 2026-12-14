#include "../../src/community_models/fish_drama3/lora.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/io/safetensors.h"
#include "test_assert.h"

#include <ggml-alloc.h>

#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <utility>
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

std::string write_adapter(const fs::path & root, int rank, const std::vector<io::SafeTensorWriteEntry> & entries) {
    const auto encoded = io::encode_safetensors(entries);
    const std::string weights(encoded.begin(), encoded.end());
    const std::string descriptor =
        R"({"format":"drama3-tower-qkv-o-v1","rank":)" + std::to_string(rank) +
        R"(,"alpha":3,"sha256":")" + digest(weights) + R"("})";
    const auto id = digest(descriptor);
    const auto folder = root / id;
    require(fs::create_directory(folder), "could not create adapter fixture");
    std::ofstream(folder / "adapter.safetensors", std::ios::binary) << weights;
    std::ofstream(folder / "adapter.json", std::ios::binary) << descriptor;
    return id;
}

std::string write_rank_two(const fs::path & root, bool invalid_shape = false) {
    // The invalid adapter changes A too, so a partial upload would change the result.
    return write_adapter(root, 2, {
        {"proj.lora_a", "F32", {3, 2}, bytes({invalid_shape ? 0.0F : 1.0F, 2, 3, 0, 2, -1})},
        {"proj.lora_b", "F32", {invalid_shape ? 4 : 2, invalid_shape ? 2 : 4}, bytes({2, -1, 5, 0, 0, 1, 1, 2})},
    });
}

void test_adapter_integrity() {
    TemporaryDirectory root;
    const auto id = write_rank_two(root.path);
    const auto reject = [&](const std::string & key, float strength = 1.0F) {
        try {
            const LoraUpdate update(root.path, key, strength);
        } catch (const std::runtime_error &) {
            return;
        }
        throw std::runtime_error("accepted an invalid adapter");
    };

    reject("../" + id);
    reject(id, -1.0F);
    reject(id, std::numeric_limits<float>::infinity());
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
    projection.allocate(store, weight, 2);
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
    const auto id = write_rank_two(root.path);
    LoraUpdate update(root.path, id);
    update.prepare(projection, "proj");
    require(run() == base, "prepare changed the live projection");
    update.commit();
    require(run() == adapted, "incorrect LoRA transpose or alpha/rank scaling");

    const auto replace = [&](LoraUpdate next) {
        next.prepare(projection, "proj");
        next.commit();
    };
    const auto reject = [&](const std::string & key, const std::string & message) {
        LoraUpdate next(root.path, key);
        bool rejected = false;
        try {
            replace(std::move(next));
        } catch (const std::runtime_error &) {
            rejected = true;
        }
        require(rejected, message);
        require(run() == adapted, "failed replacement corrupted the active projection");
    };
    reject(write_rank_two(root.path, true), "accepted a transposed B matrix with the same element count");
    const auto oversized = write_adapter(root.path, 3, {
        {"proj.lora_a", "F32", {3, 3}, bytes(std::vector<float>(9, 1.0F))},
        {"proj.lora_b", "F32", {3, 4}, bytes(std::vector<float>(12, 1.0F))},
    });
    reject(oversized, "accepted rank three into a rank-two projection");
    const auto nonfinite = write_adapter(root.path, 1, {
        {"proj.lora_a", "F32", {3, 1}, bytes({1, 0, 0})},
        {"proj.lora_b", "F32", {1, 4}, bytes({0, 1, 2, std::numeric_limits<float>::quiet_NaN()})},
    });
    reject(nonfinite, "accepted a non-finite LoRA matrix");

    const std::vector<float> half = {9.5F, -4, 22.5F, 5.5F};
    replace(LoraUpdate(root.path, id, 0.5F));
    require(run() == half, "incorrect strength for an indexed adapter");

    const auto smaller = write_adapter(root.path, 1, {
        {"proj.lora_a", "F32", {3, 1}, bytes({1, 1, 0})},
        {"proj.lora_b", "F32", {1, 4}, bytes({2, 0, -1, 1})},
    });
    replace(LoraUpdate(root.path, smaller));
    require(run() == std::vector<float>({8, -1, 0, 7}), "rank-one replacement retained a stale rank column");
    replace(LoraUpdate(root.path, id, 0.0F));
    require(run() == base, "zero strength retained the previous contribution");

    // A standalone directory has no digest in its name.
    const auto directory = root.path / "standalone";
    fs::copy(root.path / id, directory, fs::copy_options::recursive);
    auto direct = LoraUpdate::from_directory(directory, 0.5F);
    require(direct.rank() == 2, "wrong rank for a standalone adapter");
    replace(std::move(direct));
    require(run() == half, "standalone and indexed adapters differ at the same strength");

    replace(LoraUpdate(root.path, ""));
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
