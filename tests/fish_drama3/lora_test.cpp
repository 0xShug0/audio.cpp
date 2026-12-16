#include "../../src/community_models/fish_drama3/lora.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/runtime/lora_runtime.h"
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
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace core = engine::core;
namespace io = engine::io;
using engine::runtime::LoraRuntime;
using engine::models::fish_drama3::read_tower_lora;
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
            read_tower_lora(root.path, key, strength);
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

void test_multi_projection_switch() {
    core::ExecutionContext execution({core::BackendType::Cpu, 0, 1});
    core::BackendWeightStore store(execution.backend(), execution.backend_type(), "test.lora", 1 << 20);
    auto * weight = store.make_f32(core::TensorShape::from_dims({2, 2}), {1, 0, 0, 1}).tensor;
    auto * input = store.make_f32(core::TensorShape::from_dims({1, 2}), {2, 3}).tensor;
    engine::assets::WeightAdapter pending;
    int loads = 0;
    LoraRuntime runtime(execution.backend(), {{}, "catalog", 4}, [&](const auto &, const auto &, float) {
        ++loads;
        return pending;
    });
    engine::assets::WeightAdapter adapter;
    adapter.updates["a"].factors = engine::assets::LowRankWeightUpdate{{1, 0}, {2, 0}, 1, 2, 2};
    adapter.updates["b"].factors = engine::assets::LowRankWeightUpdate{{0, 1}, {0, 3}, 1, 2, 2};
    LoraRuntime fixed(execution.backend(), {"fixed", {}, 4}, [&](const auto &, const auto &, float) {
        return adapter;
    });
    const auto absent = fixed.bind(store, "unused", weight);
    const auto fixed_a = fixed.bind(store, "a", weight);
    fixed.bind(store, "b", weight);
    const auto first = runtime.bind(store, "a", weight, 1);
    const auto second = runtime.bind(store, "b", weight, 4);
    store.upload();
    runtime.finish_binding();
    fixed.finish_binding();
    fixed.select("");
    bool fixed_rejected = false;
    try {
        fixed.select("other");
    } catch (const std::runtime_error &) {
        fixed_rejected = true;
    }
    require(fixed_rejected, "fixed session accepted a switch");

    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init({1 << 20, nullptr, true}), ggml_free);
    require(ctx != nullptr, "graph context allocation failed");
    engine::runtime::LoraProjection disabled;
    auto * base = ggml_mul_mat(ctx.get(), weight, input);
    auto * fixed_output = fixed_a.apply(ctx.get(), input, base);
    ggml_set_output(fixed_output);
    auto * plain = disabled.apply(ctx.get(), input, base);
    require(plain == base && absent.apply(ctx.get(), input, base) == base, "unbound projection changed output");
    require(plain->op == GGML_OP_MUL_MAT && plain->src[0] == weight && plain->src[1] == input,
            "disabled projection added graph operations");
    auto * output = ggml_add(ctx.get(), first.apply(ctx.get(), input, base), second.apply(ctx.get(), input, base));
    ggml_set_output(output);
    auto * graph = ggml_new_graph_custom(ctx.get(), 32, false);
    ggml_build_forward_expand(graph, fixed_output);
    ggml_build_forward_expand(graph, output);
    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> allocator(
        ggml_gallocr_new(ggml_backend_get_default_buffer_type(execution.backend())), ggml_gallocr_free);
    require(ggml_gallocr_alloc_graph(allocator.get(), graph), "graph allocation failed");
    const auto run = [&] {
        require(ggml_backend_graph_compute(execution.backend(), graph) == GGML_STATUS_SUCCESS, "projection failed");
        return core::read_tensor_f32(output);
    };
    pending = adapter;
    runtime.select("both");
    runtime.select("both");
    require(loads == 1, "repeated adapter ID reloaded weights");
    const std::vector<float> expected = {8, 15};
    require(run() == expected, "incorrect canonical low-rank factors");
    require(core::read_tensor_f32(fixed_output) == std::vector<float>({6, 3}), "fixed adapter was not applied");
    auto sparse = adapter;
    sparse.updates.erase("b");
    pending = sparse;
    runtime.select("first");
    require(run() == std::vector<float>({8, 6}), "omitted second target stayed active");
    sparse = adapter;
    sparse.updates.erase("a");
    sparse.updates.at("b").factors = engine::assets::LowRankWeightUpdate{{1, 0, 0, 1}, {1, 0, 0, 1}, 2, 2, 2};
    pending = sparse;
    runtime.select("second");
    require(run() == std::vector<float>({6, 9}), "disjoint target switch retained the first projection");
    pending = adapter;
    runtime.select("both");
    const auto reject = [&](engine::assets::WeightAdapter invalid) {
        try {
            pending = std::move(invalid);
            runtime.select("invalid");
        } catch (const std::runtime_error &) {
            const int before = loads;
            runtime.select("both");
            require(loads == before, "failed activation lost the active adapter ID");
            require(run() == expected, "failed activation changed a live graph");
            return;
        }
        throw std::runtime_error("accepted unsupported runtime adapter");
    };
    auto invalid = sparse;
    invalid.updates["a"] = sparse.updates.at("b");
    reject(invalid);
    invalid = sparse;
    invalid.updates.at("b").merge_mode = engine::assets::WeightMergeMode::RoundedBF16Delta;
    reject(invalid);
    invalid.updates.at("b").merge_mode = engine::assets::WeightMergeMode::RankWiseF32;
    reject(invalid);
    invalid = sparse;
    invalid.replacements["a"] = {{2, 2}, {1, 2, 3, 4}};
    reject(invalid);
    invalid = sparse;
    invalid.updates["unknown"] = sparse.updates.at("b");
    reject(invalid);
    adapter.updates["a"].scale = 0;
    adapter.updates["b"].factors = engine::assets::KroneckerWeightUpdate{};
    bool rejected = false;
    try {
        pending = adapter;
        runtime.select("invalid");
    } catch (const std::runtime_error &) {
        rejected = true;
    }
    require(rejected && run() == expected, "invalid second projection partially replaced the first");
    runtime.select("");
    require(run() == std::vector<float>({4, 6}), "clear retained an adapter contribution");
}

void test_projection_switch() {
    TemporaryDirectory root;
    core::ExecutionContext execution({core::BackendType::Cpu, 0, 1});
    core::BackendWeightStore store(execution.backend(), execution.backend_type(), "test.drama3.lora", 1 << 20);
    auto * weight = store.make_f32(core::TensorShape::from_dims({4, 3}), {1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1}).tensor;
    auto * input = store.make_f32(core::TensorShape::from_dims({1, 3}), {2, -1, 3}).tensor;
    float strength = 1.0F;
    LoraRuntime runtime(execution.backend(), {{}, root.path, 2, 1.0F, true},
        [&](const auto & folder, const std::string & key, float) {
            if (key == "standalone") return read_tower_lora(folder / key, {}, strength);
            return read_tower_lora(folder, key.substr(0, 64), strength);
        });
    auto projection = runtime.bind(store, "proj", weight, 2);
    store.upload();
    runtime.finish_binding();

    // Build once: changing the adapter must leave the captured buffers usable.
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init({1 << 20, nullptr, true}), ggml_free);
    require(ctx != nullptr, "graph context allocation failed");
    auto * output = projection.apply(ctx.get(), input, ggml_mul_mat(ctx.get(), weight, input));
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
    const auto adapter = read_tower_lora(root.path, id, 1.0F);
    require(adapter.updates.size() == 1, "missing adapter projection");
    require(run() == base, "prepare changed the live projection");
    runtime.select(id);
    require(run() == adapted, "incorrect LoRA transpose or alpha/rank scaling");

    const auto reject = [&](const std::string & key, const std::string & message) {
        bool rejected = false;
        try {
            runtime.select(key);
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
    strength = 0.5F;
    runtime.select(id + "-half");
    require(run() == half, "incorrect strength for an indexed adapter");

    const auto smaller = write_adapter(root.path, 1, {
        {"proj.lora_a", "F32", {3, 1}, bytes({1, 1, 0})},
        {"proj.lora_b", "F32", {1, 4}, bytes({2, 0, -1, 1})},
    });
    strength = 1.0F;
    runtime.select(smaller);
    require(run() == std::vector<float>({8, -1, 0, 7}), "rank-one replacement retained a stale rank column");
    strength = 0.0F;
    runtime.select(id);
    require(run() == base, "zero strength retained the previous contribution");

    // A standalone directory has no digest in its name.
    const auto directory = root.path / "standalone";
    fs::copy(root.path / id, directory, fs::copy_options::recursive);
    strength = 0.5F;
    auto direct = read_tower_lora(directory, {}, strength);
    require(std::get<engine::assets::LowRankWeightUpdate>(direct.updates.at("proj").factors).r == 2,
            "wrong rank for a standalone adapter");
    runtime.select("standalone");
    require(run() == half, "standalone and indexed adapters differ at the same strength");

    runtime.select("");
    require(run() == base, "empty adapter did not restore the base projection");
}

}  // namespace

int main() {
    try {
        test_adapter_integrity();
        test_projection_switch();
        test_multi_projection_switch();
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "Drama 3 LoRA test failed: " << error.what() << '\n';
        return 1;
    }
}
