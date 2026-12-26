// Synthetic expert banks exercise both CPU slots and opaque backend uploads.
#include "test_assert.h"
#include "../../src/framework/moe_engine/apple_expert_reader.h"
#include "../../src/framework/moe_engine/moe_engine_internal.h"

#include <gguf.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <vector>

namespace {
namespace core = engine::core;
namespace moe = engine::moe;
namespace detail = engine::moe::detail;
using engine::test::require;

struct FixtureDirectory {
    std::filesystem::path path = std::filesystem::temp_directory_path() /
        ("audiocpp_pread_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    FixtureDirectory() { require(std::filesystem::create_directory(path), "could not create fixture directory"); }
    ~FixtureDirectory() { std::error_code ec; std::filesystem::remove_all(path, ec); }
};

const std::vector<std::string> names{"up", "gate", "down"};

void write_banks(const std::filesystem::path & path, ggml_type type) {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> tensors(ggml_init({4u << 20, nullptr, false}), ggml_free);
    std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(gguf_init_empty(), gguf_free);
    for (size_t p = 0; p < names.size(); ++p) {
        // Exercise different strides and offsets without needing a trained checkpoint.
        auto * tensor = ggml_new_tensor_3d(tensors.get(), type, 256, 8 + p, 12);
        ggml_set_name(tensor, names[p].c_str());
        auto * data = static_cast<uint8_t *>(tensor->data);
        for (size_t i = 0; i < ggml_nbytes(tensor); ++i)
            data[i] = static_cast<uint8_t>((17 * i + 13 * p + i / tensor->nb[2]) % 251);
        gguf_add_tensor(gguf.get(), tensor);
    }
    require(gguf_write_to_file(gguf.get(), path.string().c_str(), false), "could not write expert banks");
}

// Exercise an actual short pread followed by EOF, independently of the
// storage-level file size check, then reuse the same descriptor.
void check_pread_short_read(size_t readers) {
    FixtureDirectory directory;
    const auto path = directory.path / "short.bin";
    std::ofstream(path, std::ios::binary).write("abcde", 5);
    detail::AppleExpertReader reader(path);
    std::byte bytes[6]{};
    const std::vector<detail::AppleExpertReader::Range> ranges{
        {bytes, 0, 2}, {bytes + 2, 2, 2}, {bytes + 4, 4, 2}};
    bool failed = false;
    try { reader.read(ranges, readers); }
    catch (const std::system_error & e) { failed = e.code().value() == EIO; }
    require(failed, "short positional read did not report EOF");
    std::ofstream(path, std::ios::binary | std::ios::app).put('f');
    reader.read(ranges, readers);
    require(std::memcmp(bytes, "abcdef", 6) == 0, "short read corrupted a subsequent batch");
}

void check_pread_staging(core::ExecutionContext & execution, const std::filesystem::path & path, size_t readers) {
    FixtureDirectory directory;
    const auto copy = directory.path / "pread.gguf";
    std::filesystem::copy_file(path, copy);
    const auto policy = moe::prepare_policy({});
    const auto backend = execution.backend();
    detail::ExpertStorage baseline(path, false, 1, backend, policy.eviction);
    detail::ExpertStorage store(copy, false, readers, backend, policy.eviction, 0, true);
    const auto original = baseline.add_group(names, backend, 4);
    const auto group = store.add_group(names, backend, 4);
    const auto check = [&](const std::vector<int32_t> & ids, size_t loads, size_t hits) {
        const auto before = store.statistics();
        require(store.stage(group, ids) == baseline.stage(original, ids) &&
            store.cached_experts(group) == baseline.cached_experts(original), "pread changed expert slot assignments");
        const auto after = store.statistics();
        require(after.expert_loads == before.expert_loads + loads && after.cache_hits == before.cache_hits + hits &&
            after.bytes_read == before.bytes_read + loads * store.expert_bytes(group), "pread cache accounting mismatch");
        for (size_t p = 0; p < names.size(); ++p) {
            const auto * expected = baseline.tensor(original, p).tensor;
            const auto * actual = store.tensor(group, p).tensor;
            std::vector<std::byte> a(ggml_nbytes(expected)), b(ggml_nbytes(actual));
            ggml_backend_tensor_get(expected, a.data(), 0, a.size());
            ggml_backend_tensor_get(actual, b.data(), 0, b.size());
            require(a == b, "pread changed native expert projection bytes");
        }
    };
    check({2, 0, 2, 1}, 3, 0);
    check({1, 2, 0, 2}, 0, 3);
    check({3, 1}, 1, 1);
    check({7, 6, 4, 5}, 4, 0);

    // Keep the same file open across the truncation and retry. Only expert 5 can be evicted.
    std::ifstream source(path, std::ios::binary);
    char last;
    require(bool(source.seekg(-1, std::ios::end).get(last)), "cannot read the GGUF fixture's final byte");
    std::filesystem::resize_file(copy, std::filesystem::file_size(copy) - 1);
    const auto before = store.statistics();
    bool failed = false;
    try { store.stage(group, {7, 6, 4, 11}); }
    catch (const std::runtime_error &) { failed = true; }
    auto expected = baseline.cached_experts(original);
    std::replace(expected.begin(), expected.end(), int32_t{5}, int32_t{-1});
    require(failed && store.cached_experts(group) == expected && store.statistics().expert_loads == before.expert_loads,
        "failed pread published a slot or lost a protected hit");
    {
        std::ofstream restore(copy, std::ios::binary | std::ios::app);
        require(bool(restore.put(last).flush()), "cannot restore the truncated GGUF fixture");
    }
    check({7, 6, 4, 11}, 1, 3);
    check({2, 0, 2, 1}, 3, 0);
}

} // namespace

int main(int argc, char ** argv) {
    try {
        core::BackendConfig config;
        if (argc > 1 && std::string(argv[1]) == "metal") config.type = core::BackendType::Metal;
        core::ExecutionContext execution(config);
        for (size_t readers : {1, 4}) {
            check_pread_short_read(readers);
            for (auto type : {GGML_TYPE_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K}) {
                FixtureDirectory directory;
                const auto path = directory.path / "fixture.gguf";
                write_banks(path, type);
                check_pread_staging(execution, path, readers);
            }
        }
        std::cout << "apple_expert_reader: PASS\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
