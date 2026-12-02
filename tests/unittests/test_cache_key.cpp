#include "engine/framework/io/cache_key.h"
#include "engine/framework/debug/trace.h"
#include "test_assert.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>

namespace fs = std::filesystem;
using engine::test::require;

namespace {

struct TemporaryDirectory {
    fs::path path = fs::temp_directory_path() /
        ("audiocpp-cache-key-test-" + std::to_string(std::random_device{}()));
    TemporaryDirectory() { require(fs::create_directory(path), "create test directory"); }
    ~TemporaryDirectory() { std::error_code error; fs::remove_all(path, error); }
};

} // namespace

int main(int argc, char ** argv) try {
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--log") engine::debug::configure_logging({true, std::nullopt});
    }
    const auto started = std::chrono::steady_clock::now();
    engine::io::Sha256 empty;
    require(empty.hex() == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "SHA-256 empty input");
    engine::io::Sha256 abc;
    abc.update("a");
    abc.update("bc");
    require(abc.hex() == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        "SHA-256 incremental known answer");
    engine::io::Sha256 blocks;
    const std::string thousand(1000, 'a');
    for (int i = 0; i < 1000; ++i) blocks.update(thousand);
    require(blocks.hex() == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0",
        "SHA-256 multi-block known answer");

    engine::io::Sha256 first, second;
    engine::io::cache_key_field(first, "a");
    engine::io::cache_key_field(first, "bc");
    engine::io::cache_key_field(second, "ab");
    engine::io::cache_key_field(second, "c");
    require(first.hex() != second.hex(), "key fields are length delimited");

    TemporaryDirectory directory;
    const auto path = directory.path / "checkpoint";
    std::ofstream(path, std::ios::binary) << "AAAA";
    const auto original_time = fs::last_write_time(path);
    engine::io::Sha256 original, unchanged;
    engine::io::cache_file_identity(original, path);
    engine::io::cache_file_identity(unchanged, path);
    require(original.hex() == unchanged.hex(), "unchanged file identity is stable");

    const auto replacement = directory.path / "replacement";
    std::ofstream(replacement, std::ios::binary) << "BBBB";
    fs::last_write_time(replacement, original_time);
    fs::remove(path);
    fs::rename(replacement, path);
    require(fs::file_size(path) == 4 && fs::last_write_time(path) == original_time,
        "replacement preserves size and modification time");
    engine::io::Sha256 replaced;
    engine::io::cache_file_identity(replaced, path);
    require(replaced.hex() != original.hex(), "file identity detects replacement despite preserved mtime");

    bool missing_failed = false;
    try {
        engine::io::Sha256 missing;
        engine::io::cache_file_identity(missing, directory.path / "missing");
    } catch (const fs::filesystem_error &) {
        missing_failed = true;
    }
    require(missing_failed, "missing files are reported to the caller");
    const auto build_id = engine::io::module_build_id();
    require(build_id.size() == 64 && build_id.find_first_not_of("0123456789abcdef") == std::string::npos,
        "linked module has a SHA-256 identity");
    require(engine::io::module_build_id() == build_id, "module identity remains stable");
    engine::debug::timing_log_scalar("session.wall_ms",
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count());
    std::cout << "cache_key_test passed\n";
    return 0;
} catch (const std::exception & error) {
    std::cerr << error.what() << '\n';
    return 1;
}
