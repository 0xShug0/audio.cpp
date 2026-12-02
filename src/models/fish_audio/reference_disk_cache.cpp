// Runtime targets define _POSIX_C_SOURCE for libyaml. On macOS that hides Dl_info unless Darwin extensions stay on.
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE
#endif

#include "reference_disk_cache.h"

#include "../../community_models/fish_drama3/sha256.h"
#include "engine/framework/debug/trace.h"

#include <cstring>
#include <fstream>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace engine::models::fish_audio {
namespace {

using engine::models::fish_drama3::Sha256;

constexpr size_t kMaxEntries = 64;
constexpr uint64_t kMaxBytes = 1024 * 1024;
constexpr int64_t kMaxFrames = 4096;

// Length-delimit each field before hashing so adjacent fields cannot run together.
void hash_field(Sha256 & hash, std::string_view field) {
    const auto size = static_cast<uint64_t>(field.size());
    hash.update({reinterpret_cast<const char *>(&size), sizeof(size)});
    hash.update(field);
}

std::filesystem::path build_module_path() {
#ifdef _WIN32
    HMODULE module = nullptr;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            reinterpret_cast<LPCWSTR>(&build_module_path), &module)) return {};
    std::wstring path(32768, L'\0');
    const auto size = GetModuleFileNameW(module, path.data(), static_cast<DWORD>(path.size()));
    if (size == 0 || size >= path.size()) return {};
    path.resize(size);
    return path;
#else
    Dl_info module{};
    if (!dladdr(reinterpret_cast<const void *>(&build_module_path), &module) || !module.dli_fname) return {};
    return module.dli_fname;
#endif
}

}  // namespace

FishReferenceDiskCache::FishReferenceDiskCache(std::filesystem::path directory, std::string identity, int64_t codebooks)
    : cache_(io::DiskCacheConfig{std::move(directory) / "fish_audio-reference", kMaxEntries, kMaxBytes}),
      identity_(std::move(identity)),
      codebooks_(codebooks) {}

std::string FishReferenceDiskCache::build_id() {
    static const auto id = []() -> std::string {
        std::ifstream input(build_module_path(), std::ios::binary);
        if (!input) return {};
        Sha256 hash;
        std::vector<char> block(256 * 1024);
        while (input.read(block.data(), block.size()) || input.gcount() > 0) {
            hash.update({block.data(), static_cast<size_t>(input.gcount())});
        }
        return input.eof() && !input.bad() ? hash.hex() : std::string{};
    }();
    return id;
}

std::string FishReferenceDiskCache::key(const runtime::AudioBuffer & audio) const {
    Sha256 hash;
    hash_field(hash, identity_);
    hash_field(hash, std::to_string(audio.sample_rate));
    hash_field(hash, std::to_string(audio.channels));
    hash_field(hash, {reinterpret_cast<const char *>(audio.samples.data()), audio.samples.size() * sizeof(float)});
    return "fish_audio/reference/v1/" + hash.hex();
}

std::optional<engine::codecs::FishDacCodes> FishReferenceDiskCache::find(const runtime::AudioBuffer & audio) {
    if (audio.samples.empty()) return std::nullopt;
    try {
        const auto payload = cache_.get(key(audio));
        if (!payload) return std::nullopt;
        // The frame count precedes the codebook-major int32 grid.
        uint64_t frames = 0;
        if (payload->size() < sizeof(frames)) return std::nullopt;
        std::memcpy(&frames, payload->data(), sizeof(frames));
        if (frames == 0 || frames > static_cast<uint64_t>(kMaxFrames) ||
            payload->size() != sizeof(frames) + frames * static_cast<uint64_t>(codebooks_) * sizeof(int32_t)) {
            return std::nullopt;
        }
        std::vector<int32_t> codes(static_cast<size_t>(frames * static_cast<uint64_t>(codebooks_)));
        std::memcpy(codes.data(), payload->data() + sizeof(frames), codes.size() * sizeof(int32_t));
        for (const int32_t code : codes) {
            if (code < 0) return std::nullopt;
        }
        return engine::codecs::FishDacCodes{std::move(codes), codebooks_, static_cast<int64_t>(frames)};
    } catch (const std::exception & error) {
        if (!read_warned_) {
            read_warned_ = true;
            debug::log_message(debug::LogLevel::Warning, "fish_audio.reference_cache",
                "Cache read failed, encoding the reference: " + std::string(error.what()));
        }
        return std::nullopt;
    }
}

void FishReferenceDiskCache::store(const runtime::AudioBuffer & audio, const engine::codecs::FishDacCodes & codes) {
    if (audio.samples.empty() || codes.codebooks != codebooks_ || codes.frames <= 0 || codes.frames > kMaxFrames ||
        codes.codes.size() != static_cast<size_t>(codes.codebooks * codes.frames)) {
        return;
    }
    try {
        const auto frames = static_cast<uint64_t>(codes.frames);
        const auto bytes = codes.codes.size() * sizeof(int32_t);
        std::vector<std::byte> payload(sizeof(frames) + bytes);
        std::memcpy(payload.data(), &frames, sizeof(frames));
        std::memcpy(payload.data() + sizeof(frames), codes.codes.data(), bytes);
        cache_.put(key(audio), payload);
    } catch (const std::exception & error) {
        if (!write_warned_) {
            write_warned_ = true;
            debug::log_message(debug::LogLevel::Warning, "fish_audio.reference_cache",
                "Cache write failed, using the encoded reference: " + std::string(error.what()));
        }
    }
}

}  // namespace engine::models::fish_audio
