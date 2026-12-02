#include "reference_disk_cache.h"

#include "engine/framework/debug/trace.h"
#include "engine/framework/io/cache_key.h"

#include <cstring>
#include <vector>

namespace engine::models::fish_audio {
namespace {

constexpr size_t kMaxEntries = 64;
constexpr uint64_t kMaxBytes = 1024 * 1024;
constexpr int64_t kMaxFrames = 4096;

}  // namespace

FishReferenceDiskCache::FishReferenceDiskCache(std::filesystem::path directory, std::string identity, int64_t codebooks)
    : cache_(io::DiskCacheConfig{std::move(directory) / "fish_audio-reference", kMaxEntries, kMaxBytes}),
      identity_(std::move(identity)),
      codebooks_(codebooks) {}

std::string FishReferenceDiskCache::key(const runtime::AudioBuffer & audio) const {
    io::Sha256 hash;
    io::cache_key_field(hash, identity_);
    io::cache_key_field(hash, std::to_string(audio.sample_rate));
    io::cache_key_field(hash, std::to_string(audio.channels));
    io::cache_key_field(hash, io::cache_bytes(audio.samples.data(), audio.samples.size()));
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
