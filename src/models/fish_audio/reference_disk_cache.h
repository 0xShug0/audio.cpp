#pragma once

#include "engine/framework/codecs/fish_dac_codec_runtime.h"
#include "engine/framework/io/disk_cache.h"
#include "engine/framework/runtime/session.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>

namespace engine::models::fish_audio {

// Reference codes that survive a restart. The key is a SHA-256 of an identity string (the build, the codec
// weights, the backend device and the encoder options) and the reference waveform, so a changed build, checkpoint
// or option misses instead of returning codes the current encoder would not produce. Optional: a failed read or
// write warns once and the caller encodes as it would without the cache.
class FishReferenceDiskCache {
public:
    FishReferenceDiskCache(std::filesystem::path directory, std::string identity, int64_t codebooks);

    std::optional<engine::codecs::FishDacCodes> find(const runtime::AudioBuffer & audio);
    void store(const runtime::AudioBuffer & audio, const engine::codecs::FishDacCodes & codes);

    // A hash of the running binary, so a rebuilt or modified build never reuses another build's entries; empty
    // when the binary cannot be read.
    static std::string build_id();

private:
    std::string key(const runtime::AudioBuffer & audio) const;

    engine::io::DiskCache cache_;
    std::string identity_;
    int64_t codebooks_ = 0;
    bool read_warned_ = false;
    bool write_warned_ = false;
};

}  // namespace engine::models::fish_audio
