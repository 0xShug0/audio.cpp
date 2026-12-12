#pragma once

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/backend.h"
#include "engine/community_models/audio8_tts/assets.h"
#include "engine/community_models/audio8_tts/types.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace engine::models::audio8_tts {

class Audio8TtsDualARRuntime {
public:
    Audio8TtsDualARRuntime(
        std::shared_ptr<const Audio8TtsAssets> assets,
        core::BackendConfig backend,
        int threads,
        size_t graph_arena_bytes,
        size_t weight_context_bytes,
        assets::TensorStorageType weight_storage_type);
    ~Audio8TtsDualARRuntime();

    Audio8TtsCodes generate(const Audio8TtsPrompt & prompt, const Audio8TtsGenerationOptions & options);
    // Starts a new segment and replaces any pending generation.
    void begin_generation(const Audio8TtsPrompt & prompt, const Audio8TtsGenerationOptions & options);
    // Pulls one codec frame in codebook order, or nullopt after EOS, the token limit, or reset.
    std::optional<std::vector<int32_t>> next_frame();
    void reset_generation();
    void release_runtime_graphs();

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine::models::audio8_tts
