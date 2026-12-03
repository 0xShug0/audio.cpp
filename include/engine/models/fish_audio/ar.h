#pragma once

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/backend.h"
#include "engine/models/fish_audio/assets.h"
#include "engine/models/fish_audio/types.h"

#include <cstddef>
#include <functional>
#include <memory>
#include <vector>

namespace engine::models::fish_audio {

class FishAudioDualARRuntime {
public:
    // Largest native batch; batches run at 2 or kMaxBatch lanes.
    static constexpr int64_t kMaxBatch = 4;

    FishAudioDualARRuntime(
        std::shared_ptr<const FishAudioAssets> assets,
        core::BackendConfig backend,
        int threads,
        size_t graph_arena_bytes,
        size_t weight_context_bytes,
        assets::TensorStorageType weight_storage_type);
    ~FishAudioDualARRuntime();

    engine::codecs::FishDacCodes generate(
        const FishAudioPrompt & prompt,
        const FishAudioGenerationOptions & options,
        const std::function<void(const std::vector<int32_t> &)> & on_frame = {});
    void release_runtime_graphs();

    // Whether generate_batch() can run requests with these options: CUDA or HIP with the device fast-AR sampler,
    // and a top_k it supports.
    bool supports_batch(const FishAudioGenerationOptions & options) const;
    // 2 to kMaxBatch prompts generated together, one KV lane each. on_done(index, codes) is called as each one ends
    // (im_end or its max_new_tokens), so shorter prompts are reported first; the result holds every prompt's codes.
    std::vector<engine::codecs::FishDacCodes> generate_batch(
        const std::vector<FishAudioPrompt> & prompts,
        const std::vector<FishAudioGenerationOptions> & options,
        const std::function<void(size_t, const engine::codecs::FishDacCodes &)> & on_done = {});

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine::models::fish_audio
