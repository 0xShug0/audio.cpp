#pragma once

#include "engine/community_models/musicgen/assets.h"
#include "engine/framework/runtime/model.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace engine::community_models::musicgen {

struct GenerationOptions {
    float duration_sec = 10;
    float guidance_scale = 3.0f;
    float temperature = 1.0f;
    int64_t top_k = 250;
    uint64_t seed = 42;
};

// Parity-probe output: the combined (post-CFG) logits of the first prediction,
// [n_q][card]. This is the smallest signal two implementations can disagree on;
// waveform comparisons alone cannot distinguish rounding from a logic error.
struct GenerationInfo {
    std::vector<float> first_logits;
};

class MusicGenPipeline {
public:
    MusicGenPipeline(std::shared_ptr<const MusicGenAssets> assets,
                     core::ExecutionContext & execution,
                     assets::TensorStorageType storage);
    ~MusicGenPipeline();
    runtime::AudioBuffer generate(const std::string & prompt, const GenerationOptions & options);
    runtime::AudioBuffer generate(const std::string & prompt, const GenerationOptions & options,
                                  GenerationInfo & info);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

std::shared_ptr<runtime::IVoiceModelLoader> make_musicgen_loader();

} // namespace engine::community_models::musicgen
