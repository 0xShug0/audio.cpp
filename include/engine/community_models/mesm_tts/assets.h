#pragma once
#include "engine/framework/assets/resource_bundle.h"

#include <cstdint>
#include <map>
#include <vector>

namespace engine::community_models::mesm_tts {

// A mesm-tts GGUF package: weights plus the tokenizer vocabulary the phonemizer
// targets (the 178-symbol misaki English map shared with Paradee v1.1).
struct ModelAssets {
    assets::ResourceBundle resources;
    std::shared_ptr<const assets::TensorSource> weights;
    std::map<char32_t, int32_t> vocabulary;
    int64_t sample_rate = 24000;
    int64_t max_ids = 512;
};

std::shared_ptr<const ModelAssets> load_assets(const std::filesystem::path & path);

// Map a phoneme string through the model vocabulary: drop characters outside the
// vocabulary, 0 at both ends, capped at max_ids. Mirrors the reference tokenizer.
std::vector<int32_t> phoneme_ids(const std::string & phonemes, const ModelAssets & assets);

}  // namespace engine::community_models::mesm_tts