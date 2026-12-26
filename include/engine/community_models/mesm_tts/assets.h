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
    // Per-voice output post-processing. Phonon packages embed it in the runtime
    // sidecar; Heart packages predate the field and leave the defaults, so the
    // session applies nothing extra and Heart audio is unchanged.
    bool phonon = false;    // the variant family (marker-detected)
    float gain_db = 0.0F;   // applied before the soft-knee level rule
    bool has_join = false;  // the sidecar defines a join rule (the session defers it)
    double gap_scale = 1.0;
    double lead_keep_s = 0.0;
};

std::shared_ptr<const ModelAssets> load_assets(const std::filesystem::path & path);

// Map a phoneme string through the model vocabulary: drop characters outside the
// vocabulary, 0 at both ends, capped at max_ids. Mirrors the reference tokenizer.
std::vector<int32_t> phoneme_ids(const std::string & phonemes, const ModelAssets & assets);

}  // namespace engine::community_models::mesm_tts