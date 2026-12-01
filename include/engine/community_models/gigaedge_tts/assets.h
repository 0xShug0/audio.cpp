#pragma once

#include "engine/framework/assets/resource_bundle.h"
#include "engine/framework/assets/tensor_source.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace engine::models::gigaedge_tts {

// The constants of the voice: voice.json of the model part as it is (the names of the fields are those of the file).
struct GigaEdgeVoiceConfig {
    std::u32string alphabet;               // supported_characters; the id of a symbol is its index, id 0 the blank
    std::vector<int64_t> embedding_dims;   // per prosody feature: labels 0..n-1 are values, n is "no value"
    std::vector<std::pair<size_t, int64_t>> forced_labels;
    std::vector<std::pair<size_t, int64_t>> question_labels;
    std::vector<std::string> feature_names;
    bool use_question_rules = false;
    bool blank_intersperse = true;
    float pause_threshold = 0.7F;
    float length_scale = 1.0F;
    float noise_scale = 0.0F;
    float noise_scale_w = 0.0F;
    float gain_db = 0.0F;
    int64_t sample_rate = 24000;
    int64_t speakers = 0;
    int64_t num_frames = 32;      // the decoder window of the streaming synthesis, in frames
    int64_t flow_overlap = 23;    // the right context of a flow window
    int64_t decoder_overlap = 13; // the overlap of two decoder windows
};

struct GigaEdgeTtsAssets {
    assets::ResourceBundle resources;
    std::shared_ptr<const assets::TensorSource> weights;
    GigaEdgeVoiceConfig voice;
    std::string voice_json;
    std::string bert_vocab;
    std::string question_rules; // empty without the file
    std::vector<std::pair<std::string, int64_t>> voices; // name -> speaker row
    std::string default_voice;
};

std::shared_ptr<const GigaEdgeTtsAssets> load_gigaedge_tts_assets(const std::filesystem::path & model_path);

GigaEdgeVoiceConfig parse_gigaedge_voice_config(const std::string & json);

}  // namespace engine::models::gigaedge_tts
