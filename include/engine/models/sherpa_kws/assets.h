#pragma once

#include "engine/framework/modules/speech_encoders/zipformer_encoder_runtime.h"

#include "engine/framework/assets/resource_bundle.h"
#include "engine/framework/assets/tensor_source.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace engine::models::sherpa_kws {

struct SherpaKwsConfig {
    modules::ZipformerEncoderConfig encoder;
    std::string family = "sherpa_kws";
    std::string model_type = "zipformer2";
    std::string variant = "sherpa-onnx-streaming-kws";
    std::string language = "auto";
    int64_t sample_rate = 16000;
    int64_t feature_dim = 80;
    int64_t subsampling_factor = 4;
    int64_t vocab_size = 0;
    int64_t context_size = 2;
    int64_t blank_id = 0;
    int64_t unk_id = 2;
    int64_t decoder_dim = 512;
};

struct SherpaKwsAssets {
    SherpaKwsConfig config;
    assets::ResourceBundle resources;
    std::shared_ptr<const assets::TensorSource> weights;
    std::vector<std::string> tokens;
};

std::shared_ptr<const SherpaKwsAssets> load_sherpa_kws_assets(
    const std::filesystem::path & model_path);

}  // namespace engine::models::sherpa_kws
