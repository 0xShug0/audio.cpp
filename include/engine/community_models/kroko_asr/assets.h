#pragma once

#include "engine/framework/modules/speech_encoders/zipformer_encoder_runtime.h"

#include "engine/framework/decoders/hotword_decoder.h"
#include "engine/framework/assets/resource_bundle.h"
#include "engine/framework/assets/tensor_source.h"

#include <cstdint>
#include <optional>
#include <memory>
#include <string>
#include <vector>

namespace engine::models::kroko_asr {

struct KrokoASRConfig {
    modules::ZipformerEncoderConfig encoder;
    std::string model_type = "zipformer2";
    std::string variant = "Kroko-Community-Streaming";
    std::string language = "auto";
    int64_t sample_rate = 16000;
    int64_t feature_dim = 80;
    int64_t subsampling_factor = 4;
    int64_t vocab_size = 0;
    int64_t context_size = 2;
    int64_t blank_id = 0;
    int64_t unk_id = 2;
};

struct KrokoASRAssets {
    KrokoASRConfig config;
    assets::ResourceBundle resources;
    std::shared_ptr<const assets::TensorSource> weights;
    std::vector<std::string> tokens;
    std::optional<decoders::HotwordDecoder> hotwords;
};

std::shared_ptr<const KrokoASRAssets> load_kroko_asr_assets(
    const std::filesystem::path & model_path);

}  // namespace engine::models::kroko_asr
