#pragma once

#include "engine/framework/assets/resource_bundle.h"
#include "engine/framework/modules/speech_encoders/qwen3_audio_encoder_runtime.h"
#include "engine/framework/modules/transformers/qwen35_decoder_runtime.h"

namespace engine::community_models::fish_realtime {

struct Package {
    assets::ResourceBundle resources;
    modules::Qwen3AudioEncoderConfig audio;
    modules::Qwen35DecoderConfig text;
};

std::shared_ptr<const Package> load_package(const std::filesystem::path & path, const std::string & family);
modules::Qwen3AudioFeatures log_mel(const std::vector<float> & samples);

modules::Qwen3AudioEncoderRuntime make_encoder(const Package & package, core::ExecutionContext & execution);

}  // namespace engine::community_models::fish_realtime
