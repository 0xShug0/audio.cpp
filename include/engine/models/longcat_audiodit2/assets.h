#pragma once
#include "engine/framework/assets/resource_bundle.h"
#include "engine/framework/codecs/oobleck_audio_vae_runtime.h"
#include "engine/framework/modules/text_encoders/t5_base_encoder.h"
#include <memory>
namespace engine::models::longcat_audiodit2 {
struct Assets {
    assets::ResourceBundle resources;
    std::shared_ptr<const assets::TensorSource> weights;
    io::json::Value config;
    modules::T5BaseEncoderConfig text;
    codecs::OobleckAudioVaeConfig vae;
    codecs::OobleckAudioVaeRuntimeOptions vae_options;
    int64_t hidden = 0, layers = 0, heads = 0, intermediate = 0, latent = 0;
    int64_t text_width = 0, time_width = 256, hop = 0, steps = 0;
    int sample_rate = 0;
    double max_duration = 0;
};
std::shared_ptr<const Assets> load_assets(const std::filesystem::path &path);
} // namespace engine::models::longcat_audiodit2
