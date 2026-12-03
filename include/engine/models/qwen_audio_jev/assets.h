#pragma once

#include "engine/models/qwen_audio_jev/pipeline.h"
#include "engine/framework/assets/resource_bundle.h"
#include "engine/framework/tokenizers/llama_bpe.h"

namespace engine::models::qwen_audio_jev {

struct Assets {
    assets::ResourceBundle resources;
    ModelConfig config;
    std::shared_ptr<tokenizers::LlamaBpeTokenizer> tokenizer;
};

std::shared_ptr<Assets> load_assets(const std::filesystem::path & path);

}  // namespace engine::models::qwen_audio_jev
