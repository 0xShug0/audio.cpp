#pragma once

#include "engine/framework/codecs/qwen3_audio_tokenizer_runtime.h"

namespace engine::community_models::libra_tts {

struct CodecAssets {
    std::shared_ptr<const assets::TensorSource> source;
    codecs::Qwen3AudioTokenizerDecoderConfig config;
};

CodecAssets bind_codec(
    std::shared_ptr<const assets::TensorSource> source, const io::json::Value & config);

}
