#pragma once

#include "engine/framework/modules/speech_encoders/wav2vec2_bert_encoder.h"

namespace engine::community_models::mt_sidon {

core::TensorValue build_blocked_attention(
    core::ModuleBuildContext & ctx, const modules::Wav2Vec2BertShiftedAttention & input);

} // namespace engine::community_models::mt_sidon
