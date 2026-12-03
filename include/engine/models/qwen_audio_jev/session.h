#pragma once

#include "engine/framework/runtime/model.h"

namespace engine::models::qwen_audio_jev {

std::shared_ptr<runtime::IVoiceModelLoader> make_qwen_audio_jev_loader();

}  // namespace engine::models::qwen_audio_jev
