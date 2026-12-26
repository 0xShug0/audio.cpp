#pragma once

#include "engine/framework/runtime/model.h"

namespace engine::community_models::mesm_tts {

std::shared_ptr<runtime::IVoiceModelLoader> make_mesm_tts_loader();

}  // namespace engine::community_models::mesm_tts