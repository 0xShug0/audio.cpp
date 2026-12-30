#pragma once

#include "engine/framework/runtime/model.h"

#include <memory>

namespace engine::community_models::pokka_tts {

std::shared_ptr<runtime::IVoiceModelLoader> make_pokka_tts_loader();

}  // namespace engine::community_models::pokka_tts
