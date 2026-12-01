#pragma once

#include "engine/framework/runtime/model.h"

#include <memory>

namespace engine::models::gigaedge_tts {

std::shared_ptr<runtime::IVoiceModelLoader> make_gigaedge_tts_loader();

}  // namespace engine::models::gigaedge_tts
