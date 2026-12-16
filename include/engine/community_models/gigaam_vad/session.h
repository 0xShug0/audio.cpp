#pragma once

#include "engine/framework/runtime/model.h"

namespace engine::community_models::gigaam_vad {

std::shared_ptr<runtime::IVoiceModelLoader> make_gigaam_vad_loader();

}  // namespace engine::community_models::gigaam_vad
