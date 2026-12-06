#pragma once

#include "engine/framework/runtime/model.h"

namespace engine::community_models::haru {

std::shared_ptr<runtime::IVoiceModelLoader> make_haru_loader();

}  // namespace engine::community_models::haru
