#pragma once

#include "engine/framework/runtime/model.h"

namespace engine::community_models::fish_realtime {

std::shared_ptr<runtime::IVoiceModelLoader> make_fish_atd_loader();
std::shared_ptr<runtime::IVoiceModelLoader> make_fish_realtime_loader();

}  // namespace engine::community_models::fish_realtime
