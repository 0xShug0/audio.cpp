#pragma once

#include "engine/framework/runtime/model.h"

namespace engine::community_models::speaker_encoders {

std::shared_ptr<runtime::IVoiceModelLoader> make_redimnet_loader();
std::shared_ptr<runtime::IVoiceModelLoader> make_wespeaker_loader();

}  // namespace engine::community_models::speaker_encoders
