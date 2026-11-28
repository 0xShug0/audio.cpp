#pragma once
#include "engine/framework/runtime/model.h"
namespace engine::community_models::talkinghead {
std::shared_ptr<runtime::IVoiceModelLoader> make_talkinghead_loader();
}
