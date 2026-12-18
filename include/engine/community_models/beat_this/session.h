#pragma once
#include "engine/framework/runtime/model.h"

namespace engine::community_models::beat_this {
std::shared_ptr<runtime::IVoiceModelLoader> make_beat_this_loader();
}
