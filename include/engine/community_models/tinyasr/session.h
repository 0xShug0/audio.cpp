#pragma once
#include "engine/framework/runtime/model.h"

namespace engine::community_models::tinyasr {
std::shared_ptr<runtime::IVoiceModelLoader> make_tinyasr_loader();
}
