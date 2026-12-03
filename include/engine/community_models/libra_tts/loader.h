#pragma once

#include "engine/framework/runtime/model.h"

namespace engine::community_models::libra_tts {
std::shared_ptr<runtime::IVoiceModelLoader> make_libra_tts_loader();
}
