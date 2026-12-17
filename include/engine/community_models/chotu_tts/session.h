#pragma once
#include "engine/framework/runtime/model.h"

namespace engine::community_models::chotu_tts {
std::shared_ptr<runtime::IVoiceModelLoader> make_chotu_tts_loader();
}
