#pragma once
#include "engine/framework/runtime/registry.h"

namespace engine::models::groovamusic {
std::shared_ptr<runtime::IVoiceModelLoader> make_groovamusic_loader();
}
