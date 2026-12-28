#pragma once

#include "engine/framework/runtime/registry.h"

namespace engine::models::neutts_mini {
std::shared_ptr<runtime::IVoiceModelLoader> make_neutts_mini_loader();
} // namespace engine::models::neutts_mini
