#pragma once

#include "engine/framework/runtime/registry.h"

namespace engine::community_models::voxtream3 {
std::shared_ptr<runtime::IVoiceModelLoader> make_voxtream3_loader();
}  // namespace engine::community_models::voxtream3
