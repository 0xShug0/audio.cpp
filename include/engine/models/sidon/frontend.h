#pragma once

#include <vector>
#include "engine/framework/runtime/session.h"

namespace engine::models::sidon {

std::vector<float> prepare_audio(const runtime::AudioBuffer & audio);

}  // namespace engine::models::sidon
