#pragma once

#include "engine/framework/runtime/model.h"

namespace engine::models::deformer {
std::shared_ptr<runtime::IVoiceModelLoader> make_deformer_loader();
}
