#pragma once

#include "engine/framework/runtime/model.h"

namespace engine::models::magenta_realtime_3 {

std::shared_ptr<runtime::IVoiceModelLoader> make_magenta_realtime_3_loader();

}  // namespace engine::models::magenta_realtime_3
