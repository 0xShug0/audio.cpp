#pragma once

#include "engine/framework/runtime/session_base.h"
#include "engine/framework/runtime/spec_backed_model.h"

namespace engine::community_models::gigaedge_enhance {

std::shared_ptr<runtime::IVoiceModelLoader> make_gigaedge_enhance_loader();

}  // namespace engine::community_models::gigaedge_enhance
