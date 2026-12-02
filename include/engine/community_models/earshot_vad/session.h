#pragma once

#include "engine/framework/runtime/model.h"
#include "engine/community_models/earshot_vad/runtime.h"

#include <memory>

namespace engine::community_models::earshot_vad {

std::unique_ptr<runtime::ILoadedVoiceModel> load_earshot_vad_model(const runtime::ModelLoadRequest & request);
std::shared_ptr<runtime::IVoiceModelLoader> make_earshot_vad_loader();   // Earshot 1.2.2
std::shared_ptr<runtime::IVoiceModelLoader> make_earshot2_vad_loader();  // Earshot 2.0.0

}  // namespace engine::community_models::earshot_vad
