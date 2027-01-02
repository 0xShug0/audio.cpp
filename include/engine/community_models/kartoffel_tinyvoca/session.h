#pragma once

#include "engine/framework/runtime/spec_backed_model.h"
#include <memory>

namespace engine::community_models::kartoffel_tinyvoca {

std::shared_ptr<runtime::IVoiceModelLoader> make_kartoffel_tinyvoca_loader();

} // namespace engine::community_models::kartoffel_tinyvoca
