#pragma once
#include "engine/framework/runtime/model.h"
namespace engine::community_models::ditto {
std::shared_ptr<runtime::IVoiceModelLoader> make_ditto_loader();
}
