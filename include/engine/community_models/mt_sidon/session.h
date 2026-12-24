#pragma once
#include "engine/framework/runtime/model.h"
namespace engine::community_models::mt_sidon {
std::shared_ptr<runtime::IVoiceModelLoader> make_mt_sidon_loader();
}
