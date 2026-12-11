#pragma once
#include "engine/framework/runtime/model.h"
namespace engine::models::dialogue_sidon2 {
std::shared_ptr<runtime::IVoiceModelLoader> make_dialogue_sidon2_loader();
}
