#pragma once
#include "engine/framework/runtime/model.h"
namespace engine::models::yingmusic_singer_plus {
std::shared_ptr<runtime::IVoiceModelLoader> make_loader();
}
