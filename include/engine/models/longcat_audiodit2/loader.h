#pragma once
#include "engine/framework/runtime/registry.h"
namespace engine::models::longcat_audiodit2 {
std::shared_ptr<runtime::IVoiceModelLoader> make_longcat_audiodit2_loader();
}
