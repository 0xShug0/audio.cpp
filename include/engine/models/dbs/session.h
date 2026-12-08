#pragma once
#include "engine/framework/runtime/model.h"
namespace engine::models::dbs {
std::shared_ptr<runtime::IVoiceModelLoader> make_dbs_loader();
}
