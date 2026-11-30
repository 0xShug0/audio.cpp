#pragma once

#include "engine/community_models/talkinghead/pipeline.h"

namespace engine::community_models::talkinghead {

std::unique_ptr<PortraitRenderer> make_ane_renderer(
    const assets::TensorSource & source, core::ExecutionContext & execution,
    modules::LivePortraitRuntimeConfig config);

} // namespace engine::community_models::talkinghead
