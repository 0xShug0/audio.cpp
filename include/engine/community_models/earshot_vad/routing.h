#pragma once

#include "engine/community_models/earshot_vad/common.h"
#include "engine/framework/runtime/model.h"

#include <filesystem>
#include <memory>
#include <string_view>

namespace engine::community_models::earshot_vad {

// One Earshot network behind the shared loader and session. Register family
// differences here; the shared code does not interpret family names.
struct EarshotImplementation {
    EarshotFamily family;
    const char * alias;
    const char * description;
    // Loads the weights and returns the model whose sessions run this network.
    std::unique_ptr<runtime::ILoadedVoiceModel> (*load)(
        const EarshotImplementation &, const std::filesystem::path & checkpoint_path);
};

/** "earshot_vad" (Earshot 1.2.2) or "earshot2_vad" (Earshot 2.0.0). */
const EarshotImplementation & implementation_for_family(std::string_view family);

}  // namespace engine::community_models::earshot_vad
