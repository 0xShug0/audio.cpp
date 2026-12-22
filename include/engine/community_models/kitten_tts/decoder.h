#pragma once

#include "engine/community_models/kitten_tts/routing.h"
#include "engine/framework/modules/speech_decoders/styletts2_runtime.h"

namespace engine::models::kitten_tts {

modules::StyleTts2GeneratorConfig generator_config(KittenVariant variant);

} // namespace engine::models::kitten_tts
