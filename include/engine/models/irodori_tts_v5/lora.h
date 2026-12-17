#pragma once

#include "engine/models/irodori_tts_v5/assets.h"

#include <memory>
#include <string>
#include <unordered_map>

namespace engine::models::irodori_tts_v5 {

// Applies the PEFT LoRA adapter named by session option irodori_tts_v5.lora to
// the model weights. Each LoRA pair is merged into its target weight with its
// alpha/r scaling times irodori_tts_v5.lora_scale; the modules the adapter saved
// whole (modules_to_save) replace the base ones and are not scaled. The merge
// happens as the weights are read, so it precedes any weight_type conversion.
// Returns the given assets when no adapter is set. An adapter the checkpoint
// cannot take is an InvalidRequestError that begins with the model name.
std::shared_ptr<const IrodoriV5Assets> apply_irodori_tts_v5_lora(
    std::shared_ptr<const IrodoriV5Assets> assets, const std::unordered_map<std::string, std::string> & options);

}  // namespace engine::models::irodori_tts_v5
