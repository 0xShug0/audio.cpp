#pragma once

#include "engine/framework/text/language.h"

namespace engine::models::canary_asr {

// Canary and Cohere 1 share the language token layout but encode the prompt differently.
inline std::vector<std::string> prompt_tokens(const std::string & source, const std::string & target, bool pnc) {
    return {"<|startofcontext|>", "<|startoftranscript|>", "<|emo:undefined|>",
            "<|" + source + "|>", "<|" + target + "|>", pnc ? "<|pnc|>" : "<|nopnc|>",
            "<|noitn|>", "<|notimestamp|>", "<|nodiarize|>"};
}

}  // namespace engine::models::canary_asr
