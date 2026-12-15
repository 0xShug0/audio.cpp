#pragma once

#include "engine/framework/runtime/options.h"

namespace engine::models::owsm {

struct LanguagePrompt {
    std::string source;
    std::optional<std::string> target;
    int32_t language_token;
    int32_t task_token;
};

template<class Assets>
LanguagePrompt language_prompt(const std::unordered_map<std::string, std::string> & options, const Assets & assets) {
    const auto source = runtime::find_option(options, {"language"}).value_or("eng");
    const auto target = runtime::find_option(options, {"target_language"});
    return {source, target, source == "auto" ? -1 : assets.token_id("<" + source + ">"),
            assets.token_id(target ? "<st_" + *target + ">" : "<asr>")};
}

}  // namespace engine::models::owsm
