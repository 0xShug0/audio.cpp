#include "engine/models/qwen_audio_jev/assets.h"

#include "engine/framework/model_spec/package.h"

namespace engine::models::qwen_audio_jev {

std::shared_ptr<Assets> load_assets(const std::filesystem::path & path) {
    auto result = std::make_shared<Assets>();
    result->resources = model_spec::load_resource_bundle_for_family(path, "qwen_audio_jev");
    result->config = parse_config(result->resources.parse_json("config"));
    result->tokenizer = tokenizers::load_llama_bpe_tokenizer({
        result->resources.require_file("vocab"), result->resources.require_file("merges"),
        result->resources.require_file("tokenizer_config"), result->resources.require_file("tokenizer"),
        tokenizers::LlamaBpePreTokenizer::Qwen35});
    return result;
}

}  // namespace engine::models::qwen_audio_jev
