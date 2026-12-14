#include "engine/models/ace_music/text_encoders.h"

#include <stdexcept>

namespace engine::models::ace_music {
namespace {

modules::Qwen35DecoderConfig encoder_config(const Assets & assets, const std::string & prefix,
                                           assets::TensorStorageType storage, core::ExecutionContext * lookup) {
    auto config = assets.text_encoder;
    config.embedding_execution = lookup;
    config.weight_prefix = prefix;
    config.lm_head_prefix.clear();
    config.tie_word_embeddings = false;
    if (assets::resolve_tensor_storage_type(*assets.dit, prefix + ".embed_tokens.weight", storage) ==
        assets::TensorStorageType::F16)
        config.projection_precision = GGML_PREC_F32;
    return config;
}

} // namespace

TextEncoders::TextEncoders(core::ExecutionContext & execution, std::shared_ptr<const Assets> assets,
                           assets::TensorStorageType storage, core::ExecutionContext * lookup)
    : assets_(std::move(assets)),
      prompt_(assets_->dit, encoder_config(*assets_, "prompt_encoder", storage, lookup), execution,
              256 * 1024 * 1024, 8 * 1024 * 1024, storage),
      lyrics_(assets_->dit, encoder_config(*assets_, "lyrics_encoder", storage, lookup), execution,
              256 * 1024 * 1024, 8 * 1024 * 1024, storage) {}

TextConditioning TextEncoders::encode(const std::string & prompt, const std::string & lyrics) {
    auto prompt_ids = assets_->dit_tokenizer->encode(prompt, true);
    auto lyric_ids = assets_->dit_tokenizer->encode(lyrics, true);
    // The official condition frontend truncates each tower independently.
    if (prompt_ids.size() > 512)
        prompt_ids.resize(512);
    if (lyric_ids.size() > 2048)
        lyric_ids.resize(2048);
    if (prompt_ids.empty() || lyric_ids.empty())
        throw std::invalid_argument("ACE Music requires formatted nonempty caption and lyric conditions");
    TextConditioning result;
    result.prompt_tokens = static_cast<int64_t>(prompt_ids.size());
    result.lyric_tokens = static_cast<int64_t>(lyric_ids.size());
    result.prompt = prompt_.forward_embeddings(prompt_.token_embedding(prompt_ids), result.prompt_tokens).hidden;
    result.lyrics = lyrics_.forward_embeddings(lyrics_.token_embedding(lyric_ids), result.lyric_tokens).hidden;
    return result;
}

} // namespace engine::models::ace_music
