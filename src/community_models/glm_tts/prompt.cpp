#include "engine/community_models/glm_tts/prompt.h"

#include "engine/framework/text/codepoints.h"
#include "engine/framework/text/preparation.h"

#include <limits>
#include <stdexcept>
#include <string_view>

namespace engine::models::glm_tts {
namespace {

std::string normalize_text(std::string_view input) {
    namespace prep = engine::text::normalization;
    auto out = prep::prepare_text(input, {prep::UnicodeForm::Preserve, prep::Whitespace::Collapse,
                                          prep::LetterCase::Lower});
    // GLM preserves questions and ends other prompts with a language-specific full stop.
    const auto ends_with = [&](std::string_view mark) {
        return out.size() >= mark.size() && out.compare(out.size() - mark.size(), mark.size(), mark) == 0;
    };
    if (out.empty() || ends_with("?") || ends_with("？")) return out;
    static const text::CodepointMatchOptions han{{text::cjk_unified_ideographs_block}};
    for (;;) {
        const auto size = out.size();
        out.erase(out.find_last_not_of(" .?!;:,") + 1);
        for (std::string_view mark : {"。", "？", "！", "；", "：", "、", "，"}) {
            if (ends_with(mark)) out.resize(out.size() - mark.size());
        }
        if (out.size() == size) break;
    }
    out += text::process_codepoints(out, han) ? "。" : ".";
    return out;
}

}  // namespace

GlmTTSPrompt build_glm_tts_prompt(
    const GlmTTSConfig & config,
    const GlmTTSTextTokenizer & tokenizer,
    const std::string & reference_text,
    const std::string & text,
    const std::vector<int32_t> & reference_speech_tokens) {
    if (reference_text.empty()) {
        throw std::runtime_error(
            "GLM-TTS voice cloning requires reference_text");
    }
    if (text.empty()) {
        throw std::runtime_error("GLM-TTS synthesis text must not be empty");
    }
    if (reference_speech_tokens.empty()) {
        throw std::runtime_error(
            "GLM-TTS voice cloning requires reference speech tokens");
    }

    std::string normalized_reference = normalize_text(reference_text);
    const std::string normalized_text = normalize_text(text);
    // Upstream tokenizes the normalized reference transcript with one
    // trailing space so the target text begins at a clean token boundary.
    normalized_reference.push_back(' ');
    const auto reference_text_ids = tokenizer.encode(normalized_reference);
    const auto text_ids = tokenizer.encode(normalized_text);
    if (reference_text_ids.empty() || text_ids.empty()) {
        throw std::runtime_error(
            "GLM-TTS tokenizer produced an empty text prompt");
    }

    GlmTTSPrompt out;
    out.text_token_count = static_cast<int64_t>(text_ids.size());
    if (out.text_token_count >
        std::numeric_limits<int64_t>::max() / 20) {
        throw std::runtime_error("GLM-TTS text token count is too large");
    }
    out.minimum_audio_tokens = out.text_token_count * 2;
    out.maximum_audio_tokens = out.text_token_count * 20;
    out.input_ids.reserve(
        reference_text_ids.size() + text_ids.size() + 1 +
        reference_speech_tokens.size());
    out.input_ids.insert(
        out.input_ids.end(),
        reference_text_ids.begin(),
        reference_text_ids.end());
    out.input_ids.insert(out.input_ids.end(), text_ids.begin(), text_ids.end());
    out.input_ids.push_back(static_cast<int32_t>(config.begin_audio_token));
    for (const int32_t token : reference_speech_tokens) {
        if (token < 0 ||
            static_cast<int64_t>(token) >
                config.audio_token_end - config.audio_token_start) {
            throw std::runtime_error(
                "GLM-TTS reference speech token is outside the VQ range");
        }
        out.input_ids.push_back(static_cast<int32_t>(
            config.audio_token_start + static_cast<int64_t>(token)));
    }
    if (static_cast<int64_t>(out.input_ids.size()) >=
        config.llama.max_position_embeddings) {
        throw std::runtime_error(
            "GLM-TTS voice prompt exceeds the Llama context window");
    }
    return out;
}

}  // namespace engine::models::glm_tts
