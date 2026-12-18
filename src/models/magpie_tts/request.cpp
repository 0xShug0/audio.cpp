#include "engine/models/magpie_tts/request.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/runtime/language.h"

#include "engine/framework/runtime/options.h"
#include "engine/framework/text/chunking.h"
#include "engine/models/magpie_tts/tokenizer_text.h"

#include <cmath>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace engine::models::magpie_tts {
namespace {

int32_t parse_voice_id(
    const MagpieTTSAssets & assets,
    const std::optional<runtime::VoiceCondition> & voice,
    const std::unordered_map<std::string, std::string> & options,
    int32_t fallback) {
    auto value = runtime::find_option(options, {"voice_id", "speaker"});
    if (voice.has_value() && voice->speaker.has_value() && voice->speaker->cached_voice_id.has_value()) {
        value = voice->speaker->cached_voice_id;
    }
    if (!value.has_value() || value->empty()) {
        return fallback;
    }
    for (size_t index = 0; index < assets.config.speaker_names.size(); ++index) {
        if (assets.config.speaker_names[index] == *value) {
            return static_cast<int32_t>(index);
        }
    }
    size_t parsed = 0;
    const int64_t speaker = std::stoll(*value, &parsed);
    if (parsed != value->size()) {
        throw engine::runtime::InvalidRequestError("MagpieTTS voice_id must be a baked voice index or name");
    }
    if (speaker < 0 || speaker >= assets.config.speakers) {
        throw std::runtime_error("MagpieTTS voice_id is outside the baked voice range");
    }
    return static_cast<int32_t>(speaker);
}

MagpieTTSGenerationOptions generation_options(
    const MagpieTTSAssets & assets,
    const std::optional<runtime::VoiceCondition> & voice,
    const std::unordered_map<std::string, std::string> & options,
    MagpieTTSGenerationOptions defaults) {
    defaults.language = MagpieTextTokenizer::normalize_language(defaults.language);
    defaults.speaker = parse_voice_id(assets, voice, options, defaults.speaker);
    defaults.temperature = runtime::parse_float_option(options, {"temperature"}).value_or(defaults.temperature);
    defaults.top_k = runtime::parse_int_option(options, {"top_k"}).value_or(defaults.top_k);
    defaults.guidance_scale =
        runtime::parse_float_option(options, {"guidance_scale"}).value_or(defaults.guidance_scale);
    defaults.max_tokens = runtime::parse_i64_option(options, {"max_tokens"}).value_or(defaults.max_tokens);
    if (const auto size = engine::text::parse_text_chunk_size_override(options)) {
        defaults.text_chunk_size = *size;
    }
    defaults.text_chunk_mode =
        engine::text::parse_text_chunk_mode_override(options).value_or(defaults.text_chunk_mode);
    defaults.seed = runtime::parse_u64_option(options, {"seed"}).value_or(defaults.seed);
    if (!(defaults.temperature >= 0.0F) || !std::isfinite(defaults.temperature)) {
        throw engine::runtime::InvalidRequestError("MagpieTTS temperature must be finite and non-negative");
    }
    if (defaults.top_k <= 0) {
        throw engine::runtime::InvalidRequestError("MagpieTTS top_k must be positive");
    }
    if (!(defaults.guidance_scale >= 0.0F) || !std::isfinite(defaults.guidance_scale)) {
        throw engine::runtime::InvalidRequestError("MagpieTTS guidance_scale must be finite and non-negative");
    }
    if (defaults.max_tokens <= 0 || (defaults.text_chunk_size && *defaults.text_chunk_size <= 0)) {
        throw std::runtime_error("MagpieTTS length options must be positive");
    }
    return defaults;
}

}  // namespace

std::optional<MagpieTTSRequest> make_magpie_tts_prepare_defaults(
    const MagpieTTSAssets & assets,
    const runtime::SessionPreparationRequest & request) {
    MagpieTTSRequest defaults;
    if (request.text) defaults.text = request.text->text;
    defaults.generation.language = runtime::option_or_text_language(request.options, request.text)
        .value_or("en");
    bool has_defaults = request.text.has_value() || defaults.generation.language != "en";
    defaults.generation = generation_options(assets, request.voice, request.options, defaults.generation);
    return has_defaults ? std::optional<MagpieTTSRequest>(std::move(defaults)) : std::nullopt;
}

MagpieTTSRequest make_magpie_tts_request(
    const MagpieTTSAssets & assets,
    const runtime::TaskRequest & request,
    const std::optional<MagpieTTSRequest> & defaults) {
    MagpieTTSRequest out = defaults.value_or(MagpieTTSRequest{});
    if (request.text_input.has_value()) {
        out.text = request.text_input->text;
    }
    out.generation.language = runtime::option_or_text_language(request.options, request.text_input)
        .value_or(out.generation.language.empty() ? "en" : out.generation.language);
    out.generation = generation_options(assets, request.voice, request.options, out.generation);
    if (out.text.empty()) {
        throw engine::runtime::InvalidRequestError("MagpieTTS request text must not be empty");
    }
    return out;
}

}  // namespace engine::models::magpie_tts
