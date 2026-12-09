#include "engine/models/qwen3_tts/prompt_tts_voice_clone.h"

#include "engine/framework/audio/conversion.h"
#include "engine/framework/audio/resampling.h"
#include "reference_audio.h"

#include <stdexcept>
#include <string>

namespace engine::models::qwen3_tts {
namespace {

void require_text_token_limit(size_t actual, int64_t limit, const char * what) {
    if (limit <= 0) {
        throw std::runtime_error(std::string("Qwen3 voice clone ") + what + " token limit must be positive");
    }
    if (actual > static_cast<size_t>(limit)) {
        throw std::runtime_error(
            std::string("Qwen3 voice clone ") + what + " token count "
            + std::to_string(actual) + " exceeds limit " + std::to_string(limit));
    }
}

}  // namespace

runtime::AudioBuffer prepare_qwen3_reference_audio(const runtime::AudioBuffer & audio) {
    constexpr int kSampleRate = 24000;
    engine::audio::SoxrResampleOptions options;
    // librosa pads or trims the soxr output to ceil(n * target / source).
    options.output_length_policy = engine::audio::SoxrOutputLengthPolicy::ExactExpected;
    options.warning_context = "Qwen3 voice clone reference audio";
    options.fallback_description = "linear resampling";
    const auto mono = engine::audio::mixdown_interleaved_to_mono_average(audio.samples, audio.channels);
    return {kSampleRate, 1, engine::audio::resample_mono_soxr_or_linear(
        mono, audio.sample_rate, kSampleRate, options)};
}

Qwen3TTSVoiceClonePromptBuilder::Qwen3TTSVoiceClonePromptBuilder(
    const Qwen3TextTokenizer & tokenizer,
    const codecs::Qwen3SpeechTokenizerEncoderRuntime & speech_encoder,
    const Qwen3TTSEcapaTdnnEncoderRuntime & speaker_encoder,
    int64_t text_token_limit)
    : tokenizer_(tokenizer),
      speech_encoder_(speech_encoder),
      speaker_encoder_(speaker_encoder),
      text_token_limit_(text_token_limit) {}

Qwen3VoiceClonePrompt Qwen3TTSVoiceClonePromptBuilder::build_voice_prompt(const Qwen3VoiceCloneInput & input) const {
    Qwen3VoiceClonePrompt prompt;
    const auto reference_audio = prepare_qwen3_reference_audio(input.reference_audio);
    prompt.speaker_embedding = speaker_encoder_.encode(reference_audio);
    prompt.icl_mode = input.mode == Qwen3VoiceCloneMode::Icl;
    if (prompt.icl_mode) {
        if (input.reference_text.empty()) {
            throw std::runtime_error("Qwen3 voice clone ICL mode requires reference text");
        }
        prompt.reference_codes = speech_encoder_.encode(reference_audio);
        prompt.reference_text_ids = tokenizer_.encode(tokenizer_.build_reference_prompt(input.reference_text));
        require_text_token_limit(prompt.reference_text_ids.size(), text_token_limit_, "reference text");
    }
    return prompt;
}

Qwen3TalkerPrefill Qwen3TTSVoiceClonePromptBuilder::build_prefill(
    const Qwen3TTSRequest & request,
    const Qwen3VoiceClonePrompt & prompt) const {
    Qwen3TalkerPrefill prefill;
    prefill.prompt_mode = Qwen3TalkerPromptMode::VoiceClone;
    prefill.input_ids = tokenizer_.encode(tokenizer_.build_assistant_prompt(request.text));
    require_text_token_limit(prefill.input_ids.size(), text_token_limit_, "text");
    prefill.reference_ids = prompt.reference_text_ids;
    prefill.reference_codes = prompt.reference_codes;
    prefill.speaker_embedding = prompt.speaker_embedding;
    prefill.language = request.language;
    prefill.icl_mode = prompt.icl_mode;
    prefill.x_vector_only_mode = !prompt.icl_mode;
    prefill.text_conditioning_mode = request.text_conditioning_mode;
    return prefill;
}

}  // namespace engine::models::qwen3_tts
