#pragma once

#include "engine/framework/runtime/session.h"
#include "engine/framework/codecs/qwen3_audio_tokenizer_runtime.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace engine::models::qwen3_tts {

enum class Qwen3TTSVariant {
    Base,
    VoiceDesign,
    CustomVoice,
};

enum class Qwen3TTSPerfMode {
    Standard,
    FlashAttention,
    MixedAttention,
};

struct Qwen3TTSGenerationOptions {
    int64_t max_new_tokens = 2048;
    bool do_sample = true;
    bool subtalker_do_sample = true;
    float temperature = 0.9F;
    int top_k = 50;
    float top_p = 1.0F;
    float repetition_penalty = 1.05F;
    float subtalker_temperature = 0.9F;
    int subtalker_top_k = 50;
    float subtalker_top_p = 1.0F;
    uint32_t seed = 1234;
};

// Where the target text enters the talker for prompts without reference codes: Prefill places the whole
// text in the prompt; Incremental places its first token there and adds one text row to each generated
// frame until the text runs out.
enum class Qwen3TextConditioningMode {
    Prefill,
    Incremental,
};

enum class Qwen3VoiceCloneMode {
    Icl,
    SpeakerEmbeddingOnly,
};

struct Qwen3VoiceCloneInput {
    runtime::AudioBuffer reference_audio;
    std::string reference_text;
    Qwen3VoiceCloneMode mode = Qwen3VoiceCloneMode::Icl;
};

struct Qwen3VoiceDesignInput {
    std::string instruct;
};

struct Qwen3CustomVoiceInput {
    std::string speaker;
    std::string instruct;
};

struct Qwen3TTSRequest {
    std::string text;
    std::string language = "Auto";
    std::optional<Qwen3VoiceCloneInput> voice_clone = std::nullopt;
    std::optional<Qwen3VoiceDesignInput> voice_design = std::nullopt;
    std::optional<Qwen3CustomVoiceInput> custom_voice = std::nullopt;
    Qwen3TextConditioningMode text_conditioning_mode = Qwen3TextConditioningMode::Prefill;
    Qwen3TTSGenerationOptions generation;
};

struct Qwen3TTSResult {
    runtime::AudioBuffer audio;
    std::vector<int32_t> codec_codes;
};

using Qwen3SpeechCodes = codecs::Qwen3SpeechCodes;

struct Qwen3SpeakerEmbedding {
    std::vector<float> values;
    int64_t dims = 0;
};

}  // namespace engine::models::qwen3_tts
