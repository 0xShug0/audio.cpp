#pragma once

#include "engine/framework/runtime/session.h"

namespace engine::models::qwen3_tts {

// The 24 kHz mono waveform that both voice-clone encoders consume. The Python reference converts the
// reference audio once with librosa's soxr_hq before the speaker encoder and the speech tokenizer.
runtime::AudioBuffer prepare_qwen3_reference_audio(const runtime::AudioBuffer & audio);

}  // namespace engine::models::qwen3_tts
