# Models

Auto-generated from `model_specs/*.json`.

## Contents

- [Text-to-speech](#text-to-speech) (75)
- [Voice cloning](#voice-cloning) (49)
- [Singing voice conversion](#singing-voice-conversion) (3)
- [Speech recognition (ASR)](#speech-recognition-asr) (46)
- [Diarization](#diarization) (3)
- [Forced alignment](#forced-alignment) (4)
- [Voice activity detection (VAD)](#voice-activity-detection-vad) (3)
- [Wake word](#wake-word) (3)
- [Turn detection](#turn-detection) (2)
- [Speech-to-speech](#speech-to-speech) (19)
- [Voice conversion](#voice-conversion) (8)
- [Music generation](#music-generation) (17)
- [Sound effects](#sound-effects) (9)
- [Sound design](#sound-design) (11)
- [Source separation](#source-separation) (10)
- [Audio editing](#audio-editing) (5)
- [MIDI](#midi) (5)
- [Audio classification](#audio-classification) (4)
- [Speaker encoders](#speaker-encoders) (2)

## Text-to-speech


### BreezeTTS 2 (`breeze_tts`) - supported

BreezeTTS 2 native GGUF package for instruction-conditioned text-to-speech and prompt-audio voice cloning with T5Gemma text conditioning, Qwen-style acoustic code generation, depth codebook decoding, and Mimi waveform decoding.

<details>
<summary>3 packages</summary>

- **BreezeTTS 2 Q4_0 GGUF**: [`Breeze-TTS-2-GGUF/breeze-tts-2-q4_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Breeze-TTS-2-GGUF/breeze-tts-2-q4_0.gguf)
- **BreezeTTS 2 Q8_0 GGUF** **(default)**: [`Breeze-TTS-2-GGUF/breeze-tts-2-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Breeze-TTS-2-GGUF/breeze-tts-2-q8_0.gguf)
- **BreezeTTS 2 BF16 GGUF**: [`Breeze-TTS-2-GGUF/breeze-tts-2-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Breeze-TTS-2-GGUF/breeze-tts-2-bf16.gguf)

</details>

### Chatterbox (`chatterbox`) - supported

Open-source Chatterbox family for expressive TTS and voice conversion, with emotion exaggeration control, fast generation, zero-shot voice cloning, and an integrated multilingual TTS path.

<details>
<summary>3 packages</summary>

- **Chatterbox Q8_0 GGUF** **(default)**: [`Chatterbox-GGUF/chatterbox-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Chatterbox-GGUF/chatterbox-q8_0.gguf)
- **Chatterbox F16 GGUF**: [`Chatterbox-GGUF/chatterbox-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Chatterbox-GGUF/chatterbox-f16.gguf)
- **Chatterbox Safetensors (native)**: [repo root](https://huggingface.co/ResembleAI/chatterbox/tree/main), 9 files

</details>

### CosyVoice3 (`cosyvoice3`) - supported

Fun-CosyVoice3 native GGUF package for text-to-speech, voice cloning and speech-to-speech voice conversion using S3 speech tokens, causal masked flow mel decoding, CAM++ speaker conditioning, and causal HiFT waveform decoding.

<details>
<summary>2 packages</summary>

- **CosyVoice3 Q8_0 GGUF** **(default)**: [`CosyVoice3-GGUF/cosyvoice3-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/CosyVoice3-GGUF/cosyvoice3-q8_0.gguf)
- **CosyVoice3 F32 GGUF**: [`CosyVoice3-GGUF/cosyvoice3-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/CosyVoice3-GGUF/cosyvoice3-f32.gguf)

</details>

### DotTTS (`dots_tts`) - supported

DotTTS is a multilingual zero-shot TTS, voice-cloning, and speech-editing model family packaged for audio.cpp with SOAR and MeanFlow generation, prompt-audio plus prompt-text prefill, speaker-reference conditioning, language tags, multiple synthesis templates, long-form text chunking, and true streaming audio output.

<details>
<summary>6 packages</summary>

- **DotTTS SOAR Q8_0 GGUF** **(default)**: [`DotTTS-SOAR-GGUF/dots-tts-soar-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/DotTTS-SOAR-GGUF/dots-tts-soar-q8_0.gguf)
- **DotTTS SOAR BF16 GGUF**: [`DotTTS-SOAR-GGUF/dots-tts-soar-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/DotTTS-SOAR-GGUF/dots-tts-soar-bf16.gguf)
- **DotTTS MeanFlow Q8_0 GGUF**: [`DotTTS-MF-GGUF/dots-tts-mf-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/DotTTS-MF-GGUF/dots-tts-mf-q8_0.gguf)
- **DotTTS MeanFlow BF16 GGUF**: [`DotTTS-MF-GGUF/dots-tts-mf-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/DotTTS-MF-GGUF/dots-tts-mf-bf16.gguf)
- **DotTTS Edit Q8_0 GGUF**: [`DotTTS-Edit-GGUF/dots-tts-edit-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/DotTTS-Edit-GGUF/dots-tts-edit-q8_0.gguf)
- **DotTTS Edit BF16 GGUF**: [`DotTTS-Edit-GGUF/dots-tts-edit-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/DotTTS-Edit-GGUF/dots-tts-edit-bf16.gguf)

</details>

### Fish Audio S2 Pro (`fish_audio`) - supported

Fish Audio S2 Pro text-to-speech model for expressive speech across 80+ languages, with automatic language handling, inline prosody/emotion controls, and rapid voice cloning from short reference samples.

<details>
<summary>2 packages</summary>

- **Fish Audio S2 Pro Q8_0 GGUF** **(default)**: [`Fish-Audio-S2-Pro-GGUF/fish-audio-s2-pro-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Fish-Audio-S2-Pro-GGUF/fish-audio-s2-pro-q8_0.gguf)
- **Fish Audio S2 Pro BF16 GGUF**: [`Fish-Audio-S2-Pro-GGUF/fish-audio-s2-pro-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Fish-Audio-S2-Pro-GGUF/fish-audio-s2-pro-bf16.gguf)

</details>

### Higgs Audio v3 TTS (`higgs_audio_tts`) - supported

Boson AI conversational TTS model for expressive speech across 100+ languages, zero-shot voice cloning, and inline control over emotion, style, prosody, pauses, and sound effects.

<details>
<summary>2 packages</summary>

- **Higgs Audio v3 TTS 4B Q8_0 GGUF** **(default)**: [`Higgs-Audio-v3-TTS-4B-GGUF/higgs-audio-v3-tts-4b-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Higgs-Audio-v3-TTS-4B-GGUF/higgs-audio-v3-tts-4b-q8_0.gguf)
- **Higgs Audio v3 TTS 4B BF16 GGUF**: [`Higgs-Audio-v3-TTS-4B-GGUF/higgs-audio-v3-tts-4b-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Higgs-Audio-v3-TTS-4B-GGUF/higgs-audio-v3-tts-4b-bf16.gguf)

</details>

### IndexTTS2 (`index_tts2`) - supported

Zero-shot TTS system with voice cloning, emotion-speaker decoupling, text or audio emotion control, and explicit duration control. Variant v2 covers Chinese and English; variant v2.5 (config version 2.5) adds multilingual tiktoken tokenization with Japanese, Spanish and Arabic support.

<details>
<summary>7 packages</summary>

- **IndexTTS2 Q8_0 GGUF** **(default)**: [`IndexTTS2-GGUF/index-tts2-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/IndexTTS2-GGUF/index-tts2-q8_0.gguf)
- **IndexTTS2 F16 GGUF**: [`IndexTTS2-GGUF/index-tts2-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/IndexTTS2-GGUF/index-tts2-f16.gguf)
- **IndexTTS2 Original-Dtype GGUF**: [`IndexTTS2-GGUF/index-tts2-orig.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/IndexTTS2-GGUF/index-tts2-orig.gguf)
- **IndexTTS2 Safetensors (native)**: [repo root](https://huggingface.co/mlx-community/index-tts2-mlx/tree/main), 21 files
- **IndexTTS2.5 Q8_0 GGUF**: [`IndexTTS2.5-GGUF/index-tts2_5-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/IndexTTS2.5-GGUF/index-tts2_5-q8_0.gguf)
- **IndexTTS2.5 F16 GGUF**: [`IndexTTS2.5-GGUF/index-tts2_5-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/IndexTTS2.5-GGUF/index-tts2_5-f16.gguf)
- **IndexTTS2.5 Original-Dtype GGUF**: [`IndexTTS2.5-GGUF/index-tts2_5-orig.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/IndexTTS2.5-GGUF/index-tts2_5-orig.gguf)

</details>

### Irodori-TTS (`irodori_tts`) - supported

Japanese TTS with RF and MeanFlow checkpoints, supporting zero-shot voice cloning, automatic duration prediction, multimodal voice design, and emoji-style control.

<details>
<summary>9 packages</summary>

- **Irodori-TTS v4.1 Small Q8_0 GGUF** **(default)**: [`Irodori-TTS-v4-Small-GGUF/irodori-tts-v4-small-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Irodori-TTS-v4-Small-GGUF/irodori-tts-v4-small-q8_0.gguf)
- **Irodori-TTS v4.1 Anime Q8_0 GGUF**: [`Irodori-TTS-v4-Small-GGUF/irodori-tts-v4.1-anime-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Irodori-TTS-v4-Small-GGUF/irodori-tts-v4.1-anime-q8_0.gguf)
- **Irodori-TTS v4.1 Small F16 GGUF**: [`Irodori-TTS-v4-Small-GGUF/irodori-tts-v4-small-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Irodori-TTS-v4-Small-GGUF/irodori-tts-v4-small-f16.gguf)
- **Irodori-TTS 600M v3 VoiceDesign Q8_0 GGUF**: [`Irodori-TTS-600M-v3-VoiceDesign-GGUF/irodori-tts-600m-v3-voicedesign-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Irodori-TTS-600M-v3-VoiceDesign-GGUF/irodori-tts-600m-v3-voicedesign-q8_0.gguf)
- **Irodori-TTS 600M v3 VoiceDesign F16 GGUF**: [`Irodori-TTS-600M-v3-VoiceDesign-GGUF/irodori-tts-600m-v3-voicedesign-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Irodori-TTS-600M-v3-VoiceDesign-GGUF/irodori-tts-600m-v3-voicedesign-f16.gguf)
- **Irodori-TTS 500M v3 Q8_0 GGUF**: [`Irodori-TTS-500M-v3-GGUF/irodori-tts-500m-v3-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Irodori-TTS-500M-v3-GGUF/irodori-tts-500m-v3-q8_0.gguf)
- **Irodori-TTS v4.1 Small MeanFlow Q8_0 GGUF**: [`Irodori-TTS-v4-Small-GGUF/irodori-tts-v4.1-small-mf-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Irodori-TTS-v4-Small-GGUF/irodori-tts-v4.1-small-mf-q8_0.gguf)
- **Irodori-TTS v4.1 Small MeanFlow F16 GGUF**: [`Irodori-TTS-v4-Small-GGUF/irodori-tts-v4.1-small-mf-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Irodori-TTS-v4-Small-GGUF/irodori-tts-v4.1-small-mf-f16.gguf)
- **Irodori-TTS 500M v3 F16 GGUF**: [`Irodori-TTS-500M-v3-GGUF/irodori-tts-500m-v3-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Irodori-TTS-500M-v3-GGUF/irodori-tts-500m-v3-f16.gguf)

</details>

### MagpieTTS Multilingual 357M (`magpie_tts`) - supported

NVIDIA MagpieTTS is a multilingual neural text-to-speech model that generates NanoCodec audio tokens from text using baked speaker context embeddings, a decoder-only transformer, and an autoregressive local transformer before decoding the tokens to waveform audio.

<details>
<summary>2 packages</summary>

- **MagpieTTS Multilingual 357M Original-Dtype GGUF**: [`MagpieTTS-Multilingual-357M-GGUF/magpie-tts-multilingual-357m-orig.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/MagpieTTS-Multilingual-357M-GGUF/magpie-tts-multilingual-357m-orig.gguf)
- **MagpieTTS Multilingual 357M Q8_0 GGUF** **(default)**: [`MagpieTTS-Multilingual-357M-GGUF/magpie-tts-multilingual-357m-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/MagpieTTS-Multilingual-357M-GGUF/magpie-tts-multilingual-357m-q8_0.gguf)

</details>

### Maya1 (`maya1`) - supported

Maya Research's 3B expressive English text-to-speech model with natural-language voice design and inline emotion control.

<details>
<summary>2 packages</summary>

- **Maya1 Original-Precision GGUF** **(default)**: [`Maya1-GGUF/maya1-orig.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Maya1-GGUF/maya1-orig.gguf)
- **Maya1 Q8_0 GGUF**: [`Maya1-GGUF/maya1-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Maya1-GGUF/maya1-q8_0.gguf)

</details>

### Ming 3.0 TTS 0.5B (`ming3_tts`) - supported

Multilingual continuous-latent speech synthesis with a Qwen backbone, flow-matching acoustic head, CAMPPlus speaker conditioning and an audio VAE.

<details>
<summary>2 packages</summary>

- **Ming 3.0 TTS 0.5B BF16** **(default)**: [`ming-3.0-tts-0.5b-bf16.gguf`](https://huggingface.co/audio-cpp/Ming-3.0-TTS-0.5B-GGUF/resolve/main/ming-3.0-tts-0.5b-bf16.gguf)
- **Ming 3.0 TTS 0.5B Q8_0**: [`ming-3.0-tts-0.5b-q8_0.gguf`](https://huggingface.co/audio-cpp/Ming-3.0-TTS-0.5B-GGUF/resolve/main/ming-3.0-tts-0.5b-q8_0.gguf)

</details>

### MioTTS (`miotts`) - supported

Lightweight LLM-based English and Japanese TTS family built on MioCodec, supporting low-latency speech generation and zero-shot voice cloning from short reference audio.

<details>
<summary>3 packages</summary>

- **MioTTS 1.7B Q8_0 GGUF** **(default)**: [`MioTTS-1.7B-GGUF/miotts-1.7b-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/MioTTS-1.7B-GGUF/miotts-1.7b-q8_0.gguf)
- **MioTTS 1.7B BF16 GGUF**: [`MioTTS-1.7B-GGUF/miotts-1.7b-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/MioTTS-1.7B-GGUF/miotts-1.7b-bf16.gguf)
- **MioTTS 1.7B Original-Dtype GGUF**: [`MioTTS-1.7B-GGUF/miotts-1.7b-orig.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/MioTTS-1.7B-GGUF/miotts-1.7b-orig.gguf)

</details>

### MOSS-TTS-Local (`moss_tts_local`) - supported

Flagship MOSS-TTS model for high-fidelity 31-language and code-switched speech, zero-shot voice cloning, long-form generation, and fine-grained Pinyin, phoneme, and duration control.

<details>
<summary>2 packages</summary>

- **MOSS-TTS-Local v1.5 Q8_0 GGUF** **(default)**: [`MOSS-TTS-Local-v1.5-GGUF/moss-tts-local-v1.5-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/MOSS-TTS-Local-v1.5-GGUF/moss-tts-local-v1.5-q8_0.gguf)
- **MOSS-TTS-Local v1.5 BF16 GGUF**: [`MOSS-TTS-Local-v1.5-GGUF/moss-tts-local-v1.5-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/MOSS-TTS-Local-v1.5-GGUF/moss-tts-local-v1.5-bf16.gguf)

</details>

### MOSS-TTS-Nano (`moss_tts_nano`) - supported

Compact deployment-first MOSS-TTS model for real-time multilingual speech generation, lightweight integration, and zero-shot voice cloning.

<details>
<summary>2 packages</summary>

- **MOSS-TTS-Nano 100M Q8_0 GGUF** **(default)**: [`MOSS-TTS-Nano-100M-GGUF/moss-tts-nano-100m-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/MOSS-TTS-Nano-100M-GGUF/moss-tts-nano-100m-q8_0.gguf)
- **MOSS-TTS-Nano 100M BF16 GGUF**: [`MOSS-TTS-Nano-100M-GGUF/moss-tts-nano-100m-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/MOSS-TTS-Nano-100M-GGUF/moss-tts-nano-100m-bf16.gguf)

</details>

### NeuTTS (`neutts`) - supported

NeuTTS is an English text-to-speech family from Neuphonic. The current 2E package uses a Qwen3-style autoregressive speech-token backbone, NeuCodec waveform decoding, built-in speaker prompts, and emotion-token control.

<details>
<summary>1 package</summary>

- **NeuTTS 2E Original-Precision GGUF** **(default)**: [`NeuTTS-2E-GGUF/neutts-2e-orig.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/NeuTTS-2E-GGUF/neutts-2e-orig.gguf)

</details>

### NeuTTS Mini 1 (`neutts_mini`) - supported

Multilingual autoregressive speech synthesis with 24 kHz streaming audio.

<details>
<summary>1 package</summary>

- **NeuTTS Mini 1 Q8_0** **(default)**: [`NeuTTS-Mini-1-GGUF/neutts-mini-1-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/NeuTTS-Mini-1-GGUF/neutts-mini-1-q8_0.gguf)

</details>

### OmniVoice (`omnivoice`) - supported

Massively multilingual zero-shot TTS model from k2-fsa for 600+ languages, supporting short-reference voice cloning, attribute-based voice design, pronunciation controls, and nonverbal tags.

<details>
<summary>8 packages</summary>

- **OmniVoice Q8_0 GGUF** **(default)**: [`OmniVoice-GGUF/omnivoice-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/OmniVoice-GGUF/omnivoice-q8_0.gguf)
- **OmniVoice BF16 GGUF**: [`OmniVoice-GGUF/omnivoice-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/OmniVoice-GGUF/omnivoice-bf16.gguf)
- **OmniVoice F16 GGUF**: [`OmniVoice-GGUF/omnivoice-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/OmniVoice-GGUF/omnivoice-f16.gguf)
- **OmniVoice Safetensors (native)**: [repo root](https://huggingface.co/k2-fsa/OmniVoice/tree/main), 7 files
- **VoiceTut-TTS Egyptian Arabic Q8_0 GGUF**: [`voicetut-tts-q8_0.gguf`](https://huggingface.co/mohammedaly22/VoiceTut-TTS-GGUF/resolve/main/voicetut-tts-q8_0.gguf)
- **VoiceTut-TTS Egyptian Arabic F16 GGUF**: [`voicetut-tts-f16.gguf`](https://huggingface.co/mohammedaly22/VoiceTut-TTS-GGUF/resolve/main/voicetut-tts-f16.gguf)
- **OmniVoice NPU Generator Step-Graph Ladder (RK3588) (f16)**: [rk3588/omnivoice/](https://huggingface.co/wOvANAI/rknn-tts-engines/tree/main/rk3588/omnivoice), 5 files
- **OmniVoice NPU Generator Front-Shard Ladder (RK3588) (f16)**: [rk3588/omnivoice/](https://huggingface.co/wOvANAI/rknn-tts-engines/tree/main/rk3588/omnivoice), 5 files

</details>

### Plapre 3 (`plapre`) - supported

Danish speech synthesis with a Llama autoregressive decoder and Kanade audio codec. Streaming emits completed text chunks, not incremental codec frames.

<details>
<summary>2 packages</summary>

- **Plapre 3 BF16** **(default)**: [`Plapre-3-GGUF/plapre-3-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Plapre-3-GGUF/plapre-3-bf16.gguf)
- **Plapre 3 F32**: [`Plapre-3-GGUF/plapre-3-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Plapre-3-GGUF/plapre-3-f32.gguf)

</details>

### PocketTTS (`pocket_tts`) - supported

Kyutai 100M-parameter CPU-friendly TTS package set for real-time local synthesis and small-footprint voice cloning in English, French, German, Italian, Portuguese, and Spanish, plus Greek from the community fine-tune myned-ai/pocket-tts-greek.

<details>
<summary>15 packages</summary>

- **PocketTTS English Q8_0 GGUF** **(default)**: [`PocketTTS-GGUF/english/pocket-tts-english-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-GGUF/english/pocket-tts-english-q8_0.gguf), [`PocketTTS-GGUF/english/embeddings/alba.safetensors`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-GGUF/english/embeddings/alba.safetensors)
- **PocketTTS English BF16 GGUF**: [`PocketTTS-GGUF/english/pocket-tts-english-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-GGUF/english/pocket-tts-english-bf16.gguf), [`PocketTTS-GGUF/english/embeddings/alba.safetensors`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-GGUF/english/embeddings/alba.safetensors)
- **PocketTTS French Q8_0 GGUF**: [`PocketTTS-GGUF/french/pocket-tts-french-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-GGUF/french/pocket-tts-french-q8_0.gguf), [`PocketTTS-GGUF/french/embeddings/cosette.safetensors`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-GGUF/french/embeddings/cosette.safetensors)
- **PocketTTS French BF16 GGUF**: [`PocketTTS-GGUF/french/pocket-tts-french-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-GGUF/french/pocket-tts-french-bf16.gguf), [`PocketTTS-GGUF/french/embeddings/cosette.safetensors`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-GGUF/french/embeddings/cosette.safetensors)
- **PocketTTS German Q8_0 GGUF**: [`PocketTTS-GGUF/german/pocket-tts-german-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-GGUF/german/pocket-tts-german-q8_0.gguf)
- **PocketTTS German BF16 GGUF**: [`PocketTTS-GGUF/german/pocket-tts-german-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-GGUF/german/pocket-tts-german-bf16.gguf)
- **PocketTTS Italian Q8_0 GGUF**: [`PocketTTS-GGUF/italian/pocket-tts-italian-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-GGUF/italian/pocket-tts-italian-q8_0.gguf)
- **PocketTTS Italian BF16 GGUF**: [`PocketTTS-GGUF/italian/pocket-tts-italian-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-GGUF/italian/pocket-tts-italian-bf16.gguf)
- **PocketTTS Portuguese Q8_0 GGUF**: [`PocketTTS-GGUF/portuguese/pocket-tts-portuguese-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-GGUF/portuguese/pocket-tts-portuguese-q8_0.gguf)
- **PocketTTS Portuguese BF16 GGUF**: [`PocketTTS-GGUF/portuguese/pocket-tts-portuguese-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-GGUF/portuguese/pocket-tts-portuguese-bf16.gguf)
- **PocketTTS Spanish Q8_0 GGUF**: [`PocketTTS-GGUF/spanish/pocket-tts-spanish-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-GGUF/spanish/pocket-tts-spanish-q8_0.gguf)
- **PocketTTS Spanish BF16 GGUF**: [`PocketTTS-GGUF/spanish/pocket-tts-spanish-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-GGUF/spanish/pocket-tts-spanish-bf16.gguf)
- **PocketTTS Greek Q8_0 GGUF (community)**: [`PocketTTS-GGUF/greek/pocket-tts-greek-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-GGUF/greek/pocket-tts-greek-q8_0.gguf), [`PocketTTS-GGUF/greek/embeddings/eleni.safetensors`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-GGUF/greek/embeddings/eleni.safetensors)
- **PocketTTS Greek BF16 GGUF (community)**: [`PocketTTS-GGUF/greek/pocket-tts-greek-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-GGUF/greek/pocket-tts-greek-bf16.gguf), [`PocketTTS-GGUF/greek/embeddings/eleni.safetensors`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-GGUF/greek/embeddings/eleni.safetensors)
- **PocketTTS English Safetensors (native)**: [languages/english/](https://huggingface.co/kyutai/pocket-tts/tree/main/languages/english), 28 files **(gated: accept the repo license first)**

</details>

### Qwen3-TTS (`qwen3_tts`) - supported

Qwen3-TTS for controllable 10-language synthesis, 3-second voice cloning, CustomVoice, and VoiceDesign.

<details>
<summary>14 packages</summary>

- **Qwen3 TTS 12Hz 1.7B Base Q8_0 GGUF** **(default)**: [`Qwen3-TTS-12Hz-1.7B-Base-GGUF/qwen3-tts-12hz-1.7b-base-q8_0_v2.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Qwen3-TTS-12Hz-1.7B-Base-GGUF/qwen3-tts-12hz-1.7b-base-q8_0_v2.gguf)
- **Qwen3 TTS 12Hz 1.7B Base BF16 GGUF**: [`Qwen3-TTS-12Hz-1.7B-Base-GGUF/qwen3-tts-12hz-1.7b-base-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Qwen3-TTS-12Hz-1.7B-Base-GGUF/qwen3-tts-12hz-1.7b-base-bf16.gguf)
- **Qwen3 TTS 12Hz 1.7B Base Original-Dtype GGUF**: [`Qwen3-TTS-12Hz-1.7B-Base-GGUF/qwen3-tts-12hz-1.7b-base-orig.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Qwen3-TTS-12Hz-1.7B-Base-GGUF/qwen3-tts-12hz-1.7b-base-orig.gguf)
- **Qwen3 TTS 12Hz 1.7B CustomVoice Q8_0 GGUF**: [`Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF/qwen3-tts-12hz-1.7b-customvoice-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF/qwen3-tts-12hz-1.7b-customvoice-q8_0.gguf)
- **Qwen3 TTS 12Hz 1.7B CustomVoice BF16 GGUF**: [`Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF/qwen3-tts-12hz-1.7b-customvoice-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF/qwen3-tts-12hz-1.7b-customvoice-bf16.gguf)
- **Qwen3 TTS 12Hz 1.7B VoiceDesign Q8_0 GGUF**: [`Qwen3-TTS-12Hz-1.7B-VoiceDesign-GGUF/qwen3-tts-12hz-1.7b-voicedesign-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Qwen3-TTS-12Hz-1.7B-VoiceDesign-GGUF/qwen3-tts-12hz-1.7b-voicedesign-q8_0.gguf)
- **Qwen3 TTS 12Hz 1.7B VoiceDesign BF16 GGUF**: [`Qwen3-TTS-12Hz-1.7B-VoiceDesign-GGUF/qwen3-tts-12hz-1.7b-voicedesign-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Qwen3-TTS-12Hz-1.7B-VoiceDesign-GGUF/qwen3-tts-12hz-1.7b-voicedesign-bf16.gguf)
- **Qwen3 TTS 12Hz 0.6B Base Q8_0 GGUF**: [`Qwen3-TTS-12Hz-0.6B-Base-GGUF/qwen3-tts-12hz-0.6b-base-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Qwen3-TTS-12Hz-0.6B-Base-GGUF/qwen3-tts-12hz-0.6b-base-q8_0.gguf)
- **Qwen3 TTS 12Hz 0.6B Base BF16 GGUF**: [`Qwen3-TTS-12Hz-0.6B-Base-GGUF/qwen3-tts-12hz-0.6b-base-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Qwen3-TTS-12Hz-0.6B-Base-GGUF/qwen3-tts-12hz-0.6b-base-bf16.gguf)
- **Qwen3 TTS 12Hz 1.7B Base Safetensors (native)**: [repo root](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base/tree/main), 8 files
- **Qwen3 TTS 12Hz 0.6B CustomVoice Q8_0 GGUF**: [`Qwen3-TTS-12Hz-0.6B-CustomVoice-GGUF/qwen3-tts-12hz-0.6b-customvoice-q8_0.gguf`](https://huggingface.co/estebanstifli/audio.cpp-gguf/resolve/main/Qwen3-TTS-12Hz-0.6B-CustomVoice-GGUF/qwen3-tts-12hz-0.6b-customvoice-q8_0.gguf)
- **Qwen3 TTS 12Hz 0.6B CustomVoice BF16 GGUF**: [`Qwen3-TTS-12Hz-0.6B-CustomVoice-GGUF/qwen3-tts-12hz-0.6b-customvoice-bf16.gguf`](https://huggingface.co/estebanstifli/audio.cpp-gguf/resolve/main/Qwen3-TTS-12Hz-0.6B-CustomVoice-GGUF/qwen3-tts-12hz-0.6b-customvoice-bf16.gguf)
- **Qwen3 TTS 12Hz 0.6B CustomVoice Safetensors (native)**: [repo root](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice/tree/main), 8 files
- **Qwen3 TTS 12Hz 0.6B NPU Speech Decoder RKNN Pair (RK3588) (f16)**: [`rk3588/qwen3-tts/vocoder_stateful_16_fp16.rknn`](https://huggingface.co/wOvANAI/rknn-tts-engines/resolve/main/rk3588/qwen3-tts/vocoder_stateful_16_fp16.rknn), [`rk3588/qwen3-tts/vocoder_stateful_64b_fp16.rknn`](https://huggingface.co/wOvANAI/rknn-tts-engines/resolve/main/rk3588/qwen3-tts/vocoder_stateful_64b_fp16.rknn)

</details>

### Supertonic 3 (`supertonic`) - supported

Supertone on-device TTS model designed for fast local speech synthesis across 31 languages, with preset voices and compact deployment for browser, mobile, and desktop applications.

<details>
<summary>4 packages</summary>

- **Supertonic 3 Q8_0 GGUF**: [`Supertonic-3-GGUF/supertonic-3-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Supertonic-3-GGUF/supertonic-3-q8_0.gguf)
- **Supertonic 3 F16 GGUF**: [`Supertonic-3-GGUF/supertonic-3-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Supertonic-3-GGUF/supertonic-3-f16.gguf)
- **Supertonic 3 Original-Dtype GGUF** **(default)**: [`Supertonic-3-GGUF/supertonic-3-orig.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Supertonic-3-GGUF/supertonic-3-orig.gguf)
- **Supertonic 3 Safetensors (native)**: [repo root](https://huggingface.co/mlx-community/supertonic-3-mlx/tree/main), 13 files

</details>

### Vevo2 (`vevo2`) - supported

Unified controllable framework for English and Chinese speech and singing voice generation, voice conversion, and editing, with tokenizers that disentangle content, prosody, melody, style, and timbre.

<details>
<summary>3 packages</summary>

- **Vevo2 Q8_0 GGUF** **(default)**: [`Vevo2-GGUF/vevo2-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Vevo2-GGUF/vevo2-q8_0.gguf)
- **Vevo2 F16 GGUF**: [`Vevo2-GGUF/vevo2-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Vevo2-GGUF/vevo2-f16.gguf)
- **Vevo2 Original-Dtype GGUF**: [`Vevo2-GGUF/vevo2-orig.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Vevo2-GGUF/vevo2-orig.gguf)

</details>

### VibeVoice (`vibevoice`) - supported

Microsoft long-form multi-speaker TTS model for expressive conversational audio such as podcasts, supporting up to 90 minutes of speech with as many as four speakers.

<details>
<summary>3 packages</summary>

- **VibeVoice 1.5B Q8_0 GGUF** **(default)**: [`VibeVoice-1.5B-GGUF/vibevoice-1.5b-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/VibeVoice-1.5B-GGUF/vibevoice-1.5b-q8_0.gguf)
- **VibeVoice 1.5B BF16 GGUF**: [`VibeVoice-1.5B-GGUF/vibevoice-1.5b-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/VibeVoice-1.5B-GGUF/vibevoice-1.5b-bf16.gguf)
- **VibeVoice 7B Q8_0 GGUF**: [`vibevoice-7b-q8_0.gguf`](https://huggingface.co/audio-cpp/VibeVoice-7B-GGUF/resolve/main/vibevoice-7b-q8_0.gguf)

</details>

### VoxCPM1 (`voxcpm1`) - supported

OpenBMB VoxCPM 0.5B tokenizer-free TTS model supporting short-reference voice cloning and streaming output (16kHz).

<details>
<summary>1 package</summary>

- **VoxCPM 0.5B Q8_0 GGUF** **(default)**: [`VoxCPM1-GGUF/voxcpm-0.5b-q8_0-audiovae-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/VoxCPM1-GGUF/voxcpm-0.5b-q8_0-audiovae-f16.gguf)

</details>

### VoxCPM2 (`voxcpm2`) - supported

OpenBMB tokenizer-free TTS model supporting 30 languages and 9 Chinese dialects, with 48 kHz output, natural-language voice design, controllable short-reference voice cloning, and expressive style guidance.

<details>
<summary>5 packages</summary>

- **VoxCPM2 Q8_0 GGUF** **(default)**: [`VoxCPM2-GGUF/voxcpm2-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/VoxCPM2-GGUF/voxcpm2-q8_0.gguf)
- **VoxCPM2 BF16 GGUF**: [`VoxCPM2-GGUF/voxcpm2-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/VoxCPM2-GGUF/voxcpm2-bf16.gguf)
- **VoxCPM2 Original-Dtype GGUF**: [`VoxCPM2-GGUF/voxcpm2-orig.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/VoxCPM2-GGUF/voxcpm2-orig.gguf)
- **VocalRender-Pro (VoxCPM2) Original-Dtype GGUF**: [`VoxCPM2-GGUF/finetune/vocalrender-pro-orig.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/VoxCPM2-GGUF/finetune/vocalrender-pro-orig.gguf)
- **VoxCPM2 Safetensors (native)**: [`config.json`](https://huggingface.co/OpenBMB/VoxCPM2/resolve/main/config.json), [`model.safetensors`](https://huggingface.co/OpenBMB/VoxCPM2/resolve/main/model.safetensors), [`tokenizer.json`](https://huggingface.co/OpenBMB/VoxCPM2/resolve/main/tokenizer.json), [`tokenizer_config.json`](https://huggingface.co/OpenBMB/VoxCPM2/resolve/main/tokenizer_config.json)

</details>

### VoxMel (`voxmel_tts`) - supported

Wavelet-factorized continuous autoregressive English and Mandarin speech synthesis and reference-audio voice cloning.

<details>
<summary>2 packages</summary>

- **VoxMel 0.6B F16** **(default)**: [`VoxMel-TTS-GGUF/voxmel-tts-0.6b-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/VoxMel-TTS-GGUF/voxmel-tts-0.6b-f16.gguf)
- **VoxMel 0.6B Q8_0**: [`VoxMel-TTS-GGUF/voxmel-tts-0.6b-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/VoxMel-TTS-GGUF/voxmel-tts-0.6b-q8_0.gguf)

</details>

### Voxtral 4B TTS (`voxtral_tts`) - supported

Mistral's Ministral-based autoregressive and flow-matching TTS model with 20 embedded preset voices.

<details>
<summary>2 packages</summary>

- **Voxtral 4B TTS 2603 BF16 GGUF** **(default)**: [`Voxtral-4B-TTS-2603-GGUF/voxtral-4b-tts-2603-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Voxtral-4B-TTS-2603-GGUF/voxtral-4b-tts-2603-bf16.gguf)
- **Voxtral 4B TTS 2603 Q8_0 GGUF**: [`Voxtral-4B-TTS-2603-GGUF/voxtral-4b-tts-2603-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Voxtral-4B-TTS-2603-GGUF/voxtral-4b-tts-2603-q8_0.gguf)

</details>

### Audio8 TTS (`audio8_tts`) - community

Audio8 TTS Realistic and Preview 0.6B DualAR text-to-speech model with expressive multilingual speech across yue, zh, nl, en, fr, de, it, ja, ko, pl, and es, automatic language handling, and rapid voice cloning from short reference samples.

<details>
<summary>3 packages</summary>

- **Audio8 TTS Realistic 0.6B Q8_0 GGUF** **(default)**: [`audio8-tts-realistic-0.6b-q8_0.gguf`](https://huggingface.co/audio-cpp/Audio8-TTS-Realistic-0.6b-GGUF/resolve/main/audio8-tts-realistic-0.6b-q8_0.gguf)
- **Audio8 TTS Realistic 0.6B BF16 GGUF**: [`audio8-tts-realistic-0.6b-bf16.gguf`](https://huggingface.co/audio-cpp/Audio8-TTS-Realistic-0.6b-GGUF/resolve/main/audio8-tts-realistic-0.6b-bf16.gguf)
- **Audio8 TTS Preview 0.6B Q8_0 GGUF**: [`audio8-tts-preview-0.6b-q8_0.gguf`](https://huggingface.co/js-byte/Audio8-TTS-Preview-0.6b-GGUF/resolve/main/audio8-tts-preview-0.6b-q8_0.gguf)

</details>

### F5-TTS (`f5_tts`) - community

Community F5-TTS flow-matching diffusion transformer for zero-shot voice cloning, including Arabic via the Habibi-TTS finetune (SWivid). Text conv conditioner, RoPE DiT, CFM sampler, Vocos vocoder.

<details>
<summary>9 packages</summary>

- **Habibi-TTS Unified (Arabic, multi-dialect) (orig)** **(default)**: [`habibi-unified/habibi-unified-orig.gguf`](https://huggingface.co/trklou/audio.cpp/resolve/main/habibi-unified/habibi-unified-orig.gguf), [`habibi-unified/vocab.txt`](https://huggingface.co/trklou/audio.cpp/resolve/main/habibi-unified/vocab.txt)
- **Vocos mel 24kHz vocoder (GGUF) (orig)**: [`vocos-mel-24khz/vocos-mel-24khz-orig.gguf`](https://huggingface.co/trklou/audio.cpp/resolve/main/vocos-mel-24khz/vocos-mel-24khz-orig.gguf)
- **Habibi-TTS ALG specialized checkpoint (GGUF) (orig)**: [`habibi-alg/habibi-alg-orig.gguf`](https://huggingface.co/trklou/audio.cpp/resolve/main/habibi-alg/habibi-alg-orig.gguf), [`habibi-alg/vocab.txt`](https://huggingface.co/trklou/audio.cpp/resolve/main/habibi-alg/vocab.txt)
- **Habibi-TTS EGY specialized checkpoint (GGUF) (orig)**: [`habibi-egy/habibi-egy-orig.gguf`](https://huggingface.co/trklou/audio.cpp/resolve/main/habibi-egy/habibi-egy-orig.gguf), [`habibi-egy/vocab.txt`](https://huggingface.co/trklou/audio.cpp/resolve/main/habibi-egy/vocab.txt)
- **Habibi-TTS IRQ specialized checkpoint (GGUF) (orig)**: [`habibi-irq/habibi-irq-orig.gguf`](https://huggingface.co/trklou/audio.cpp/resolve/main/habibi-irq/habibi-irq-orig.gguf), [`habibi-irq/vocab.txt`](https://huggingface.co/trklou/audio.cpp/resolve/main/habibi-irq/vocab.txt)
- **Habibi-TTS MAR specialized checkpoint (GGUF) (orig)**: [`habibi-mar/habibi-mar-orig.gguf`](https://huggingface.co/trklou/audio.cpp/resolve/main/habibi-mar/habibi-mar-orig.gguf), [`habibi-mar/vocab.txt`](https://huggingface.co/trklou/audio.cpp/resolve/main/habibi-mar/vocab.txt)
- **Habibi-TTS MSA specialized checkpoint (GGUF) (orig)**: [`habibi-msa/habibi-msa-orig.gguf`](https://huggingface.co/trklou/audio.cpp/resolve/main/habibi-msa/habibi-msa-orig.gguf), [`habibi-msa/vocab.txt`](https://huggingface.co/trklou/audio.cpp/resolve/main/habibi-msa/vocab.txt)
- **Habibi-TTS SAU specialized checkpoint (GGUF) (orig)**: [`habibi-sau/habibi-sau-orig.gguf`](https://huggingface.co/trklou/audio.cpp/resolve/main/habibi-sau/habibi-sau-orig.gguf), [`habibi-sau/vocab.txt`](https://huggingface.co/trklou/audio.cpp/resolve/main/habibi-sau/vocab.txt)
- **Habibi-TTS UAE specialized checkpoint (GGUF) (orig)**: [`habibi-uae/habibi-uae-orig.gguf`](https://huggingface.co/trklou/audio.cpp/resolve/main/habibi-uae/habibi-uae-orig.gguf), [`habibi-uae/vocab.txt`](https://huggingface.co/trklou/audio.cpp/resolve/main/habibi-uae/vocab.txt)

</details>

### GigaEdge TTS (`gigaedge_tts`) - community

GigaEdge TTS: compact Russian VITS-family text-to-speech with BERT prosody features, two built-in voices and its own Russian text normalization, stress and homograph models.

<details>
<summary>2 packages</summary>

- **GigaEdge TTS F32 GGUF** **(default)**: [`gigaedge-tts-f32.gguf`](https://huggingface.co/amx-community/GigaEdge-TTS-GGUF/resolve/77a0cda3c61825fd146e2903a2590476188381ff/gigaedge-tts-f32.gguf)
- **GigaEdge TTS F16 GGUF**: [`gigaedge-tts-f16.gguf`](https://huggingface.co/amx-community/GigaEdge-TTS-GGUF/resolve/77a0cda3c61825fd146e2903a2590476188381ff/gigaedge-tts-f16.gguf)

</details>

### GLM-TTS (`glm_tts`) - community

Community Chinese-English zero-shot speech synthesis and voice cloning with native Llama, Whisper-VQ, Flow/DiT, CAMPPlus, and HiFT execution.

<details>
<summary>1 package</summary>

- **GLM-TTS mixed Q8_0/F16 GGUF** **(default)**: [`Text to audio (TTS)/GLM-TTS_Q8.gguf`](https://huggingface.co/mirek190/audio.cpp/resolve/main/Text%20to%20audio%20%28TTS%29/GLM-TTS_Q8.gguf)

</details>

### Inflect Micro v2 (`inflect_v2`) - community

Compact English VITS text-to-speech models with a native GGML inference path and an external eSpeak-ng phonemizer.

<details>
<summary>1 package</summary>

- **Inflect Micro v2 Original-Dtype GGUF** **(default)**: [`Inflect-Micro-v2-GGUF/inflect-micro-v2-orig.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Inflect-Micro-v2-GGUF/inflect-micro-v2-orig.gguf)

</details>

### kale-tts-1 (`kale_tts`) - community

Small English text-to-speech with 10 designed voices (8 US, 2 British): kale-tts-1-tiny (45.7M, Ettin word reader) and kale-tts-1-nano (7.5M). Distilled from kale-tts-1-base (Kokoro-82M fine-tuned), with a frame-rate source-filter decoder. Text goes through the model's own word list; eSpeak-ng reads only numbers and words not in it.

<details>
<summary>2 packages</summary>

- **kale-tts-1-nano F32 GGUF** **(default)**: [`kale-tts-1-GGUF/kale-tts-1-nano-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/kale-tts-1-GGUF/kale-tts-1-nano-f32.gguf)
- **kale-tts-1-tiny F32 GGUF**: [`kale-tts-1-GGUF/kale-tts-1-tiny-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/kale-tts-1-GGUF/kale-tts-1-tiny-f32.gguf)

</details>

### KittenTTS (`kitten_tts`) - community

Native KittenTTS Mini 0.8 and multilingual KittenTTS 2 Mini with shared ALBERT, prosody predictor and iSTFTNet inference.

<details>
<summary>2 packages</summary>

- **KittenTTS Mini 0.8 Original-Dtype GGUF** **(default)**: [`KittenTTS-GGUF/kitten-tts-mini-0.8-orig.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/KittenTTS-GGUF/kitten-tts-mini-0.8-orig.gguf)
- **KittenTTS 2 Mini F32 GGUF**: [`KittenTTS-GGUF/kitten-tts-2-mini-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/KittenTTS-GGUF/kitten-tts-2-mini-f32.gguf)

</details>

### Kokoro 82M (`kokoro_tts`) - community

Kokoro 82M multilingual text-to-speech with 54 preset voices, optimized native CPU inference, and shared eSpeak-ng phonemization.

<details>
<summary>3 packages</summary>

- **Kokoro 82M Q8_0 GGUF** **(default)**: [`Kokoro-82M-GGUF/kokoro-82m-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Kokoro-82M-GGUF/kokoro-82m-q8_0.gguf)
- **Kokoro 82M BF16 GGUF**: [`Kokoro-82M-GGUF/kokoro-82m-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Kokoro-82M-GGUF/kokoro-82m-bf16.gguf)
- **Kokoro 82M NPU Generator RKNN (RK3588) (f16)**: [`rk3588/generator_w512.rknn`](https://huggingface.co/wOvANAI/rknn-tts-engines/resolve/main/rk3588/generator_w512.rknn)

</details>

### Llama-OuteTTS 1.0 (`outetts`) - community

Llama-based open-weight TTS model for 23-language speech synthesis with one-shot voice cloning from short reference audio and automatic word-alignment support.

<details>
<summary>1 package</summary>

- **Llama-OuteTTS 1.0 1B Q8_0 GGUF** **(default)**: [`Text to audio (TTS)/Llama-OuteTTS-1.0-1B_Q8.gguf`](https://huggingface.co/mirek190/audio.cpp/resolve/main/Text%20to%20audio%20%28TTS%29/Llama-OuteTTS-1.0-1B_Q8.gguf)

</details>

### Piper TTS (`piper_tts`) - community

Native VITS inference for Piper text-to-speech voices using the shared eSpeak-ng frontend.

<details>
<summary>2 packages</summary>

- **Piper Lessac Medium Original-Dtype GGUF** **(default)**: [`Piper-TTS-GGUF/piper-en-us-lessac-medium-orig.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Piper-TTS-GGUF/piper-en-us-lessac-medium-orig.gguf)
- **Piper Lessac Medium NPU Decoder RKNN (RK3588) (f16)**: [`rk3588/piper-lessac-w93.rknn`](https://huggingface.co/wOvANAI/rknn-tts-engines/resolve/main/rk3588/piper-lessac-w93.rknn)

</details>

### sanoTTS Nano (`sanotts`) - community

Very small multilingual text-to-speech across fourteen languages. Two graphs: the nano lineage (duration student, contextual acoustic student to mel-100, noise-fed ConvNeXt-1D decoder with an iSTFT head; voices heart 2.27M and heart-nano 294k, English, 24 kHz) and the deterministic piperlite lineage (duration student, acoustic student to a 192-channel latent, optionally through a calibration adapter, then a 3-stage ConvTranspose1d decoder with dilated residual banks; voices amy, hfc and kristin for English, vi, id, cs, de, es, fr, it, pt, ro, ru, tr, ne and hi at 1.1-1.8M parameters, 22.05 kHz). Uses an external eSpeak-ng phonemizer.

<details>
<summary>18 packages</summary>

- **sanoTTS heart-nano 294k FP32 GGUF (orig)** **(default)**: [`gguf/heart-nano-f32.gguf`](https://huggingface.co/ampixa/sanoTTS/resolve/main/gguf/heart-nano-f32.gguf), [`gguf/config.json`](https://huggingface.co/ampixa/sanoTTS/resolve/main/gguf/config.json)
- **sanoTTS heart 2.27M FP32 GGUF (orig)**: [`gguf/heart/heart-f32.gguf`](https://huggingface.co/ampixa/sanoTTS/resolve/main/gguf/heart/heart-f32.gguf), [`gguf/heart/config.json`](https://huggingface.co/ampixa/sanoTTS/resolve/main/gguf/heart/config.json)
- **sanoTTS amy 1.46M FP32 GGUF (English, piperlite) (orig)**: [`gguf/amy/amy-f32.gguf`](https://huggingface.co/ampixa/sanoTTS/resolve/main/gguf/amy/amy-f32.gguf), [`gguf/amy/config.json`](https://huggingface.co/ampixa/sanoTTS/resolve/main/gguf/amy/config.json)
- **sanoTTS hfc 1.83M FP32 GGUF (English, piperlite) (orig)**: [`gguf/hfc/hfc-f32.gguf`](https://huggingface.co/ampixa/sanoTTS/resolve/main/gguf/hfc/hfc-f32.gguf), [`gguf/hfc/config.json`](https://huggingface.co/ampixa/sanoTTS/resolve/main/gguf/hfc/config.json)
- **sanoTTS kristin 1.40M FP32 GGUF (English, piperlite) (orig)**: [`gguf/kristin/kristin-f32.gguf`](https://huggingface.co/ampixa/sanoTTS/resolve/main/gguf/kristin/kristin-f32.gguf), [`gguf/kristin/config.json`](https://huggingface.co/ampixa/sanoTTS/resolve/main/gguf/kristin/config.json)
- **sanoTTS vi 1.57M FP32 GGUF (Vietnamese, piperlite) (orig)**: [`gguf/vi/vi-f32.gguf`](https://huggingface.co/ampixa/sanoTTS/resolve/main/gguf/vi/vi-f32.gguf), [`gguf/vi/config.json`](https://huggingface.co/ampixa/sanoTTS/resolve/main/gguf/vi/config.json)
- **sanoTTS id 1.56M FP32 GGUF (Indonesian, piperlite) (orig)**: [`gguf/id/id-f32.gguf`](https://huggingface.co/ampixa/sanoTTS/resolve/main/gguf/id/id-f32.gguf), [`gguf/id/config.json`](https://huggingface.co/ampixa/sanoTTS/resolve/main/gguf/id/config.json)
- **sanoTTS cs 1.57M FP32 GGUF (Czech, piperlite) (orig)**: [`gguf/cs/cs-f32.gguf`](https://huggingface.co/ampixa/sanoTTS/resolve/main/gguf/cs/cs-f32.gguf), [`gguf/cs/config.json`](https://huggingface.co/ampixa/sanoTTS/resolve/main/gguf/cs/config.json)
- **sanoTTS de 1.57M FP32 GGUF (German, piperlite) (orig)**: [`gguf/de/de-f32.gguf`](https://huggingface.co/ampixa/sanoTTS/resolve/main/gguf/de/de-f32.gguf), [`gguf/de/config.json`](https://huggingface.co/ampixa/sanoTTS/resolve/main/gguf/de/config.json)
- **sanoTTS es 1.56M FP32 GGUF (Spanish, piperlite) (orig)**: [`gguf/es/es-f32.gguf`](https://huggingface.co/ampixa/sanoTTS/resolve/main/gguf/es/es-f32.gguf), [`gguf/es/config.json`](https://huggingface.co/ampixa/sanoTTS/resolve/main/gguf/es/config.json)
- **sanoTTS fr 1.57M FP32 GGUF (French, piperlite) (orig)**: [`gguf/fr/fr-f32.gguf`](https://huggingface.co/ampixa/sanoTTS/resolve/main/gguf/fr/fr-f32.gguf), [`gguf/fr/config.json`](https://huggingface.co/ampixa/sanoTTS/resolve/main/gguf/fr/config.json)
- **sanoTTS it 1.57M FP32 GGUF (Italian, piperlite) (orig)**: [`gguf/it/it-f32.gguf`](https://huggingface.co/ampixa/sanoTTS/resolve/main/gguf/it/it-f32.gguf), [`gguf/it/config.json`](https://huggingface.co/ampixa/sanoTTS/resolve/main/gguf/it/config.json)
- **sanoTTS pt 1.57M FP32 GGUF (Portuguese (Brazil), piperlite) (orig)**: [`gguf/pt/pt-f32.gguf`](https://huggingface.co/ampixa/sanoTTS/resolve/main/gguf/pt/pt-f32.gguf), [`gguf/pt/config.json`](https://huggingface.co/ampixa/sanoTTS/resolve/main/gguf/pt/config.json)
- **sanoTTS ro 1.57M FP32 GGUF (Romanian, piperlite) (orig)**: [`gguf/ro/ro-f32.gguf`](https://huggingface.co/ampixa/sanoTTS/resolve/main/gguf/ro/ro-f32.gguf), [`gguf/ro/config.json`](https://huggingface.co/ampixa/sanoTTS/resolve/main/gguf/ro/config.json)
- **sanoTTS ru 1.57M FP32 GGUF (Russian, piperlite) (orig)**: [`gguf/ru/ru-f32.gguf`](https://huggingface.co/ampixa/sanoTTS/resolve/main/gguf/ru/ru-f32.gguf), [`gguf/ru/config.json`](https://huggingface.co/ampixa/sanoTTS/resolve/main/gguf/ru/config.json)
- **sanoTTS tr 1.56M FP32 GGUF (Turkish, piperlite) (orig)**: [`gguf/tr/tr-f32.gguf`](https://huggingface.co/ampixa/sanoTTS/resolve/main/gguf/tr/tr-f32.gguf), [`gguf/tr/config.json`](https://huggingface.co/ampixa/sanoTTS/resolve/main/gguf/tr/config.json)
- **sanoTTS ne 1.47M FP32 GGUF (Nepali, piperlite) (orig)**: [`gguf/ne/ne-f32.gguf`](https://huggingface.co/ampixa/sanoTTS/resolve/main/gguf/ne/ne-f32.gguf), [`gguf/ne/config.json`](https://huggingface.co/ampixa/sanoTTS/resolve/main/gguf/ne/config.json)
- **sanoTTS hi 1.50M FP32 GGUF (Hindi, piperlite) (orig)**: [`gguf/hi/hi-f32.gguf`](https://huggingface.co/ampixa/sanoTTS/resolve/main/gguf/hi/hi-f32.gguf), [`gguf/hi/config.json`](https://huggingface.co/ampixa/sanoTTS/resolve/main/gguf/hi/config.json)

</details>

### Soprano (`soprano_tts`) - community

Soprano is an ultra-lightweight (~80M) English-only text-to-speech model. Syntax uses a 17-layer Qwen3-style causal LM (hidden 512, vocab 8192) that autoregressively emits per-frame 512-dimensional features; a non-iterative Vocos-style decoder (ConvNeXt backbone + single ISTFT head, n_fft 2048 / hop 512) turns those features into 32 kHz audio. No diffusion refinement is performed in the decoder.

<details>
<summary>2 packages</summary>

- **Soprano-1.1-80M Q8_0 GGUF** **(default)**: [`Soprano-1.1-80M-GGUF/soprano-1.1-80m-q8_0.gguf`](https://huggingface.co/WalkingCat/Soprano-1.1-80M-GGUF/resolve/main/Soprano-1.1-80M-GGUF/soprano-1.1-80m-q8_0.gguf)
- **Soprano-1.1-80M BF16 GGUF**: [`Soprano-1.1-80M-GGUF/soprano-1.1-80m-bf16.gguf`](https://huggingface.co/WalkingCat/Soprano-1.1-80M-GGUF/resolve/main/Soprano-1.1-80M-GGUF/soprano-1.1-80m-bf16.gguf)

</details>

### Sopro V2 Turbo (`sopro_tts`) - community

Community Sopro V2 Turbo (samuel-vitorino/sopro-v2-turbo): a 120M zero-shot voice-cloning TTS. SentencePiece text tokenizer, style-prefix conditioned autoregressive semantic LM over FSQ tokens, rectified-flow acoustic DiT and a Vocos ISTFT vocoder at 24 kHz.

<details>
<summary>2 packages</summary>

- **Sopro V2 Turbo F16 GGUF** **(default)**: [`sopro-v2-turbo-f16.gguf`](https://huggingface.co/samuel-vitorino/sopro-v2-turbo/resolve/main/sopro-v2-turbo-f16.gguf)
- **Sopro V2 Turbo (upstream safetensors) (orig)**: [repo root](https://huggingface.co/samuel-vitorino/sopro-v2-turbo/tree/main), 6 files

</details>

### tiny-voca (`tiny_voca`) - community

A 4.5M-parameter English text-to-speech model with two voices and its own phonemizer (dizione). No external phonemizer is needed.

<details>
<summary>1 package</summary>

- **tiny-voca Original-Dtype GGUF** **(default)**: [`gguf/tiny-voca-orig.gguf`](https://huggingface.co/n4ze3m/tiny-voca/resolve/main/gguf/tiny-voca-orig.gguf)

</details>

### VieNeu-TTS v3 Turbo (`vieneu_v3_turbo`) - community

On-device Vietnamese/English TTS (48 kHz) with instant voice cloning from 3-5 s of reference audio, by Phạm Nguyễn Ngọc Bảo (pnnbao97). Takes SEA-G2P phonemes as text input.

<details>
<summary>3 packages</summary>

- **VieNeu-TTS v3 Turbo Q8_0 GGUF** **(default)**: [`gguf/vieneu-v3-turbo-q8_0.gguf`](https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo/resolve/main/gguf/vieneu-v3-turbo-q8_0.gguf), [`gguf/voices/manifest.json`](https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo/resolve/main/gguf/voices/manifest.json), [`gguf/voices/minh_quan_pro/ref_codes.txt`](https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo/resolve/main/gguf/voices/minh_quan_pro/ref_codes.txt), [`gguf/voices/minh_quan_pro/speaker.emb.txt`](https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo/resolve/main/gguf/voices/minh_quan_pro/speaker.emb.txt)
- **VieNeu-TTS v3 Turbo BF16 GGUF**: [`gguf/vieneu-v3-turbo-bf16.gguf`](https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo/resolve/main/gguf/vieneu-v3-turbo-bf16.gguf), [`gguf/voices/manifest.json`](https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo/resolve/main/gguf/voices/manifest.json), [`gguf/voices/minh_quan_pro/ref_codes.txt`](https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo/resolve/main/gguf/voices/minh_quan_pro/ref_codes.txt), [`gguf/voices/minh_quan_pro/speaker.emb.txt`](https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo/resolve/main/gguf/voices/minh_quan_pro/speaker.emb.txt)
- **VieNeu-TTS v3 Turbo Q8_0 GGUF (first community port, July 2026 weights)**: [`model.gguf`](https://huggingface.co/phuocnguyen90/VieNeu-TTS-v3-Turbo-GGUF/resolve/main/model.gguf)

</details>

### XTTS v2 (`xtts_v2`) - community

Coqui XTTS v2 cross-lingual text-to-speech with voice cloning: GPT-2 mel-code generator, perceiver conditioning resampler, HiFi-GAN decoder, and speaker encoder.

<details>
<summary>3 packages</summary>

- **XTTS v2 GGUF (Q8_0)** **(default)**: [`q8_0/xtts-v2-gpt-q8_0.gguf`](https://huggingface.co/onicubag/xTTSv2-GGUF/resolve/main/q8_0/xtts-v2-gpt-q8_0.gguf), [`q8_0/xtts-v2-vocoder-f16.gguf`](https://huggingface.co/onicubag/xTTSv2-GGUF/resolve/main/q8_0/xtts-v2-vocoder-f16.gguf), [`q8_0/mel_norms.bin`](https://huggingface.co/onicubag/xTTSv2-GGUF/resolve/main/q8_0/mel_norms.bin)
- **XTTS v2 GGUF (Original)**: [`xtts-v2-gpt.gguf`](https://huggingface.co/onicubag/xTTSv2-GGUF/resolve/main/xtts-v2-gpt.gguf), [`xtts-v2-vocoder-f16.gguf`](https://huggingface.co/onicubag/xTTSv2-GGUF/resolve/main/xtts-v2-vocoder-f16.gguf), [`mel_norms.bin`](https://huggingface.co/onicubag/xTTSv2-GGUF/resolve/main/mel_norms.bin)
- **XTTS v2 GGUF (Q4_K_M)**: [`q4_k_m/xtts-v2-gpt-q4_k_m.gguf`](https://huggingface.co/onicubag/xTTSv2-GGUF/resolve/main/q4_k_m/xtts-v2-gpt-q4_k_m.gguf), [`q4_k_m/xtts-v2-vocoder-f16.gguf`](https://huggingface.co/onicubag/xTTSv2-GGUF/resolve/main/q4_k_m/xtts-v2-vocoder-f16.gguf), [`q4_k_m/mel_norms.bin`](https://huggingface.co/onicubag/xTTSv2-GGUF/resolve/main/q4_k_m/mel_norms.bin)

</details>

### ZipVoice (`zipvoice`) - community

Community ZipVoice / ZipVoice-Distill flow-matching TTS with a TTSZipformer backbone (U-Net downsampling stacks, compact relative position attention), duration prediction from prompt ratio, Euler solver with t-shift and classifier-free guidance, and Vocos mel-24kHz vocoder (k2-fsa/ZipVoice).

<details>
<summary>2 packages</summary>

- **ZipVoice-Distill GGUF (local conversion) (orig)** **(default)**: [`zipvoice-distill-orig.gguf`](https://huggingface.co/davidxifeng/zipvoice-gguf/resolve/main/zipvoice-distill-orig.gguf)
- **ZipVoice-Distill GGUF (Q8_0)**: [`zipvoice-distill-q8_0.gguf`](https://huggingface.co/davidxifeng/zipvoice-gguf/resolve/main/zipvoice-distill-q8_0.gguf)

</details>

### ZONOS2 (`zonos2`) - community

Zyphra ZONOS2: a 28-layer GQA/MoE TTS backbone (16 experts, EDA router) over 9 delayed 1024-entry DAC codebooks, decoded by the 44.1 kHz Descript Audio Codec, with ECAPA speaker-embedding cloning.

<details>
<summary>1 package</summary>

- **ZONOS2 Q8_0** **(default)**: [`zonos2-q8_0.gguf`](https://huggingface.co/Zyphra/ZONOS2-GGUF/resolve/main/zonos2-q8_0.gguf), [`dac.gguf`](https://huggingface.co/Zyphra/ZONOS2-GGUF/resolve/main/dac.gguf), [`spk-encoder.gguf`](https://huggingface.co/Zyphra/ZONOS2-GGUF/resolve/main/spk-encoder.gguf)

</details>

### ZONOS3-Mini (`zonos3`) - community

Zyphra ZONOS3-Mini: a GDN/attention latent-MoE TTS backbone with Full AttnRes over 10 delayed 4096-entry codebooks and a 44.1 kHz MR-iSTFT decoder, with speaker-embedding and raw-reference cloning.

<details>
<summary>2 packages</summary>

- **ZONOS3-Mini PTQ (q4_0)** **(default)**: [`gguf/backbone-ptq.gguf`](https://huggingface.co/Zyphra/ZONOS3-Mini/resolve/main/gguf/backbone-ptq.gguf), [`gguf/zac-keep2.gguf`](https://huggingface.co/Zyphra/ZONOS3-Mini/resolve/main/gguf/zac-keep2.gguf), [`gguf/spk-encoder.gguf`](https://huggingface.co/Zyphra/ZONOS3-Mini/resolve/main/gguf/spk-encoder.gguf)
- **ZONOS3-Mini PTQ + raw-reference encoder (q4_0)**: [gguf/](https://huggingface.co/Zyphra/ZONOS3-Mini/tree/main/gguf), 5 files

</details>

### ZONOS3-Small (`zonos3_small`) - community

Zyphra ZONOS3-Small: a 61B-parameter speech and text model (48 GDN/attention layers with Block AttnRes, 256-expert latent MoE, a wave encoder for input audio, 10-codebook 15 Hz codec at 44.1 kHz) for text-to-speech, cloning from reference audio, transcription and speech translation.

<details>
<summary>2 packages</summary>

- **ZONOS3-Small Q8_0** **(default)**: [`gguf/backbone-q8_0.gguf`](https://huggingface.co/Zyphra/ZONOS3-Small/resolve/39209811e793187767dc8cd633aee2314c5b44ae/gguf/backbone-q8_0.gguf), [`gguf/refcomp.gguf`](https://huggingface.co/Zyphra/ZONOS3-Small/resolve/39209811e793187767dc8cd633aee2314c5b44ae/gguf/refcomp.gguf), [`gguf/wave-encoder.gguf`](https://huggingface.co/Zyphra/ZONOS3-Small/resolve/39209811e793187767dc8cd633aee2314c5b44ae/gguf/wave-encoder.gguf), [`gguf/zac.gguf`](https://huggingface.co/Zyphra/ZONOS3-Small/resolve/39209811e793187767dc8cd633aee2314c5b44ae/gguf/zac.gguf)
- **ZONOS3-Small Q4_0 experts**: [`gguf/backbone-q4_0.gguf`](https://huggingface.co/Zyphra/ZONOS3-Small/resolve/39209811e793187767dc8cd633aee2314c5b44ae/gguf/backbone-q4_0.gguf), [`gguf/refcomp.gguf`](https://huggingface.co/Zyphra/ZONOS3-Small/resolve/39209811e793187767dc8cd633aee2314c5b44ae/gguf/refcomp.gguf), [`gguf/wave-encoder.gguf`](https://huggingface.co/Zyphra/ZONOS3-Small/resolve/39209811e793187767dc8cd633aee2314c5b44ae/gguf/wave-encoder.gguf), [`gguf/zac.gguf`](https://huggingface.co/Zyphra/ZONOS3-Small/resolve/39209811e793187767dc8cd633aee2314c5b44ae/gguf/zac.gguf)

</details>

### Chatterbox Turbo (`chatterbox_turbo`) - testing

Resemble AI's distilled 350M Chatterbox Turbo: GPT2 T3 backbone, GPT2 BPE tokenizer, and a 2-step meanflow S3Gen decoder for fast English TTS with a built-in voice.

<details>
<summary>1 package</summary>

- **Chatterbox Turbo Q8_0 GGUF** **(default)**: [`Chatterbox-Turbo-GGUF/chatterbox-turbo-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Chatterbox-Turbo-GGUF/chatterbox-turbo-q8_0.gguf)

</details>

### AuK (`auk`) - experimental

Tencent AuK base and AuK-Flash speech generation and editing models.

<details>
<summary>9 packages</summary>

- **AuK Base F32** **(default)**: [repo root](https://huggingface.co/audio-cpp/AuK-Base-and-Flash-GGUF/tree/main), 5 files
- **AuK Base F16**: [repo root](https://huggingface.co/audio-cpp/AuK-Base-and-Flash-GGUF/tree/main), 5 files
- **AuK Base Q8_0**: [repo root](https://huggingface.co/audio-cpp/AuK-Base-and-Flash-GGUF/tree/main), 5 files
- **AuK-Flash F32**: [repo root](https://huggingface.co/audio-cpp/AuK-Base-and-Flash-GGUF/tree/main), 5 files
- **AuK-Flash F16**: [repo root](https://huggingface.co/audio-cpp/AuK-Base-and-Flash-GGUF/tree/main), 5 files
- **AuK-Flash Q8_0**: [repo root](https://huggingface.co/audio-cpp/AuK-Base-and-Flash-GGUF/tree/main), 5 files
- **AuK Qwen BF16**: [repo root](https://huggingface.co/audio-cpp/AuK-Base-and-Flash-GGUF/tree/main), 5 files
- **AuK Qwen Q8_0**: [repo root](https://huggingface.co/audio-cpp/AuK-Base-and-Flash-GGUF/tree/main), 5 files
- **AuK VAE F32**: [repo root](https://huggingface.co/audio-cpp/AuK-Base-and-Flash-GGUF/tree/main), 5 files

</details>

### Chotu-TTS v0.3 (`chotu_tts`) - experimental

Native CPU FP32 English TTS with eight built-in voices and a standalone GGUF package.

<details>
<summary>1 package</summary>

- **Chotu-TTS v0.3 F32 GGUF** **(default)**: [`chotu-tts-v0.3-f32.gguf`](https://huggingface.co/estebanstifli/Chotu-TTS-v0.3-GGUF/resolve/4bac501eaae9134ea196d81b868121ca2e665a93/chotu-tts-v0.3-f32.gguf)

</details>

### Confucius4-TTS (`confucius4_tts`) - experimental

Confucius4-TTS is a multilingual voice-cloning TTS model packaged for audio.cpp with offline and streaming generation. It uses reference speech, language-aware text normalization, T2S semantic generation, S2A flow matching, style encoding, semantic audio features, and BigVGAN vocoding.

<details>
<summary>1 package</summary>

- **Confucius4-TTS Original-Dtype GGUF** **(default)**: [`Confucius4-TTS-GGUF/confucius4-tts-orig.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Confucius4-TTS-GGUF/confucius4-tts-orig.gguf)

</details>

### DramaBox (`dramabox`) - experimental

DramaBox is an English expressive TTS and voice-cloning model packaged for audio.cpp as a standalone GGUF bundle. It combines Gemma text conditioning, diffusion sampling, reference-audio conditioning, long-form chunking, and 48 kHz stereo output.

<details>
<summary>1 package</summary>

- **DramaBox Q8_0 GGUF** **(default)**: [`DramaBox-GGUF/dramabox-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/DramaBox-GGUF/dramabox-q8_0.gguf)

</details>

### Echo-TTS (`echo_tts`) - experimental

Echo-TTS is an English zero-shot voice-cloning TTS model packaged for audio.cpp. A 2.8B diffusion transformer generates 80-D latents in PCA space which the Fish S1-DAC decodes to 44.1 kHz audio. Generation is a fixed 29.72 s window (640 latents).

<details>
<summary>2 packages</summary>

- **Echo-TTS Q8_0 GGUF** **(default)**: [`echo-tts-q8_0.gguf`](https://huggingface.co/dignome/Echo-TTS/resolve/919681c9906c88963352d5f96e0f732ddd3989ce/echo-tts-q8_0.gguf)
- **Echo-TTS F16 GGUF**: [`echo-tts-f16.gguf`](https://huggingface.co/dignome/Echo-TTS/resolve/919681c9906c88963352d5f96e0f732ddd3989ce/echo-tts-f16.gguf)

</details>

### FireRedAudio (`firered_audio`) - experimental

FireRedAudio native GGUF package for generation paths backed by a Qwen3.5 hybrid backbone, FireRed RedAE conditioning, RedPatchEncoder, RedDiT latent flow, and RedAE waveform decoding.

<details>
<summary>2 packages</summary>

- **FireRedAudio Orig GGUF**: [`FireRedAudio-GGUF/firered-audio-orig.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/FireRedAudio-GGUF/firered-audio-orig.gguf)
- **FireRedAudio Q8_0 GGUF** **(default)**: [`FireRedAudio-GGUF/firered-audio-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/FireRedAudio-GGUF/firered-audio-q8_0.gguf)

</details>

### FireRedTTS3 (`fireredtts3`) - experimental

FireRedTTS3 family for Base zero-shot voice cloning and Instruct instruction-conditioned TTS, voice design, semantic edit, and acoustic edit with Qwen3 autoregressive hidden-state generation, FireRed DiT latent patch flow, and RedAE waveform decoding.

<details>
<summary>4 packages</summary>

- **FireRedTTS3 Instruct Orig GGUF**: [`FireRedTTS3-Instruct-GGUF/fireredtts3-instruct-orig.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/FireRedTTS3-Instruct-GGUF/fireredtts3-instruct-orig.gguf)
- **FireRedTTS3 Instruct Q8_0 GGUF** **(default)**: [`FireRedTTS3-Instruct-GGUF/fireredtts3-instruct-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/FireRedTTS3-Instruct-GGUF/fireredtts3-instruct-q8_0.gguf)
- **FireRedTTS3 Base Orig GGUF**: [`FireRedTTS3-Base-GGUF/fireredtts3-base-orig.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/FireRedTTS3-Base-GGUF/fireredtts3-base-orig.gguf)
- **FireRedTTS3 Base Q8_0 GGUF**: [`FireRedTTS3-Base-GGUF/fireredtts3-base-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/FireRedTTS3-Base-GGUF/fireredtts3-base-q8_0.gguf)

</details>

### Fish Audio Drama 3 (`fish_drama3`) - experimental

Fish Audio Drama 3 native MoE speech generation, voice cloning, and continuation.

<details>
<summary>5 packages</summary>

- **Drama 3 Q4_K experts / Q8_0 backbone** **(default)**: [`drama-3-backbone-8bit-experts-Q4_K_S.gguf`](https://huggingface.co/Jmica/Drama-3-GGUF/resolve/main/drama-3-backbone-8bit-experts-Q4_K_S.gguf)
- **Drama 3 Q3_K experts / Q8_0 backbone (q3_k_s)**: [`drama-3-backbone-8bit-experts-Q3_K_S.gguf`](https://huggingface.co/Jmica/Drama-3-GGUF/resolve/main/drama-3-backbone-8bit-experts-Q3_K_S.gguf)
- **Drama 3 Q2_K experts / Q8_0 backbone**: [`drama-3-backbone-8bit-experts-Q2_K.gguf`](https://huggingface.co/Jmica/Drama-3-GGUF/resolve/main/drama-3-backbone-8bit-experts-Q2_K.gguf)
- **Drama 3 Q4_K experts / Q4_K backbone**: [`drama-3-backbone-4bit-experts-Q4_K_S.gguf`](https://huggingface.co/Jmica/Drama-3-GGUF/resolve/main/drama-3-backbone-4bit-experts-Q4_K_S.gguf)
- **Drama3-small IQ3_XXS**: [`drama3-small-IQ3_XXS.gguf`](https://huggingface.co/pentacoxian-dev/drama3-small-GGUF/resolve/main/drama3-small-IQ3_XXS.gguf)

</details>

### Gradium Phonon (`gradium_phonon`) - experimental

Gradium's Phonon text-to-speech: a small flow-matching language model with a Mimi decoder, a descendant of Kyutai's pocket-tts, for real-time local synthesis on CPU and GPU with prepared voices.

<details>
<summary>18 packages</summary>

- **Phonon 31m English Q8_0 GGUF** **(default)**: [`phonon-31m-en-q8_0.gguf`](https://huggingface.co/gradium/phonon-31m-en-audiocpp/resolve/main/phonon-31m-en-q8_0.gguf), [`default-voice.safetensors`](https://huggingface.co/gradium/phonon-31m-en-audiocpp/resolve/main/default-voice.safetensors)
- **Phonon 31m English Safetensors (native)**: [`config.json`](https://huggingface.co/gradium/phonon-31m-en/resolve/52433c46975bfa13144c56204c9f4ee1c5b148aa/config.json), [`tokenizer.model`](https://huggingface.co/gradium/phonon-31m-en/resolve/52433c46975bfa13144c56204c9f4ee1c5b148aa/tokenizer.model), [`model.safetensors`](https://huggingface.co/gradium/phonon-31m-en/resolve/52433c46975bfa13144c56204c9f4ee1c5b148aa/model.safetensors), [`default-voice.safetensors`](https://huggingface.co/gradium/phonon-31m-en/resolve/52433c46975bfa13144c56204c9f4ee1c5b148aa/default-voice.safetensors)
- **Phonon 40m French Q8_0 GGUF (Noncommercial)**: [Gradium-Phonon-GGUF/40m-fr/](https://huggingface.co/audio-cpp/audio.cpp-gguf/tree/main/Gradium-Phonon-GGUF/40m-fr), 5 files
- **Phonon 40m Multilingual Q8_0 GGUF (Noncommercial)**: [Gradium-Phonon-GGUF/40m-multilingual/](https://huggingface.co/audio-cpp/audio.cpp-gguf/tree/main/Gradium-Phonon-GGUF/40m-multilingual), 5 files
- **Phonon 40m English Q8_0 GGUF (Noncommercial)**: [Gradium-Phonon-GGUF/40m-en/](https://huggingface.co/audio-cpp/audio.cpp-gguf/tree/main/Gradium-Phonon-GGUF/40m-en), 5 files
- **Phonon 40m German Q8_0 GGUF (Noncommercial)**: [Gradium-Phonon-GGUF/40m-de/](https://huggingface.co/audio-cpp/audio.cpp-gguf/tree/main/Gradium-Phonon-GGUF/40m-de), 5 files
- **Phonon 40m Spanish Q8_0 GGUF (Noncommercial)**: [Gradium-Phonon-GGUF/40m-es/](https://huggingface.co/audio-cpp/audio.cpp-gguf/tree/main/Gradium-Phonon-GGUF/40m-es), 5 files
- **Phonon 40m Portuguese Q8_0 GGUF (Noncommercial)**: [Gradium-Phonon-GGUF/40m-pt/](https://huggingface.co/audio-cpp/audio.cpp-gguf/tree/main/Gradium-Phonon-GGUF/40m-pt), 5 files
- **Phonon 40m Arabic Q8_0 GGUF (Noncommercial)**: [Gradium-Phonon-GGUF/40m-ar/](https://huggingface.co/audio-cpp/audio.cpp-gguf/tree/main/Gradium-Phonon-GGUF/40m-ar), 5 files
- **Phonon 40m Dutch Q8_0 GGUF (Noncommercial)**: [Gradium-Phonon-GGUF/40m-nl/](https://huggingface.co/audio-cpp/audio.cpp-gguf/tree/main/Gradium-Phonon-GGUF/40m-nl), 5 files
- **Phonon 40m Finnish Q8_0 GGUF (Noncommercial)**: [Gradium-Phonon-GGUF/40m-fi/](https://huggingface.co/audio-cpp/audio.cpp-gguf/tree/main/Gradium-Phonon-GGUF/40m-fi), 5 files
- **Phonon 40m Hindi Q8_0 GGUF (Noncommercial)**: [Gradium-Phonon-GGUF/40m-hi/](https://huggingface.co/audio-cpp/audio.cpp-gguf/tree/main/Gradium-Phonon-GGUF/40m-hi), 5 files
- **Phonon 40m Italian Q8_0 GGUF (Noncommercial)**: [Gradium-Phonon-GGUF/40m-it/](https://huggingface.co/audio-cpp/audio.cpp-gguf/tree/main/Gradium-Phonon-GGUF/40m-it), 5 files
- **Phonon 40m Japanese Q8_0 GGUF (Noncommercial)**: [Gradium-Phonon-GGUF/40m-ja/](https://huggingface.co/audio-cpp/audio.cpp-gguf/tree/main/Gradium-Phonon-GGUF/40m-ja), 5 files
- **Phonon 40m Korean Q8_0 GGUF (Noncommercial)**: [Gradium-Phonon-GGUF/40m-ko/](https://huggingface.co/audio-cpp/audio.cpp-gguf/tree/main/Gradium-Phonon-GGUF/40m-ko), 5 files
- **Phonon 40m Norwegian Q8_0 GGUF (Noncommercial)**: [Gradium-Phonon-GGUF/40m-no/](https://huggingface.co/audio-cpp/audio.cpp-gguf/tree/main/Gradium-Phonon-GGUF/40m-no), 5 files
- **Phonon 40m Polish Q8_0 GGUF (Noncommercial)**: [Gradium-Phonon-GGUF/40m-pl/](https://huggingface.co/audio-cpp/audio.cpp-gguf/tree/main/Gradium-Phonon-GGUF/40m-pl), 5 files
- **Phonon 40m Swedish Q8_0 GGUF (Noncommercial)**: [Gradium-Phonon-GGUF/40m-sv/](https://huggingface.co/audio-cpp/audio.cpp-gguf/tree/main/Gradium-Phonon-GGUF/40m-sv), 5 files

</details>

### Irodori-TTS v5 (`irodori_tts_v5`) - experimental

Japanese TTS with RF and MeanFlow v5 checkpoints: voice and style captions, annotation tags, zero-shot voice cloning, automatic duration prediction and continuation of preceding speech.

<details>
<summary>4 packages</summary>

- **Irodori-TTS v5 Small RF Q8_0 GGUF** **(default)**: [`Irodori-TTS-v5-Small-GGUF/irodori-tts-v5-small-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Irodori-TTS-v5-Small-GGUF/irodori-tts-v5-small-q8_0.gguf)
- **Irodori-TTS v5 Small RF F16 GGUF**: [`Irodori-TTS-v5-Small-GGUF/irodori-tts-v5-small-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Irodori-TTS-v5-Small-GGUF/irodori-tts-v5-small-f16.gguf)
- **Irodori-TTS v5 Small MeanFlow Q8_0 GGUF**: [`Irodori-TTS-v5-Small-GGUF/irodori-tts-v5-small-mf-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Irodori-TTS-v5-Small-GGUF/irodori-tts-v5-small-mf-q8_0.gguf)
- **Irodori-TTS v5 Small MeanFlow F16 GGUF**: [`Irodori-TTS-v5-Small-GGUF/irodori-tts-v5-small-mf-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Irodori-TTS-v5-Small-GGUF/irodori-tts-v5-small-mf-f16.gguf)

</details>

### Kitten TTS 2 (`kitten_tts2`) - experimental

Native multilingual Kitten TTS 2 Qwen3 speech generation, S3 meanflow decoder, and reference-audio voice cloning.

<details>
<summary>5 packages</summary>

- **Kitten TTS 2 BF16 GGUF (Previous Checkpoint)**: [repo root](https://huggingface.co/dignome/kitten_tts2/tree/main), 6 files
- **Kitten TTS 2 Q8 GGUF (Previous Checkpoint) (q8_0)**: [repo root](https://huggingface.co/dignome/kitten_tts2/tree/main), 6 files
- **Kitten TTS 2 Hybrid Q4 GGUF (Previous Checkpoint, Experimental) (q4_0)**: [repo root](https://huggingface.co/dignome/kitten_tts2/tree/main), 6 files
- **Kitten TTS 2 2026-10-21 Q8 GGUF (q8_0)** **(default)**: [`KittenTTS2-GGUF/kitten-tts2-20261021-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/KittenTTS2-GGUF/kitten-tts2-20261021-q8_0.gguf)
- **Kitten TTS 2 2026-10-21 Q4 GGUF (BF16 Embedding) (q4_0)**: [`KittenTTS2-GGUF/kitten-tts2-20261021-q4_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/KittenTTS2-GGUF/kitten-tts2-20261021-q4_0.gguf)

</details>

### KugelAudio-0-Open (`kugelaudio`) - experimental

KugelAudio text-to-speech with preset voices, optional acoustic-encoder reference-audio cloning, and incremental output.

<details>
<summary>3 packages</summary>

- **KugelAudio-0-Open BF16 GGUF**: [`KugelAudio-0-Open-GGUF/kugelaudio-0-open-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/KugelAudio-0-Open-GGUF/kugelaudio-0-open-bf16.gguf)
- **KugelAudio-0-Open Q8_0 GGUF** **(default)**: [`KugelAudio-0-Open-GGUF/kugelaudio-0-open-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/KugelAudio-0-Open-GGUF/kugelaudio-0-open-q8_0.gguf)
- **KugelAudio-0-Open Q4_K GGUF**: [`KugelAudio-0-Open-GGUF/kugelaudio-0-open-q4_k.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/KugelAudio-0-Open-GGUF/kugelaudio-0-open-q4_k.gguf)

</details>

### LFM2.5-Audio (`lfm2_audio`) - experimental

Liquid AI's LFM2.5-Audio, loaded from the llama.cpp-format GGUF components Liquid publishes. ASR: a FastConformer encoder feeds an LFM2 hybrid short-conv/attention backbone. TTS: the backbone generates audio frames through a depthformer, and an LFM2 detokenizer and ISTFT turn them into 24 kHz audio. S2S: a spoken question goes in as for ASR, and the reply comes out as interleaved text and audio.

<details>
<summary>7 packages</summary>

- **LFM2.5-Audio-1.5B Q8_0 GGUF** **(default)**: [`LFM2.5-Audio-1.5B-Q8_0.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-GGUF/resolve/7d525f883a077e20afb782f2ff618edcae0e39e4/LFM2.5-Audio-1.5B-Q8_0.gguf), [`mmproj-LFM2.5-Audio-1.5B-Q8_0.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-GGUF/resolve/7d525f883a077e20afb782f2ff618edcae0e39e4/mmproj-LFM2.5-Audio-1.5B-Q8_0.gguf), [`vocoder-LFM2.5-Audio-1.5B-Q8_0.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-GGUF/resolve/7d525f883a077e20afb782f2ff618edcae0e39e4/vocoder-LFM2.5-Audio-1.5B-Q8_0.gguf), [`tokenizer-LFM2.5-Audio-1.5B-Q8_0.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-GGUF/resolve/7d525f883a077e20afb782f2ff618edcae0e39e4/tokenizer-LFM2.5-Audio-1.5B-Q8_0.gguf)
- **LFM2.5-Audio-1.5B F16 GGUF**: [`LFM2.5-Audio-1.5B-F16.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-GGUF/resolve/7d525f883a077e20afb782f2ff618edcae0e39e4/LFM2.5-Audio-1.5B-F16.gguf), [`mmproj-LFM2.5-Audio-1.5B-F16.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-GGUF/resolve/7d525f883a077e20afb782f2ff618edcae0e39e4/mmproj-LFM2.5-Audio-1.5B-F16.gguf), [`vocoder-LFM2.5-Audio-1.5B-F16.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-GGUF/resolve/7d525f883a077e20afb782f2ff618edcae0e39e4/vocoder-LFM2.5-Audio-1.5B-F16.gguf), [`tokenizer-LFM2.5-Audio-1.5B-F16.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-GGUF/resolve/7d525f883a077e20afb782f2ff618edcae0e39e4/tokenizer-LFM2.5-Audio-1.5B-F16.gguf)
- **LFM2.5-Audio-1.5B Q4_0 GGUF**: [`LFM2.5-Audio-1.5B-Q4_0.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-GGUF/resolve/7d525f883a077e20afb782f2ff618edcae0e39e4/LFM2.5-Audio-1.5B-Q4_0.gguf), [`mmproj-LFM2.5-Audio-1.5B-Q4_0.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-GGUF/resolve/7d525f883a077e20afb782f2ff618edcae0e39e4/mmproj-LFM2.5-Audio-1.5B-Q4_0.gguf), [`vocoder-LFM2.5-Audio-1.5B-Q4_0.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-GGUF/resolve/7d525f883a077e20afb782f2ff618edcae0e39e4/vocoder-LFM2.5-Audio-1.5B-Q4_0.gguf), [`tokenizer-LFM2.5-Audio-1.5B-Q4_0.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-GGUF/resolve/7d525f883a077e20afb782f2ff618edcae0e39e4/tokenizer-LFM2.5-Audio-1.5B-Q4_0.gguf)
- **LFM2.5-Audio-1.5B-JP Q8_0 GGUF**: [`LFM2.5-Audio-1.5B-JP-Q8_0.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP-GGUF/resolve/64b96718b341dbd5650f9e85627cecdcbd4ac61b/LFM2.5-Audio-1.5B-JP-Q8_0.gguf), [`mmproj-LFM2.5-Audio-1.5B-JP-Q8_0.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP-GGUF/resolve/64b96718b341dbd5650f9e85627cecdcbd4ac61b/mmproj-LFM2.5-Audio-1.5B-JP-Q8_0.gguf), [`vocoder-LFM2.5-Audio-1.5B-JP-Q8_0.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP-GGUF/resolve/64b96718b341dbd5650f9e85627cecdcbd4ac61b/vocoder-LFM2.5-Audio-1.5B-JP-Q8_0.gguf), [`tokenizer-LFM2.5-Audio-1.5B-JP-Q8_0.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP-GGUF/resolve/64b96718b341dbd5650f9e85627cecdcbd4ac61b/tokenizer-LFM2.5-Audio-1.5B-JP-Q8_0.gguf)
- **LFM2.5-Audio-1.5B-JP F16 GGUF**: [`LFM2.5-Audio-1.5B-JP-F16.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP-GGUF/resolve/64b96718b341dbd5650f9e85627cecdcbd4ac61b/LFM2.5-Audio-1.5B-JP-F16.gguf), [`mmproj-LFM2.5-Audio-1.5B-JP-F16.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP-GGUF/resolve/64b96718b341dbd5650f9e85627cecdcbd4ac61b/mmproj-LFM2.5-Audio-1.5B-JP-F16.gguf), [`vocoder-LFM2.5-Audio-1.5B-JP-F16.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP-GGUF/resolve/64b96718b341dbd5650f9e85627cecdcbd4ac61b/vocoder-LFM2.5-Audio-1.5B-JP-F16.gguf), [`tokenizer-LFM2.5-Audio-1.5B-JP-F16.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP-GGUF/resolve/64b96718b341dbd5650f9e85627cecdcbd4ac61b/tokenizer-LFM2.5-Audio-1.5B-JP-F16.gguf)
- **LFM2.5-Audio-1.5B-JP F32 GGUF**: [`LFM2.5-Audio-1.5B-JP-F32.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP-GGUF/resolve/64b96718b341dbd5650f9e85627cecdcbd4ac61b/LFM2.5-Audio-1.5B-JP-F32.gguf), [`mmproj-LFM2.5-Audio-1.5B-JP-F32.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP-GGUF/resolve/64b96718b341dbd5650f9e85627cecdcbd4ac61b/mmproj-LFM2.5-Audio-1.5B-JP-F32.gguf), [`vocoder-LFM2.5-Audio-1.5B-JP-F32.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP-GGUF/resolve/64b96718b341dbd5650f9e85627cecdcbd4ac61b/vocoder-LFM2.5-Audio-1.5B-JP-F32.gguf), [`tokenizer-LFM2.5-Audio-1.5B-JP-F32.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP-GGUF/resolve/64b96718b341dbd5650f9e85627cecdcbd4ac61b/tokenizer-LFM2.5-Audio-1.5B-JP-F32.gguf)
- **LFM2.5-Audio-1.5B-JP Q4_0 GGUF**: [`LFM2.5-Audio-1.5B-JP-Q4_0.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP-GGUF/resolve/64b96718b341dbd5650f9e85627cecdcbd4ac61b/LFM2.5-Audio-1.5B-JP-Q4_0.gguf), [`mmproj-LFM2.5-Audio-1.5B-JP-Q4_0.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP-GGUF/resolve/64b96718b341dbd5650f9e85627cecdcbd4ac61b/mmproj-LFM2.5-Audio-1.5B-JP-Q4_0.gguf), [`vocoder-LFM2.5-Audio-1.5B-JP-Q4_0.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP-GGUF/resolve/64b96718b341dbd5650f9e85627cecdcbd4ac61b/vocoder-LFM2.5-Audio-1.5B-JP-Q4_0.gguf), [`tokenizer-LFM2.5-Audio-1.5B-JP-Q4_0.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP-GGUF/resolve/64b96718b341dbd5650f9e85627cecdcbd4ac61b/tokenizer-LFM2.5-Audio-1.5B-JP-Q4_0.gguf)

</details>

### LFM3-Audio (`lfm3_audio`) - experimental

Liquid AI's LFM3-Audio-2B, from the llama.cpp-format GGUFs Liquid publishes or the upstream safetensors directory. ASR: a log-mel LFM2 encoder feeds an LFM3 hybrid conv/attention backbone. TTS: the backbone drives a bidirectional MaskGIT depth decoder (12 codebooks, 12.5 Hz) and the LiquidCodec decoder and ISTFT give 24 kHz audio. S2S: a spoken question in, interleaved text and audio out, with client-held multi-turn history.

<details>
<summary>5 packages</summary>

- **LFM3-Audio-2B Q8_0 GGUF** **(default)**: [`LFM3-Audio-2B-Q8_0.gguf`](https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF/resolve/fcfae9027c00a6f3f872c48a841cfeb77e2b5a1c/LFM3-Audio-2B-Q8_0.gguf), [`mmproj-LFM3-Audio-2B-Q8_0.gguf`](https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF/resolve/fcfae9027c00a6f3f872c48a841cfeb77e2b5a1c/mmproj-LFM3-Audio-2B-Q8_0.gguf)
- **LFM3-Audio-2B F16 GGUF**: [`LFM3-Audio-2B-F16.gguf`](https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF/resolve/fcfae9027c00a6f3f872c48a841cfeb77e2b5a1c/LFM3-Audio-2B-F16.gguf), [`mmproj-LFM3-Audio-2B-F16.gguf`](https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF/resolve/fcfae9027c00a6f3f872c48a841cfeb77e2b5a1c/mmproj-LFM3-Audio-2B-F16.gguf)
- **LFM3-Audio-2B BF16 GGUF**: [`LFM3-Audio-2B-BF16.gguf`](https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF/resolve/fcfae9027c00a6f3f872c48a841cfeb77e2b5a1c/LFM3-Audio-2B-BF16.gguf), [`mmproj-LFM3-Audio-2B-BF16.gguf`](https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF/resolve/fcfae9027c00a6f3f872c48a841cfeb77e2b5a1c/mmproj-LFM3-Audio-2B-BF16.gguf)
- **LFM3-Audio-2B Q4_K_M GGUF (Q8_0 mmproj)**: [`LFM3-Audio-2B-Q4_K_M.gguf`](https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF/resolve/fcfae9027c00a6f3f872c48a841cfeb77e2b5a1c/LFM3-Audio-2B-Q4_K_M.gguf), [`mmproj-LFM3-Audio-2B-Q8_0.gguf`](https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF/resolve/fcfae9027c00a6f3f872c48a841cfeb77e2b5a1c/mmproj-LFM3-Audio-2B-Q8_0.gguf)
- **LFM3-Audio-2B Q4_0 GGUF (Q8_0 mmproj)**: [`LFM3-Audio-2B-Q4_0.gguf`](https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF/resolve/fcfae9027c00a6f3f872c48a841cfeb77e2b5a1c/LFM3-Audio-2B-Q4_0.gguf), [`mmproj-LFM3-Audio-2B-Q8_0.gguf`](https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF/resolve/fcfae9027c00a6f3f872c48a841cfeb77e2b5a1c/mmproj-LFM3-Audio-2B-Q8_0.gguf)

</details>

### Libra-TTS (`libra_tts`) - experimental

Libra-TTS preset-voice synthesis in 16 languages with speaking styles.

<details>
<summary>3 packages</summary>

- **Libra-TTS Q8_0 GGUF** **(default)**: [`Libra-TTS-GGUF/libra-tts-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Libra-TTS-GGUF/libra-tts-q8_0.gguf)
- **Libra-TTS F16 GGUF**: [`Libra-TTS-GGUF/libra-tts-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Libra-TTS-GGUF/libra-tts-f16.gguf)
- **Libra-TTS BF16 GGUF**: [`Libra-TTS-GGUF/libra-tts-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Libra-TTS-GGUF/libra-tts-bf16.gguf)

</details>

### LongCat-AudioDiT2 NAR 3.5B DMDR (`longcat_audiodit2`) - experimental

Two-step non-autoregressive diffusion speech synthesis and zero-shot voice cloning with a UMT5 encoder and continuous WavVAE.

<details>
<summary>2 packages</summary>

- **LongCat-AudioDiT2 NAR 3.5B DMDR F16** **(default)**: [`longcat-audiodit2-nar-3.5b-dmdr-f16.gguf`](https://huggingface.co/audio-cpp/LongCat-AudioDiT2-GGUF/resolve/main/longcat-audiodit2-nar-3.5b-dmdr-f16.gguf)
- **LongCat-AudioDiT2 NAR 3.5B DMDR Q8_0**: [`longcat-audiodit2-nar-3.5b-dmdr-q8_0.gguf`](https://huggingface.co/audio-cpp/LongCat-AudioDiT2-GGUF/resolve/main/longcat-audiodit2-nar-3.5b-dmdr-q8_0.gguf)

</details>

### M5-TTS (`m5_tts`) - experimental

Multilingual autoregressive speech synthesis and reference-audio voice cloning with a Qwen3 speech codec.

<details>
<summary>4 packages</summary>

- **M5-TTS 50M VoiceClone F16** **(default)**: [`M5-TTS-GGUF/m5-tts-50m-voiceclone-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/M5-TTS-GGUF/m5-tts-50m-voiceclone-f16.gguf)
- **M5-TTS 50M VoiceClone Q8_0**: [`M5-TTS-GGUF/m5-tts-50m-voiceclone-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/M5-TTS-GGUF/m5-tts-50m-voiceclone-q8_0.gguf)
- **M5-TTS 50M CustomVoice F16**: [`M5-TTS-GGUF/m5-tts-50m-customvoice-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/M5-TTS-GGUF/m5-tts-50m-customvoice-f16.gguf)
- **M5-TTS 50M CustomVoice Q8_0**: [`M5-TTS-GGUF/m5-tts-50m-customvoice-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/M5-TTS-GGUF/m5-tts-50m-customvoice-q8_0.gguf)

</details>

### mesm-tts (`mesm_tts`) - experimental

mesm-tts: tiny English TTS voices distilled from Kokoro-82M (the Heart variants v2f / v2f_lite / v2g) and gradium/phonon-31m-en (the nine Phonon voices), each packaged as a standalone GGUF. See docs/models/mesm_tts.md.

No downloadable packages in the spec.

### Ming 3.0 Audio Tiny (`ming3_audio`) - experimental

Whisper audio encoder and hybrid KDA/MLA mixture-of-experts Thinker, with a separate continuous-latent Talker for spoken responses.

<details>
<summary>3 packages</summary>

- **Ming 3.0 Audio Tiny BF16** **(default)**: [`ming-3.0-audio-tiny-bf16.gguf`](https://huggingface.co/audio-cpp/Ming-3.0-Audio-Tiny-GGUF/resolve/main/ming-3.0-audio-tiny-bf16.gguf)
- **Ming 3.0 Audio Tiny Q8_0 Experts**: [`ming-3.0-audio-tiny-q8_0.gguf`](https://huggingface.co/audio-cpp/Ming-3.0-Audio-Tiny-GGUF/resolve/main/ming-3.0-audio-tiny-q8_0.gguf)
- **Ming 3.0 Audio Tiny Q4_K Experts**: [`ming-3.0-audio-tiny-q4_k.gguf`](https://huggingface.co/audio-cpp/Ming-3.0-Audio-Tiny-GGUF/resolve/main/ming-3.0-audio-tiny-q4_k.gguf)

</details>

### MiniMax-H3 (`minimax_h3`) - experimental

MiniMax-H3 text-to-audio/video generation through the official T2VA pipeline: Qwen3-VL text conditioning, joint audio/video DiT denoising, and MiniMax-H3 audio/video VAE decode.

<details>
<summary>2 packages</summary>

- **MiniMax-H3 Q4_K GGUF** **(default)**: [MiniMax-H3-Q4-GGUF/](https://huggingface.co/audio-cpp/audio.cpp-gguf/tree/main/MiniMax-H3-Q4-GGUF), 12 files
- **MiniMax-H3 Q4_K GGUF + INT8 ConvRot DiT**: [MiniMax-H3-Q4-GGUF/](https://huggingface.co/audio-cpp/audio.cpp-gguf/tree/main/MiniMax-H3-Q4-GGUF), 12 files

</details>

### MiraTTS (`mira_tts`) - experimental

MiraTTS is a community voice-cloning TTS model with a Qwen2 autoregressive speech-token generator, ECAPA/Perceiver speaker tokenizer, conditional acoustic processor, and DAC decoder.

No downloadable packages in the spec.

### MOSS-TTS-v1.5 (`moss_tts_v15`) - experimental

8B delay-pattern MOSS-TTS: zero-shot voice cloning from a short reference, 24 kHz, with an explicit duration budget.

<details>
<summary>3 packages</summary>

- **MOSS-TTS-v1.5 Q8_0 GGUF** **(default)**: [`moss_tts_v15_q8_0_codec_f16.gguf`](https://huggingface.co/christopherthompson81/MOSS-TTS-v1.5-GGUF/resolve/main/moss_tts_v15_q8_0_codec_f16.gguf)
- **MOSS-TTS-v1.5 Q4_K GGUF**: [`moss_tts_v15_q4_k_codec_f16.gguf`](https://huggingface.co/christopherthompson81/MOSS-TTS-v1.5-GGUF/resolve/main/moss_tts_v15_q4_k_codec_f16.gguf)
- **MOSS-TTS-v1.5 BF16 GGUF**: [`moss_tts_v15_bf16_codec_f16.gguf`](https://huggingface.co/christopherthompson81/MOSS-TTS-v1.5-GGUF/resolve/main/moss_tts_v15_bf16_codec_f16.gguf)

</details>

### MOSS-TTSD (`moss_ttsd`) - experimental

8B delay-pattern dialogue TTS: speaker-tagged conversation in one take, with per-speaker zero-shot voice cloning. 24 kHz, 16 codebooks.

<details>
<summary>3 packages</summary>

- **MOSS-TTSD Q8_0 GGUF** **(default)**: [`moss_ttsd_q8_0_codec_f16.gguf`](https://huggingface.co/christopherthompson81/MOSS-TTSD-GGUF/resolve/main/moss_ttsd_q8_0_codec_f16.gguf)
- **MOSS-TTSD Q4_K GGUF (f16 heads)**: [`moss_ttsd_q4_k_codec_f16.gguf`](https://huggingface.co/christopherthompson81/MOSS-TTSD-GGUF/resolve/main/moss_ttsd_q4_k_codec_f16.gguf)
- **MOSS-TTSD BF16 GGUF**: [`moss_ttsd_bf16_codec_f16.gguf`](https://huggingface.co/christopherthompson81/MOSS-TTSD-GGUF/resolve/main/moss_ttsd_bf16_codec_f16.gguf)

</details>

### PocketTTS Small (`pocket_tts_small`) - experimental

English PocketTTS Small 18m, 7m, and 2m models, with regular and ReFL variants, for text-to-speech and voice cloning.

<details>
<summary>6 packages</summary>

- **PocketTTS Small English 18m ReFL F32 GGUF** **(default)**: [`PocketTTS-Small-GGUF/english-18m-refl/english-18m-refl-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-Small-GGUF/english-18m-refl/english-18m-refl-f32.gguf), [`PocketTTS-Small-GGUF/english-18m-refl/embeddings/alba.safetensors`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-Small-GGUF/english-18m-refl/embeddings/alba.safetensors)
- **PocketTTS Small English 18m F32 GGUF**: [`PocketTTS-Small-GGUF/english-18m/english-18m-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-Small-GGUF/english-18m/english-18m-f32.gguf), [`PocketTTS-Small-GGUF/english-18m/embeddings/alba.safetensors`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-Small-GGUF/english-18m/embeddings/alba.safetensors)
- **PocketTTS Small English 7m ReFL F32 GGUF**: [`PocketTTS-Small-GGUF/english-7m-refl/english-7m-refl-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-Small-GGUF/english-7m-refl/english-7m-refl-f32.gguf), [`PocketTTS-Small-GGUF/english-7m-refl/embeddings/alba.safetensors`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-Small-GGUF/english-7m-refl/embeddings/alba.safetensors)
- **PocketTTS Small English 7m F32 GGUF**: [`PocketTTS-Small-GGUF/english-7m/english-7m-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-Small-GGUF/english-7m/english-7m-f32.gguf), [`PocketTTS-Small-GGUF/english-7m/embeddings/alba.safetensors`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-Small-GGUF/english-7m/embeddings/alba.safetensors)
- **PocketTTS Small English 2m ReFL F32 GGUF**: [`PocketTTS-Small-GGUF/english-2m-refl/english-2m-refl-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-Small-GGUF/english-2m-refl/english-2m-refl-f32.gguf), [`PocketTTS-Small-GGUF/english-2m-refl/embeddings/alba.safetensors`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-Small-GGUF/english-2m-refl/embeddings/alba.safetensors)
- **PocketTTS Small English 2m F32 GGUF**: [`PocketTTS-Small-GGUF/english-2m/english-2m-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-Small-GGUF/english-2m/english-2m-f32.gguf), [`PocketTTS-Small-GGUF/english-2m/embeddings/alba.safetensors`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-Small-GGUF/english-2m/embeddings/alba.safetensors)

</details>

### Pokka TTS (`pokka_tts`) - experimental

Pokka TTS (bgub/pokka): a prefix-LM flow transformer over 32-dim latents with a one-step LSD flow head and a causal Vocos vocoder at 24 kHz. Pokka Mini (110M) and Pokka (421M) share the family. This port covers English text with the built-in voices. See docs/models/pokka_tts.md.

<details>
<summary>3 packages</summary>

- **Pokka Mini Q8_0** **(default)**: [`Pokka-TTS-GGUF/pokka-mini-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Pokka-TTS-GGUF/pokka-mini-q8_0.gguf)
- **Pokka Mini F16**: [`Pokka-TTS-GGUF/pokka-mini-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Pokka-TTS-GGUF/pokka-mini-f16.gguf)
- **Pokka Mini F32**: [`Pokka-TTS-GGUF/pokka-mini-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Pokka-TTS-GGUF/pokka-mini-f32.gguf)

</details>

### Reverb-TTS (`reverb`) - experimental

Software Mansion's 297M-parameter zero-shot voice-cloning TTS for seven languages: a pruned and retrained OmniVoice with prefix-cached masked-diffusion sampling. Reuses the OmniVoice text tokenizer and Higgs Audio v2 codec.

<details>
<summary>2 packages</summary>

- **Reverb-TTS Q8_0 GGUF** **(default)**: [`reverb-tts-q8_0.gguf`](https://huggingface.co/JRufer/Reverb-TTS-GGUF/resolve/main/reverb-tts-q8_0.gguf)
- **Reverb-TTS F16 GGUF**: [`reverb-tts-f16.gguf`](https://huggingface.co/JRufer/Reverb-TTS-GGUF/resolve/main/reverb-tts-f16.gguf)

</details>

### VoXtream3 (`voxtream3`) - experimental

Text in twelve languages and multilingual IPA speech synthesis with voice cloning and streaming.

<details>
<summary>3 packages</summary>

- **VoXtream3 GGUF Q8_0** **(default)**: [`VoXtream3-GGUF/voxtream3-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/VoXtream3-GGUF/voxtream3-q8_0.gguf)
- **VoXtream3 GGUF F16**: [`VoXtream3-GGUF/voxtream3-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/VoXtream3-GGUF/voxtream3-f16.gguf)
- **VoXtream3 GGUF Native**: [`VoXtream3-GGUF/voxtream3-native.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/VoXtream3-GGUF/voxtream3-native.gguf)

</details>

## Voice cloning


### BreezeTTS 2 (`breeze_tts`) - supported

BreezeTTS 2 native GGUF package for instruction-conditioned text-to-speech and prompt-audio voice cloning with T5Gemma text conditioning, Qwen-style acoustic code generation, depth codebook decoding, and Mimi waveform decoding.

<details>
<summary>3 packages</summary>

- **BreezeTTS 2 Q4_0 GGUF**: [`Breeze-TTS-2-GGUF/breeze-tts-2-q4_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Breeze-TTS-2-GGUF/breeze-tts-2-q4_0.gguf)
- **BreezeTTS 2 Q8_0 GGUF** **(default)**: [`Breeze-TTS-2-GGUF/breeze-tts-2-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Breeze-TTS-2-GGUF/breeze-tts-2-q8_0.gguf)
- **BreezeTTS 2 BF16 GGUF**: [`Breeze-TTS-2-GGUF/breeze-tts-2-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Breeze-TTS-2-GGUF/breeze-tts-2-bf16.gguf)

</details>

### Chatterbox (`chatterbox`) - supported

Open-source Chatterbox family for expressive TTS and voice conversion, with emotion exaggeration control, fast generation, zero-shot voice cloning, and an integrated multilingual TTS path.

<details>
<summary>3 packages</summary>

- **Chatterbox Q8_0 GGUF** **(default)**: [`Chatterbox-GGUF/chatterbox-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Chatterbox-GGUF/chatterbox-q8_0.gguf)
- **Chatterbox F16 GGUF**: [`Chatterbox-GGUF/chatterbox-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Chatterbox-GGUF/chatterbox-f16.gguf)
- **Chatterbox Safetensors (native)**: [repo root](https://huggingface.co/ResembleAI/chatterbox/tree/main), 9 files

</details>

### CosyVoice3 (`cosyvoice3`) - supported

Fun-CosyVoice3 native GGUF package for text-to-speech, voice cloning and speech-to-speech voice conversion using S3 speech tokens, causal masked flow mel decoding, CAM++ speaker conditioning, and causal HiFT waveform decoding.

<details>
<summary>2 packages</summary>

- **CosyVoice3 Q8_0 GGUF** **(default)**: [`CosyVoice3-GGUF/cosyvoice3-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/CosyVoice3-GGUF/cosyvoice3-q8_0.gguf)
- **CosyVoice3 F32 GGUF**: [`CosyVoice3-GGUF/cosyvoice3-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/CosyVoice3-GGUF/cosyvoice3-f32.gguf)

</details>

### DotTTS (`dots_tts`) - supported

DotTTS is a multilingual zero-shot TTS, voice-cloning, and speech-editing model family packaged for audio.cpp with SOAR and MeanFlow generation, prompt-audio plus prompt-text prefill, speaker-reference conditioning, language tags, multiple synthesis templates, long-form text chunking, and true streaming audio output.

<details>
<summary>6 packages</summary>

- **DotTTS SOAR Q8_0 GGUF** **(default)**: [`DotTTS-SOAR-GGUF/dots-tts-soar-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/DotTTS-SOAR-GGUF/dots-tts-soar-q8_0.gguf)
- **DotTTS SOAR BF16 GGUF**: [`DotTTS-SOAR-GGUF/dots-tts-soar-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/DotTTS-SOAR-GGUF/dots-tts-soar-bf16.gguf)
- **DotTTS MeanFlow Q8_0 GGUF**: [`DotTTS-MF-GGUF/dots-tts-mf-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/DotTTS-MF-GGUF/dots-tts-mf-q8_0.gguf)
- **DotTTS MeanFlow BF16 GGUF**: [`DotTTS-MF-GGUF/dots-tts-mf-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/DotTTS-MF-GGUF/dots-tts-mf-bf16.gguf)
- **DotTTS Edit Q8_0 GGUF**: [`DotTTS-Edit-GGUF/dots-tts-edit-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/DotTTS-Edit-GGUF/dots-tts-edit-q8_0.gguf)
- **DotTTS Edit BF16 GGUF**: [`DotTTS-Edit-GGUF/dots-tts-edit-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/DotTTS-Edit-GGUF/dots-tts-edit-bf16.gguf)

</details>

### Fish Audio S2 Pro (`fish_audio`) - supported

Fish Audio S2 Pro text-to-speech model for expressive speech across 80+ languages, with automatic language handling, inline prosody/emotion controls, and rapid voice cloning from short reference samples.

<details>
<summary>2 packages</summary>

- **Fish Audio S2 Pro Q8_0 GGUF** **(default)**: [`Fish-Audio-S2-Pro-GGUF/fish-audio-s2-pro-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Fish-Audio-S2-Pro-GGUF/fish-audio-s2-pro-q8_0.gguf)
- **Fish Audio S2 Pro BF16 GGUF**: [`Fish-Audio-S2-Pro-GGUF/fish-audio-s2-pro-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Fish-Audio-S2-Pro-GGUF/fish-audio-s2-pro-bf16.gguf)

</details>

### Higgs Audio v3 TTS (`higgs_audio_tts`) - supported

Boson AI conversational TTS model for expressive speech across 100+ languages, zero-shot voice cloning, and inline control over emotion, style, prosody, pauses, and sound effects.

<details>
<summary>2 packages</summary>

- **Higgs Audio v3 TTS 4B Q8_0 GGUF** **(default)**: [`Higgs-Audio-v3-TTS-4B-GGUF/higgs-audio-v3-tts-4b-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Higgs-Audio-v3-TTS-4B-GGUF/higgs-audio-v3-tts-4b-q8_0.gguf)
- **Higgs Audio v3 TTS 4B BF16 GGUF**: [`Higgs-Audio-v3-TTS-4B-GGUF/higgs-audio-v3-tts-4b-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Higgs-Audio-v3-TTS-4B-GGUF/higgs-audio-v3-tts-4b-bf16.gguf)

</details>

### IndexTTS2 (`index_tts2`) - supported

Zero-shot TTS system with voice cloning, emotion-speaker decoupling, text or audio emotion control, and explicit duration control. Variant v2 covers Chinese and English; variant v2.5 (config version 2.5) adds multilingual tiktoken tokenization with Japanese, Spanish and Arabic support.

<details>
<summary>7 packages</summary>

- **IndexTTS2 Q8_0 GGUF** **(default)**: [`IndexTTS2-GGUF/index-tts2-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/IndexTTS2-GGUF/index-tts2-q8_0.gguf)
- **IndexTTS2 F16 GGUF**: [`IndexTTS2-GGUF/index-tts2-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/IndexTTS2-GGUF/index-tts2-f16.gguf)
- **IndexTTS2 Original-Dtype GGUF**: [`IndexTTS2-GGUF/index-tts2-orig.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/IndexTTS2-GGUF/index-tts2-orig.gguf)
- **IndexTTS2 Safetensors (native)**: [repo root](https://huggingface.co/mlx-community/index-tts2-mlx/tree/main), 21 files
- **IndexTTS2.5 Q8_0 GGUF**: [`IndexTTS2.5-GGUF/index-tts2_5-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/IndexTTS2.5-GGUF/index-tts2_5-q8_0.gguf)
- **IndexTTS2.5 F16 GGUF**: [`IndexTTS2.5-GGUF/index-tts2_5-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/IndexTTS2.5-GGUF/index-tts2_5-f16.gguf)
- **IndexTTS2.5 Original-Dtype GGUF**: [`IndexTTS2.5-GGUF/index-tts2_5-orig.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/IndexTTS2.5-GGUF/index-tts2_5-orig.gguf)

</details>

### Irodori-TTS (`irodori_tts`) - supported

Japanese TTS with RF and MeanFlow checkpoints, supporting zero-shot voice cloning, automatic duration prediction, multimodal voice design, and emoji-style control.

<details>
<summary>9 packages</summary>

- **Irodori-TTS v4.1 Small Q8_0 GGUF** **(default)**: [`Irodori-TTS-v4-Small-GGUF/irodori-tts-v4-small-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Irodori-TTS-v4-Small-GGUF/irodori-tts-v4-small-q8_0.gguf)
- **Irodori-TTS v4.1 Anime Q8_0 GGUF**: [`Irodori-TTS-v4-Small-GGUF/irodori-tts-v4.1-anime-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Irodori-TTS-v4-Small-GGUF/irodori-tts-v4.1-anime-q8_0.gguf)
- **Irodori-TTS v4.1 Small F16 GGUF**: [`Irodori-TTS-v4-Small-GGUF/irodori-tts-v4-small-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Irodori-TTS-v4-Small-GGUF/irodori-tts-v4-small-f16.gguf)
- **Irodori-TTS 600M v3 VoiceDesign Q8_0 GGUF**: [`Irodori-TTS-600M-v3-VoiceDesign-GGUF/irodori-tts-600m-v3-voicedesign-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Irodori-TTS-600M-v3-VoiceDesign-GGUF/irodori-tts-600m-v3-voicedesign-q8_0.gguf)
- **Irodori-TTS 600M v3 VoiceDesign F16 GGUF**: [`Irodori-TTS-600M-v3-VoiceDesign-GGUF/irodori-tts-600m-v3-voicedesign-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Irodori-TTS-600M-v3-VoiceDesign-GGUF/irodori-tts-600m-v3-voicedesign-f16.gguf)
- **Irodori-TTS 500M v3 Q8_0 GGUF**: [`Irodori-TTS-500M-v3-GGUF/irodori-tts-500m-v3-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Irodori-TTS-500M-v3-GGUF/irodori-tts-500m-v3-q8_0.gguf)
- **Irodori-TTS v4.1 Small MeanFlow Q8_0 GGUF**: [`Irodori-TTS-v4-Small-GGUF/irodori-tts-v4.1-small-mf-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Irodori-TTS-v4-Small-GGUF/irodori-tts-v4.1-small-mf-q8_0.gguf)
- **Irodori-TTS v4.1 Small MeanFlow F16 GGUF**: [`Irodori-TTS-v4-Small-GGUF/irodori-tts-v4.1-small-mf-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Irodori-TTS-v4-Small-GGUF/irodori-tts-v4.1-small-mf-f16.gguf)
- **Irodori-TTS 500M v3 F16 GGUF**: [`Irodori-TTS-500M-v3-GGUF/irodori-tts-500m-v3-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Irodori-TTS-500M-v3-GGUF/irodori-tts-500m-v3-f16.gguf)

</details>

### Ming 3.0 TTS 0.5B (`ming3_tts`) - supported

Multilingual continuous-latent speech synthesis with a Qwen backbone, flow-matching acoustic head, CAMPPlus speaker conditioning and an audio VAE.

<details>
<summary>2 packages</summary>

- **Ming 3.0 TTS 0.5B BF16** **(default)**: [`ming-3.0-tts-0.5b-bf16.gguf`](https://huggingface.co/audio-cpp/Ming-3.0-TTS-0.5B-GGUF/resolve/main/ming-3.0-tts-0.5b-bf16.gguf)
- **Ming 3.0 TTS 0.5B Q8_0**: [`ming-3.0-tts-0.5b-q8_0.gguf`](https://huggingface.co/audio-cpp/Ming-3.0-TTS-0.5B-GGUF/resolve/main/ming-3.0-tts-0.5b-q8_0.gguf)

</details>

### MioTTS (`miotts`) - supported

Lightweight LLM-based English and Japanese TTS family built on MioCodec, supporting low-latency speech generation and zero-shot voice cloning from short reference audio.

<details>
<summary>3 packages</summary>

- **MioTTS 1.7B Q8_0 GGUF** **(default)**: [`MioTTS-1.7B-GGUF/miotts-1.7b-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/MioTTS-1.7B-GGUF/miotts-1.7b-q8_0.gguf)
- **MioTTS 1.7B BF16 GGUF**: [`MioTTS-1.7B-GGUF/miotts-1.7b-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/MioTTS-1.7B-GGUF/miotts-1.7b-bf16.gguf)
- **MioTTS 1.7B Original-Dtype GGUF**: [`MioTTS-1.7B-GGUF/miotts-1.7b-orig.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/MioTTS-1.7B-GGUF/miotts-1.7b-orig.gguf)

</details>

### MOSS-TTS-Local (`moss_tts_local`) - supported

Flagship MOSS-TTS model for high-fidelity 31-language and code-switched speech, zero-shot voice cloning, long-form generation, and fine-grained Pinyin, phoneme, and duration control.

<details>
<summary>2 packages</summary>

- **MOSS-TTS-Local v1.5 Q8_0 GGUF** **(default)**: [`MOSS-TTS-Local-v1.5-GGUF/moss-tts-local-v1.5-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/MOSS-TTS-Local-v1.5-GGUF/moss-tts-local-v1.5-q8_0.gguf)
- **MOSS-TTS-Local v1.5 BF16 GGUF**: [`MOSS-TTS-Local-v1.5-GGUF/moss-tts-local-v1.5-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/MOSS-TTS-Local-v1.5-GGUF/moss-tts-local-v1.5-bf16.gguf)

</details>

### MOSS-TTS-Nano (`moss_tts_nano`) - supported

Compact deployment-first MOSS-TTS model for real-time multilingual speech generation, lightweight integration, and zero-shot voice cloning.

<details>
<summary>2 packages</summary>

- **MOSS-TTS-Nano 100M Q8_0 GGUF** **(default)**: [`MOSS-TTS-Nano-100M-GGUF/moss-tts-nano-100m-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/MOSS-TTS-Nano-100M-GGUF/moss-tts-nano-100m-q8_0.gguf)
- **MOSS-TTS-Nano 100M BF16 GGUF**: [`MOSS-TTS-Nano-100M-GGUF/moss-tts-nano-100m-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/MOSS-TTS-Nano-100M-GGUF/moss-tts-nano-100m-bf16.gguf)

</details>

### NeuTTS Mini 1 (`neutts_mini`) - supported

Multilingual autoregressive speech synthesis with 24 kHz streaming audio.

<details>
<summary>1 package</summary>

- **NeuTTS Mini 1 Q8_0** **(default)**: [`NeuTTS-Mini-1-GGUF/neutts-mini-1-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/NeuTTS-Mini-1-GGUF/neutts-mini-1-q8_0.gguf)

</details>

### OmniVoice (`omnivoice`) - supported

Massively multilingual zero-shot TTS model from k2-fsa for 600+ languages, supporting short-reference voice cloning, attribute-based voice design, pronunciation controls, and nonverbal tags.

<details>
<summary>8 packages</summary>

- **OmniVoice Q8_0 GGUF** **(default)**: [`OmniVoice-GGUF/omnivoice-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/OmniVoice-GGUF/omnivoice-q8_0.gguf)
- **OmniVoice BF16 GGUF**: [`OmniVoice-GGUF/omnivoice-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/OmniVoice-GGUF/omnivoice-bf16.gguf)
- **OmniVoice F16 GGUF**: [`OmniVoice-GGUF/omnivoice-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/OmniVoice-GGUF/omnivoice-f16.gguf)
- **OmniVoice Safetensors (native)**: [repo root](https://huggingface.co/k2-fsa/OmniVoice/tree/main), 7 files
- **VoiceTut-TTS Egyptian Arabic Q8_0 GGUF**: [`voicetut-tts-q8_0.gguf`](https://huggingface.co/mohammedaly22/VoiceTut-TTS-GGUF/resolve/main/voicetut-tts-q8_0.gguf)
- **VoiceTut-TTS Egyptian Arabic F16 GGUF**: [`voicetut-tts-f16.gguf`](https://huggingface.co/mohammedaly22/VoiceTut-TTS-GGUF/resolve/main/voicetut-tts-f16.gguf)
- **OmniVoice NPU Generator Step-Graph Ladder (RK3588) (f16)**: [rk3588/omnivoice/](https://huggingface.co/wOvANAI/rknn-tts-engines/tree/main/rk3588/omnivoice), 5 files
- **OmniVoice NPU Generator Front-Shard Ladder (RK3588) (f16)**: [rk3588/omnivoice/](https://huggingface.co/wOvANAI/rknn-tts-engines/tree/main/rk3588/omnivoice), 5 files

</details>

### Plapre 3 (`plapre`) - supported

Danish speech synthesis with a Llama autoregressive decoder and Kanade audio codec. Streaming emits completed text chunks, not incremental codec frames.

<details>
<summary>2 packages</summary>

- **Plapre 3 BF16** **(default)**: [`Plapre-3-GGUF/plapre-3-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Plapre-3-GGUF/plapre-3-bf16.gguf)
- **Plapre 3 F32**: [`Plapre-3-GGUF/plapre-3-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Plapre-3-GGUF/plapre-3-f32.gguf)

</details>

### PocketTTS (`pocket_tts`) - supported

Kyutai 100M-parameter CPU-friendly TTS package set for real-time local synthesis and small-footprint voice cloning in English, French, German, Italian, Portuguese, and Spanish, plus Greek from the community fine-tune myned-ai/pocket-tts-greek.

<details>
<summary>15 packages</summary>

- **PocketTTS English Q8_0 GGUF** **(default)**: [`PocketTTS-GGUF/english/pocket-tts-english-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-GGUF/english/pocket-tts-english-q8_0.gguf), [`PocketTTS-GGUF/english/embeddings/alba.safetensors`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-GGUF/english/embeddings/alba.safetensors)
- **PocketTTS English BF16 GGUF**: [`PocketTTS-GGUF/english/pocket-tts-english-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-GGUF/english/pocket-tts-english-bf16.gguf), [`PocketTTS-GGUF/english/embeddings/alba.safetensors`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-GGUF/english/embeddings/alba.safetensors)
- **PocketTTS French Q8_0 GGUF**: [`PocketTTS-GGUF/french/pocket-tts-french-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-GGUF/french/pocket-tts-french-q8_0.gguf), [`PocketTTS-GGUF/french/embeddings/cosette.safetensors`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-GGUF/french/embeddings/cosette.safetensors)
- **PocketTTS French BF16 GGUF**: [`PocketTTS-GGUF/french/pocket-tts-french-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-GGUF/french/pocket-tts-french-bf16.gguf), [`PocketTTS-GGUF/french/embeddings/cosette.safetensors`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-GGUF/french/embeddings/cosette.safetensors)
- **PocketTTS German Q8_0 GGUF**: [`PocketTTS-GGUF/german/pocket-tts-german-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-GGUF/german/pocket-tts-german-q8_0.gguf)
- **PocketTTS German BF16 GGUF**: [`PocketTTS-GGUF/german/pocket-tts-german-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-GGUF/german/pocket-tts-german-bf16.gguf)
- **PocketTTS Italian Q8_0 GGUF**: [`PocketTTS-GGUF/italian/pocket-tts-italian-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-GGUF/italian/pocket-tts-italian-q8_0.gguf)
- **PocketTTS Italian BF16 GGUF**: [`PocketTTS-GGUF/italian/pocket-tts-italian-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-GGUF/italian/pocket-tts-italian-bf16.gguf)
- **PocketTTS Portuguese Q8_0 GGUF**: [`PocketTTS-GGUF/portuguese/pocket-tts-portuguese-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-GGUF/portuguese/pocket-tts-portuguese-q8_0.gguf)
- **PocketTTS Portuguese BF16 GGUF**: [`PocketTTS-GGUF/portuguese/pocket-tts-portuguese-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-GGUF/portuguese/pocket-tts-portuguese-bf16.gguf)
- **PocketTTS Spanish Q8_0 GGUF**: [`PocketTTS-GGUF/spanish/pocket-tts-spanish-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-GGUF/spanish/pocket-tts-spanish-q8_0.gguf)
- **PocketTTS Spanish BF16 GGUF**: [`PocketTTS-GGUF/spanish/pocket-tts-spanish-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-GGUF/spanish/pocket-tts-spanish-bf16.gguf)
- **PocketTTS Greek Q8_0 GGUF (community)**: [`PocketTTS-GGUF/greek/pocket-tts-greek-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-GGUF/greek/pocket-tts-greek-q8_0.gguf), [`PocketTTS-GGUF/greek/embeddings/eleni.safetensors`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-GGUF/greek/embeddings/eleni.safetensors)
- **PocketTTS Greek BF16 GGUF (community)**: [`PocketTTS-GGUF/greek/pocket-tts-greek-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-GGUF/greek/pocket-tts-greek-bf16.gguf), [`PocketTTS-GGUF/greek/embeddings/eleni.safetensors`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-GGUF/greek/embeddings/eleni.safetensors)
- **PocketTTS English Safetensors (native)**: [languages/english/](https://huggingface.co/kyutai/pocket-tts/tree/main/languages/english), 28 files **(gated: accept the repo license first)**

</details>

### Qwen3-TTS (`qwen3_tts`) - supported

Qwen3-TTS for controllable 10-language synthesis, 3-second voice cloning, CustomVoice, and VoiceDesign.

<details>
<summary>14 packages</summary>

- **Qwen3 TTS 12Hz 1.7B Base Q8_0 GGUF** **(default)**: [`Qwen3-TTS-12Hz-1.7B-Base-GGUF/qwen3-tts-12hz-1.7b-base-q8_0_v2.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Qwen3-TTS-12Hz-1.7B-Base-GGUF/qwen3-tts-12hz-1.7b-base-q8_0_v2.gguf)
- **Qwen3 TTS 12Hz 1.7B Base BF16 GGUF**: [`Qwen3-TTS-12Hz-1.7B-Base-GGUF/qwen3-tts-12hz-1.7b-base-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Qwen3-TTS-12Hz-1.7B-Base-GGUF/qwen3-tts-12hz-1.7b-base-bf16.gguf)
- **Qwen3 TTS 12Hz 1.7B Base Original-Dtype GGUF**: [`Qwen3-TTS-12Hz-1.7B-Base-GGUF/qwen3-tts-12hz-1.7b-base-orig.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Qwen3-TTS-12Hz-1.7B-Base-GGUF/qwen3-tts-12hz-1.7b-base-orig.gguf)
- **Qwen3 TTS 12Hz 1.7B CustomVoice Q8_0 GGUF**: [`Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF/qwen3-tts-12hz-1.7b-customvoice-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF/qwen3-tts-12hz-1.7b-customvoice-q8_0.gguf)
- **Qwen3 TTS 12Hz 1.7B CustomVoice BF16 GGUF**: [`Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF/qwen3-tts-12hz-1.7b-customvoice-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF/qwen3-tts-12hz-1.7b-customvoice-bf16.gguf)
- **Qwen3 TTS 12Hz 1.7B VoiceDesign Q8_0 GGUF**: [`Qwen3-TTS-12Hz-1.7B-VoiceDesign-GGUF/qwen3-tts-12hz-1.7b-voicedesign-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Qwen3-TTS-12Hz-1.7B-VoiceDesign-GGUF/qwen3-tts-12hz-1.7b-voicedesign-q8_0.gguf)
- **Qwen3 TTS 12Hz 1.7B VoiceDesign BF16 GGUF**: [`Qwen3-TTS-12Hz-1.7B-VoiceDesign-GGUF/qwen3-tts-12hz-1.7b-voicedesign-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Qwen3-TTS-12Hz-1.7B-VoiceDesign-GGUF/qwen3-tts-12hz-1.7b-voicedesign-bf16.gguf)
- **Qwen3 TTS 12Hz 0.6B Base Q8_0 GGUF**: [`Qwen3-TTS-12Hz-0.6B-Base-GGUF/qwen3-tts-12hz-0.6b-base-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Qwen3-TTS-12Hz-0.6B-Base-GGUF/qwen3-tts-12hz-0.6b-base-q8_0.gguf)
- **Qwen3 TTS 12Hz 0.6B Base BF16 GGUF**: [`Qwen3-TTS-12Hz-0.6B-Base-GGUF/qwen3-tts-12hz-0.6b-base-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Qwen3-TTS-12Hz-0.6B-Base-GGUF/qwen3-tts-12hz-0.6b-base-bf16.gguf)
- **Qwen3 TTS 12Hz 1.7B Base Safetensors (native)**: [repo root](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base/tree/main), 8 files
- **Qwen3 TTS 12Hz 0.6B CustomVoice Q8_0 GGUF**: [`Qwen3-TTS-12Hz-0.6B-CustomVoice-GGUF/qwen3-tts-12hz-0.6b-customvoice-q8_0.gguf`](https://huggingface.co/estebanstifli/audio.cpp-gguf/resolve/main/Qwen3-TTS-12Hz-0.6B-CustomVoice-GGUF/qwen3-tts-12hz-0.6b-customvoice-q8_0.gguf)
- **Qwen3 TTS 12Hz 0.6B CustomVoice BF16 GGUF**: [`Qwen3-TTS-12Hz-0.6B-CustomVoice-GGUF/qwen3-tts-12hz-0.6b-customvoice-bf16.gguf`](https://huggingface.co/estebanstifli/audio.cpp-gguf/resolve/main/Qwen3-TTS-12Hz-0.6B-CustomVoice-GGUF/qwen3-tts-12hz-0.6b-customvoice-bf16.gguf)
- **Qwen3 TTS 12Hz 0.6B CustomVoice Safetensors (native)**: [repo root](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice/tree/main), 8 files
- **Qwen3 TTS 12Hz 0.6B NPU Speech Decoder RKNN Pair (RK3588) (f16)**: [`rk3588/qwen3-tts/vocoder_stateful_16_fp16.rknn`](https://huggingface.co/wOvANAI/rknn-tts-engines/resolve/main/rk3588/qwen3-tts/vocoder_stateful_16_fp16.rknn), [`rk3588/qwen3-tts/vocoder_stateful_64b_fp16.rknn`](https://huggingface.co/wOvANAI/rknn-tts-engines/resolve/main/rk3588/qwen3-tts/vocoder_stateful_64b_fp16.rknn)

</details>

### VoxCPM1 (`voxcpm1`) - supported

OpenBMB VoxCPM 0.5B tokenizer-free TTS model supporting short-reference voice cloning and streaming output (16kHz).

<details>
<summary>1 package</summary>

- **VoxCPM 0.5B Q8_0 GGUF** **(default)**: [`VoxCPM1-GGUF/voxcpm-0.5b-q8_0-audiovae-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/VoxCPM1-GGUF/voxcpm-0.5b-q8_0-audiovae-f16.gguf)

</details>

### VoxCPM2 (`voxcpm2`) - supported

OpenBMB tokenizer-free TTS model supporting 30 languages and 9 Chinese dialects, with 48 kHz output, natural-language voice design, controllable short-reference voice cloning, and expressive style guidance.

<details>
<summary>5 packages</summary>

- **VoxCPM2 Q8_0 GGUF** **(default)**: [`VoxCPM2-GGUF/voxcpm2-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/VoxCPM2-GGUF/voxcpm2-q8_0.gguf)
- **VoxCPM2 BF16 GGUF**: [`VoxCPM2-GGUF/voxcpm2-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/VoxCPM2-GGUF/voxcpm2-bf16.gguf)
- **VoxCPM2 Original-Dtype GGUF**: [`VoxCPM2-GGUF/voxcpm2-orig.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/VoxCPM2-GGUF/voxcpm2-orig.gguf)
- **VocalRender-Pro (VoxCPM2) Original-Dtype GGUF**: [`VoxCPM2-GGUF/finetune/vocalrender-pro-orig.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/VoxCPM2-GGUF/finetune/vocalrender-pro-orig.gguf)
- **VoxCPM2 Safetensors (native)**: [`config.json`](https://huggingface.co/OpenBMB/VoxCPM2/resolve/main/config.json), [`model.safetensors`](https://huggingface.co/OpenBMB/VoxCPM2/resolve/main/model.safetensors), [`tokenizer.json`](https://huggingface.co/OpenBMB/VoxCPM2/resolve/main/tokenizer.json), [`tokenizer_config.json`](https://huggingface.co/OpenBMB/VoxCPM2/resolve/main/tokenizer_config.json)

</details>

### VoxMel (`voxmel_tts`) - supported

Wavelet-factorized continuous autoregressive English and Mandarin speech synthesis and reference-audio voice cloning.

<details>
<summary>2 packages</summary>

- **VoxMel 0.6B F16** **(default)**: [`VoxMel-TTS-GGUF/voxmel-tts-0.6b-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/VoxMel-TTS-GGUF/voxmel-tts-0.6b-f16.gguf)
- **VoxMel 0.6B Q8_0**: [`VoxMel-TTS-GGUF/voxmel-tts-0.6b-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/VoxMel-TTS-GGUF/voxmel-tts-0.6b-q8_0.gguf)

</details>

### Audio8 TTS (`audio8_tts`) - community

Audio8 TTS Realistic and Preview 0.6B DualAR text-to-speech model with expressive multilingual speech across yue, zh, nl, en, fr, de, it, ja, ko, pl, and es, automatic language handling, and rapid voice cloning from short reference samples.

<details>
<summary>3 packages</summary>

- **Audio8 TTS Realistic 0.6B Q8_0 GGUF** **(default)**: [`audio8-tts-realistic-0.6b-q8_0.gguf`](https://huggingface.co/audio-cpp/Audio8-TTS-Realistic-0.6b-GGUF/resolve/main/audio8-tts-realistic-0.6b-q8_0.gguf)
- **Audio8 TTS Realistic 0.6B BF16 GGUF**: [`audio8-tts-realistic-0.6b-bf16.gguf`](https://huggingface.co/audio-cpp/Audio8-TTS-Realistic-0.6b-GGUF/resolve/main/audio8-tts-realistic-0.6b-bf16.gguf)
- **Audio8 TTS Preview 0.6B Q8_0 GGUF**: [`audio8-tts-preview-0.6b-q8_0.gguf`](https://huggingface.co/js-byte/Audio8-TTS-Preview-0.6b-GGUF/resolve/main/audio8-tts-preview-0.6b-q8_0.gguf)

</details>

### F5-TTS (`f5_tts`) - community

Community F5-TTS flow-matching diffusion transformer for zero-shot voice cloning, including Arabic via the Habibi-TTS finetune (SWivid). Text conv conditioner, RoPE DiT, CFM sampler, Vocos vocoder.

<details>
<summary>9 packages</summary>

- **Habibi-TTS Unified (Arabic, multi-dialect) (orig)** **(default)**: [`habibi-unified/habibi-unified-orig.gguf`](https://huggingface.co/trklou/audio.cpp/resolve/main/habibi-unified/habibi-unified-orig.gguf), [`habibi-unified/vocab.txt`](https://huggingface.co/trklou/audio.cpp/resolve/main/habibi-unified/vocab.txt)
- **Vocos mel 24kHz vocoder (GGUF) (orig)**: [`vocos-mel-24khz/vocos-mel-24khz-orig.gguf`](https://huggingface.co/trklou/audio.cpp/resolve/main/vocos-mel-24khz/vocos-mel-24khz-orig.gguf)
- **Habibi-TTS ALG specialized checkpoint (GGUF) (orig)**: [`habibi-alg/habibi-alg-orig.gguf`](https://huggingface.co/trklou/audio.cpp/resolve/main/habibi-alg/habibi-alg-orig.gguf), [`habibi-alg/vocab.txt`](https://huggingface.co/trklou/audio.cpp/resolve/main/habibi-alg/vocab.txt)
- **Habibi-TTS EGY specialized checkpoint (GGUF) (orig)**: [`habibi-egy/habibi-egy-orig.gguf`](https://huggingface.co/trklou/audio.cpp/resolve/main/habibi-egy/habibi-egy-orig.gguf), [`habibi-egy/vocab.txt`](https://huggingface.co/trklou/audio.cpp/resolve/main/habibi-egy/vocab.txt)
- **Habibi-TTS IRQ specialized checkpoint (GGUF) (orig)**: [`habibi-irq/habibi-irq-orig.gguf`](https://huggingface.co/trklou/audio.cpp/resolve/main/habibi-irq/habibi-irq-orig.gguf), [`habibi-irq/vocab.txt`](https://huggingface.co/trklou/audio.cpp/resolve/main/habibi-irq/vocab.txt)
- **Habibi-TTS MAR specialized checkpoint (GGUF) (orig)**: [`habibi-mar/habibi-mar-orig.gguf`](https://huggingface.co/trklou/audio.cpp/resolve/main/habibi-mar/habibi-mar-orig.gguf), [`habibi-mar/vocab.txt`](https://huggingface.co/trklou/audio.cpp/resolve/main/habibi-mar/vocab.txt)
- **Habibi-TTS MSA specialized checkpoint (GGUF) (orig)**: [`habibi-msa/habibi-msa-orig.gguf`](https://huggingface.co/trklou/audio.cpp/resolve/main/habibi-msa/habibi-msa-orig.gguf), [`habibi-msa/vocab.txt`](https://huggingface.co/trklou/audio.cpp/resolve/main/habibi-msa/vocab.txt)
- **Habibi-TTS SAU specialized checkpoint (GGUF) (orig)**: [`habibi-sau/habibi-sau-orig.gguf`](https://huggingface.co/trklou/audio.cpp/resolve/main/habibi-sau/habibi-sau-orig.gguf), [`habibi-sau/vocab.txt`](https://huggingface.co/trklou/audio.cpp/resolve/main/habibi-sau/vocab.txt)
- **Habibi-TTS UAE specialized checkpoint (GGUF) (orig)**: [`habibi-uae/habibi-uae-orig.gguf`](https://huggingface.co/trklou/audio.cpp/resolve/main/habibi-uae/habibi-uae-orig.gguf), [`habibi-uae/vocab.txt`](https://huggingface.co/trklou/audio.cpp/resolve/main/habibi-uae/vocab.txt)

</details>

### GLM-TTS (`glm_tts`) - community

Community Chinese-English zero-shot speech synthesis and voice cloning with native Llama, Whisper-VQ, Flow/DiT, CAMPPlus, and HiFT execution.

<details>
<summary>1 package</summary>

- **GLM-TTS mixed Q8_0/F16 GGUF** **(default)**: [`Text to audio (TTS)/GLM-TTS_Q8.gguf`](https://huggingface.co/mirek190/audio.cpp/resolve/main/Text%20to%20audio%20%28TTS%29/GLM-TTS_Q8.gguf)

</details>

### Llama-OuteTTS 1.0 (`outetts`) - community

Llama-based open-weight TTS model for 23-language speech synthesis with one-shot voice cloning from short reference audio and automatic word-alignment support.

<details>
<summary>1 package</summary>

- **Llama-OuteTTS 1.0 1B Q8_0 GGUF** **(default)**: [`Text to audio (TTS)/Llama-OuteTTS-1.0-1B_Q8.gguf`](https://huggingface.co/mirek190/audio.cpp/resolve/main/Text%20to%20audio%20%28TTS%29/Llama-OuteTTS-1.0-1B_Q8.gguf)

</details>

### Sopro V2 Turbo (`sopro_tts`) - community

Community Sopro V2 Turbo (samuel-vitorino/sopro-v2-turbo): a 120M zero-shot voice-cloning TTS. SentencePiece text tokenizer, style-prefix conditioned autoregressive semantic LM over FSQ tokens, rectified-flow acoustic DiT and a Vocos ISTFT vocoder at 24 kHz.

<details>
<summary>2 packages</summary>

- **Sopro V2 Turbo F16 GGUF** **(default)**: [`sopro-v2-turbo-f16.gguf`](https://huggingface.co/samuel-vitorino/sopro-v2-turbo/resolve/main/sopro-v2-turbo-f16.gguf)
- **Sopro V2 Turbo (upstream safetensors) (orig)**: [repo root](https://huggingface.co/samuel-vitorino/sopro-v2-turbo/tree/main), 6 files

</details>

### VieNeu-TTS v3 Turbo (`vieneu_v3_turbo`) - community

On-device Vietnamese/English TTS (48 kHz) with instant voice cloning from 3-5 s of reference audio, by Phạm Nguyễn Ngọc Bảo (pnnbao97). Takes SEA-G2P phonemes as text input.

<details>
<summary>3 packages</summary>

- **VieNeu-TTS v3 Turbo Q8_0 GGUF** **(default)**: [`gguf/vieneu-v3-turbo-q8_0.gguf`](https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo/resolve/main/gguf/vieneu-v3-turbo-q8_0.gguf), [`gguf/voices/manifest.json`](https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo/resolve/main/gguf/voices/manifest.json), [`gguf/voices/minh_quan_pro/ref_codes.txt`](https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo/resolve/main/gguf/voices/minh_quan_pro/ref_codes.txt), [`gguf/voices/minh_quan_pro/speaker.emb.txt`](https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo/resolve/main/gguf/voices/minh_quan_pro/speaker.emb.txt)
- **VieNeu-TTS v3 Turbo BF16 GGUF**: [`gguf/vieneu-v3-turbo-bf16.gguf`](https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo/resolve/main/gguf/vieneu-v3-turbo-bf16.gguf), [`gguf/voices/manifest.json`](https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo/resolve/main/gguf/voices/manifest.json), [`gguf/voices/minh_quan_pro/ref_codes.txt`](https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo/resolve/main/gguf/voices/minh_quan_pro/ref_codes.txt), [`gguf/voices/minh_quan_pro/speaker.emb.txt`](https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo/resolve/main/gguf/voices/minh_quan_pro/speaker.emb.txt)
- **VieNeu-TTS v3 Turbo Q8_0 GGUF (first community port, July 2026 weights)**: [`model.gguf`](https://huggingface.co/phuocnguyen90/VieNeu-TTS-v3-Turbo-GGUF/resolve/main/model.gguf)

</details>

### ZipVoice (`zipvoice`) - community

Community ZipVoice / ZipVoice-Distill flow-matching TTS with a TTSZipformer backbone (U-Net downsampling stacks, compact relative position attention), duration prediction from prompt ratio, Euler solver with t-shift and classifier-free guidance, and Vocos mel-24kHz vocoder (k2-fsa/ZipVoice).

<details>
<summary>2 packages</summary>

- **ZipVoice-Distill GGUF (local conversion) (orig)** **(default)**: [`zipvoice-distill-orig.gguf`](https://huggingface.co/davidxifeng/zipvoice-gguf/resolve/main/zipvoice-distill-orig.gguf)
- **ZipVoice-Distill GGUF (Q8_0)**: [`zipvoice-distill-q8_0.gguf`](https://huggingface.co/davidxifeng/zipvoice-gguf/resolve/main/zipvoice-distill-q8_0.gguf)

</details>

### ZONOS2 (`zonos2`) - community

Zyphra ZONOS2: a 28-layer GQA/MoE TTS backbone (16 experts, EDA router) over 9 delayed 1024-entry DAC codebooks, decoded by the 44.1 kHz Descript Audio Codec, with ECAPA speaker-embedding cloning.

<details>
<summary>1 package</summary>

- **ZONOS2 Q8_0** **(default)**: [`zonos2-q8_0.gguf`](https://huggingface.co/Zyphra/ZONOS2-GGUF/resolve/main/zonos2-q8_0.gguf), [`dac.gguf`](https://huggingface.co/Zyphra/ZONOS2-GGUF/resolve/main/dac.gguf), [`spk-encoder.gguf`](https://huggingface.co/Zyphra/ZONOS2-GGUF/resolve/main/spk-encoder.gguf)

</details>

### ZONOS3-Mini (`zonos3`) - community

Zyphra ZONOS3-Mini: a GDN/attention latent-MoE TTS backbone with Full AttnRes over 10 delayed 4096-entry codebooks and a 44.1 kHz MR-iSTFT decoder, with speaker-embedding and raw-reference cloning.

<details>
<summary>2 packages</summary>

- **ZONOS3-Mini PTQ (q4_0)** **(default)**: [`gguf/backbone-ptq.gguf`](https://huggingface.co/Zyphra/ZONOS3-Mini/resolve/main/gguf/backbone-ptq.gguf), [`gguf/zac-keep2.gguf`](https://huggingface.co/Zyphra/ZONOS3-Mini/resolve/main/gguf/zac-keep2.gguf), [`gguf/spk-encoder.gguf`](https://huggingface.co/Zyphra/ZONOS3-Mini/resolve/main/gguf/spk-encoder.gguf)
- **ZONOS3-Mini PTQ + raw-reference encoder (q4_0)**: [gguf/](https://huggingface.co/Zyphra/ZONOS3-Mini/tree/main/gguf), 5 files

</details>

### ZONOS3-Small (`zonos3_small`) - community

Zyphra ZONOS3-Small: a 61B-parameter speech and text model (48 GDN/attention layers with Block AttnRes, 256-expert latent MoE, a wave encoder for input audio, 10-codebook 15 Hz codec at 44.1 kHz) for text-to-speech, cloning from reference audio, transcription and speech translation.

<details>
<summary>2 packages</summary>

- **ZONOS3-Small Q8_0** **(default)**: [`gguf/backbone-q8_0.gguf`](https://huggingface.co/Zyphra/ZONOS3-Small/resolve/39209811e793187767dc8cd633aee2314c5b44ae/gguf/backbone-q8_0.gguf), [`gguf/refcomp.gguf`](https://huggingface.co/Zyphra/ZONOS3-Small/resolve/39209811e793187767dc8cd633aee2314c5b44ae/gguf/refcomp.gguf), [`gguf/wave-encoder.gguf`](https://huggingface.co/Zyphra/ZONOS3-Small/resolve/39209811e793187767dc8cd633aee2314c5b44ae/gguf/wave-encoder.gguf), [`gguf/zac.gguf`](https://huggingface.co/Zyphra/ZONOS3-Small/resolve/39209811e793187767dc8cd633aee2314c5b44ae/gguf/zac.gguf)
- **ZONOS3-Small Q4_0 experts**: [`gguf/backbone-q4_0.gguf`](https://huggingface.co/Zyphra/ZONOS3-Small/resolve/39209811e793187767dc8cd633aee2314c5b44ae/gguf/backbone-q4_0.gguf), [`gguf/refcomp.gguf`](https://huggingface.co/Zyphra/ZONOS3-Small/resolve/39209811e793187767dc8cd633aee2314c5b44ae/gguf/refcomp.gguf), [`gguf/wave-encoder.gguf`](https://huggingface.co/Zyphra/ZONOS3-Small/resolve/39209811e793187767dc8cd633aee2314c5b44ae/gguf/wave-encoder.gguf), [`gguf/zac.gguf`](https://huggingface.co/Zyphra/ZONOS3-Small/resolve/39209811e793187767dc8cd633aee2314c5b44ae/gguf/zac.gguf)

</details>

### AuK (`auk`) - experimental

Tencent AuK base and AuK-Flash speech generation and editing models.

<details>
<summary>9 packages</summary>

- **AuK Base F32** **(default)**: [repo root](https://huggingface.co/audio-cpp/AuK-Base-and-Flash-GGUF/tree/main), 5 files
- **AuK Base F16**: [repo root](https://huggingface.co/audio-cpp/AuK-Base-and-Flash-GGUF/tree/main), 5 files
- **AuK Base Q8_0**: [repo root](https://huggingface.co/audio-cpp/AuK-Base-and-Flash-GGUF/tree/main), 5 files
- **AuK-Flash F32**: [repo root](https://huggingface.co/audio-cpp/AuK-Base-and-Flash-GGUF/tree/main), 5 files
- **AuK-Flash F16**: [repo root](https://huggingface.co/audio-cpp/AuK-Base-and-Flash-GGUF/tree/main), 5 files
- **AuK-Flash Q8_0**: [repo root](https://huggingface.co/audio-cpp/AuK-Base-and-Flash-GGUF/tree/main), 5 files
- **AuK Qwen BF16**: [repo root](https://huggingface.co/audio-cpp/AuK-Base-and-Flash-GGUF/tree/main), 5 files
- **AuK Qwen Q8_0**: [repo root](https://huggingface.co/audio-cpp/AuK-Base-and-Flash-GGUF/tree/main), 5 files
- **AuK VAE F32**: [repo root](https://huggingface.co/audio-cpp/AuK-Base-and-Flash-GGUF/tree/main), 5 files

</details>

### Confucius4-TTS (`confucius4_tts`) - experimental

Confucius4-TTS is a multilingual voice-cloning TTS model packaged for audio.cpp with offline and streaming generation. It uses reference speech, language-aware text normalization, T2S semantic generation, S2A flow matching, style encoding, semantic audio features, and BigVGAN vocoding.

<details>
<summary>1 package</summary>

- **Confucius4-TTS Original-Dtype GGUF** **(default)**: [`Confucius4-TTS-GGUF/confucius4-tts-orig.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Confucius4-TTS-GGUF/confucius4-tts-orig.gguf)

</details>

### DramaBox (`dramabox`) - experimental

DramaBox is an English expressive TTS and voice-cloning model packaged for audio.cpp as a standalone GGUF bundle. It combines Gemma text conditioning, diffusion sampling, reference-audio conditioning, long-form chunking, and 48 kHz stereo output.

<details>
<summary>1 package</summary>

- **DramaBox Q8_0 GGUF** **(default)**: [`DramaBox-GGUF/dramabox-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/DramaBox-GGUF/dramabox-q8_0.gguf)

</details>

### Echo-TTS (`echo_tts`) - experimental

Echo-TTS is an English zero-shot voice-cloning TTS model packaged for audio.cpp. A 2.8B diffusion transformer generates 80-D latents in PCA space which the Fish S1-DAC decodes to 44.1 kHz audio. Generation is a fixed 29.72 s window (640 latents).

<details>
<summary>2 packages</summary>

- **Echo-TTS Q8_0 GGUF** **(default)**: [`echo-tts-q8_0.gguf`](https://huggingface.co/dignome/Echo-TTS/resolve/919681c9906c88963352d5f96e0f732ddd3989ce/echo-tts-q8_0.gguf)
- **Echo-TTS F16 GGUF**: [`echo-tts-f16.gguf`](https://huggingface.co/dignome/Echo-TTS/resolve/919681c9906c88963352d5f96e0f732ddd3989ce/echo-tts-f16.gguf)

</details>

### FireRedAudio (`firered_audio`) - experimental

FireRedAudio native GGUF package for generation paths backed by a Qwen3.5 hybrid backbone, FireRed RedAE conditioning, RedPatchEncoder, RedDiT latent flow, and RedAE waveform decoding.

<details>
<summary>2 packages</summary>

- **FireRedAudio Orig GGUF**: [`FireRedAudio-GGUF/firered-audio-orig.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/FireRedAudio-GGUF/firered-audio-orig.gguf)
- **FireRedAudio Q8_0 GGUF** **(default)**: [`FireRedAudio-GGUF/firered-audio-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/FireRedAudio-GGUF/firered-audio-q8_0.gguf)

</details>

### FireRedTTS3 (`fireredtts3`) - experimental

FireRedTTS3 family for Base zero-shot voice cloning and Instruct instruction-conditioned TTS, voice design, semantic edit, and acoustic edit with Qwen3 autoregressive hidden-state generation, FireRed DiT latent patch flow, and RedAE waveform decoding.

<details>
<summary>4 packages</summary>

- **FireRedTTS3 Instruct Orig GGUF**: [`FireRedTTS3-Instruct-GGUF/fireredtts3-instruct-orig.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/FireRedTTS3-Instruct-GGUF/fireredtts3-instruct-orig.gguf)
- **FireRedTTS3 Instruct Q8_0 GGUF** **(default)**: [`FireRedTTS3-Instruct-GGUF/fireredtts3-instruct-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/FireRedTTS3-Instruct-GGUF/fireredtts3-instruct-q8_0.gguf)
- **FireRedTTS3 Base Orig GGUF**: [`FireRedTTS3-Base-GGUF/fireredtts3-base-orig.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/FireRedTTS3-Base-GGUF/fireredtts3-base-orig.gguf)
- **FireRedTTS3 Base Q8_0 GGUF**: [`FireRedTTS3-Base-GGUF/fireredtts3-base-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/FireRedTTS3-Base-GGUF/fireredtts3-base-q8_0.gguf)

</details>

### Fish Audio Drama 3 (`fish_drama3`) - experimental

Fish Audio Drama 3 native MoE speech generation, voice cloning, and continuation.

<details>
<summary>5 packages</summary>

- **Drama 3 Q4_K experts / Q8_0 backbone** **(default)**: [`drama-3-backbone-8bit-experts-Q4_K_S.gguf`](https://huggingface.co/Jmica/Drama-3-GGUF/resolve/main/drama-3-backbone-8bit-experts-Q4_K_S.gguf)
- **Drama 3 Q3_K experts / Q8_0 backbone (q3_k_s)**: [`drama-3-backbone-8bit-experts-Q3_K_S.gguf`](https://huggingface.co/Jmica/Drama-3-GGUF/resolve/main/drama-3-backbone-8bit-experts-Q3_K_S.gguf)
- **Drama 3 Q2_K experts / Q8_0 backbone**: [`drama-3-backbone-8bit-experts-Q2_K.gguf`](https://huggingface.co/Jmica/Drama-3-GGUF/resolve/main/drama-3-backbone-8bit-experts-Q2_K.gguf)
- **Drama 3 Q4_K experts / Q4_K backbone**: [`drama-3-backbone-4bit-experts-Q4_K_S.gguf`](https://huggingface.co/Jmica/Drama-3-GGUF/resolve/main/drama-3-backbone-4bit-experts-Q4_K_S.gguf)
- **Drama3-small IQ3_XXS**: [`drama3-small-IQ3_XXS.gguf`](https://huggingface.co/pentacoxian-dev/drama3-small-GGUF/resolve/main/drama3-small-IQ3_XXS.gguf)

</details>

### Irodori-TTS v5 (`irodori_tts_v5`) - experimental

Japanese TTS with RF and MeanFlow v5 checkpoints: voice and style captions, annotation tags, zero-shot voice cloning, automatic duration prediction and continuation of preceding speech.

<details>
<summary>4 packages</summary>

- **Irodori-TTS v5 Small RF Q8_0 GGUF** **(default)**: [`Irodori-TTS-v5-Small-GGUF/irodori-tts-v5-small-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Irodori-TTS-v5-Small-GGUF/irodori-tts-v5-small-q8_0.gguf)
- **Irodori-TTS v5 Small RF F16 GGUF**: [`Irodori-TTS-v5-Small-GGUF/irodori-tts-v5-small-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Irodori-TTS-v5-Small-GGUF/irodori-tts-v5-small-f16.gguf)
- **Irodori-TTS v5 Small MeanFlow Q8_0 GGUF**: [`Irodori-TTS-v5-Small-GGUF/irodori-tts-v5-small-mf-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Irodori-TTS-v5-Small-GGUF/irodori-tts-v5-small-mf-q8_0.gguf)
- **Irodori-TTS v5 Small MeanFlow F16 GGUF**: [`Irodori-TTS-v5-Small-GGUF/irodori-tts-v5-small-mf-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Irodori-TTS-v5-Small-GGUF/irodori-tts-v5-small-mf-f16.gguf)

</details>

### Kitten TTS 2 (`kitten_tts2`) - experimental

Native multilingual Kitten TTS 2 Qwen3 speech generation, S3 meanflow decoder, and reference-audio voice cloning.

<details>
<summary>5 packages</summary>

- **Kitten TTS 2 BF16 GGUF (Previous Checkpoint)**: [repo root](https://huggingface.co/dignome/kitten_tts2/tree/main), 6 files
- **Kitten TTS 2 Q8 GGUF (Previous Checkpoint) (q8_0)**: [repo root](https://huggingface.co/dignome/kitten_tts2/tree/main), 6 files
- **Kitten TTS 2 Hybrid Q4 GGUF (Previous Checkpoint, Experimental) (q4_0)**: [repo root](https://huggingface.co/dignome/kitten_tts2/tree/main), 6 files
- **Kitten TTS 2 2026-10-21 Q8 GGUF (q8_0)** **(default)**: [`KittenTTS2-GGUF/kitten-tts2-20261021-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/KittenTTS2-GGUF/kitten-tts2-20261021-q8_0.gguf)
- **Kitten TTS 2 2026-10-21 Q4 GGUF (BF16 Embedding) (q4_0)**: [`KittenTTS2-GGUF/kitten-tts2-20261021-q4_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/KittenTTS2-GGUF/kitten-tts2-20261021-q4_0.gguf)

</details>

### KugelAudio-0-Open (`kugelaudio`) - experimental

KugelAudio text-to-speech with preset voices, optional acoustic-encoder reference-audio cloning, and incremental output.

<details>
<summary>3 packages</summary>

- **KugelAudio-0-Open BF16 GGUF**: [`KugelAudio-0-Open-GGUF/kugelaudio-0-open-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/KugelAudio-0-Open-GGUF/kugelaudio-0-open-bf16.gguf)
- **KugelAudio-0-Open Q8_0 GGUF** **(default)**: [`KugelAudio-0-Open-GGUF/kugelaudio-0-open-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/KugelAudio-0-Open-GGUF/kugelaudio-0-open-q8_0.gguf)
- **KugelAudio-0-Open Q4_K GGUF**: [`KugelAudio-0-Open-GGUF/kugelaudio-0-open-q4_k.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/KugelAudio-0-Open-GGUF/kugelaudio-0-open-q4_k.gguf)

</details>

### LongCat-AudioDiT2 NAR 3.5B DMDR (`longcat_audiodit2`) - experimental

Two-step non-autoregressive diffusion speech synthesis and zero-shot voice cloning with a UMT5 encoder and continuous WavVAE.

<details>
<summary>2 packages</summary>

- **LongCat-AudioDiT2 NAR 3.5B DMDR F16** **(default)**: [`longcat-audiodit2-nar-3.5b-dmdr-f16.gguf`](https://huggingface.co/audio-cpp/LongCat-AudioDiT2-GGUF/resolve/main/longcat-audiodit2-nar-3.5b-dmdr-f16.gguf)
- **LongCat-AudioDiT2 NAR 3.5B DMDR Q8_0**: [`longcat-audiodit2-nar-3.5b-dmdr-q8_0.gguf`](https://huggingface.co/audio-cpp/LongCat-AudioDiT2-GGUF/resolve/main/longcat-audiodit2-nar-3.5b-dmdr-q8_0.gguf)

</details>

### M5-TTS (`m5_tts`) - experimental

Multilingual autoregressive speech synthesis and reference-audio voice cloning with a Qwen3 speech codec.

<details>
<summary>4 packages</summary>

- **M5-TTS 50M VoiceClone F16** **(default)**: [`M5-TTS-GGUF/m5-tts-50m-voiceclone-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/M5-TTS-GGUF/m5-tts-50m-voiceclone-f16.gguf)
- **M5-TTS 50M VoiceClone Q8_0**: [`M5-TTS-GGUF/m5-tts-50m-voiceclone-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/M5-TTS-GGUF/m5-tts-50m-voiceclone-q8_0.gguf)
- **M5-TTS 50M CustomVoice F16**: [`M5-TTS-GGUF/m5-tts-50m-customvoice-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/M5-TTS-GGUF/m5-tts-50m-customvoice-f16.gguf)
- **M5-TTS 50M CustomVoice Q8_0**: [`M5-TTS-GGUF/m5-tts-50m-customvoice-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/M5-TTS-GGUF/m5-tts-50m-customvoice-q8_0.gguf)

</details>

### Ming 3.0 Audio Tiny (`ming3_audio`) - experimental

Whisper audio encoder and hybrid KDA/MLA mixture-of-experts Thinker, with a separate continuous-latent Talker for spoken responses.

<details>
<summary>3 packages</summary>

- **Ming 3.0 Audio Tiny BF16** **(default)**: [`ming-3.0-audio-tiny-bf16.gguf`](https://huggingface.co/audio-cpp/Ming-3.0-Audio-Tiny-GGUF/resolve/main/ming-3.0-audio-tiny-bf16.gguf)
- **Ming 3.0 Audio Tiny Q8_0 Experts**: [`ming-3.0-audio-tiny-q8_0.gguf`](https://huggingface.co/audio-cpp/Ming-3.0-Audio-Tiny-GGUF/resolve/main/ming-3.0-audio-tiny-q8_0.gguf)
- **Ming 3.0 Audio Tiny Q4_K Experts**: [`ming-3.0-audio-tiny-q4_k.gguf`](https://huggingface.co/audio-cpp/Ming-3.0-Audio-Tiny-GGUF/resolve/main/ming-3.0-audio-tiny-q4_k.gguf)

</details>

### MiraTTS (`mira_tts`) - experimental

MiraTTS is a community voice-cloning TTS model with a Qwen2 autoregressive speech-token generator, ECAPA/Perceiver speaker tokenizer, conditional acoustic processor, and DAC decoder.

No downloadable packages in the spec.

### MOSS-TTS-v1.5 (`moss_tts_v15`) - experimental

8B delay-pattern MOSS-TTS: zero-shot voice cloning from a short reference, 24 kHz, with an explicit duration budget.

<details>
<summary>3 packages</summary>

- **MOSS-TTS-v1.5 Q8_0 GGUF** **(default)**: [`moss_tts_v15_q8_0_codec_f16.gguf`](https://huggingface.co/christopherthompson81/MOSS-TTS-v1.5-GGUF/resolve/main/moss_tts_v15_q8_0_codec_f16.gguf)
- **MOSS-TTS-v1.5 Q4_K GGUF**: [`moss_tts_v15_q4_k_codec_f16.gguf`](https://huggingface.co/christopherthompson81/MOSS-TTS-v1.5-GGUF/resolve/main/moss_tts_v15_q4_k_codec_f16.gguf)
- **MOSS-TTS-v1.5 BF16 GGUF**: [`moss_tts_v15_bf16_codec_f16.gguf`](https://huggingface.co/christopherthompson81/MOSS-TTS-v1.5-GGUF/resolve/main/moss_tts_v15_bf16_codec_f16.gguf)

</details>

### MOSS-TTSD (`moss_ttsd`) - experimental

8B delay-pattern dialogue TTS: speaker-tagged conversation in one take, with per-speaker zero-shot voice cloning. 24 kHz, 16 codebooks.

<details>
<summary>3 packages</summary>

- **MOSS-TTSD Q8_0 GGUF** **(default)**: [`moss_ttsd_q8_0_codec_f16.gguf`](https://huggingface.co/christopherthompson81/MOSS-TTSD-GGUF/resolve/main/moss_ttsd_q8_0_codec_f16.gguf)
- **MOSS-TTSD Q4_K GGUF (f16 heads)**: [`moss_ttsd_q4_k_codec_f16.gguf`](https://huggingface.co/christopherthompson81/MOSS-TTSD-GGUF/resolve/main/moss_ttsd_q4_k_codec_f16.gguf)
- **MOSS-TTSD BF16 GGUF**: [`moss_ttsd_bf16_codec_f16.gguf`](https://huggingface.co/christopherthompson81/MOSS-TTSD-GGUF/resolve/main/moss_ttsd_bf16_codec_f16.gguf)

</details>

### PocketTTS Small (`pocket_tts_small`) - experimental

English PocketTTS Small 18m, 7m, and 2m models, with regular and ReFL variants, for text-to-speech and voice cloning.

<details>
<summary>6 packages</summary>

- **PocketTTS Small English 18m ReFL F32 GGUF** **(default)**: [`PocketTTS-Small-GGUF/english-18m-refl/english-18m-refl-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-Small-GGUF/english-18m-refl/english-18m-refl-f32.gguf), [`PocketTTS-Small-GGUF/english-18m-refl/embeddings/alba.safetensors`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-Small-GGUF/english-18m-refl/embeddings/alba.safetensors)
- **PocketTTS Small English 18m F32 GGUF**: [`PocketTTS-Small-GGUF/english-18m/english-18m-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-Small-GGUF/english-18m/english-18m-f32.gguf), [`PocketTTS-Small-GGUF/english-18m/embeddings/alba.safetensors`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-Small-GGUF/english-18m/embeddings/alba.safetensors)
- **PocketTTS Small English 7m ReFL F32 GGUF**: [`PocketTTS-Small-GGUF/english-7m-refl/english-7m-refl-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-Small-GGUF/english-7m-refl/english-7m-refl-f32.gguf), [`PocketTTS-Small-GGUF/english-7m-refl/embeddings/alba.safetensors`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-Small-GGUF/english-7m-refl/embeddings/alba.safetensors)
- **PocketTTS Small English 7m F32 GGUF**: [`PocketTTS-Small-GGUF/english-7m/english-7m-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-Small-GGUF/english-7m/english-7m-f32.gguf), [`PocketTTS-Small-GGUF/english-7m/embeddings/alba.safetensors`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-Small-GGUF/english-7m/embeddings/alba.safetensors)
- **PocketTTS Small English 2m ReFL F32 GGUF**: [`PocketTTS-Small-GGUF/english-2m-refl/english-2m-refl-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-Small-GGUF/english-2m-refl/english-2m-refl-f32.gguf), [`PocketTTS-Small-GGUF/english-2m-refl/embeddings/alba.safetensors`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-Small-GGUF/english-2m-refl/embeddings/alba.safetensors)
- **PocketTTS Small English 2m F32 GGUF**: [`PocketTTS-Small-GGUF/english-2m/english-2m-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-Small-GGUF/english-2m/english-2m-f32.gguf), [`PocketTTS-Small-GGUF/english-2m/embeddings/alba.safetensors`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PocketTTS-Small-GGUF/english-2m/embeddings/alba.safetensors)

</details>

### Reverb-TTS (`reverb`) - experimental

Software Mansion's 297M-parameter zero-shot voice-cloning TTS for seven languages: a pruned and retrained OmniVoice with prefix-cached masked-diffusion sampling. Reuses the OmniVoice text tokenizer and Higgs Audio v2 codec.

<details>
<summary>2 packages</summary>

- **Reverb-TTS Q8_0 GGUF** **(default)**: [`reverb-tts-q8_0.gguf`](https://huggingface.co/JRufer/Reverb-TTS-GGUF/resolve/main/reverb-tts-q8_0.gguf)
- **Reverb-TTS F16 GGUF**: [`reverb-tts-f16.gguf`](https://huggingface.co/JRufer/Reverb-TTS-GGUF/resolve/main/reverb-tts-f16.gguf)

</details>

### VoXtream3 (`voxtream3`) - experimental

Text in twelve languages and multilingual IPA speech synthesis with voice cloning and streaming.

<details>
<summary>3 packages</summary>

- **VoXtream3 GGUF Q8_0** **(default)**: [`VoXtream3-GGUF/voxtream3-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/VoXtream3-GGUF/voxtream3-q8_0.gguf)
- **VoXtream3 GGUF F16**: [`VoXtream3-GGUF/voxtream3-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/VoXtream3-GGUF/voxtream3-f16.gguf)
- **VoXtream3 GGUF Native**: [`VoXtream3-GGUF/voxtream3-native.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/VoXtream3-GGUF/voxtream3-native.gguf)

</details>

## Singing voice conversion


### Seed-VC (`seed_vc`) - supported

Zero-shot voice conversion and singing voice conversion model for transferring timbre and style from reference audio, with low-latency realtime conversion and optional lightweight fine-tuning.

<details>
<summary>4 packages</summary>

- **SeedVC-MLX Q8_0 GGUF** **(default)**: [`SeedVC-MLX-GGUF/seed-vc-mlx-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/SeedVC-MLX-GGUF/seed-vc-mlx-q8_0.gguf)
- **SeedVC-MLX F16 GGUF**: [`SeedVC-MLX-GGUF/seed-vc-mlx-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/SeedVC-MLX-GGUF/seed-vc-mlx-f16.gguf)
- **SeedVC-MLX Original-Dtype GGUF**: [`SeedVC-MLX-GGUF/seed-vc-mlx-orig.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/SeedVC-MLX-GGUF/seed-vc-mlx-orig.gguf)
- **SeedVC-MLX Safetensors (native)**: [repo root](https://huggingface.co/mlx-community/SeedVC-MLX/tree/main), 28 files

</details>

### SoulX-Singer (`soulx_singer`) - supported

Reference-conditioned singing synthesis and singing voice conversion.

<details>
<summary>4 packages</summary>

- **SoulX-Singer SVS Q8_0** **(default)**: [`SoulX-Singer-GGUF/soulx-singer-q8_0.gguf`](https://huggingface.co/audio-cpp/SoulX-Singer-GGUF/resolve/main/SoulX-Singer-GGUF/soulx-singer-q8_0.gguf)
- **SoulX-Singer SVS F16**: [`SoulX-Singer-GGUF/soulx-singer-f16.gguf`](https://huggingface.co/audio-cpp/SoulX-Singer-GGUF/resolve/main/SoulX-Singer-GGUF/soulx-singer-f16.gguf)
- **SoulX-Singer SVC Q8_0**: [`SoulX-Singer-SVC-GGUF/soulx-singer-svc-q8_0.gguf`](https://huggingface.co/audio-cpp/SoulX-Singer-GGUF/resolve/main/SoulX-Singer-SVC-GGUF/soulx-singer-svc-q8_0.gguf)
- **SoulX-Singer SVC F16**: [`SoulX-Singer-SVC-GGUF/soulx-singer-svc-f16.gguf`](https://huggingface.co/audio-cpp/SoulX-Singer-GGUF/resolve/main/SoulX-Singer-SVC-GGUF/soulx-singer-svc-f16.gguf)

</details>

### Vevo2 (`vevo2`) - supported

Unified controllable framework for English and Chinese speech and singing voice generation, voice conversion, and editing, with tokenizers that disentangle content, prosody, melody, style, and timbre.

<details>
<summary>3 packages</summary>

- **Vevo2 Q8_0 GGUF** **(default)**: [`Vevo2-GGUF/vevo2-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Vevo2-GGUF/vevo2-q8_0.gguf)
- **Vevo2 F16 GGUF**: [`Vevo2-GGUF/vevo2-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Vevo2-GGUF/vevo2-f16.gguf)
- **Vevo2 Original-Dtype GGUF**: [`Vevo2-GGUF/vevo2-orig.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Vevo2-GGUF/vevo2-orig.gguf)

</details>

## Speech recognition (ASR)


### Audio Flamingo 3 / Next / Music Flamingo (`audio_flamingo`) - supported

Audio Flamingo 3, Audio Flamingo Next, and Music Flamingo for transcription, captioning, and audio questions, with optional PEFT LoRA and SpotSound temporal grounding.

<details>
<summary>7 packages</summary>

- **Audio Flamingo Next GGUF Q4_K** **(default)**: [`audio-flamingo-next-q4_k.gguf`](https://huggingface.co/audio-cpp/Audio-Flamingo-GGUF/resolve/main/audio-flamingo-next-q4_k.gguf)
- **Audio Flamingo Next GGUF Q8_0**: [`audio-flamingo-next-q8_0.gguf`](https://huggingface.co/audio-cpp/Audio-Flamingo-GGUF/resolve/main/audio-flamingo-next-q8_0.gguf)
- **Audio Flamingo Next GGUF BF16**: [`audio-flamingo-next-bf16.gguf`](https://huggingface.co/audio-cpp/Audio-Flamingo-GGUF/resolve/main/audio-flamingo-next-bf16.gguf)
- **Audio Flamingo 3 GGUF Q4_K**: [`audio-flamingo-3-q4_k.gguf`](https://huggingface.co/audio-cpp/Audio-Flamingo-GGUF/resolve/main/audio-flamingo-3-q4_k.gguf)
- **Audio Flamingo 3 GGUF Q8_0**: [`audio-flamingo-3-q8_0.gguf`](https://huggingface.co/audio-cpp/Audio-Flamingo-GGUF/resolve/main/audio-flamingo-3-q8_0.gguf)
- **Audio Flamingo 3 GGUF BF16**: [`audio-flamingo-3-bf16.gguf`](https://huggingface.co/audio-cpp/Audio-Flamingo-GGUF/resolve/main/audio-flamingo-3-bf16.gguf)
- **Music Flamingo 2601 GGUF Q8_0**: [`music-flamingo-2601-q8_0.gguf`](https://huggingface.co/audio-cpp/Audio-Flamingo-GGUF/resolve/main/music-flamingo-2601-q8_0.gguf)

</details>

### Canary 180M Flash (`canary_asr`) - supported

NVIDIA Canary multilingual speech recognition and speech translation.

<details>
<summary>2 packages</summary>

- **Canary 180M Flash GGUF F32** **(default)**: [`Canary-180M-Flash-GGUF/canary-180m-flash-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Canary-180M-Flash-GGUF/canary-180m-flash-f32.gguf)
- **Canary 180M Flash GGUF Q8_0**: [`Canary-180M-Flash-GGUF/canary-180m-flash-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Canary-180M-Flash-GGUF/canary-180m-flash-q8_0.gguf)

</details>

### Citrinet ASR (`citrinet_asr`) - supported

NVIDIA CitriNet-family end-to-end English ASR model using a convolutional CTC architecture optimized for transcribing speech segments to text.

<details>
<summary>1 package</summary>

- **Citrinet ASR Q8_0 GGUF** **(default)**: [`Citrinet-ASR-GGUF/citrinet-asr-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Citrinet-ASR-GGUF/citrinet-asr-q8_0.gguf)

</details>

### Cohere Transcribe (`cohere_asr`) - supported

Cohere multilingual speech transcription with punctuation control.

<details>
<summary>3 packages</summary>

- **Cohere Transcribe GGUF BF16** **(default)**: [`Cohere-Transcribe-GGUF/cohere-transcribe-03-2026-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Cohere-Transcribe-GGUF/cohere-transcribe-03-2026-bf16.gguf)
- **Cohere Transcribe GGUF Q8_0**: [`Cohere-Transcribe-GGUF/cohere-transcribe-03-2026-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Cohere-Transcribe-GGUF/cohere-transcribe-03-2026-q8_0.gguf)
- **Cohere Transcribe GGUF Q4_0**: [`Cohere-Transcribe-GGUF/cohere-transcribe-03-2026-q4_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Cohere-Transcribe-GGUF/cohere-transcribe-03-2026-q4_0.gguf)

</details>

### Cohere Transcribe 2.0 (`cohere_asr2`) - supported

Cohere Transcribe 2.0 and Nano multilingual speech recognition.

<details>
<summary>4 packages</summary>

- **Nano GGUF Q8_0** **(default)**: [`Cohere-Transcribe-2-GGUF/cohere-transcribe-2.0-nano-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Cohere-Transcribe-2-GGUF/cohere-transcribe-2.0-nano-q8_0.gguf)
- **Nano GGUF BF16**: [`Cohere-Transcribe-2-GGUF/cohere-transcribe-2.0-nano-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Cohere-Transcribe-2-GGUF/cohere-transcribe-2.0-nano-bf16.gguf)
- **2B GGUF Q8_0**: [`Cohere-Transcribe-2-GGUF/cohere-transcribe-2.0-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Cohere-Transcribe-2-GGUF/cohere-transcribe-2.0-q8_0.gguf)
- **2B GGUF BF16**: [`Cohere-Transcribe-2-GGUF/cohere-transcribe-2.0-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Cohere-Transcribe-2-GGUF/cohere-transcribe-2.0-bf16.gguf)

</details>

### CrisperWhisper 2.0 (`crisperwhisper`) - supported

Whisper-based verbatim and intended speech transcription.

<details>
<summary>5 packages</summary>

- **CrisperWhisper 2.0 Large GGUF BF16**: [`CrisperWhisper2.0-GGUF/crisperwhisper-2-large-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/CrisperWhisper2.0-GGUF/crisperwhisper-2-large-bf16.gguf)
- **CrisperWhisper 2.0 Large GGUF Q8_0** **(default)**: [`CrisperWhisper2.0-GGUF/crisperwhisper-2-large-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/CrisperWhisper2.0-GGUF/crisperwhisper-2-large-q8_0.gguf)
- **CrisperWhisper 2.0 Large GGUF Q4_K**: [`CrisperWhisper2.0-GGUF/crisperwhisper-2-large-q4_k.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/CrisperWhisper2.0-GGUF/crisperwhisper-2-large-q4_k.gguf)
- **Whisper large-v3-turbo GGUF Q8_0**: [`whisper-large-v3-turbo-q8_0.gguf`](https://huggingface.co/amx-community/whisper-large-v3-turbo-GGUF/resolve/f9fa6fb36f38952b8d7fcce6e2272ae7429c78ea/whisper-large-v3-turbo-q8_0.gguf)
- **TheWhisper large-v3-turbo GGUF Q8_0**: [`thewhisper-large-v3-turbo-q8_0.gguf`](https://huggingface.co/amx-community/TheWhisper-large-v3-turbo-GGUF/resolve/bd5bef575f67570f356aa5d6c5b2e599aee2bf60/thewhisper-large-v3-turbo-q8_0.gguf)

</details>

### GigaAM ASR (`gigaam_asr`) - supported

GigaAM v3 and Multilingual Conformer; GigaAM-v4 and Multilingual-v2 Zapformer speech recognition.

<details>
<summary>10 packages</summary>

- **GigaAM v3 CTC F16 GGUF** **(default)**: [`GigaAM-ASR-GGUF/gigaam-v3-ctc-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/GigaAM-ASR-GGUF/gigaam-v3-ctc-f16.gguf)
- **GigaAM v3 RNN-T F16 GGUF**: [`GigaAM-ASR-GGUF/gigaam-v3-rnnt-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/GigaAM-ASR-GGUF/gigaam-v3-rnnt-f16.gguf)
- **GigaAM v3 E2E CTC F16 GGUF**: [`GigaAM-ASR-GGUF/gigaam-v3-e2e-ctc-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/GigaAM-ASR-GGUF/gigaam-v3-e2e-ctc-f16.gguf)
- **GigaAM v3 E2E RNN-T F16 GGUF**: [`GigaAM-ASR-GGUF/gigaam-v3-e2e-rnnt-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/GigaAM-ASR-GGUF/gigaam-v3-e2e-rnnt-f16.gguf)
- **GigaAM Multilingual CTC F32 GGUF**: [`GigaAM-ASR-GGUF/gigaam-multilingual-ctc-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/GigaAM-ASR-GGUF/gigaam-multilingual-ctc-f32.gguf)
- **GigaAM Multilingual CTC F16 GGUF**: [`GigaAM-ASR-GGUF/gigaam-multilingual-ctc-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/GigaAM-ASR-GGUF/gigaam-multilingual-ctc-f16.gguf)
- **GigaAM Multilingual Large CTC F32 GGUF**: [`GigaAM-ASR-GGUF/gigaam-multilingual-large-ctc-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/GigaAM-ASR-GGUF/gigaam-multilingual-large-ctc-f32.gguf)
- **GigaAM Multilingual Large CTC F16 GGUF**: [`GigaAM-ASR-GGUF/gigaam-multilingual-large-ctc-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/GigaAM-ASR-GGUF/gigaam-multilingual-large-ctc-f16.gguf)
- **GigaAM Multilingual-v2 RNN-T F16 GGUF**: [`GigaAM-ASR-GGUF/gigaam-multilingual-v2-rnnt-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/GigaAM-ASR-GGUF/gigaam-multilingual-v2-rnnt-f16.gguf)
- **GigaAM Multilingual-v2 RNN-T Q8_0 GGUF**: [`GigaAM-ASR-GGUF/gigaam-multilingual-v2-rnnt-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/GigaAM-ASR-GGUF/gigaam-multilingual-v2-rnnt-q8_0.gguf)

</details>

### Granite Speech 5.0 470M TurboCTC (`granite5asr`) - supported

IBM Granite Speech 5.0 TurboCTC 470M parameter Conformer CTC model. The current checkpoint transcribes English, French, German, Spanish, Portuguese, Italian, and Japanese with punctuation and capitalization. An older English-only checkpoint still loads.

<details>
<summary>2 packages</summary>

- **Granite Speech 5.0 470M TurboCTC Q8_0 GGUF** **(default)**: [`Granite-Speech-5.0-470M-TurboCTC-GGUF/granite-speech-5.0-470m-turboctc-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Granite-Speech-5.0-470M-TurboCTC-GGUF/granite-speech-5.0-470m-turboctc-q8_0.gguf)
- **Granite Speech 5.0 470M TurboCTC Native Safetensors (bfloat16)**: [`config.json`](https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc/resolve/main/config.json), [`tokenizer.json`](https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc/resolve/main/tokenizer.json), [`model.safetensors`](https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc/resolve/main/model.safetensors)

</details>

### Higgs Audio v3 STT (`higgs_audio_stt`) - supported

Boson AI English speech-to-text model combining a Whisper Large v3 speech encoder with a Qwen decoder for robust ASR.

<details>
<summary>2 packages</summary>

- **Higgs Audio v3 STT Q8_0 GGUF** **(default)**: [`Higgs-Audio-v3-STT-GGUF/higgs-audio-v3-stt-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Higgs-Audio-v3-STT-GGUF/higgs-audio-v3-stt-q8_0.gguf)
- **Higgs Audio v3 STT F16 GGUF**: [`Higgs-Audio-v3-STT-GGUF/higgs-audio-v3-stt-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Higgs-Audio-v3-STT-GGUF/higgs-audio-v3-stt-f16.gguf)

</details>

### Hviske ASR (`hviske_asr`) - supported

Danish-optimized Conformer encoder-decoder ASR model fine-tuned from the Hviske v5 family, with selectable Cohere ASR language prompts.

<details>
<summary>2 packages</summary>

- **Hviske v5.3 Q8_0 GGUF** **(default)**: [`Audio to text (ASR)/hviske-v5.3_Q8.gguf`](https://huggingface.co/mirek190/audio.cpp/resolve/main/Audio%20to%20text%20%28ASR%29/hviske-v5.3_Q8.gguf)
- **Hviske v5.3 Safetensors (native)**: [`config.json`](https://huggingface.co/syvai/hviske-v5.3/resolve/main/config.json), [`generation_config.json`](https://huggingface.co/syvai/hviske-v5.3/resolve/main/generation_config.json), [`model.safetensors`](https://huggingface.co/syvai/hviske-v5.3/resolve/main/model.safetensors), [`tokenizer.model`](https://huggingface.co/syvai/hviske-v5.3/resolve/main/tokenizer.model)

</details>

### Hviske v6 (`hviske_asr_v6`) - supported

Danish speech recognition with a rotary Whisper encoder and Qwen3 decoder.

<details>
<summary>2 packages</summary>

- **Hviske v6 BF16 GGUF** **(default)**: [`Hviske-v6-GGUF/hviske-v6-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Hviske-v6-GGUF/hviske-v6-bf16.gguf)
- **Hviske v6 Q8_0 GGUF**: [`Hviske-v6-GGUF/hviske-v6-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Hviske-v6-GGUF/hviske-v6-q8_0.gguf)

</details>

### MOSS-Transcribe-Diarize (`moss_transcribe_diarize`) - supported

Joint transcription, speaker diarization, and timestamps across 50+ languages with a Whisper encoder and Qwen3 decoder.

<details>
<summary>3 packages</summary>

- **MOSS-Transcribe-Diarize GGUF BF16** **(default)**: [`MOSS-Transcribe-Diarize-GGUF/moss-transcribe-diarize-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/MOSS-Transcribe-Diarize-GGUF/moss-transcribe-diarize-bf16.gguf)
- **MOSS-Transcribe-Diarize GGUF Q8_0**: [`MOSS-Transcribe-Diarize-GGUF/moss-transcribe-diarize-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/MOSS-Transcribe-Diarize-GGUF/moss-transcribe-diarize-q8_0.gguf)
- **MOSS-Transcribe-Diarize GGUF Q4_K**: [`MOSS-Transcribe-Diarize-GGUF/moss-transcribe-diarize-q4_k.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/MOSS-Transcribe-Diarize-GGUF/moss-transcribe-diarize-q4_k.gguf)

</details>

### Nemotron 3.5 ASR (`nemotron_asr`) - supported

NVIDIA 600M streaming ASR model for low-latency and batch transcription across 40 language-locales, with native punctuation, capitalization, automatic language detection, and configurable chunk sizes.

<details>
<summary>3 packages</summary>

- **Nemotron 3.5 ASR Streaming 0.6B Q8_0 GGUF** **(default)**: [`Nemotron-3.5-ASR-Streaming-0.6B-GGUF/nemotron-3.5-asr-streaming-0.6b-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Nemotron-3.5-ASR-Streaming-0.6B-GGUF/nemotron-3.5-asr-streaming-0.6b-q8_0.gguf)
- **Nemotron 3.5 ASR Streaming 0.6B F16 GGUF**: [`Nemotron-3.5-ASR-Streaming-0.6B-GGUF/nemotron-3.5-asr-streaming-0.6b-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Nemotron-3.5-ASR-Streaming-0.6B-GGUF/nemotron-3.5-asr-streaming-0.6b-f16.gguf)
- **Nemotron 3.5 ASR Streaming 0.6B Safetensors (native)**: [`config.json`](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b/resolve/main/config.json), [`model.safetensors`](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b/resolve/main/model.safetensors), [`processor_config.json`](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b/resolve/main/processor_config.json), [`tokenizer.json`](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b/resolve/main/tokenizer.json)

</details>

### Niagara ASR (`niagara_asr`) - supported

ABR Niagara English batch ASR state-space models with attention, greedy CTC decoding, and SentencePiece tokenization.

<details>
<summary>2 packages</summary>

- **Niagara 19M Batch English F32 GGUF** **(default)**: [`Niagara-ASR-GGUF/niagara-19m-batch.en-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Niagara-ASR-GGUF/niagara-19m-batch.en-f32.gguf)
- **Niagara 38M Batch English F32 GGUF**: [`Niagara-ASR-GGUF/niagara-38m-batch.en-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Niagara-ASR-GGUF/niagara-38m-batch.en-f32.gguf)

</details>

### OWSM (`owsm`) - supported

ESPnet Open Whisper-style multilingual speech recognition and speech translation.

<details>
<summary>8 packages</summary>

- **OWSM v4 Base 102M F32** **(default)**: [`OWSM-GGUF/owsm-v4-base-102m-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/OWSM-GGUF/owsm-v4-base-102m-f32.gguf)
- **OWSM v4 Base 102M Q8_0**: [`OWSM-GGUF/owsm-v4-base-102m-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/OWSM-GGUF/owsm-v4-base-102m-q8_0.gguf)
- **OWSM v4 Small 370M F32**: [`OWSM-GGUF/owsm-v4-small-370m-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/OWSM-GGUF/owsm-v4-small-370m-f32.gguf)
- **OWSM v4 Small 370M Q8_0**: [`OWSM-GGUF/owsm-v4-small-370m-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/OWSM-GGUF/owsm-v4-small-370m-q8_0.gguf)
- **OWSM v4 Small 370M Q4_K**: [`OWSM-GGUF/owsm-v4-small-370m-q4_k.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/OWSM-GGUF/owsm-v4-small-370m-q4_k.gguf)
- **OWSM v4 Medium 1B F32**: [`OWSM-GGUF/owsm-v4-medium-1b-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/OWSM-GGUF/owsm-v4-medium-1b-f32.gguf)
- **OWSM v4 Medium 1B Q8_0**: [`OWSM-GGUF/owsm-v4-medium-1b-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/OWSM-GGUF/owsm-v4-medium-1b-q8_0.gguf)
- **OWSM v4 Medium 1B Q4_K**: [`OWSM-GGUF/owsm-v4-medium-1b-q4_k.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/OWSM-GGUF/owsm-v4-medium-1b-q4_k.gguf)

</details>

### OWSM-CTC (`owsm_ctc`) - supported

ESPnet non-autoregressive multilingual speech recognition and speech translation with self-conditioned CTC.

<details>
<summary>2 packages</summary>

- **OWSM-CTC v4 1B F32** **(default)**: [`OWSM-CTC-GGUF/owsm-ctc-v4-1b-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/OWSM-CTC-GGUF/owsm-ctc-v4-1b-f32.gguf)
- **OWSM-CTC v4 1B Q8_0**: [`OWSM-CTC-GGUF/owsm-ctc-v4-1b-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/OWSM-CTC-GGUF/owsm-ctc-v4-1b-q8_0.gguf)

</details>

### Qwen3-ASR (`qwen3_asr`) - supported

Qwen ASR model family for language identification and speech recognition across 30 languages, 22 Chinese dialects, and multiple English accents, with robustness for noisy, long-form, and singing audio.

<details>
<summary>10 packages</summary>

- **Qwen3-ASR 1.7B Q8_0 GGUF** **(default)**: [`Qwen3-ASR-1.7B-GGUF/qwen3-asr-1.7b-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Qwen3-ASR-1.7B-GGUF/qwen3-asr-1.7b-q8_0.gguf)
- **Qwen3-ASR 1.7B F16 GGUF**: [`Qwen3-ASR-1.7B-GGUF/qwen3-asr-1.7b-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Qwen3-ASR-1.7B-GGUF/qwen3-asr-1.7b-f16.gguf)
- **Qwen3-ASR 0.6B Q8_0 GGUF**: [`Qwen3-ASR-0.6B-GGUF/qwen3-asr-0.6b-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Qwen3-ASR-0.6B-GGUF/qwen3-asr-0.6b-q8_0.gguf)
- **Qwen3-ASR 0.6B F16 GGUF**: [`Qwen3-ASR-0.6B-GGUF/qwen3-asr-0.6b-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Qwen3-ASR-0.6B-GGUF/qwen3-asr-0.6b-f16.gguf)
- **Qwen3-ASR 1.7B HF Safetensors (native)**: [repo root](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf/tree/main), 6 files
- **Qwen3-ASR 0.6B Safetensors (native)**: [repo root](https://huggingface.co/Qwen/Qwen3-ASR-0.6B/tree/main), 5 files
- **Oruk Fourier 2B (English, local noncommercial use) (native)**: [repo root](https://huggingface.co/oruk/oruk-fourier-2b/tree/8c2a8871f1304aa2f634da4fb95e24438c4945b9), 6 files
- **QwenCleo-ASR Egyptian Arabic Q8_0 GGUF**: [`qwencleo-asr-q8_0.gguf`](https://huggingface.co/mohammedaly22/QwenCleo-ASR-GGUF/resolve/main/qwencleo-asr-q8_0.gguf)
- **QwenCleo-ASR Egyptian Arabic F16 GGUF**: [`qwencleo-asr-f16.gguf`](https://huggingface.co/mohammedaly22/QwenCleo-ASR-GGUF/resolve/main/qwencleo-asr-f16.gguf)
- **QwenCleo-ASR Egyptian Arabic Safetensors (native)**: [repo root](https://huggingface.co/mohammedaly22/QwenCleo-ASR/tree/main), 9 files

</details>

### SAMSONE (`samsone`) - supported

Compact audio-language models for audio captioning, question answering, and sound, music, and speech understanding.

<details>
<summary>6 packages</summary>

- **SAMSONE 99M GGUF BF16** **(default)**: [`Samsone-GGUF/samsone-99m-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Samsone-GGUF/samsone-99m-bf16.gguf)
- **SAMSONE 99M GGUF Q8_0**: [`Samsone-GGUF/samsone-99m-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Samsone-GGUF/samsone-99m-q8_0.gguf)
- **SAMSONE 134M GGUF BF16**: [`Samsone-GGUF/samsone-134m-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Samsone-GGUF/samsone-134m-bf16.gguf)
- **SAMSONE 134M GGUF Q8_0**: [`Samsone-GGUF/samsone-134m-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Samsone-GGUF/samsone-134m-q8_0.gguf)
- **SAMSONE 356M GGUF BF16**: [`Samsone-GGUF/samsone-356m-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Samsone-GGUF/samsone-356m-bf16.gguf)
- **SAMSONE 356M GGUF Q8_0**: [`Samsone-GGUF/samsone-356m-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Samsone-GGUF/samsone-356m-q8_0.gguf)

</details>

### VibeVoice ASR (`vibevoice_asr`) - supported

Microsoft long-form speech-to-text model that processes up to 60 minutes of audio in one pass and produces structured transcripts with speakers, timestamps, content, hotwords, and 50+ language support.

<details>
<summary>2 packages</summary>

- **VibeVoice ASR Q8_0 GGUF** **(default)**: [`VibeVoice-ASR-GGUF/vibevoice-asr-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/VibeVoice-ASR-GGUF/vibevoice-asr-q8_0.gguf)
- **VibeVoice ASR F16 GGUF**: [`VibeVoice-ASR-GGUF/vibevoice-asr-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/VibeVoice-ASR-GGUF/vibevoice-asr-f16.gguf)

</details>

### VibeVoice ASR Streaming (`vibevoice_asr_streaming`) - supported

Microsoft VibeVoice ASR Streaming models (7B and 1.5B) for chunked streaming speech-to-text with persistent decoder state.

<details>
<summary>6 packages</summary>

- **VibeVoice ASR Streaming 7B Q8_0 GGUF** **(default)**: [`vibevoice-asr-streaming-7b-q8_0.gguf`](https://huggingface.co/audio-cpp/VibeVoice-ASR-Streaming-7B-GGUF/resolve/main/vibevoice-asr-streaming-7b-q8_0.gguf)
- **VibeVoice ASR Streaming 7B BF16 GGUF**: [`vibevoice-asr-streaming-7b-bf16.gguf`](https://huggingface.co/audio-cpp/VibeVoice-ASR-Streaming-7B-GGUF/resolve/main/vibevoice-asr-streaming-7b-bf16.gguf)
- **VibeVoice ASR Streaming 7B Q4_K GGUF**: [`vibevoice-asr-streaming-7b-q4_k.gguf`](https://huggingface.co/audio-cpp/VibeVoice-ASR-Streaming-7B-GGUF/resolve/main/vibevoice-asr-streaming-7b-q4_k.gguf)
- **VibeVoice ASR Streaming 1.5B Q8_0 GGUF**: [`vibevoice-asr-streaming-1.5b-q8_0.gguf`](https://huggingface.co/christopherthompson81/VibeVoice-ASR-Streaming-1.5B-GGUF/resolve/main/vibevoice-asr-streaming-1.5b-q8_0.gguf)
- **VibeVoice ASR Streaming 1.5B BF16 GGUF**: [`vibevoice-asr-streaming-1.5b-bf16.gguf`](https://huggingface.co/christopherthompson81/VibeVoice-ASR-Streaming-1.5B-GGUF/resolve/main/vibevoice-asr-streaming-1.5b-bf16.gguf)
- **VibeVoice ASR Streaming 1.5B Q4_K GGUF**: [`vibevoice-asr-streaming-1.5b-q4_k.gguf`](https://huggingface.co/christopherthompson81/VibeVoice-ASR-Streaming-1.5B-GGUF/resolve/main/vibevoice-asr-streaming-1.5b-q4_k.gguf)

</details>

### Voxtral Mini 4B Realtime (`voxtral_realtime`) - supported

Mistral 13-language realtime ASR model with a natively streaming causal audio encoder, configurable low-latency transcription delay, and accuracy competitive with offline open-source systems.

<details>
<summary>3 packages</summary>

- **Voxtral Mini 4B Realtime Q8_0 GGUF** **(default)**: [`Voxtral-Mini-4B-Realtime-2602-GGUF/voxtral-mini-4b-realtime-2602-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Voxtral-Mini-4B-Realtime-2602-GGUF/voxtral-mini-4b-realtime-2602-q8_0.gguf)
- **Voxtral Mini 4B Realtime Q4_K GGUF**: [`Voxtral-Mini-4B-Realtime-2602-GGUF/voxtral-mini-4b-realtime-2602-q4_k.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Voxtral-Mini-4B-Realtime-2602-GGUF/voxtral-mini-4b-realtime-2602-q4_k.gguf)
- **Voxtral Mini 4B Realtime BF16 GGUF**: [`Voxtral-Mini-4B-Realtime-2602-GGUF/voxtral-mini-4b-realtime-2602-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Voxtral-Mini-4B-Realtime-2602-GGUF/voxtral-mini-4b-realtime-2602-bf16.gguf)

</details>

### Audio8-ASR-0.1B (`audio8_asr`) - community

Audio8-ASR-0.1B compact multilingual ASR (en/zh/yue/ja/ko/fr/de): Qwen3-ASR audio encoder with an MLP-tower adapter and an 8-layer Qwen2-style decoder. 30-second offline transcription windows. Checkpoint license: CC-BY-NC-4.0; GGUF conversion is local-only, no public redistribution is approved.

<details>
<summary>3 packages</summary>

- **Audio8-ASR-0.1B Q8_0 GGUF** **(default)**: (no published package; convert your own weights)
- **Audio8-ASR-0.1B F16 GGUF**: (no published package; convert your own weights)
- **Audio8-ASR-0.1B HF Safetensors (bfloat16)**: [repo root](https://huggingface.co/Audio8/Audio8-ASR-0.1B/tree/main), 8 files

</details>

### Confucius4-R2T2 (`confucius4_r2t2`) - community

NetEase Youdao Confucius4-R2T2 real-time ASR: a Qwen3-ASR fine-tune with Longest Stable Prefix (LSP) streaming. Low-latency append-only streaming from 80 ms to 2 s chunks, context and hotword prompts, 30 languages.

<details>
<summary>7 packages</summary>

- **Confucius4-R2T2 Q8_0 GGUF** **(default)**: [`r2t2-q8_0.gguf`](https://huggingface.co/davidxifeng/Confucius4-R2T2-gguf/resolve/main/r2t2-q8_0.gguf)
- **Confucius4-R2T2 F16 GGUF**: [`r2t2-f16.gguf`](https://huggingface.co/davidxifeng/Confucius4-R2T2-gguf/resolve/main/r2t2-f16.gguf)
- **Confucius4-R2T2 1.7B Q4_K_M GGUF (speech imatrix)**: [`r2t2-1.7b-q4_k_m.gguf`](https://huggingface.co/Nairod785/Confucius4-R2T2-1.7B-GGUF/resolve/66d1eb220580db18986630c44c45b934ff05d1e6/r2t2-1.7b-q4_k_m.gguf)
- **Confucius4-R2T2 1.7B Q3_K_M GGUF (compact speech imatrix)**: [`r2t2-1.7b-q3_k_m.gguf`](https://huggingface.co/Nairod785/Confucius4-R2T2-1.7B-GGUF/resolve/66d1eb220580db18986630c44c45b934ff05d1e6/r2t2-1.7b-q3_k_m.gguf)
- **Confucius4-R2T2 0.6B Q6_K GGUF (speech imatrix)**: [`r2t2-0.6b-q6_k.gguf`](https://huggingface.co/Nairod785/Confucius4-R2T2-0.6B-GGUF/resolve/f6a9611f9a59e50ae5909b2997b165d850f9d83b/r2t2-0.6b-q6_k.gguf)
- **Confucius4-R2T2 0.6B IQ4_XS GGUF (compact fast speech imatrix)**: [`r2t2-0.6b-iq4_xs.gguf`](https://huggingface.co/Nairod785/Confucius4-R2T2-0.6B-GGUF/resolve/f6a9611f9a59e50ae5909b2997b165d850f9d83b/r2t2-0.6b-iq4_xs.gguf)
- **Confucius4-R2T2 (HF safetensors) (native)**: [repo root](https://huggingface.co/netease-youdao/Confucius4-R2T2/tree/main), 11 files

</details>

### Fluid Speech Pro (`fluid_speech`) - community

FluidVoice Labs' Fluid Speech Pro: a Parakeet-TDT 0.6B v3 fine-tune with one extra residual block between subsampling and the first FastConformer layer, covering 25 European languages with automatic language detection. Runs on the shared Parakeet implementation from a converted GGUF (the upstream Transformers safetensors omit the extra block), with offline full-context, bounded-window long-form, and buffered streaming. An optional clean-mode GGUF folds the publisher's adapter for edited, non-verbatim text.

<details>
<summary>3 packages</summary>

- **Fluid Speech Pro Q8_0 GGUF** **(default)**: [`fluid-speech-pro-q8_0.gguf`](https://huggingface.co/Etherll/Fluid-Speech-Pro-GGUF/resolve/main/fluid-speech-pro-q8_0.gguf)
- **Fluid Speech Pro F16 GGUF**: [`fluid-speech-pro-f16.gguf`](https://huggingface.co/Etherll/Fluid-Speech-Pro-GGUF/resolve/main/fluid-speech-pro-f16.gguf)
- **Fluid Speech Pro clean mode Q8_0 GGUF (edited text)**: [`fluid-speech-pro-clean-q8_0.gguf`](https://huggingface.co/Etherll/Fluid-Speech-Pro-GGUF/resolve/main/fluid-speech-pro-clean-q8_0.gguf)

</details>

### Granite Speech 5.0 2B (`granite_speech5`) - community

IBM Granite Speech 5.0 2B autoregressive multilingual ASR (Conformer encoder, Q-Former projector, Granite text decoder). Transcribes English, French, German, Spanish, Portuguese, and Japanese with punctuation and capitalization.

<details>
<summary>2 packages</summary>

- **Granite Speech 5.0 2B HF Safetensors (bf16)**: [repo root](https://huggingface.co/ibm-granite/granite-speech-5.0-2b/tree/ec49ca6b1a5e7e9176127e09cb303ab78cbacdf7), 9 files
- **Granite Speech 5.0 2B Q8_0 GGUF** **(default)**: [`Granite-Speech-5.0-2B-GGUF/granite-speech-5.0-2b-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Granite-Speech-5.0-2B-GGUF/granite-speech-5.0-2b-q8_0.gguf)

</details>

### Haas-ja-v1.0 (`haas_asr`) - community

Japanese FastConformer-TDT ASR with a Kimi Delta Attention predictor, using the shared Parakeet implementation.

<details>
<summary>2 packages</summary>

- **Haas-ja-v1.0 Q8_0 GGUF (Japanese KDA-TDT)** **(default)**: [`Haas-ja-v1.0-GGUF/haas-ja-v1.0-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Haas-ja-v1.0-GGUF/haas-ja-v1.0-q8_0.gguf)
- **Haas-ja-v1.0 F16 GGUF (Japanese KDA-TDT)**: [`Haas-ja-v1.0-GGUF/haas-ja-v1.0-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Haas-ja-v1.0-GGUF/haas-ja-v1.0-f16.gguf)

</details>

### Kroko Community ASR (`kroko_asr`) - community

Native Zipformer2 RNN-T transcription for the public free Kroko Community single-language packages, with offline and stateful streaming inference, greedy and modified beam decoding, hotwords, endpoint segments, partial results, and word timestamps.

<details>
<summary>1 package</summary>

- **Kroko Community ASR Q8_0 GGUF** **(default)**: [`Kroko-ASR-GGUF/kroko-en-community-64-l-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Kroko-ASR-GGUF/kroko-en-community-64-l-q8_0.gguf)

</details>

### Parakeet-TDT 0.6B v3 (`parakeet_tdt`) - community

NVIDIA Parakeet-TDT 0.6B v3 FastConformer-TDT ASR covering 25 European languages with automatic language detection. Supports the upstream Transformers-compatible safetensors package and standalone audio.cpp GGUF, with offline full-context, bounded-window long-form, and buffered streaming; the checkpoint uses unlimited bidirectional attention and is not a native cache-aware streaming model.

<details>
<summary>6 packages</summary>

- **Parakeet-TDT 0.6B v3 Q8_0 GGUF** **(default)**: [`Parakeet-TDT-0.6B-v3-GGUF/parakeet-tdt-0.6b-v3-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Parakeet-TDT-0.6B-v3-GGUF/parakeet-tdt-0.6b-v3-q8_0.gguf)
- **Parakeet-TDT 0.6B v3 F16 GGUF**: [`Parakeet-TDT-0.6B-v3-GGUF/parakeet-tdt-0.6b-v3-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Parakeet-TDT-0.6B-v3-GGUF/parakeet-tdt-0.6b-v3-f16.gguf)
- **Orukeet r3 Q8_0 GGUF (Parakeet-TDT 0.6B v3 fine-tune)**: [`Orukeet-GGUF/orukeet-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Orukeet-GGUF/orukeet-q8_0.gguf)
- **Orukeet r3 F16 GGUF (Parakeet-TDT 0.6B v3 fine-tune)**: [`Orukeet-GGUF/orukeet-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Orukeet-GGUF/orukeet-f16.gguf)
- **Parakeet Ultra Q8_0 GGUF (Parakeet-TDT 0.6B v3 fine-tune)**: [`parakeet-ultra-q8_0.gguf`](https://huggingface.co/drakulavich/Parakeet-Ultra-GGUF/resolve/main/parakeet-ultra-q8_0.gguf)
- **Parakeet Ultra F16 GGUF (Parakeet-TDT 0.6B v3 fine-tune)**: [`parakeet-ultra-f16.gguf`](https://huggingface.co/drakulavich/Parakeet-Ultra-GGUF/resolve/main/parakeet-ultra-f16.gguf)

</details>

### Phonon-2 (`phonon2_asr`) - community

Fermion Research Phonon-2 English ASR using the shared Parakeet implementation, with native hotwords and phrase-based streaming.

<details>
<summary>2 packages</summary>

- **Phonon-2 mixed Q8 GGUF (q8_0)** **(default)**: [`Phonon-2-GGUF/phonon-2-mixed-q8.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Phonon-2-GGUF/phonon-2-mixed-q8.gguf)
- **Phonon-2 mixed F16 GGUF**: [`Phonon-2-GGUF/phonon-2-mixed-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Phonon-2-GGUF/phonon-2-mixed-f16.gguf)

</details>

### SenseVoice-Small (`sense_asr`) - community

SenseVoice-Small multilingual speech recognition with rich event/emotion/ITN tags via a SAN-M encoder and CTC head, ported to audio.cpp.

<details>
<summary>1 package</summary>

- **SenseVoice-Small Q8 GGUF (q8_0)** **(default)**: [`sensevoice-small-q8-audiocpp-v1.gguf`](https://huggingface.co/FunAudioLLM/SenseVoiceSmall-GGUF-audiocpp/resolve/5c3fcfe748a8714216bc135476d5863084fddb72/sensevoice-small-q8-audiocpp-v1.gguf)

</details>

### Underdog Bark 3 (`underdog_bark3`) - community

Conway Research Underdog Bark 3 Standard, Plus and Pro English ASR, with the publisher input prefix and model-local streaming frontend.

<details>
<summary>1 package</summary>

- **Underdog Bark 3.0 Standard mixed F16 GGUF** **(default)**: [`Underdog-Bark-3.0-GGUF/underdog-bark-3.0-mixed-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Underdog-Bark-3.0-GGUF/underdog-bark-3.0-mixed-f16.gguf)

</details>

### VibeVoice-ASR-BitNet (`vibeasr`) - community

VibeASR.cpp's CPU-first VibeVoice ASR port: an INT8 (I8_S) audio VAE encoder feeding a ternary (I2_S) Qwen2 decoder, ported to audio.cpp.

<details>
<summary>1 package</summary>

- **VibeVoice-ASR-BitNet I8_S encoder + I2_S decoder (native)** **(default)**: [`vibeasr-vae-encoder-i8_s.gguf`](https://huggingface.co/microsoft/VibeVoice-ASR-BitNet/resolve/main/vibeasr-vae-encoder-i8_s.gguf), [`vibeasr-lm-i2_s-embed-q6_k.gguf`](https://huggingface.co/microsoft/VibeVoice-ASR-BitNet/resolve/main/vibeasr-lm-i2_s-embed-q6_k.gguf), [`tokenizer.json`](https://huggingface.co/microsoft/VibeVoice-ASR-BitNet/resolve/main/tokenizer.json), [`tokenizer_config.json`](https://huggingface.co/microsoft/VibeVoice-ASR-BitNet/resolve/main/tokenizer_config.json)

</details>

### ZONOS3-Small (`zonos3_small`) - community

Zyphra ZONOS3-Small: a 61B-parameter speech and text model (48 GDN/attention layers with Block AttnRes, 256-expert latent MoE, a wave encoder for input audio, 10-codebook 15 Hz codec at 44.1 kHz) for text-to-speech, cloning from reference audio, transcription and speech translation.

<details>
<summary>2 packages</summary>

- **ZONOS3-Small Q8_0** **(default)**: [`gguf/backbone-q8_0.gguf`](https://huggingface.co/Zyphra/ZONOS3-Small/resolve/39209811e793187767dc8cd633aee2314c5b44ae/gguf/backbone-q8_0.gguf), [`gguf/refcomp.gguf`](https://huggingface.co/Zyphra/ZONOS3-Small/resolve/39209811e793187767dc8cd633aee2314c5b44ae/gguf/refcomp.gguf), [`gguf/wave-encoder.gguf`](https://huggingface.co/Zyphra/ZONOS3-Small/resolve/39209811e793187767dc8cd633aee2314c5b44ae/gguf/wave-encoder.gguf), [`gguf/zac.gguf`](https://huggingface.co/Zyphra/ZONOS3-Small/resolve/39209811e793187767dc8cd633aee2314c5b44ae/gguf/zac.gguf)
- **ZONOS3-Small Q4_0 experts**: [`gguf/backbone-q4_0.gguf`](https://huggingface.co/Zyphra/ZONOS3-Small/resolve/39209811e793187767dc8cd633aee2314c5b44ae/gguf/backbone-q4_0.gguf), [`gguf/refcomp.gguf`](https://huggingface.co/Zyphra/ZONOS3-Small/resolve/39209811e793187767dc8cd633aee2314c5b44ae/gguf/refcomp.gguf), [`gguf/wave-encoder.gguf`](https://huggingface.co/Zyphra/ZONOS3-Small/resolve/39209811e793187767dc8cd633aee2314c5b44ae/gguf/wave-encoder.gguf), [`gguf/zac.gguf`](https://huggingface.co/Zyphra/ZONOS3-Small/resolve/39209811e793187767dc8cd633aee2314c5b44ae/gguf/zac.gguf)

</details>

### Edda ASR (`edda_asr`) - experimental

Danish Whisper-large-v3 ASR (Edda v0.2 large) with optional lossless DFlash2 speculative decoding from the edda-v0.2-large-hurtig drafter.

<details>
<summary>4 packages</summary>

- **Edda v0.2 Large Hurtig GGUF Q8_0** **(default)**: (no published package; convert your own weights)
- **Edda v0.2 Large Hurtig GGUF F16**: (no published package; convert your own weights)
- **Edda v0.2 Large Hurtig Safetensors (with drafter) (f16)**: [repo root](https://huggingface.co/syvai/edda-v0.2-large-hurtig/tree/e51b9e9bc1d9e8028f45f154473d65b96955758b), 11 files
- **Edda v0.2 Large Safetensors (f16)**: [repo root](https://huggingface.co/danish-foundation-models/edda-v0.2-large/tree/796bf033ce51d03bfe793844fa3412e72997b826), 7 files

</details>

### FireRedAudio (`firered_audio`) - experimental

FireRedAudio native GGUF package for generation paths backed by a Qwen3.5 hybrid backbone, FireRed RedAE conditioning, RedPatchEncoder, RedDiT latent flow, and RedAE waveform decoding.

<details>
<summary>2 packages</summary>

- **FireRedAudio Orig GGUF**: [`FireRedAudio-GGUF/firered-audio-orig.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/FireRedAudio-GGUF/firered-audio-orig.gguf)
- **FireRedAudio Q8_0 GGUF** **(default)**: [`FireRedAudio-GGUF/firered-audio-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/FireRedAudio-GGUF/firered-audio-q8_0.gguf)

</details>

### Fish Audio Realtime1-Mini Thinker (`fish_realtime`) - experimental

Answer spoken questions and generate text or tool calls from speech.

<details>
<summary>3 packages</summary>

- **Fish Realtime1-Mini Thinker Q8_0** **(default)**: [`Fish-Realtime1-Mini-Thinker-Q8_0.gguf`](https://huggingface.co/Jmica/Fish-Realtime1-Mini-Thinker-GGUF-audiocpp/resolve/fcc70a8b1c21afdcd8c33b59fc40ed4428602a7d/Fish-Realtime1-Mini-Thinker-Q8_0.gguf)
- **Fish Realtime1-Mini Thinker Q4_K experts / Q8_0 backbone**: [`Fish-Realtime1-Mini-Thinker-Q8_0-experts-Q4_K.gguf`](https://huggingface.co/Jmica/Fish-Realtime1-Mini-Thinker-GGUF-audiocpp/resolve/fcc70a8b1c21afdcd8c33b59fc40ed4428602a7d/Fish-Realtime1-Mini-Thinker-Q8_0-experts-Q4_K.gguf)
- **Fish Realtime1-Mini Thinker Q3_K experts / Q8_0 backbone**: [`Fish-Realtime1-Mini-Thinker-Q8_0-experts-Q3_K.gguf`](https://huggingface.co/Jmica/Fish-Realtime1-Mini-Thinker-GGUF-audiocpp/resolve/fcc70a8b1c21afdcd8c33b59fc40ed4428602a7d/Fish-Realtime1-Mini-Thinker-Q8_0-experts-Q3_K.gguf)

</details>

### Index-Echo-S2TT (`index_echo`) - experimental

Index-Echo speech-to-text translation with bilingual timestamped subtitles.

<details>
<summary>5 packages</summary>

- **Index-Echo-S2TT 2B Original** **(default)**: [`index-echo-s2tt-2b-orig.gguf`](https://huggingface.co/audio-cpp/Index-Echo-S2TT-GGUF/resolve/main/index-echo-s2tt-2b-orig.gguf)
- **Index-Echo-S2TT 2B Q8_0**: [`index-echo-s2tt-2b-q8_0.gguf`](https://huggingface.co/audio-cpp/Index-Echo-S2TT-GGUF/resolve/main/index-echo-s2tt-2b-q8_0.gguf)
- **Index-Echo-S2TT 2B Q4_K (experimental)**: [`index-echo-s2tt-2b-q4_k.gguf`](https://huggingface.co/audio-cpp/Index-Echo-S2TT-GGUF/resolve/main/index-echo-s2tt-2b-q4_k.gguf)
- **Index-Echo-S2TT 9B Original**: [`index-echo-s2tt-9b-orig.gguf`](https://huggingface.co/audio-cpp/Index-Echo-S2TT-GGUF/resolve/main/index-echo-s2tt-9b-orig.gguf)
- **Index-Echo-S2TT 9B Q8_0**: [`index-echo-s2tt-9b-q8_0.gguf`](https://huggingface.co/audio-cpp/Index-Echo-S2TT-GGUF/resolve/main/index-echo-s2tt-9b-q8_0.gguf)

</details>

### LFM2.5-Audio (`lfm2_audio`) - experimental

Liquid AI's LFM2.5-Audio, loaded from the llama.cpp-format GGUF components Liquid publishes. ASR: a FastConformer encoder feeds an LFM2 hybrid short-conv/attention backbone. TTS: the backbone generates audio frames through a depthformer, and an LFM2 detokenizer and ISTFT turn them into 24 kHz audio. S2S: a spoken question goes in as for ASR, and the reply comes out as interleaved text and audio.

<details>
<summary>7 packages</summary>

- **LFM2.5-Audio-1.5B Q8_0 GGUF** **(default)**: [`LFM2.5-Audio-1.5B-Q8_0.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-GGUF/resolve/7d525f883a077e20afb782f2ff618edcae0e39e4/LFM2.5-Audio-1.5B-Q8_0.gguf), [`mmproj-LFM2.5-Audio-1.5B-Q8_0.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-GGUF/resolve/7d525f883a077e20afb782f2ff618edcae0e39e4/mmproj-LFM2.5-Audio-1.5B-Q8_0.gguf), [`vocoder-LFM2.5-Audio-1.5B-Q8_0.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-GGUF/resolve/7d525f883a077e20afb782f2ff618edcae0e39e4/vocoder-LFM2.5-Audio-1.5B-Q8_0.gguf), [`tokenizer-LFM2.5-Audio-1.5B-Q8_0.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-GGUF/resolve/7d525f883a077e20afb782f2ff618edcae0e39e4/tokenizer-LFM2.5-Audio-1.5B-Q8_0.gguf)
- **LFM2.5-Audio-1.5B F16 GGUF**: [`LFM2.5-Audio-1.5B-F16.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-GGUF/resolve/7d525f883a077e20afb782f2ff618edcae0e39e4/LFM2.5-Audio-1.5B-F16.gguf), [`mmproj-LFM2.5-Audio-1.5B-F16.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-GGUF/resolve/7d525f883a077e20afb782f2ff618edcae0e39e4/mmproj-LFM2.5-Audio-1.5B-F16.gguf), [`vocoder-LFM2.5-Audio-1.5B-F16.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-GGUF/resolve/7d525f883a077e20afb782f2ff618edcae0e39e4/vocoder-LFM2.5-Audio-1.5B-F16.gguf), [`tokenizer-LFM2.5-Audio-1.5B-F16.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-GGUF/resolve/7d525f883a077e20afb782f2ff618edcae0e39e4/tokenizer-LFM2.5-Audio-1.5B-F16.gguf)
- **LFM2.5-Audio-1.5B Q4_0 GGUF**: [`LFM2.5-Audio-1.5B-Q4_0.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-GGUF/resolve/7d525f883a077e20afb782f2ff618edcae0e39e4/LFM2.5-Audio-1.5B-Q4_0.gguf), [`mmproj-LFM2.5-Audio-1.5B-Q4_0.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-GGUF/resolve/7d525f883a077e20afb782f2ff618edcae0e39e4/mmproj-LFM2.5-Audio-1.5B-Q4_0.gguf), [`vocoder-LFM2.5-Audio-1.5B-Q4_0.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-GGUF/resolve/7d525f883a077e20afb782f2ff618edcae0e39e4/vocoder-LFM2.5-Audio-1.5B-Q4_0.gguf), [`tokenizer-LFM2.5-Audio-1.5B-Q4_0.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-GGUF/resolve/7d525f883a077e20afb782f2ff618edcae0e39e4/tokenizer-LFM2.5-Audio-1.5B-Q4_0.gguf)
- **LFM2.5-Audio-1.5B-JP Q8_0 GGUF**: [`LFM2.5-Audio-1.5B-JP-Q8_0.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP-GGUF/resolve/64b96718b341dbd5650f9e85627cecdcbd4ac61b/LFM2.5-Audio-1.5B-JP-Q8_0.gguf), [`mmproj-LFM2.5-Audio-1.5B-JP-Q8_0.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP-GGUF/resolve/64b96718b341dbd5650f9e85627cecdcbd4ac61b/mmproj-LFM2.5-Audio-1.5B-JP-Q8_0.gguf), [`vocoder-LFM2.5-Audio-1.5B-JP-Q8_0.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP-GGUF/resolve/64b96718b341dbd5650f9e85627cecdcbd4ac61b/vocoder-LFM2.5-Audio-1.5B-JP-Q8_0.gguf), [`tokenizer-LFM2.5-Audio-1.5B-JP-Q8_0.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP-GGUF/resolve/64b96718b341dbd5650f9e85627cecdcbd4ac61b/tokenizer-LFM2.5-Audio-1.5B-JP-Q8_0.gguf)
- **LFM2.5-Audio-1.5B-JP F16 GGUF**: [`LFM2.5-Audio-1.5B-JP-F16.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP-GGUF/resolve/64b96718b341dbd5650f9e85627cecdcbd4ac61b/LFM2.5-Audio-1.5B-JP-F16.gguf), [`mmproj-LFM2.5-Audio-1.5B-JP-F16.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP-GGUF/resolve/64b96718b341dbd5650f9e85627cecdcbd4ac61b/mmproj-LFM2.5-Audio-1.5B-JP-F16.gguf), [`vocoder-LFM2.5-Audio-1.5B-JP-F16.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP-GGUF/resolve/64b96718b341dbd5650f9e85627cecdcbd4ac61b/vocoder-LFM2.5-Audio-1.5B-JP-F16.gguf), [`tokenizer-LFM2.5-Audio-1.5B-JP-F16.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP-GGUF/resolve/64b96718b341dbd5650f9e85627cecdcbd4ac61b/tokenizer-LFM2.5-Audio-1.5B-JP-F16.gguf)
- **LFM2.5-Audio-1.5B-JP F32 GGUF**: [`LFM2.5-Audio-1.5B-JP-F32.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP-GGUF/resolve/64b96718b341dbd5650f9e85627cecdcbd4ac61b/LFM2.5-Audio-1.5B-JP-F32.gguf), [`mmproj-LFM2.5-Audio-1.5B-JP-F32.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP-GGUF/resolve/64b96718b341dbd5650f9e85627cecdcbd4ac61b/mmproj-LFM2.5-Audio-1.5B-JP-F32.gguf), [`vocoder-LFM2.5-Audio-1.5B-JP-F32.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP-GGUF/resolve/64b96718b341dbd5650f9e85627cecdcbd4ac61b/vocoder-LFM2.5-Audio-1.5B-JP-F32.gguf), [`tokenizer-LFM2.5-Audio-1.5B-JP-F32.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP-GGUF/resolve/64b96718b341dbd5650f9e85627cecdcbd4ac61b/tokenizer-LFM2.5-Audio-1.5B-JP-F32.gguf)
- **LFM2.5-Audio-1.5B-JP Q4_0 GGUF**: [`LFM2.5-Audio-1.5B-JP-Q4_0.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP-GGUF/resolve/64b96718b341dbd5650f9e85627cecdcbd4ac61b/LFM2.5-Audio-1.5B-JP-Q4_0.gguf), [`mmproj-LFM2.5-Audio-1.5B-JP-Q4_0.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP-GGUF/resolve/64b96718b341dbd5650f9e85627cecdcbd4ac61b/mmproj-LFM2.5-Audio-1.5B-JP-Q4_0.gguf), [`vocoder-LFM2.5-Audio-1.5B-JP-Q4_0.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP-GGUF/resolve/64b96718b341dbd5650f9e85627cecdcbd4ac61b/vocoder-LFM2.5-Audio-1.5B-JP-Q4_0.gguf), [`tokenizer-LFM2.5-Audio-1.5B-JP-Q4_0.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP-GGUF/resolve/64b96718b341dbd5650f9e85627cecdcbd4ac61b/tokenizer-LFM2.5-Audio-1.5B-JP-Q4_0.gguf)

</details>

### LFM3-Audio (`lfm3_audio`) - experimental

Liquid AI's LFM3-Audio-2B, from the llama.cpp-format GGUFs Liquid publishes or the upstream safetensors directory. ASR: a log-mel LFM2 encoder feeds an LFM3 hybrid conv/attention backbone. TTS: the backbone drives a bidirectional MaskGIT depth decoder (12 codebooks, 12.5 Hz) and the LiquidCodec decoder and ISTFT give 24 kHz audio. S2S: a spoken question in, interleaved text and audio out, with client-held multi-turn history.

<details>
<summary>5 packages</summary>

- **LFM3-Audio-2B Q8_0 GGUF** **(default)**: [`LFM3-Audio-2B-Q8_0.gguf`](https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF/resolve/fcfae9027c00a6f3f872c48a841cfeb77e2b5a1c/LFM3-Audio-2B-Q8_0.gguf), [`mmproj-LFM3-Audio-2B-Q8_0.gguf`](https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF/resolve/fcfae9027c00a6f3f872c48a841cfeb77e2b5a1c/mmproj-LFM3-Audio-2B-Q8_0.gguf)
- **LFM3-Audio-2B F16 GGUF**: [`LFM3-Audio-2B-F16.gguf`](https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF/resolve/fcfae9027c00a6f3f872c48a841cfeb77e2b5a1c/LFM3-Audio-2B-F16.gguf), [`mmproj-LFM3-Audio-2B-F16.gguf`](https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF/resolve/fcfae9027c00a6f3f872c48a841cfeb77e2b5a1c/mmproj-LFM3-Audio-2B-F16.gguf)
- **LFM3-Audio-2B BF16 GGUF**: [`LFM3-Audio-2B-BF16.gguf`](https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF/resolve/fcfae9027c00a6f3f872c48a841cfeb77e2b5a1c/LFM3-Audio-2B-BF16.gguf), [`mmproj-LFM3-Audio-2B-BF16.gguf`](https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF/resolve/fcfae9027c00a6f3f872c48a841cfeb77e2b5a1c/mmproj-LFM3-Audio-2B-BF16.gguf)
- **LFM3-Audio-2B Q4_K_M GGUF (Q8_0 mmproj)**: [`LFM3-Audio-2B-Q4_K_M.gguf`](https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF/resolve/fcfae9027c00a6f3f872c48a841cfeb77e2b5a1c/LFM3-Audio-2B-Q4_K_M.gguf), [`mmproj-LFM3-Audio-2B-Q8_0.gguf`](https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF/resolve/fcfae9027c00a6f3f872c48a841cfeb77e2b5a1c/mmproj-LFM3-Audio-2B-Q8_0.gguf)
- **LFM3-Audio-2B Q4_0 GGUF (Q8_0 mmproj)**: [`LFM3-Audio-2B-Q4_0.gguf`](https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF/resolve/fcfae9027c00a6f3f872c48a841cfeb77e2b5a1c/LFM3-Audio-2B-Q4_0.gguf), [`mmproj-LFM3-Audio-2B-Q8_0.gguf`](https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF/resolve/fcfae9027c00a6f3f872c48a841cfeb77e2b5a1c/mmproj-LFM3-Audio-2B-Q8_0.gguf)

</details>

### Ming 3.0 Audio Tiny (`ming3_audio`) - experimental

Whisper audio encoder and hybrid KDA/MLA mixture-of-experts Thinker, with a separate continuous-latent Talker for spoken responses.

<details>
<summary>3 packages</summary>

- **Ming 3.0 Audio Tiny BF16** **(default)**: [`ming-3.0-audio-tiny-bf16.gguf`](https://huggingface.co/audio-cpp/Ming-3.0-Audio-Tiny-GGUF/resolve/main/ming-3.0-audio-tiny-bf16.gguf)
- **Ming 3.0 Audio Tiny Q8_0 Experts**: [`ming-3.0-audio-tiny-q8_0.gguf`](https://huggingface.co/audio-cpp/Ming-3.0-Audio-Tiny-GGUF/resolve/main/ming-3.0-audio-tiny-q8_0.gguf)
- **Ming 3.0 Audio Tiny Q4_K Experts**: [`ming-3.0-audio-tiny-q4_k.gguf`](https://huggingface.co/audio-cpp/Ming-3.0-Audio-Tiny-GGUF/resolve/main/ming-3.0-audio-tiny-q4_k.gguf)

</details>

### Moonshine Streaming ASR (`moonshine_asr`) - experimental

Moonshine tiny/small/medium streaming English speech recognition models.

<details>
<summary>6 packages</summary>

- **Moonshine Streaming Tiny Q8_0 GGUF** **(default)**: [`Moonshine-Streaming-GGUF/moonshine-streaming-tiny-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Moonshine-Streaming-GGUF/moonshine-streaming-tiny-q8_0.gguf)
- **Moonshine Streaming Small Q8_0 GGUF**: [`Moonshine-Streaming-GGUF/moonshine-streaming-small-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Moonshine-Streaming-GGUF/moonshine-streaming-small-q8_0.gguf)
- **Moonshine Streaming Medium Q8_0 GGUF**: [`Moonshine-Streaming-GGUF/moonshine-streaming-medium-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Moonshine-Streaming-GGUF/moonshine-streaming-medium-q8_0.gguf)
- **Moonshine Streaming Tiny Safetensors (f32)**: [`config.json`](https://huggingface.co/moonshine-ai/moonshine-streaming-tiny/resolve/main/config.json), [`tokenizer.json`](https://huggingface.co/moonshine-ai/moonshine-streaming-tiny/resolve/main/tokenizer.json), [`model.safetensors`](https://huggingface.co/moonshine-ai/moonshine-streaming-tiny/resolve/main/model.safetensors)
- **Moonshine Streaming Small Safetensors (f32)**: [`config.json`](https://huggingface.co/moonshine-ai/moonshine-streaming-small/resolve/main/config.json), [`tokenizer.json`](https://huggingface.co/moonshine-ai/moonshine-streaming-small/resolve/main/tokenizer.json), [`model.safetensors`](https://huggingface.co/moonshine-ai/moonshine-streaming-small/resolve/main/model.safetensors)
- **Moonshine Streaming Medium Safetensors (f32)**: [`config.json`](https://huggingface.co/moonshine-ai/moonshine-streaming-medium/resolve/main/config.json), [`tokenizer.json`](https://huggingface.co/moonshine-ai/moonshine-streaming-medium/resolve/main/tokenizer.json), [`model.safetensors`](https://huggingface.co/moonshine-ai/moonshine-streaming-medium/resolve/main/model.safetensors)

</details>

### NVIDIA NeMo Conformer-CTC Small (`nemo_conformer_ctc`) - experimental

Experimental offline English Conformer-CTC ASR port targeting NVIDIA NeMo stt_en_conformer_ctc_small with greedy SentencePiece CTC decoding.

No downloadable packages in the spec.

### NVIDIA Nemotron 3.5 Transcribe 30B-A4B (`nemotron_transcribe`) - experimental

Experimental community port of the Nemotron-H speech language model for offline transcription, translation, audio questions, language identification, word timestamps and speaker labels.

<details>
<summary>4 packages</summary>

- **Nemotron 3.5 Transcribe 30B-A4B IQ4_NL experts** **(default)**: [`nemotron-transcribe-30b-a4b-experts-IQ4_NL.gguf`](https://huggingface.co/Jmica/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-GGUF/resolve/304032f14e1e9e4042f5491d2d0194c044710bb7/nemotron-transcribe-30b-a4b-experts-IQ4_NL.gguf), [`mmproj-NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-Encoder-F16.gguf`](https://huggingface.co/Jmica/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-GGUF/resolve/304032f14e1e9e4042f5491d2d0194c044710bb7/mmproj-NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-Encoder-F16.gguf)
- **Nemotron 3.5 Transcribe 30B-A4B Q4_K experts**: [`nemotron-transcribe-30b-a4b-experts-Q4_K_S.gguf`](https://huggingface.co/Jmica/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-GGUF/resolve/304032f14e1e9e4042f5491d2d0194c044710bb7/nemotron-transcribe-30b-a4b-experts-Q4_K_S.gguf), [`mmproj-NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-Encoder-F16.gguf`](https://huggingface.co/Jmica/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-GGUF/resolve/304032f14e1e9e4042f5491d2d0194c044710bb7/mmproj-NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-Encoder-F16.gguf)
- **Nemotron 3.5 Transcribe 30B-A4B Q3_K experts**: [`nemotron-transcribe-30b-a4b-experts-Q3_K_S.gguf`](https://huggingface.co/Jmica/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-GGUF/resolve/304032f14e1e9e4042f5491d2d0194c044710bb7/nemotron-transcribe-30b-a4b-experts-Q3_K_S.gguf), [`mmproj-NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-Encoder-F16.gguf`](https://huggingface.co/Jmica/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-GGUF/resolve/304032f14e1e9e4042f5491d2d0194c044710bb7/mmproj-NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-Encoder-F16.gguf)
- **Nemotron 3.5 Transcribe 30B-A4B Q2_K experts**: [`nemotron-transcribe-30b-a4b-experts-Q2_K.gguf`](https://huggingface.co/Jmica/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-GGUF/resolve/304032f14e1e9e4042f5491d2d0194c044710bb7/nemotron-transcribe-30b-a4b-experts-Q2_K.gguf), [`mmproj-NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-Encoder-F16.gguf`](https://huggingface.co/Jmica/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-GGUF/resolve/304032f14e1e9e4042f5491d2d0194c044710bb7/mmproj-NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-Encoder-F16.gguf)

</details>

### TinyASR (`tinyasr`) - experimental

Offline speech recognition with punctuation for 23 languages in 12 packs of 1 to 4 languages each: a 63M-parameter Zipformer2 encoder with a transducer and Silero VAD segmentation.

<details>
<summary>15 packages</summary>

- **TinyASR AR Q4_0**: [`tinyasr-ar-q4_0.gguf`](https://huggingface.co/amx-community/TinyASR-GGUF/resolve/56a6230b4e486b5cd00caff028644a8051bc3992/tinyasr-ar-q4_0.gguf)
- **TinyASR EN-ES-IT-PT Q4_0**: [`tinyasr-en-es-it-pt-q4_0.gguf`](https://huggingface.co/amx-community/TinyASR-GGUF/resolve/56a6230b4e486b5cd00caff028644a8051bc3992/tinyasr-en-es-it-pt-q4_0.gguf)
- **TinyASR EN-FA Q4_0**: [`tinyasr-en-fa-q4_0.gguf`](https://huggingface.co/amx-community/TinyASR-GGUF/resolve/56a6230b4e486b5cd00caff028644a8051bc3992/tinyasr-en-fa-q4_0.gguf)
- **TinyASR EN-KM Q4_0**: [`tinyasr-en-km-q4_0.gguf`](https://huggingface.co/amx-community/TinyASR-GGUF/resolve/56a6230b4e486b5cd00caff028644a8051bc3992/tinyasr-en-km-q4_0.gguf)
- **TinyASR EN-RU-UK F16**: [`tinyasr-en-ru-uk-f16.gguf`](https://huggingface.co/amx-community/TinyASR-GGUF/resolve/56a6230b4e486b5cd00caff028644a8051bc3992/tinyasr-en-ru-uk-f16.gguf)
- **TinyASR EN-RU-UK F32**: [`tinyasr-en-ru-uk-f32.gguf`](https://huggingface.co/amx-community/TinyASR-GGUF/resolve/56a6230b4e486b5cd00caff028644a8051bc3992/tinyasr-en-ru-uk-f32.gguf)
- **TinyASR EN-RU-UK Q4_0** **(default)**: [`tinyasr-en-ru-uk-q4_0.gguf`](https://huggingface.co/amx-community/TinyASR-GGUF/resolve/56a6230b4e486b5cd00caff028644a8051bc3992/tinyasr-en-ru-uk-q4_0.gguf)
- **TinyASR EN-RU-UK Q8_0**: [`tinyasr-en-ru-uk-q8_0.gguf`](https://huggingface.co/amx-community/TinyASR-GGUF/resolve/56a6230b4e486b5cd00caff028644a8051bc3992/tinyasr-en-ru-uk-q8_0.gguf)
- **TinyASR FR-DE Q4_0**: [`tinyasr-fr-de-q4_0.gguf`](https://huggingface.co/amx-community/TinyASR-GGUF/resolve/56a6230b4e486b5cd00caff028644a8051bc3992/tinyasr-fr-de-q4_0.gguf)
- **TinyASR HI-MR-UR Q4_0**: [`tinyasr-hi-mr-ur-q4_0.gguf`](https://huggingface.co/amx-community/TinyASR-GGUF/resolve/56a6230b4e486b5cd00caff028644a8051bc3992/tinyasr-hi-mr-ur-q4_0.gguf)
- **TinyASR ID-MS Q4_0**: [`tinyasr-id-ms-q4_0.gguf`](https://huggingface.co/amx-community/TinyASR-GGUF/resolve/56a6230b4e486b5cd00caff028644a8051bc3992/tinyasr-id-ms-q4_0.gguf)
- **TinyASR PL-CS-SK Q4_0**: [`tinyasr-pl-cs-sk-q4_0.gguf`](https://huggingface.co/amx-community/TinyASR-GGUF/resolve/56a6230b4e486b5cd00caff028644a8051bc3992/tinyasr-pl-cs-sk-q4_0.gguf)
- **TinyASR TR-AZ Q4_0**: [`tinyasr-tr-az-q4_0.gguf`](https://huggingface.co/amx-community/TinyASR-GGUF/resolve/56a6230b4e486b5cd00caff028644a8051bc3992/tinyasr-tr-az-q4_0.gguf)
- **TinyASR UZ Q4_0**: [`tinyasr-uz-q4_0.gguf`](https://huggingface.co/amx-community/TinyASR-GGUF/resolve/56a6230b4e486b5cd00caff028644a8051bc3992/tinyasr-uz-q4_0.gguf)
- **TinyASR ZH Q4_0**: [`tinyasr-zh-q4_0.gguf`](https://huggingface.co/amx-community/TinyASR-GGUF/resolve/56a6230b4e486b5cd00caff028644a8051bc3992/tinyasr-zh-q4_0.gguf)

</details>

### Whistle ASR (`whistle_asr`) - experimental

Whistle offline speech recognition with FP32 GGUF weights, a GGML encoder and a host decoder.

<details>
<summary>1 package</summary>

- **Whistle ASR GGUF F32** **(default)**: [`Whistle-GGUF/whistle-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Whistle-GGUF/whistle-f32.gguf)

</details>

### Fun-ASR-Nano (`fun_asr_nano`) - wip

Offline multilingual speech recognition with the FunAudioLLM Fun-ASR-Nano-2512 model.

<details>
<summary>3 packages</summary>

- **Fun-ASR-Nano-2512 Q8_0 GGUF** **(default)**: [`fun-asr-nano-2512-q8_0.gguf`](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512-GGUF/resolve/ce72677f84900f0dc57f498ace253bfb3c9155b6/fun-asr-nano-2512-q8_0.gguf)
- **Fun-ASR-Nano-2512 F16 GGUF**: [`fun-asr-nano-2512-f16.gguf`](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512-GGUF/resolve/ce72677f84900f0dc57f498ace253bfb3c9155b6/fun-asr-nano-2512-f16.gguf)
- **Fun-ASR-Nano-2512 HF Safetensors (native)**: [repo root](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512-hf/tree/854d88f94205cd17d2afdb24332130d86fbe654a), 7 files

</details>

## Diarization


### Nemotron 3 Diarization (`nemotron_3_diar`) - supported

NVIDIA eight-speaker streaming diarization model with arrival-order speaker identities and configurable latency profiles.

<details>
<summary>2 packages</summary>

- **Nemotron 3 Diarization BF16 GGUF** **(default)**: [`nemotron-3-diarization-bf16.gguf`](https://huggingface.co/audio-cpp/Nemotron-3-Diarization-GGUF/resolve/main/nemotron-3-diarization-bf16.gguf)
- **Nemotron 3 Diarization Q8_0 GGUF**: [`nemotron-3-diarization-q8_0.gguf`](https://huggingface.co/audio-cpp/Nemotron-3-Diarization-GGUF/resolve/main/nemotron-3-diarization-q8_0.gguf)

</details>

### Sortformer Diarization (`sortformer_diar`) - supported

NVIDIA Transformer-based end-to-end speaker diarization model trained primarily on English speech, predicting speaker labels directly from audio and resolving speaker ordering by arrival time for up to four speakers.

<details>
<summary>3 packages</summary>

- **Sortformer Diar 4spk v1 Q8_0 GGUF** **(default)**: [`Sortformer-Diar-4spk-v1-GGUF/sortformer-diar-4spk-v1-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Sortformer-Diar-4spk-v1-GGUF/sortformer-diar-4spk-v1-q8_0.gguf)
- **Sortformer Diar 4spk v1 F16 GGUF**: [`Sortformer-Diar-4spk-v1-GGUF/sortformer-diar-4spk-v1-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Sortformer-Diar-4spk-v1-GGUF/sortformer-diar-4spk-v1-f16.gguf)
- **Sortformer Diar 4spk v1 Safetensors (native)**: [`config.json`](https://huggingface.co/nvidia/diar_sortformer_4spk-v1/resolve/main/config.json), [`model.safetensors`](https://huggingface.co/nvidia/diar_sortformer_4spk-v1/resolve/main/model.safetensors), [`processor_config.json`](https://huggingface.co/nvidia/diar_sortformer_4spk-v1/resolve/main/processor_config.json)

</details>

### Sortformer Diarization v2.1 (`sortformer_diar_v2`) - community

NVIDIA Sortformer v2.1 streaming speaker diarization model with four speaker channels, AOSC state, stable arrival-order speaker identities, and bounded-context offline and streaming execution. The model has no published language whitelist: it was trained primarily on English speech, includes non-English meeting data such as AISHELL-4 and AliMeeting, and may degrade on other languages. The checkpoint is governed by the NVIDIA Open Model License and is local-use only until redistribution approval.

<details>
<summary>3 packages</summary>

- **Sortformer Diar v2.1 F32 local package**: (no published package; convert your own weights)
- **Sortformer Diar v2.1 F32 GGUF local package** **(default)**: (no published package; convert your own weights)
- **Sortformer Diar v2.1 mixed F16/F32 GGUF local package**: (no published package; convert your own weights)

</details>

## Forced alignment


### Cohere Transcribe 2.0 (`cohere_asr2`) - supported

Cohere Transcribe 2.0 and Nano multilingual speech recognition.

<details>
<summary>4 packages</summary>

- **Nano GGUF Q8_0** **(default)**: [`Cohere-Transcribe-2-GGUF/cohere-transcribe-2.0-nano-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Cohere-Transcribe-2-GGUF/cohere-transcribe-2.0-nano-q8_0.gguf)
- **Nano GGUF BF16**: [`Cohere-Transcribe-2-GGUF/cohere-transcribe-2.0-nano-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Cohere-Transcribe-2-GGUF/cohere-transcribe-2.0-nano-bf16.gguf)
- **2B GGUF Q8_0**: [`Cohere-Transcribe-2-GGUF/cohere-transcribe-2.0-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Cohere-Transcribe-2-GGUF/cohere-transcribe-2.0-q8_0.gguf)
- **2B GGUF BF16**: [`Cohere-Transcribe-2-GGUF/cohere-transcribe-2.0-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Cohere-Transcribe-2-GGUF/cohere-transcribe-2.0-bf16.gguf)

</details>

### CrisperWhisper 2.0 (`crisperwhisper`) - supported

Whisper-based verbatim and intended speech transcription.

<details>
<summary>5 packages</summary>

- **CrisperWhisper 2.0 Large GGUF BF16**: [`CrisperWhisper2.0-GGUF/crisperwhisper-2-large-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/CrisperWhisper2.0-GGUF/crisperwhisper-2-large-bf16.gguf)
- **CrisperWhisper 2.0 Large GGUF Q8_0** **(default)**: [`CrisperWhisper2.0-GGUF/crisperwhisper-2-large-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/CrisperWhisper2.0-GGUF/crisperwhisper-2-large-q8_0.gguf)
- **CrisperWhisper 2.0 Large GGUF Q4_K**: [`CrisperWhisper2.0-GGUF/crisperwhisper-2-large-q4_k.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/CrisperWhisper2.0-GGUF/crisperwhisper-2-large-q4_k.gguf)
- **Whisper large-v3-turbo GGUF Q8_0**: [`whisper-large-v3-turbo-q8_0.gguf`](https://huggingface.co/amx-community/whisper-large-v3-turbo-GGUF/resolve/f9fa6fb36f38952b8d7fcce6e2272ae7429c78ea/whisper-large-v3-turbo-q8_0.gguf)
- **TheWhisper large-v3-turbo GGUF Q8_0**: [`thewhisper-large-v3-turbo-q8_0.gguf`](https://huggingface.co/amx-community/TheWhisper-large-v3-turbo-GGUF/resolve/bd5bef575f67570f356aa5d6c5b2e599aee2bf60/thewhisper-large-v3-turbo-q8_0.gguf)

</details>

### Qwen3 Forced Aligner (`qwen3_forced_aligner`) - supported

Qwen3 non-autoregressive forced aligner that aligns transcript text to speech and returns word- or character-level timestamps across 11 supported languages.

<details>
<summary>3 packages</summary>

- **Qwen3 Forced Aligner 0.6B Q8_0 GGUF** **(default)**: [`Qwen3-ForcedAligner-0.6B-GGUF/qwen3-forced-aligner-0.6b-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Qwen3-ForcedAligner-0.6B-GGUF/qwen3-forced-aligner-0.6b-q8_0.gguf)
- **Qwen3 Forced Aligner 0.6B F16 GGUF**: [`Qwen3-ForcedAligner-0.6B-GGUF/qwen3-forced-aligner-0.6b-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Qwen3-ForcedAligner-0.6B-GGUF/qwen3-forced-aligner-0.6b-f16.gguf)
- **Qwen3 Forced Aligner 0.6B Safetensors (native)**: [repo root](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B/tree/main), 5 files

</details>

### Meta MMS-300M Forced Aligner (`mms_forced_aligner`) - community

Meta MMS-300M multilingual CTC forced aligner (Wav2Vec2ForCTC) that aligns an exact transcript to mono/stereo audio and returns word timestamps. The checkpoint covers 1,130 languages, but this port's native text normalization supports Dutch (nl/nld) and English (en/eng) Latin script only; text_normalization=pre_romanized accepts caller-supplied ASCII romanization, and unsupported non-Latin input is rejected. Checkpoint license: CC-BY-NC-4.0; GGUF conversion is local-only, no public redistribution is approved.

<details>
<summary>3 packages</summary>

- **Meta MMS-300M Forced Aligner F16 GGUF** **(default)**: (no published package; convert your own weights)
- **Meta MMS-300M Forced Aligner Safetensors (native)**: [repo root](https://huggingface.co/MahmoudAshraf/mms-300m-1130-forced-aligner/tree/49402e9577b1158620820667c218cd494cc44486), 5 files
- **Meta MMS-300M Forced Aligner Q8_0 GGUF**: (no published package; convert your own weights)

</details>

## Voice activity detection (VAD)


### PulseVAD (`pulsevad`) - supported

Speech activity detection for 16 kHz mono audio with 2.1K student and 81K teacher weights.

<details>
<summary>2 packages</summary>

- **PulseVAD 2.1K GGUF F32** **(default)**: [`PulseVAD-GGUF/pulsevad-2.1k-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PulseVAD-GGUF/pulsevad-2.1k-f32.gguf)
- **PulseVAD 81K GGUF F32**: [`PulseVAD-GGUF/pulsevad-81k-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PulseVAD-GGUF/pulsevad-81k-f32.gguf)

</details>

### FireRed VAD (`firered_vad`) - experimental

DFSMN speech activity detection with offline and causal Stream-VAD checkpoints.

<details>
<summary>2 packages</summary>

- **FireRed VAD GGUF F32** **(default)**: [`FireRedVAD-GGUF/firered-vad-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/FireRedVAD-GGUF/firered-vad-f32.gguf)
- **FireRed Stream-VAD GGUF F32**: [`FireRedVAD-GGUF/firered-stream-vad-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/FireRedVAD-GGUF/firered-stream-vad-f32.gguf)

</details>

### GigaAM VAD (`gigaam_vad`) - experimental

GigaAM's own long-form VAD: a small Conformer that scores speech every 40 ms, with GigaAM's long-form segmentation.

<details>
<summary>1 package</summary>

- **GigaAM VAD GGUF F32** **(default)**: [`gigaam-vad-f32.gguf`](https://huggingface.co/amx-community/GigaAM-v4-GGUF/resolve/main/gigaam-vad-f32.gguf)

</details>

## Wake word


### microWakeWord (`micro_wake_word`) - experimental

Streaming wake-word detection for trained microWakeWord MixedNet TFLite models converted to GGUF.

<details>
<summary>1 package</summary>

- **microWakeWord Okay Nabu GGUF F32** **(default)**: [`MicroWakeWord-GGUF/micro-wake-word-okay-nabu-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/MicroWakeWord-GGUF/micro-wake-word-okay-nabu-f32.gguf)

</details>

### OpenWakeWord (`open_wake_word`) - experimental

OpenWakeWord wake-word detection with a shared speech embedding CNN and a converted classifier.

<details>
<summary>1 package</summary>

- **OpenWakeWord Alexa GGUF F32** **(default)**: [`OpenWakeWord-GGUF/open-wake-word-alexa-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/OpenWakeWord-GGUF/open-wake-word-alexa-f32.gguf)

</details>

### sherpa-onnx Zipformer KWS (`sherpa_kws`) - experimental

Streaming Zipformer transducer keyword spotting from sherpa-onnx model exports.

<details>
<summary>1 package</summary>

- **Sherpa KWS Zipformer Chinese-English 3M GGUF F32** **(default)**: [`Sherpa-KWS-GGUF/sherpa-kws-zipformer-zh-en-3m-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Sherpa-KWS-GGUF/sherpa-kws-zipformer-zh-en-3m-f32.gguf)

</details>

## Turn detection


### Smart Turn v3.2 (`smart_turn`) - supported

Audio-native conversational turn-completion detection using a Whisper-Tiny encoder and attention-pooling classifier.

<details>
<summary>1 package</summary>

- **Smart Turn v3.2 F32 GGUF** **(default)**: [`Smart-Turn-v3-GGUF/smart-turn-v3.2-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Smart-Turn-v3-GGUF/smart-turn-v3.2-f32.gguf)

</details>

### Fish Audio Realtime1-Mini ATD (`fish_atd`) - experimental

Detect speech, interruptions, backchannels and turn endings in 320 ms chunks.

<details>
<summary>1 package</summary>

- **Fish Realtime1-Mini ATD Q8_0** **(default)**: [`Fish-Realtime1-Mini-ATD-Q8_0.gguf`](https://huggingface.co/Jmica/Fish-Realtime1-Mini-ATD-GGUF-audiocpp/resolve/c8734a973803d59375794bd113e454630ebb3bb6/Fish-Realtime1-Mini-ATD-Q8_0.gguf)

</details>

## Speech-to-speech


### Apollo (`apollo`) - supported

Band-sequence music restoration for compressed audio at 44.1 kHz.

<details>
<summary>1 package</summary>

- **Apollo GGUF F32** **(default)**: [`Apollo-GGUF/apollo-orig.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Apollo-GGUF/apollo-orig.gguf)

</details>

### MioCodec (`miocodec`) - supported

Lightweight neural audio codec that encodes 44.1 kHz audio into a low-rate 25 Hz discrete token stream and decodes tokens with speaker conditioning for efficient speech modeling.

<details>
<summary>3 packages</summary>

- **MioCodec 25Hz 44.1kHz v2 Q8_0 GGUF** **(default)**: [`MioCodec-25Hz-44.1kHz-v2-GGUF/miocodec-25hz-44khz-v2-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/MioCodec-25Hz-44.1kHz-v2-GGUF/miocodec-25hz-44khz-v2-q8_0.gguf)
- **MioCodec 25Hz 44.1kHz v2 F16 GGUF**: [`MioCodec-25Hz-44.1kHz-v2-GGUF/miocodec-25hz-44khz-v2-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/MioCodec-25Hz-44.1kHz-v2-GGUF/miocodec-25hz-44khz-v2-f16.gguf)
- **MioCodec 25Hz 44.1kHz v2 Original-Dtype GGUF**: [`MioCodec-25Hz-44.1kHz-v2-GGUF/miocodec-25hz-44khz-v2-orig.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/MioCodec-25Hz-44.1kHz-v2-GGUF/miocodec-25hz-44khz-v2-orig.gguf)

</details>

### MossFormer2 (`mossformer2`) - supported

MossFormer2 two-speaker separation at 16 kHz, speech enhancement and super-resolution at 48 kHz.

<details>
<summary>4 packages</summary>

- **MossFormer2 SS 16K F32** **(default)**: [`MossFormer2-GGUF/mossformer2-ss-16k-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/MossFormer2-GGUF/mossformer2-ss-16k-f32.gguf)
- **MossFormer2 SS 16K F16**: [`MossFormer2-GGUF/mossformer2-ss-16k-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/MossFormer2-GGUF/mossformer2-ss-16k-f16.gguf)
- **MossFormer2 Speech Enhancement 48K F32**: [`MossFormer2-GGUF/mossformer2-se-48k-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/MossFormer2-GGUF/mossformer2-se-48k-f32.gguf)
- **MossFormer2 Speech Super-Resolution 48K F16**: [`MossFormer2-GGUF/mossformer2-sr-48k-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/MossFormer2-GGUF/mossformer2-sr-48k-f16.gguf)

</details>

### PersonaPlex (`personaplex`) - supported

PersonaPlex is a Moshi-style full-duplex speech-to-speech conversational model with Mimi audio tokenization, packaged speaker/persona prompts, streaming audio input, text generation, and generated assistant speech.

<details>
<summary>2 packages</summary>

- **PersonaPlex 7B v1 Q4_K GGUF** **(default)**: [`PersonaPlex-GGUF/personaplex-7b-v1-q4_k.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PersonaPlex-GGUF/personaplex-7b-v1-q4_k.gguf)
- **PersonaPlex 7B v1 Q8_0 GGUF**: [`PersonaPlex-GGUF/personaplex-7b-v1-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/PersonaPlex-GGUF/personaplex-7b-v1-q8_0.gguf)

</details>

### Real-time RE-USE (`realtime_reuse`) - supported

Causal universal speech enhancement with selectable exit layer and lookahead.

<details>
<summary>1 package</summary>

- **Real-time RE-USE F32** **(default)**: [`realtime-reuse-f32.gguf`](https://huggingface.co/audio-cpp/RE-USE-GGUF/resolve/main/realtime-reuse-f32.gguf)

</details>

### RE-USE (`reuse`) - supported

Sample-rate-independent speech restoration with bidirectional Mamba.

<details>
<summary>1 package</summary>

- **RE-USE F32 GGUF** **(default)**: [`reuse-f32.gguf`](https://huggingface.co/audio-cpp/RE-USE-GGUF/resolve/main/reuse-f32.gguf)

</details>

### SAM Audio (`sam_audio`) - supported

Prompt-conditioned audio separation.

<details>
<summary>9 packages</summary>

- **SAM Audio Small F32 GGUF** **(default)**: [`sam-audio-small-f32.gguf`](https://huggingface.co/audio-cpp/SAM-Audio-GGUF/resolve/main/sam-audio-small-f32.gguf)
- **SAM Audio Small BF16 GGUF**: [`sam-audio-small-bf16.gguf`](https://huggingface.co/audio-cpp/SAM-Audio-GGUF/resolve/main/sam-audio-small-bf16.gguf)
- **SAM Audio Small Q8_0 GGUF**: [`sam-audio-small-q8_0.gguf`](https://huggingface.co/audio-cpp/SAM-Audio-GGUF/resolve/main/sam-audio-small-q8_0.gguf)
- **SAM Audio Base F32 GGUF**: [`sam-audio-base-f32.gguf`](https://huggingface.co/audio-cpp/SAM-Audio-GGUF/resolve/main/sam-audio-base-f32.gguf)
- **SAM Audio Base BF16 GGUF**: [`sam-audio-base-bf16.gguf`](https://huggingface.co/audio-cpp/SAM-Audio-GGUF/resolve/main/sam-audio-base-bf16.gguf)
- **SAM Audio Base Q8_0 GGUF**: [`sam-audio-base-q8_0.gguf`](https://huggingface.co/audio-cpp/SAM-Audio-GGUF/resolve/main/sam-audio-base-q8_0.gguf)
- **SAM Audio Large F32 GGUF**: [`sam-audio-large-f32.gguf`](https://huggingface.co/audio-cpp/SAM-Audio-GGUF/resolve/main/sam-audio-large-f32.gguf)
- **SAM Audio Large BF16 GGUF**: [`sam-audio-large-bf16.gguf`](https://huggingface.co/audio-cpp/SAM-Audio-GGUF/resolve/main/sam-audio-large-bf16.gguf)
- **SAM Audio Large Q8_0 GGUF**: [`sam-audio-large-q8_0.gguf`](https://huggingface.co/audio-cpp/SAM-Audio-GGUF/resolve/main/sam-audio-large-q8_0.gguf)

</details>

### Sidon v0.1 (`sidon`) - supported

Single-speaker speech restoration with 48 kHz output.

<details>
<summary>1 package</summary>

- **Sidon v0.1 F32 GGUF** **(default)**: [`Sidon-GGUF/sidon-v0.1-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Sidon-GGUF/sidon-v0.1-f32.gguf)

</details>

### UniverSR (`universr`) - supported

Complex-STFT flow-matching audio super-resolution to 48 kHz.

<details>
<summary>2 packages</summary>

- **UniverSR Audio GGUF F32** **(default)**: [`UniverSR-GGUF/universr-audio-orig.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/UniverSR-GGUF/universr-audio-orig.gguf)
- **UniverSR Speech GGUF F32**: [`UniverSR-GGUF/universr-speech-orig.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/UniverSR-GGUF/universr-speech-orig.gguf)

</details>

### Vevo2 (`vevo2`) - supported

Unified controllable framework for English and Chinese speech and singing voice generation, voice conversion, and editing, with tokenizers that disentangle content, prosody, melody, style, and timbre.

<details>
<summary>3 packages</summary>

- **Vevo2 Q8_0 GGUF** **(default)**: [`Vevo2-GGUF/vevo2-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Vevo2-GGUF/vevo2-q8_0.gguf)
- **Vevo2 F16 GGUF**: [`Vevo2-GGUF/vevo2-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Vevo2-GGUF/vevo2-f16.gguf)
- **Vevo2 Original-Dtype GGUF**: [`Vevo2-GGUF/vevo2-orig.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Vevo2-GGUF/vevo2-orig.gguf)

</details>

### Voice Isolator v1 (`voice_isolator`) - supported

Inworld's 48 kHz voice isolation: an offline checkpoint and a causal realtime checkpoint with selectable look-ahead.

<details>
<summary>3 packages</summary>

- **Voice Isolator v1 Realtime F32 GGUF** **(default)**: [`voice-isolator-realtime-f32.gguf`](https://huggingface.co/Etherll/voice-isolator-GGUF/resolve/488f02f87199e3f24ad195b5b2d4b44705aca545/voice-isolator-realtime-f32.gguf)
- **Voice Isolator v1 Offline F32 GGUF**: [`voice-isolator-offline-f32.gguf`](https://huggingface.co/Etherll/voice-isolator-GGUF/resolve/488f02f87199e3f24ad195b5b2d4b44705aca545/voice-isolator-offline-f32.gguf)
- **Voice Isolator v1 Safetensors (offline + realtime) (f32)**: [`denoiser.safetensors`](https://huggingface.co/inworld/voice-isolator/resolve/9b0285b3fe8403aa8e2f1dbb2165a80a4294c970/denoiser.safetensors), [`denoiser_realtime.safetensors`](https://huggingface.co/inworld/voice-isolator/resolve/9b0285b3fe8403aa8e2f1dbb2165a80a4294c970/denoiser_realtime.safetensors), [`LICENSE`](https://huggingface.co/inworld/voice-isolator/resolve/9b0285b3fe8403aa8e2f1dbb2165a80a4294c970/LICENSE), [`NOTICE`](https://huggingface.co/inworld/voice-isolator/resolve/9b0285b3fe8403aa8e2f1dbb2165a80a4294c970/NOTICE)

</details>

### AudioSR (`audiosr`) - experimental

AudioSR performs latent-diffusion audio super-resolution from an input waveform.

<details>
<summary>1 package</summary>

- **AudioSR Basic F32 GGUF** **(default)**: [`AudioSR-GGUF/audiosr-basic-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/AudioSR-GGUF/audiosr-basic-f32.gguf)

</details>

### Built-in Audio Utilities (`builtin_audio_utils`) - experimental

Built-in denoise, enhancement, and audio super-resolution utilities with separately downloaded weights.

No downloadable packages in the spec.

### GigaEdge Enhance (`gigaedge_enhance`) - experimental

GigaEdge Enhance speech denoising: 48 kHz discriminator quality48 and hybrid48 checkpoints, plus the 8 kHz fast8 narrowband checkpoint.

<details>
<summary>4 packages</summary>

- **GigaEdge Enhance quality48 F32 GGUF** **(default)**: [`gigaedge-enhance-quality48-f32.gguf`](https://huggingface.co/wOvANAI/GigaEdge-Enhance-GGUF/resolve/main/gigaedge-enhance-quality48-f32.gguf)
- **GigaEdge Enhance quality48 NPU Engine RKNN (RK3588) (f16)**: [`rk3588/gigaedge-enhance-quality48-rk3588-f16.rknn`](https://huggingface.co/wOvANAI/GigaEdge-Enhance-GGUF/resolve/main/rk3588/gigaedge-enhance-quality48-rk3588-f16.rknn)
- **GigaEdge Enhance hybrid48 F32 GGUF**: [`gigaedge-enhance-hybrid48-f32.gguf`](https://huggingface.co/wOvANAI/GigaEdge-Enhance-GGUF/resolve/main/gigaedge-enhance-hybrid48-f32.gguf)
- **GigaEdge Enhance fast8 F32 GGUF**: [`gigaedge-enhance-fast8-f32.gguf`](https://huggingface.co/wOvANAI/GigaEdge-Enhance-GGUF/resolve/main/gigaedge-enhance-fast8-f32.gguf)

</details>

### Haru (`haru`) - experimental

Full-duplex speech conversation with a character prompt and optional reference voice. Each 3,200-sample frame at 24 kHz carries audio and incremental text.

<details>
<summary>2 packages</summary>

- **Haru-4B Q8_0** **(default)**: [`Haru-4B-Q8_0.gguf`](https://huggingface.co/Jmica/Haru-GGUF-audiocpp/resolve/579922bb7e8135b6343edf9c66fc33747d59e7da/Haru-4B-Q8_0.gguf)
- **Haru-122B Preview IQ2_S/IQ4_XS**: [`Haru-122B-A10B-Preview-IQ2_S-IQ4_XS.gguf`](https://huggingface.co/Jmica/Haru-GGUF-audiocpp/resolve/579922bb7e8135b6343edf9c66fc33747d59e7da/Haru-122B-A10B-Preview-IQ2_S-IQ4_XS.gguf)

</details>

### LFM2.5-Audio (`lfm2_audio`) - experimental

Liquid AI's LFM2.5-Audio, loaded from the llama.cpp-format GGUF components Liquid publishes. ASR: a FastConformer encoder feeds an LFM2 hybrid short-conv/attention backbone. TTS: the backbone generates audio frames through a depthformer, and an LFM2 detokenizer and ISTFT turn them into 24 kHz audio. S2S: a spoken question goes in as for ASR, and the reply comes out as interleaved text and audio.

<details>
<summary>7 packages</summary>

- **LFM2.5-Audio-1.5B Q8_0 GGUF** **(default)**: [`LFM2.5-Audio-1.5B-Q8_0.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-GGUF/resolve/7d525f883a077e20afb782f2ff618edcae0e39e4/LFM2.5-Audio-1.5B-Q8_0.gguf), [`mmproj-LFM2.5-Audio-1.5B-Q8_0.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-GGUF/resolve/7d525f883a077e20afb782f2ff618edcae0e39e4/mmproj-LFM2.5-Audio-1.5B-Q8_0.gguf), [`vocoder-LFM2.5-Audio-1.5B-Q8_0.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-GGUF/resolve/7d525f883a077e20afb782f2ff618edcae0e39e4/vocoder-LFM2.5-Audio-1.5B-Q8_0.gguf), [`tokenizer-LFM2.5-Audio-1.5B-Q8_0.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-GGUF/resolve/7d525f883a077e20afb782f2ff618edcae0e39e4/tokenizer-LFM2.5-Audio-1.5B-Q8_0.gguf)
- **LFM2.5-Audio-1.5B F16 GGUF**: [`LFM2.5-Audio-1.5B-F16.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-GGUF/resolve/7d525f883a077e20afb782f2ff618edcae0e39e4/LFM2.5-Audio-1.5B-F16.gguf), [`mmproj-LFM2.5-Audio-1.5B-F16.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-GGUF/resolve/7d525f883a077e20afb782f2ff618edcae0e39e4/mmproj-LFM2.5-Audio-1.5B-F16.gguf), [`vocoder-LFM2.5-Audio-1.5B-F16.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-GGUF/resolve/7d525f883a077e20afb782f2ff618edcae0e39e4/vocoder-LFM2.5-Audio-1.5B-F16.gguf), [`tokenizer-LFM2.5-Audio-1.5B-F16.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-GGUF/resolve/7d525f883a077e20afb782f2ff618edcae0e39e4/tokenizer-LFM2.5-Audio-1.5B-F16.gguf)
- **LFM2.5-Audio-1.5B Q4_0 GGUF**: [`LFM2.5-Audio-1.5B-Q4_0.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-GGUF/resolve/7d525f883a077e20afb782f2ff618edcae0e39e4/LFM2.5-Audio-1.5B-Q4_0.gguf), [`mmproj-LFM2.5-Audio-1.5B-Q4_0.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-GGUF/resolve/7d525f883a077e20afb782f2ff618edcae0e39e4/mmproj-LFM2.5-Audio-1.5B-Q4_0.gguf), [`vocoder-LFM2.5-Audio-1.5B-Q4_0.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-GGUF/resolve/7d525f883a077e20afb782f2ff618edcae0e39e4/vocoder-LFM2.5-Audio-1.5B-Q4_0.gguf), [`tokenizer-LFM2.5-Audio-1.5B-Q4_0.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-GGUF/resolve/7d525f883a077e20afb782f2ff618edcae0e39e4/tokenizer-LFM2.5-Audio-1.5B-Q4_0.gguf)
- **LFM2.5-Audio-1.5B-JP Q8_0 GGUF**: [`LFM2.5-Audio-1.5B-JP-Q8_0.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP-GGUF/resolve/64b96718b341dbd5650f9e85627cecdcbd4ac61b/LFM2.5-Audio-1.5B-JP-Q8_0.gguf), [`mmproj-LFM2.5-Audio-1.5B-JP-Q8_0.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP-GGUF/resolve/64b96718b341dbd5650f9e85627cecdcbd4ac61b/mmproj-LFM2.5-Audio-1.5B-JP-Q8_0.gguf), [`vocoder-LFM2.5-Audio-1.5B-JP-Q8_0.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP-GGUF/resolve/64b96718b341dbd5650f9e85627cecdcbd4ac61b/vocoder-LFM2.5-Audio-1.5B-JP-Q8_0.gguf), [`tokenizer-LFM2.5-Audio-1.5B-JP-Q8_0.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP-GGUF/resolve/64b96718b341dbd5650f9e85627cecdcbd4ac61b/tokenizer-LFM2.5-Audio-1.5B-JP-Q8_0.gguf)
- **LFM2.5-Audio-1.5B-JP F16 GGUF**: [`LFM2.5-Audio-1.5B-JP-F16.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP-GGUF/resolve/64b96718b341dbd5650f9e85627cecdcbd4ac61b/LFM2.5-Audio-1.5B-JP-F16.gguf), [`mmproj-LFM2.5-Audio-1.5B-JP-F16.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP-GGUF/resolve/64b96718b341dbd5650f9e85627cecdcbd4ac61b/mmproj-LFM2.5-Audio-1.5B-JP-F16.gguf), [`vocoder-LFM2.5-Audio-1.5B-JP-F16.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP-GGUF/resolve/64b96718b341dbd5650f9e85627cecdcbd4ac61b/vocoder-LFM2.5-Audio-1.5B-JP-F16.gguf), [`tokenizer-LFM2.5-Audio-1.5B-JP-F16.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP-GGUF/resolve/64b96718b341dbd5650f9e85627cecdcbd4ac61b/tokenizer-LFM2.5-Audio-1.5B-JP-F16.gguf)
- **LFM2.5-Audio-1.5B-JP F32 GGUF**: [`LFM2.5-Audio-1.5B-JP-F32.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP-GGUF/resolve/64b96718b341dbd5650f9e85627cecdcbd4ac61b/LFM2.5-Audio-1.5B-JP-F32.gguf), [`mmproj-LFM2.5-Audio-1.5B-JP-F32.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP-GGUF/resolve/64b96718b341dbd5650f9e85627cecdcbd4ac61b/mmproj-LFM2.5-Audio-1.5B-JP-F32.gguf), [`vocoder-LFM2.5-Audio-1.5B-JP-F32.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP-GGUF/resolve/64b96718b341dbd5650f9e85627cecdcbd4ac61b/vocoder-LFM2.5-Audio-1.5B-JP-F32.gguf), [`tokenizer-LFM2.5-Audio-1.5B-JP-F32.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP-GGUF/resolve/64b96718b341dbd5650f9e85627cecdcbd4ac61b/tokenizer-LFM2.5-Audio-1.5B-JP-F32.gguf)
- **LFM2.5-Audio-1.5B-JP Q4_0 GGUF**: [`LFM2.5-Audio-1.5B-JP-Q4_0.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP-GGUF/resolve/64b96718b341dbd5650f9e85627cecdcbd4ac61b/LFM2.5-Audio-1.5B-JP-Q4_0.gguf), [`mmproj-LFM2.5-Audio-1.5B-JP-Q4_0.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP-GGUF/resolve/64b96718b341dbd5650f9e85627cecdcbd4ac61b/mmproj-LFM2.5-Audio-1.5B-JP-Q4_0.gguf), [`vocoder-LFM2.5-Audio-1.5B-JP-Q4_0.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP-GGUF/resolve/64b96718b341dbd5650f9e85627cecdcbd4ac61b/vocoder-LFM2.5-Audio-1.5B-JP-Q4_0.gguf), [`tokenizer-LFM2.5-Audio-1.5B-JP-Q4_0.gguf`](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP-GGUF/resolve/64b96718b341dbd5650f9e85627cecdcbd4ac61b/tokenizer-LFM2.5-Audio-1.5B-JP-Q4_0.gguf)

</details>

### LFM3-Audio (`lfm3_audio`) - experimental

Liquid AI's LFM3-Audio-2B, from the llama.cpp-format GGUFs Liquid publishes or the upstream safetensors directory. ASR: a log-mel LFM2 encoder feeds an LFM3 hybrid conv/attention backbone. TTS: the backbone drives a bidirectional MaskGIT depth decoder (12 codebooks, 12.5 Hz) and the LiquidCodec decoder and ISTFT give 24 kHz audio. S2S: a spoken question in, interleaved text and audio out, with client-held multi-turn history.

<details>
<summary>5 packages</summary>

- **LFM3-Audio-2B Q8_0 GGUF** **(default)**: [`LFM3-Audio-2B-Q8_0.gguf`](https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF/resolve/fcfae9027c00a6f3f872c48a841cfeb77e2b5a1c/LFM3-Audio-2B-Q8_0.gguf), [`mmproj-LFM3-Audio-2B-Q8_0.gguf`](https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF/resolve/fcfae9027c00a6f3f872c48a841cfeb77e2b5a1c/mmproj-LFM3-Audio-2B-Q8_0.gguf)
- **LFM3-Audio-2B F16 GGUF**: [`LFM3-Audio-2B-F16.gguf`](https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF/resolve/fcfae9027c00a6f3f872c48a841cfeb77e2b5a1c/LFM3-Audio-2B-F16.gguf), [`mmproj-LFM3-Audio-2B-F16.gguf`](https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF/resolve/fcfae9027c00a6f3f872c48a841cfeb77e2b5a1c/mmproj-LFM3-Audio-2B-F16.gguf)
- **LFM3-Audio-2B BF16 GGUF**: [`LFM3-Audio-2B-BF16.gguf`](https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF/resolve/fcfae9027c00a6f3f872c48a841cfeb77e2b5a1c/LFM3-Audio-2B-BF16.gguf), [`mmproj-LFM3-Audio-2B-BF16.gguf`](https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF/resolve/fcfae9027c00a6f3f872c48a841cfeb77e2b5a1c/mmproj-LFM3-Audio-2B-BF16.gguf)
- **LFM3-Audio-2B Q4_K_M GGUF (Q8_0 mmproj)**: [`LFM3-Audio-2B-Q4_K_M.gguf`](https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF/resolve/fcfae9027c00a6f3f872c48a841cfeb77e2b5a1c/LFM3-Audio-2B-Q4_K_M.gguf), [`mmproj-LFM3-Audio-2B-Q8_0.gguf`](https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF/resolve/fcfae9027c00a6f3f872c48a841cfeb77e2b5a1c/mmproj-LFM3-Audio-2B-Q8_0.gguf)
- **LFM3-Audio-2B Q4_0 GGUF (Q8_0 mmproj)**: [`LFM3-Audio-2B-Q4_0.gguf`](https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF/resolve/fcfae9027c00a6f3f872c48a841cfeb77e2b5a1c/LFM3-Audio-2B-Q4_0.gguf), [`mmproj-LFM3-Audio-2B-Q8_0.gguf`](https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF/resolve/fcfae9027c00a6f3f872c48a841cfeb77e2b5a1c/mmproj-LFM3-Audio-2B-Q8_0.gguf)

</details>

### Ming 3.0 Audio Tiny (`ming3_audio`) - experimental

Whisper audio encoder and hybrid KDA/MLA mixture-of-experts Thinker, with a separate continuous-latent Talker for spoken responses.

<details>
<summary>3 packages</summary>

- **Ming 3.0 Audio Tiny BF16** **(default)**: [`ming-3.0-audio-tiny-bf16.gguf`](https://huggingface.co/audio-cpp/Ming-3.0-Audio-Tiny-GGUF/resolve/main/ming-3.0-audio-tiny-bf16.gguf)
- **Ming 3.0 Audio Tiny Q8_0 Experts**: [`ming-3.0-audio-tiny-q8_0.gguf`](https://huggingface.co/audio-cpp/Ming-3.0-Audio-Tiny-GGUF/resolve/main/ming-3.0-audio-tiny-q8_0.gguf)
- **Ming 3.0 Audio Tiny Q4_K Experts**: [`ming-3.0-audio-tiny-q4_k.gguf`](https://huggingface.co/audio-cpp/Ming-3.0-Audio-Tiny-GGUF/resolve/main/ming-3.0-audio-tiny-q4_k.gguf)

</details>

### Overtone (`overtone`) - experimental

Overtone: 48 kHz stereo audio bandwidth extension and codec restoration. Restores compressed or band-limited stereo audio (low-bitrate MP3/AAC/OGG/Opus, lowpass-filtered tracks) to full 48 kHz bandwidth in 2 flow-matching steps, operating in cubic-compressed Mid/Side complex STFT space with a 2D Conv U-Net and Axial DiT bottleneck.

<details>
<summary>3 packages</summary>

- **Overtone Base F16 GGUF** **(default)**: [`Overtone-GGUF/overtone-base-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Overtone-GGUF/overtone-base-f16.gguf)
- **Overtone Small F16 GGUF**: [`Overtone-GGUF/overtone-small-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Overtone-GGUF/overtone-small-f16.gguf)
- **Overtone safetensors (base + small) (f32)**: [`overtone-base.safetensors`](https://huggingface.co/mrfakename/overtone/resolve/main/overtone-base.safetensors), [`overtone-base.json`](https://huggingface.co/mrfakename/overtone/resolve/main/overtone-base.json), [`overtone-small.safetensors`](https://huggingface.co/mrfakename/overtone/resolve/main/overtone-small.safetensors), [`overtone-small.json`](https://huggingface.co/mrfakename/overtone/resolve/main/overtone-small.json)

</details>

## Voice conversion


### Chatterbox (`chatterbox`) - supported

Open-source Chatterbox family for expressive TTS and voice conversion, with emotion exaggeration control, fast generation, zero-shot voice cloning, and an integrated multilingual TTS path.

<details>
<summary>3 packages</summary>

- **Chatterbox Q8_0 GGUF** **(default)**: [`Chatterbox-GGUF/chatterbox-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Chatterbox-GGUF/chatterbox-q8_0.gguf)
- **Chatterbox F16 GGUF**: [`Chatterbox-GGUF/chatterbox-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Chatterbox-GGUF/chatterbox-f16.gguf)
- **Chatterbox Safetensors (native)**: [repo root](https://huggingface.co/ResembleAI/chatterbox/tree/main), 9 files

</details>

### CosyVoice3 (`cosyvoice3`) - supported

Fun-CosyVoice3 native GGUF package for text-to-speech, voice cloning and speech-to-speech voice conversion using S3 speech tokens, causal masked flow mel decoding, CAM++ speaker conditioning, and causal HiFT waveform decoding.

<details>
<summary>2 packages</summary>

- **CosyVoice3 Q8_0 GGUF** **(default)**: [`CosyVoice3-GGUF/cosyvoice3-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/CosyVoice3-GGUF/cosyvoice3-q8_0.gguf)
- **CosyVoice3 F32 GGUF**: [`CosyVoice3-GGUF/cosyvoice3-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/CosyVoice3-GGUF/cosyvoice3-f32.gguf)

</details>

### MeanVC2 (`meanvc2`) - supported

MeanVC2 is a lightweight streaming zero-shot voice conversion model. The current audio.cpp package covers the recommended 120ms/40ms quality path.

<details>
<summary>2 packages</summary>

- **MeanVC2 120ms/40ms F32 GGUF** **(default)**: [`MeanVC2-GGUF/meanvc2-120ms-40ms-fp32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/MeanVC2-GGUF/meanvc2-120ms-40ms-fp32.gguf)
- **MeanVC2 120ms/40ms Q4_K GGUF**: [`MeanVC2-GGUF/meanvc2-120ms-40ms-q4_k.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/MeanVC2-GGUF/meanvc2-120ms-40ms-q4_k.gguf)

</details>

### MioCodec (`miocodec`) - supported

Lightweight neural audio codec that encodes 44.1 kHz audio into a low-rate 25 Hz discrete token stream and decodes tokens with speaker conditioning for efficient speech modeling.

<details>
<summary>3 packages</summary>

- **MioCodec 25Hz 44.1kHz v2 Q8_0 GGUF** **(default)**: [`MioCodec-25Hz-44.1kHz-v2-GGUF/miocodec-25hz-44khz-v2-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/MioCodec-25Hz-44.1kHz-v2-GGUF/miocodec-25hz-44khz-v2-q8_0.gguf)
- **MioCodec 25Hz 44.1kHz v2 F16 GGUF**: [`MioCodec-25Hz-44.1kHz-v2-GGUF/miocodec-25hz-44khz-v2-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/MioCodec-25Hz-44.1kHz-v2-GGUF/miocodec-25hz-44khz-v2-f16.gguf)
- **MioCodec 25Hz 44.1kHz v2 Original-Dtype GGUF**: [`MioCodec-25Hz-44.1kHz-v2-GGUF/miocodec-25hz-44khz-v2-orig.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/MioCodec-25Hz-44.1kHz-v2-GGUF/miocodec-25hz-44khz-v2-orig.gguf)

</details>

### Seed-VC (`seed_vc`) - supported

Zero-shot voice conversion and singing voice conversion model for transferring timbre and style from reference audio, with low-latency realtime conversion and optional lightweight fine-tuning.

<details>
<summary>4 packages</summary>

- **SeedVC-MLX Q8_0 GGUF** **(default)**: [`SeedVC-MLX-GGUF/seed-vc-mlx-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/SeedVC-MLX-GGUF/seed-vc-mlx-q8_0.gguf)
- **SeedVC-MLX F16 GGUF**: [`SeedVC-MLX-GGUF/seed-vc-mlx-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/SeedVC-MLX-GGUF/seed-vc-mlx-f16.gguf)
- **SeedVC-MLX Original-Dtype GGUF**: [`SeedVC-MLX-GGUF/seed-vc-mlx-orig.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/SeedVC-MLX-GGUF/seed-vc-mlx-orig.gguf)
- **SeedVC-MLX Safetensors (native)**: [repo root](https://huggingface.co/mlx-community/SeedVC-MLX/tree/main), 28 files

</details>

### Vevo2 (`vevo2`) - supported

Unified controllable framework for English and Chinese speech and singing voice generation, voice conversion, and editing, with tokenizers that disentangle content, prosody, melody, style, and timbre.

<details>
<summary>3 packages</summary>

- **Vevo2 Q8_0 GGUF** **(default)**: [`Vevo2-GGUF/vevo2-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Vevo2-GGUF/vevo2-q8_0.gguf)
- **Vevo2 F16 GGUF**: [`Vevo2-GGUF/vevo2-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Vevo2-GGUF/vevo2-f16.gguf)
- **Vevo2 Original-Dtype GGUF**: [`Vevo2-GGUF/vevo2-orig.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Vevo2-GGUF/vevo2-orig.gguf)

</details>

### RVC (`rvc`) - experimental

RVC is an offline retrieval-based voice conversion family packaged for audio.cpp with native HuBERT content features, RMVPE pitch extraction, optional IVF retrieval blending, packaged v1/v2 voices, and support for user-supplied RVC checkpoints.

<details>
<summary>1 package</summary>

- **RVC F16 GGUF** **(default)**: [`RVC-GGUF/rvc-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/RVC-GGUF/rvc-f16.gguf)

</details>

### Tone Color VC (`tone_color_vc`) - experimental

Standalone voice conversion with a reference speaker recording.

<details>
<summary>2 packages</summary>

- **Tone Color VC F32 GGUF** **(default)**: [`Tone-Color-VC-GGUF/tone-color-vc-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Tone-Color-VC-GGUF/tone-color-vc-f32.gguf)
- **Tone Color VC F16 GGUF**: [`Tone-Color-VC-GGUF/tone-color-vc-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Tone-Color-VC-GGUF/tone-color-vc-f16.gguf)

</details>

## Music generation


### ACE-Step (`ace_step`) - supported

Open-source ACE-Step 1.5 music generation model for text-to-music and lyrics-to-song workflows across 50+ languages, with editing routes such as cover generation, repainting, continuation, stem extraction, and vocal-to-BGM conversion.

<details>
<summary>8 packages</summary>

- **ACE-Step 1.5 Turbo Q8_0 GGUF**: [`ACE-Step1.5-GGUF/turbo/ace-step-1.5-turbo-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/ACE-Step1.5-GGUF/turbo/ace-step-1.5-turbo-q8_0.gguf)
- **ACE-Step 1.5 Turbo BF16 GGUF** **(default)**: [`ACE-Step1.5-GGUF/turbo/ace-step-1.5-turbo-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/ACE-Step1.5-GGUF/turbo/ace-step-1.5-turbo-bf16.gguf)
- **ACE-Step 1.5 Base Q8_0 GGUF**: [`ACE-Step1.5-GGUF/base/ace-step-1.5-base-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/ACE-Step1.5-GGUF/base/ace-step-1.5-base-q8_0.gguf)
- **ACE-Step 1.5 Base BF16 GGUF**: [`ACE-Step1.5-GGUF/base/ace-step-1.5-base-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/ACE-Step1.5-GGUF/base/ace-step-1.5-base-bf16.gguf)
- **ACE-Step 1.5 XL Turbo BF16 GGUF**: [`ACE-Step1.5-GGUF/xl-turbo/ace-step-1.5-xl-turbo-bf16.gguf`](https://huggingface.co/CaptainArni/audio.cpp-gguf/resolve/main/ACE-Step1.5-GGUF/xl-turbo/ace-step-1.5-xl-turbo-bf16.gguf)
- **ACE-Step 1.5 XL SFT BF16 GGUF**: [`ACE-Step1.5-GGUF/xl-sft/ace-step-1.5-xl-sft-bf16.gguf`](https://huggingface.co/CaptainArni/audio.cpp-gguf/resolve/main/ACE-Step1.5-GGUF/xl-sft/ace-step-1.5-xl-sft-bf16.gguf)
- **ACE-Step 1.5 XL Turbo Q8_0 DiT GGUF (BF16 planner)**: [`ACE-Step1.5-GGUF/xl-turbo-q8dit/ace-step-1.5-xl-turbo-q8dit.gguf`](https://huggingface.co/CaptainArni/audio.cpp-gguf/resolve/main/ACE-Step1.5-GGUF/xl-turbo-q8dit/ace-step-1.5-xl-turbo-q8dit.gguf)
- **ACE-Step 1.5 XL SFT Q8_0 DiT GGUF (BF16 planner)**: [`ACE-Step1.5-GGUF/xl-sft-q8dit/ace-step-1.5-xl-sft-q8dit.gguf`](https://huggingface.co/CaptainArni/audio.cpp-gguf/resolve/main/ACE-Step1.5-GGUF/xl-sft-q8dit/ace-step-1.5-xl-sft-q8dit.gguf)

</details>

### GroovaMusic (`groovamusic`) - supported

GroovaMusic Producer generates 48 kHz stereo music from style and lyrics with optional ABC planning.

<details>
<summary>3 packages</summary>

- **GroovaMusic Producer Q8_0** **(default)**: [`groovamusic-q8_0.gguf`](https://huggingface.co/audio-cpp/GroovaMusic-GGUF/resolve/main/groovamusic-q8_0.gguf)
- **GroovaMusic Producer F16**: [`groovamusic-f16.gguf`](https://huggingface.co/audio-cpp/GroovaMusic-GGUF/resolve/main/groovamusic-f16.gguf)
- **GroovaMusic Producer Q4_K**: [`groovamusic-q4_k.gguf`](https://huggingface.co/audio-cpp/GroovaMusic-GGUF/resolve/main/groovamusic-q4_k.gguf)

</details>

### HeartMuLa (`heartmula`) - supported

Open-source music foundation model for generating complete songs from text, lyric prompts, and style tags, with controllable song structure and broad multilingual lyric conditioning.

<details>
<summary>2 packages</summary>

- **HeartMuLa Q8_0 GGUF** **(default)**: [`HeartMuLa-GGUF/heartmula-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/HeartMuLa-GGUF/heartmula-q8_0.gguf)
- **HeartMuLa F16 GGUF**: [`HeartMuLa-GGUF/heartmula-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/HeartMuLa-GGUF/heartmula-f16.gguf)

</details>

### Magenta RealTime 3 (`magenta_realtime_3`) - supported

Streaming audio-to-audio musical accompaniment with text or audio style, target roles, and masked-input generation.

<details>
<summary>2 packages</summary>

- **Magenta RealTime 3 Base F16** **(default)**: [`magenta-rt3-base-f16.gguf`](https://huggingface.co/audio-cpp/Magenta-RealTime-3-GGUF/resolve/main/magenta-rt3-base-f16.gguf)
- **Magenta RealTime 3 Base Q8_0**: [`magenta-rt3-base-q8_0.gguf`](https://huggingface.co/audio-cpp/Magenta-RealTime-3-GGUF/resolve/main/magenta-rt3-base-q8_0.gguf)

</details>

### SoulX-Singer (`soulx_singer`) - supported

Reference-conditioned singing synthesis and singing voice conversion.

<details>
<summary>4 packages</summary>

- **SoulX-Singer SVS Q8_0** **(default)**: [`SoulX-Singer-GGUF/soulx-singer-q8_0.gguf`](https://huggingface.co/audio-cpp/SoulX-Singer-GGUF/resolve/main/SoulX-Singer-GGUF/soulx-singer-q8_0.gguf)
- **SoulX-Singer SVS F16**: [`SoulX-Singer-GGUF/soulx-singer-f16.gguf`](https://huggingface.co/audio-cpp/SoulX-Singer-GGUF/resolve/main/SoulX-Singer-GGUF/soulx-singer-f16.gguf)
- **SoulX-Singer SVC Q8_0**: [`SoulX-Singer-SVC-GGUF/soulx-singer-svc-q8_0.gguf`](https://huggingface.co/audio-cpp/SoulX-Singer-GGUF/resolve/main/SoulX-Singer-SVC-GGUF/soulx-singer-svc-q8_0.gguf)
- **SoulX-Singer SVC F16**: [`SoulX-Singer-SVC-GGUF/soulx-singer-svc-f16.gguf`](https://huggingface.co/audio-cpp/SoulX-Singer-GGUF/resolve/main/SoulX-Singer-SVC-GGUF/soulx-singer-svc-f16.gguf)

</details>

### Stable Audio 3 (`stable_audio`) - supported

Stability AI generative audio model family for text-to-music, sound effects, audio-to-audio editing, inpainting, continuation, variable-length generation, and LoRA personalization.

<details>
<summary>9 packages</summary>

- **Stable Audio 3 Medium Q8_0 GGUF** **(default)**: [`Stable-Audio-3-Medium-GGUF/stable-audio-3-medium-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Stable-Audio-3-Medium-GGUF/stable-audio-3-medium-q8_0.gguf)
- **Stable Audio 3 Medium F16 GGUF**: [`Stable-Audio-3-Medium-GGUF/stable-audio-3-medium-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Stable-Audio-3-Medium-GGUF/stable-audio-3-medium-f16.gguf)
- **Stable Audio 3 Small Music Q8_0 GGUF**: [`Stable-Audio-3-Small-Music-GGUF/stable-audio-3-small-music-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Stable-Audio-3-Small-Music-GGUF/stable-audio-3-small-music-q8_0.gguf)
- **Stable Audio 3 Small Music F16 GGUF**: [`Stable-Audio-3-Small-Music-GGUF/stable-audio-3-small-music-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Stable-Audio-3-Small-Music-GGUF/stable-audio-3-small-music-f16.gguf)
- **Stable Audio 3 Small SFX Q8_0 GGUF**: [`Stable-Audio-3-Small-SFX-GGUF/stable-audio-3-small-sfx-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Stable-Audio-3-Small-SFX-GGUF/stable-audio-3-small-sfx-q8_0.gguf)
- **Stable Audio 3 Small SFX F16 GGUF**: [`Stable-Audio-3-Small-SFX-GGUF/stable-audio-3-small-sfx-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Stable-Audio-3-Small-SFX-GGUF/stable-audio-3-small-sfx-f16.gguf)
- **Stable Audio 3 Medium Safetensors (native)**: [`model_config.json`](https://huggingface.co/stabilityai/stable-audio-3-medium/resolve/main/model_config.json), [`model.safetensors`](https://huggingface.co/stabilityai/stable-audio-3-medium/resolve/main/model.safetensors) **(gated: accept the repo license first)**
- **Stable Audio 3 Small Music Safetensors (native)**: [`model_config.json`](https://huggingface.co/stabilityai/stable-audio-3-small-music/resolve/main/model_config.json), [`model.safetensors`](https://huggingface.co/stabilityai/stable-audio-3-small-music/resolve/main/model.safetensors) **(gated: accept the repo license first)**
- **Stable Audio 3 Small SFX Safetensors (native)**: [`model_config.json`](https://huggingface.co/stabilityai/stable-audio-3-small-sfx/resolve/main/model_config.json), [`model.safetensors`](https://huggingface.co/stabilityai/stable-audio-3-small-sfx/resolve/main/model.safetensors) **(gated: accept the repo license first)**

</details>

### Vevo2 (`vevo2`) - supported

Unified controllable framework for English and Chinese speech and singing voice generation, voice conversion, and editing, with tokenizers that disentangle content, prosody, melody, style, and timbre.

<details>
<summary>3 packages</summary>

- **Vevo2 Q8_0 GGUF** **(default)**: [`Vevo2-GGUF/vevo2-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Vevo2-GGUF/vevo2-q8_0.gguf)
- **Vevo2 F16 GGUF**: [`Vevo2-GGUF/vevo2-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Vevo2-GGUF/vevo2-f16.gguf)
- **Vevo2 Original-Dtype GGUF**: [`Vevo2-GGUF/vevo2-orig.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Vevo2-GGUF/vevo2-orig.gguf)

</details>

### YingMusic-Singer-Plus (`yingmusic_singer_plus`) - supported

Singing synthesis from melody audio, new lyrics and a reference voice.

<details>
<summary>2 packages</summary>

- **YingMusic-Singer-Plus GGUF F16** **(default)**: [`YingMusic-Singer-Plus-GGUF/yingmusic-singer-plus-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/YingMusic-Singer-Plus-GGUF/yingmusic-singer-plus-f16.gguf)
- **YingMusic-Singer-Plus GGUF Q8_0**: [`YingMusic-Singer-Plus-GGUF/yingmusic-singer-plus-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/YingMusic-Singer-Plus-GGUF/yingmusic-singer-plus-q8_0.gguf)

</details>

### YuE2 (`yue2`) - supported

YuE2 music generation model with symbolic ABC planning, semantic codec generation, NAR acoustic flow synthesis, and Oobleck VAE decode.

<details>
<summary>9 packages</summary>

- **Yue2 3B Main Q8_0** **(default)**: [repo root](https://huggingface.co/audio-cpp/Yue2-3B-GGUF/tree/main), 5 files
- **Yue2 3B Main BF16**: [repo root](https://huggingface.co/audio-cpp/Yue2-3B-GGUF/tree/main), 5 files
- **Yue2 3B Main Q4_0**: [repo root](https://huggingface.co/audio-cpp/Yue2-3B-GGUF/tree/main), 5 files
- **YuE2 RS-FTW 4.6B Q8_0**: [`rs-ftw-4.6b/yue2-rs-ftw-4.6b-q8_0.gguf`](https://huggingface.co/audio-cpp/Yue2-3B-GGUF/resolve/main/rs-ftw-4.6b/yue2-rs-ftw-4.6b-q8_0.gguf)
- **YuE2 RS-FTW 4.6B BF16**: [`rs-ftw-4.6b/yue2-rs-ftw-4.6b-bf16.gguf`](https://huggingface.co/audio-cpp/Yue2-3B-GGUF/resolve/main/rs-ftw-4.6b/yue2-rs-ftw-4.6b-bf16.gguf)
- **YuE2 RS-FTW 4.6B v2 Q8_0**: [`rs-ftw-4.6b-v2/yue2-rs-ftw-4.6b-v2-q8_0.gguf`](https://huggingface.co/audio-cpp/Yue2-3B-GGUF/resolve/main/rs-ftw-4.6b-v2/yue2-rs-ftw-4.6b-v2-q8_0.gguf)
- **YuE2 RS-FTW 4.6B v2 BF16**: [`rs-ftw-4.6b-v2/yue2-rs-ftw-4.6b-v2-bf16.gguf`](https://huggingface.co/audio-cpp/Yue2-3B-GGUF/resolve/main/rs-ftw-4.6b-v2/yue2-rs-ftw-4.6b-v2-bf16.gguf)
- **Yue2 VAE F16**: [repo root](https://huggingface.co/audio-cpp/Yue2-3B-GGUF/tree/main), 5 files
- **Yue2 VAE F32**: [repo root](https://huggingface.co/audio-cpp/Yue2-3B-GGUF/tree/main), 5 files

</details>

### ACE Music V1 Flash (`ace_music`) - experimental

Text-conditioned music and singing with a looped hybrid language model, flow-matching DiT and stereo spectral decoder.

<details>
<summary>3 packages</summary>

- **ACE Music V1 Flash Q8_0** **(default)**: [`ace-music-v1-flash-q8_0.gguf`](https://huggingface.co/audio-cpp/ACE-Music-V1-Flash-GGUF/resolve/main/ace-music-v1-flash-q8_0.gguf)
- **ACE Music V1 Flash Q4_0**: [`ace-music-v1-flash-q4_0.gguf`](https://huggingface.co/audio-cpp/ACE-Music-V1-Flash-GGUF/resolve/main/ace-music-v1-flash-q4_0.gguf)
- **ACE Music V1 Flash F16**: [`ace-music-v1-flash-f16.gguf`](https://huggingface.co/audio-cpp/ACE-Music-V1-Flash-GGUF/resolve/main/ace-music-v1-flash-f16.gguf)

</details>

### Foundation-1 (`foundation_1`) - experimental

Text-conditioned stereo instrument and musical-loop generation.

No downloadable packages in the spec.

### Magenta RealTime 2 (`magenta_realtime_2`) - experimental

Frame-autoregressive stereo music generation with text, audio style, and MIDI conditioning.

<details>
<summary>4 packages</summary>

- **Magenta RealTime 2 Small F16** **(default)**: [`magenta-rt2-small-f16.gguf`](https://huggingface.co/audio-cpp/Magenta-RealTime-2-GGUF/resolve/main/magenta-rt2-small-f16.gguf)
- **Magenta RealTime 2 Small Q8_0**: [`magenta-rt2-small-q8_0.gguf`](https://huggingface.co/audio-cpp/Magenta-RealTime-2-GGUF/resolve/main/magenta-rt2-small-q8_0.gguf)
- **Magenta RealTime 2 Base F16**: [`magenta-rt2-base-f16.gguf`](https://huggingface.co/audio-cpp/Magenta-RealTime-2-GGUF/resolve/main/magenta-rt2-base-f16.gguf)
- **Magenta RealTime 2 Base Q8_0**: [`magenta-rt2-base-q8_0.gguf`](https://huggingface.co/audio-cpp/Magenta-RealTime-2-GGUF/resolve/main/magenta-rt2-base-q8_0.gguf)

</details>

### MiDashengLM-Gen (`midashenglm_gen`) - experimental

DashengLM generative audio model for speech, music, sound effects, and ambience prompts.

<details>
<summary>2 packages</summary>

- **MiDashengLM-Gen F32 GGUF**: [`MiDashengLM-Gen-GGUF/midashenglm-gen-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/MiDashengLM-Gen-GGUF/midashenglm-gen-f32.gguf)
- **MiDashengLM-Gen Q8_0 GGUF** **(default)**: [`MiDashengLM-Gen-GGUF/midashenglm-gen-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/MiDashengLM-Gen-GGUF/midashenglm-gen-q8_0.gguf)

</details>

### MiniMax-H3 (`minimax_h3`) - experimental

MiniMax-H3 text-to-audio/video generation through the official T2VA pipeline: Qwen3-VL text conditioning, joint audio/video DiT denoising, and MiniMax-H3 audio/video VAE decode.

<details>
<summary>2 packages</summary>

- **MiniMax-H3 Q4_K GGUF** **(default)**: [MiniMax-H3-Q4-GGUF/](https://huggingface.co/audio-cpp/audio.cpp-gguf/tree/main/MiniMax-H3-Q4-GGUF), 12 files
- **MiniMax-H3 Q4_K GGUF + INT8 ConvRot DiT**: [MiniMax-H3-Q4-GGUF/](https://huggingface.co/audio-cpp/audio.cpp-gguf/tree/main/MiniMax-H3-Q4-GGUF), 12 files

</details>

### MiniMax Music 3 (`minimax_music3`) - experimental

MiniMax Music 3 text-to-music generation with lyrics conditioning.

<details>
<summary>3 packages</summary>

- **MiniMax Music 3 Q4_0 GGUF** **(default)**: [repo root](https://huggingface.co/audio-cpp/MiniMax-Music3-GGUF/tree/main), 13 files
- **MiniMax Music 3 Q8_0 GGUF**: [repo root](https://huggingface.co/audio-cpp/MiniMax-Music3-GGUF/tree/main), 13 files
- **MiniMax Music 3 BF16 GGUF**: [repo root](https://huggingface.co/audio-cpp/MiniMax-Music3-GGUF/tree/main), 13 files

</details>

### MuLaCover (`mulacover`) - experimental

Generate cover songs from reference audio or melody/chord MIDI with new lyrics and musical style.

<details>
<summary>2 packages</summary>

- **MuLaCover Q8_0 GGUF** **(default)**: [`MuLaCover-GGUF/mulacover-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/MuLaCover-GGUF/mulacover-q8_0.gguf)
- **MuLaCover F16 GGUF**: [`MuLaCover-GGUF/mulacover-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/MuLaCover-GGUF/mulacover-f16.gguf)

</details>

### MusicGen Small (`musicgen`) - experimental

Meta MusicGen Small (0.4B) text-to-music generation: a T5-conditioned autoregressive transformer over 32 kHz EnCodec codes with a four-codebook delay pattern and classifier-free guidance.

No downloadable packages in the spec.

## Sound effects


### DITTO (`ditto`) - supported

Audio-driven talking-portrait generation with complete DITTO facial motion and LivePortrait rendering.

<details>
<summary>2 packages</summary>

- **DITTO F16** **(default)**: [`ditto-f16.gguf`](https://huggingface.co/audio-cpp/DITTO-GGUF/resolve/main/ditto-f16.gguf)
- **DITTO Q8_0**: [`ditto-q8_0.gguf`](https://huggingface.co/audio-cpp/DITTO-GGUF/resolve/main/ditto-q8_0.gguf)

</details>

### MOSS-SoundEffect v2 (`moss_soundeffect`) - supported

English and Chinese text-to-sound-effects generation with a Qwen3 text encoder, Wan audio DiT and continuous DAC decoder.

<details>
<summary>2 packages</summary>

- **MOSS-SoundEffect v2 Q8_0 GGUF** **(default)**: [`MOSS-SoundEffect-v2-GGUF/moss-soundeffect-v2-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/MOSS-SoundEffect-v2-GGUF/moss-soundeffect-v2-q8_0.gguf)
- **MOSS-SoundEffect v2 BF16 GGUF**: [`MOSS-SoundEffect-v2-GGUF/moss-soundeffect-v2-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/MOSS-SoundEffect-v2-GGUF/moss-soundeffect-v2-bf16.gguf)

</details>

### Stable Audio 3 (`stable_audio`) - supported

Stability AI generative audio model family for text-to-music, sound effects, audio-to-audio editing, inpainting, continuation, variable-length generation, and LoRA personalization.

<details>
<summary>9 packages</summary>

- **Stable Audio 3 Medium Q8_0 GGUF** **(default)**: [`Stable-Audio-3-Medium-GGUF/stable-audio-3-medium-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Stable-Audio-3-Medium-GGUF/stable-audio-3-medium-q8_0.gguf)
- **Stable Audio 3 Medium F16 GGUF**: [`Stable-Audio-3-Medium-GGUF/stable-audio-3-medium-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Stable-Audio-3-Medium-GGUF/stable-audio-3-medium-f16.gguf)
- **Stable Audio 3 Small Music Q8_0 GGUF**: [`Stable-Audio-3-Small-Music-GGUF/stable-audio-3-small-music-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Stable-Audio-3-Small-Music-GGUF/stable-audio-3-small-music-q8_0.gguf)
- **Stable Audio 3 Small Music F16 GGUF**: [`Stable-Audio-3-Small-Music-GGUF/stable-audio-3-small-music-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Stable-Audio-3-Small-Music-GGUF/stable-audio-3-small-music-f16.gguf)
- **Stable Audio 3 Small SFX Q8_0 GGUF**: [`Stable-Audio-3-Small-SFX-GGUF/stable-audio-3-small-sfx-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Stable-Audio-3-Small-SFX-GGUF/stable-audio-3-small-sfx-q8_0.gguf)
- **Stable Audio 3 Small SFX F16 GGUF**: [`Stable-Audio-3-Small-SFX-GGUF/stable-audio-3-small-sfx-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Stable-Audio-3-Small-SFX-GGUF/stable-audio-3-small-sfx-f16.gguf)
- **Stable Audio 3 Medium Safetensors (native)**: [`model_config.json`](https://huggingface.co/stabilityai/stable-audio-3-medium/resolve/main/model_config.json), [`model.safetensors`](https://huggingface.co/stabilityai/stable-audio-3-medium/resolve/main/model.safetensors) **(gated: accept the repo license first)**
- **Stable Audio 3 Small Music Safetensors (native)**: [`model_config.json`](https://huggingface.co/stabilityai/stable-audio-3-small-music/resolve/main/model_config.json), [`model.safetensors`](https://huggingface.co/stabilityai/stable-audio-3-small-music/resolve/main/model.safetensors) **(gated: accept the repo license first)**
- **Stable Audio 3 Small SFX Safetensors (native)**: [`model_config.json`](https://huggingface.co/stabilityai/stable-audio-3-small-sfx/resolve/main/model_config.json), [`model.safetensors`](https://huggingface.co/stabilityai/stable-audio-3-small-sfx/resolve/main/model.safetensors) **(gated: accept the repo license first)**

</details>

### TalkingHead (`talkinghead`) - supported

Distilled Ditto audio-driven portrait animation with a HuBERT student and one-step motion generator.

<details>
<summary>4 packages</summary>

- **TalkingHead Real-time F16** **(default)**: [`talkinghead-realtime-f16.gguf`](https://huggingface.co/audio-cpp/TalkingHead-GGUF/resolve/main/talkinghead-realtime-f16.gguf)
- **TalkingHead Real-time F32**: [`talkinghead-realtime-f32.gguf`](https://huggingface.co/audio-cpp/TalkingHead-GGUF/resolve/main/talkinghead-realtime-f32.gguf)
- **TalkingHead Full F16**: [`talkinghead-full-f16.gguf`](https://huggingface.co/audio-cpp/TalkingHead-GGUF/resolve/main/talkinghead-full-f16.gguf)
- **TalkingHead Full F32**: [`talkinghead-full-f32.gguf`](https://huggingface.co/audio-cpp/TalkingHead-GGUF/resolve/main/talkinghead-full-f32.gguf)

</details>

### ControlFoley (`controlfoley`) - experimental

Multimodal Foley audio generation model.

<details>
<summary>2 packages</summary>

- **ControlFoley Large 44k F32 GGUF**: [`ControlFoley-GGUF/controlfoley-large-44k-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/ControlFoley-GGUF/controlfoley-large-44k-f32.gguf)
- **ControlFoley Large 44k Q8_0 GGUF** **(default)**: [`ControlFoley-GGUF/controlfoley-large-44k-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/ControlFoley-GGUF/controlfoley-large-44k-q8_0.gguf)

</details>

### LatentSync 1.6 (`latentsync`) - experimental

Audio-conditioned lip synchronization of a reference video.

<details>
<summary>3 packages</summary>

- **LatentSync 1.6 Q8/F16 (q8_0)** **(default)**: [`latentsync-1.6-q8_0-f16.gguf`](https://huggingface.co/audio-cpp/LatentSync-1.6-GGUF/resolve/main/latentsync-1.6-q8_0-f16.gguf)
- **LatentSync 1.6 F16**: [`latentsync-1.6-f16.gguf`](https://huggingface.co/audio-cpp/LatentSync-1.6-GGUF/resolve/main/latentsync-1.6-f16.gguf)
- **LatentSync 1.6 F32/F16 (orig)**: [`latentsync-1.6-f32-f16.gguf`](https://huggingface.co/audio-cpp/LatentSync-1.6-GGUF/resolve/main/latentsync-1.6-f32-f16.gguf)

</details>

### LiveAvatar (`liveavatar`) - experimental

LiveAvatar audio-driven avatar video generation using the Wan2.2 S2V architecture.

<details>
<summary>1 package</summary>

- **LiveAvatar NVFP4 LoRA GGUF (native)** **(default)**: [`Wan2.2-S2V-Support-Q4_K_S-F16.gguf`](https://huggingface.co/audio-cpp/LiveAvatar-GGUF/resolve/main/Wan2.2-S2V-Support-Q4_K_S-F16.gguf), [`Wan2.2-S2V-VAE-F16.gguf`](https://huggingface.co/audio-cpp/LiveAvatar-GGUF/resolve/main/Wan2.2-S2V-VAE-F16.gguf), [`Wan2.2-S2V-14B-NVFP4-LORA.gguf`](https://huggingface.co/audio-cpp/LiveAvatar-GGUF/resolve/main/Wan2.2-S2V-14B-NVFP4-LORA.gguf)

</details>

### MiniMax-H3 (`minimax_h3`) - experimental

MiniMax-H3 text-to-audio/video generation through the official T2VA pipeline: Qwen3-VL text conditioning, joint audio/video DiT denoising, and MiniMax-H3 audio/video VAE decode.

<details>
<summary>2 packages</summary>

- **MiniMax-H3 Q4_K GGUF** **(default)**: [MiniMax-H3-Q4-GGUF/](https://huggingface.co/audio-cpp/audio.cpp-gguf/tree/main/MiniMax-H3-Q4-GGUF), 12 files
- **MiniMax-H3 Q4_K GGUF + INT8 ConvRot DiT**: [MiniMax-H3-Q4-GGUF/](https://huggingface.co/audio-cpp/audio.cpp-gguf/tree/main/MiniMax-H3-Q4-GGUF), 12 files

</details>

### SoulX-FlashHead (`soulx_flashhead`) - experimental

Audio-driven streaming portrait video generation.

<details>
<summary>2 packages</summary>

- **SoulX-FlashHead Lite Q8 (q8_0)** **(default)**: [`SoulX-FlashHead-Lite-Q8_0.gguf`](https://huggingface.co/audio-cpp/SoulX-FlashHead-GGUF/resolve/main/SoulX-FlashHead-Lite-Q8_0.gguf)
- **SoulX-FlashHead Lite BF16**: [`SoulX-FlashHead-Lite-BF16.gguf`](https://huggingface.co/audio-cpp/SoulX-FlashHead-GGUF/resolve/main/SoulX-FlashHead-Lite-BF16.gguf)

</details>

## Sound design


### BreezeTTS 2 (`breeze_tts`) - supported

BreezeTTS 2 native GGUF package for instruction-conditioned text-to-speech and prompt-audio voice cloning with T5Gemma text conditioning, Qwen-style acoustic code generation, depth codebook decoding, and Mimi waveform decoding.

<details>
<summary>3 packages</summary>

- **BreezeTTS 2 Q4_0 GGUF**: [`Breeze-TTS-2-GGUF/breeze-tts-2-q4_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Breeze-TTS-2-GGUF/breeze-tts-2-q4_0.gguf)
- **BreezeTTS 2 Q8_0 GGUF** **(default)**: [`Breeze-TTS-2-GGUF/breeze-tts-2-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Breeze-TTS-2-GGUF/breeze-tts-2-q8_0.gguf)
- **BreezeTTS 2 BF16 GGUF**: [`Breeze-TTS-2-GGUF/breeze-tts-2-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Breeze-TTS-2-GGUF/breeze-tts-2-bf16.gguf)

</details>

### Irodori-TTS (`irodori_tts`) - supported

Japanese TTS with RF and MeanFlow checkpoints, supporting zero-shot voice cloning, automatic duration prediction, multimodal voice design, and emoji-style control.

<details>
<summary>9 packages</summary>

- **Irodori-TTS v4.1 Small Q8_0 GGUF** **(default)**: [`Irodori-TTS-v4-Small-GGUF/irodori-tts-v4-small-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Irodori-TTS-v4-Small-GGUF/irodori-tts-v4-small-q8_0.gguf)
- **Irodori-TTS v4.1 Anime Q8_0 GGUF**: [`Irodori-TTS-v4-Small-GGUF/irodori-tts-v4.1-anime-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Irodori-TTS-v4-Small-GGUF/irodori-tts-v4.1-anime-q8_0.gguf)
- **Irodori-TTS v4.1 Small F16 GGUF**: [`Irodori-TTS-v4-Small-GGUF/irodori-tts-v4-small-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Irodori-TTS-v4-Small-GGUF/irodori-tts-v4-small-f16.gguf)
- **Irodori-TTS 600M v3 VoiceDesign Q8_0 GGUF**: [`Irodori-TTS-600M-v3-VoiceDesign-GGUF/irodori-tts-600m-v3-voicedesign-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Irodori-TTS-600M-v3-VoiceDesign-GGUF/irodori-tts-600m-v3-voicedesign-q8_0.gguf)
- **Irodori-TTS 600M v3 VoiceDesign F16 GGUF**: [`Irodori-TTS-600M-v3-VoiceDesign-GGUF/irodori-tts-600m-v3-voicedesign-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Irodori-TTS-600M-v3-VoiceDesign-GGUF/irodori-tts-600m-v3-voicedesign-f16.gguf)
- **Irodori-TTS 500M v3 Q8_0 GGUF**: [`Irodori-TTS-500M-v3-GGUF/irodori-tts-500m-v3-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Irodori-TTS-500M-v3-GGUF/irodori-tts-500m-v3-q8_0.gguf)
- **Irodori-TTS v4.1 Small MeanFlow Q8_0 GGUF**: [`Irodori-TTS-v4-Small-GGUF/irodori-tts-v4.1-small-mf-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Irodori-TTS-v4-Small-GGUF/irodori-tts-v4.1-small-mf-q8_0.gguf)
- **Irodori-TTS v4.1 Small MeanFlow F16 GGUF**: [`Irodori-TTS-v4-Small-GGUF/irodori-tts-v4.1-small-mf-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Irodori-TTS-v4-Small-GGUF/irodori-tts-v4.1-small-mf-f16.gguf)
- **Irodori-TTS 500M v3 F16 GGUF**: [`Irodori-TTS-500M-v3-GGUF/irodori-tts-500m-v3-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Irodori-TTS-500M-v3-GGUF/irodori-tts-500m-v3-f16.gguf)

</details>

### Maya1 (`maya1`) - supported

Maya Research's 3B expressive English text-to-speech model with natural-language voice design and inline emotion control.

<details>
<summary>2 packages</summary>

- **Maya1 Original-Precision GGUF** **(default)**: [`Maya1-GGUF/maya1-orig.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Maya1-GGUF/maya1-orig.gguf)
- **Maya1 Q8_0 GGUF**: [`Maya1-GGUF/maya1-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Maya1-GGUF/maya1-q8_0.gguf)

</details>

### Ming 3.0 TTS 0.5B (`ming3_tts`) - supported

Multilingual continuous-latent speech synthesis with a Qwen backbone, flow-matching acoustic head, CAMPPlus speaker conditioning and an audio VAE.

<details>
<summary>2 packages</summary>

- **Ming 3.0 TTS 0.5B BF16** **(default)**: [`ming-3.0-tts-0.5b-bf16.gguf`](https://huggingface.co/audio-cpp/Ming-3.0-TTS-0.5B-GGUF/resolve/main/ming-3.0-tts-0.5b-bf16.gguf)
- **Ming 3.0 TTS 0.5B Q8_0**: [`ming-3.0-tts-0.5b-q8_0.gguf`](https://huggingface.co/audio-cpp/Ming-3.0-TTS-0.5B-GGUF/resolve/main/ming-3.0-tts-0.5b-q8_0.gguf)

</details>

### OmniVoice (`omnivoice`) - supported

Massively multilingual zero-shot TTS model from k2-fsa for 600+ languages, supporting short-reference voice cloning, attribute-based voice design, pronunciation controls, and nonverbal tags.

<details>
<summary>8 packages</summary>

- **OmniVoice Q8_0 GGUF** **(default)**: [`OmniVoice-GGUF/omnivoice-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/OmniVoice-GGUF/omnivoice-q8_0.gguf)
- **OmniVoice BF16 GGUF**: [`OmniVoice-GGUF/omnivoice-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/OmniVoice-GGUF/omnivoice-bf16.gguf)
- **OmniVoice F16 GGUF**: [`OmniVoice-GGUF/omnivoice-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/OmniVoice-GGUF/omnivoice-f16.gguf)
- **OmniVoice Safetensors (native)**: [repo root](https://huggingface.co/k2-fsa/OmniVoice/tree/main), 7 files
- **VoiceTut-TTS Egyptian Arabic Q8_0 GGUF**: [`voicetut-tts-q8_0.gguf`](https://huggingface.co/mohammedaly22/VoiceTut-TTS-GGUF/resolve/main/voicetut-tts-q8_0.gguf)
- **VoiceTut-TTS Egyptian Arabic F16 GGUF**: [`voicetut-tts-f16.gguf`](https://huggingface.co/mohammedaly22/VoiceTut-TTS-GGUF/resolve/main/voicetut-tts-f16.gguf)
- **OmniVoice NPU Generator Step-Graph Ladder (RK3588) (f16)**: [rk3588/omnivoice/](https://huggingface.co/wOvANAI/rknn-tts-engines/tree/main/rk3588/omnivoice), 5 files
- **OmniVoice NPU Generator Front-Shard Ladder (RK3588) (f16)**: [rk3588/omnivoice/](https://huggingface.co/wOvANAI/rknn-tts-engines/tree/main/rk3588/omnivoice), 5 files

</details>

### Qwen3-TTS (`qwen3_tts`) - supported

Qwen3-TTS for controllable 10-language synthesis, 3-second voice cloning, CustomVoice, and VoiceDesign.

<details>
<summary>14 packages</summary>

- **Qwen3 TTS 12Hz 1.7B Base Q8_0 GGUF** **(default)**: [`Qwen3-TTS-12Hz-1.7B-Base-GGUF/qwen3-tts-12hz-1.7b-base-q8_0_v2.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Qwen3-TTS-12Hz-1.7B-Base-GGUF/qwen3-tts-12hz-1.7b-base-q8_0_v2.gguf)
- **Qwen3 TTS 12Hz 1.7B Base BF16 GGUF**: [`Qwen3-TTS-12Hz-1.7B-Base-GGUF/qwen3-tts-12hz-1.7b-base-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Qwen3-TTS-12Hz-1.7B-Base-GGUF/qwen3-tts-12hz-1.7b-base-bf16.gguf)
- **Qwen3 TTS 12Hz 1.7B Base Original-Dtype GGUF**: [`Qwen3-TTS-12Hz-1.7B-Base-GGUF/qwen3-tts-12hz-1.7b-base-orig.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Qwen3-TTS-12Hz-1.7B-Base-GGUF/qwen3-tts-12hz-1.7b-base-orig.gguf)
- **Qwen3 TTS 12Hz 1.7B CustomVoice Q8_0 GGUF**: [`Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF/qwen3-tts-12hz-1.7b-customvoice-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF/qwen3-tts-12hz-1.7b-customvoice-q8_0.gguf)
- **Qwen3 TTS 12Hz 1.7B CustomVoice BF16 GGUF**: [`Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF/qwen3-tts-12hz-1.7b-customvoice-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF/qwen3-tts-12hz-1.7b-customvoice-bf16.gguf)
- **Qwen3 TTS 12Hz 1.7B VoiceDesign Q8_0 GGUF**: [`Qwen3-TTS-12Hz-1.7B-VoiceDesign-GGUF/qwen3-tts-12hz-1.7b-voicedesign-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Qwen3-TTS-12Hz-1.7B-VoiceDesign-GGUF/qwen3-tts-12hz-1.7b-voicedesign-q8_0.gguf)
- **Qwen3 TTS 12Hz 1.7B VoiceDesign BF16 GGUF**: [`Qwen3-TTS-12Hz-1.7B-VoiceDesign-GGUF/qwen3-tts-12hz-1.7b-voicedesign-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Qwen3-TTS-12Hz-1.7B-VoiceDesign-GGUF/qwen3-tts-12hz-1.7b-voicedesign-bf16.gguf)
- **Qwen3 TTS 12Hz 0.6B Base Q8_0 GGUF**: [`Qwen3-TTS-12Hz-0.6B-Base-GGUF/qwen3-tts-12hz-0.6b-base-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Qwen3-TTS-12Hz-0.6B-Base-GGUF/qwen3-tts-12hz-0.6b-base-q8_0.gguf)
- **Qwen3 TTS 12Hz 0.6B Base BF16 GGUF**: [`Qwen3-TTS-12Hz-0.6B-Base-GGUF/qwen3-tts-12hz-0.6b-base-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Qwen3-TTS-12Hz-0.6B-Base-GGUF/qwen3-tts-12hz-0.6b-base-bf16.gguf)
- **Qwen3 TTS 12Hz 1.7B Base Safetensors (native)**: [repo root](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base/tree/main), 8 files
- **Qwen3 TTS 12Hz 0.6B CustomVoice Q8_0 GGUF**: [`Qwen3-TTS-12Hz-0.6B-CustomVoice-GGUF/qwen3-tts-12hz-0.6b-customvoice-q8_0.gguf`](https://huggingface.co/estebanstifli/audio.cpp-gguf/resolve/main/Qwen3-TTS-12Hz-0.6B-CustomVoice-GGUF/qwen3-tts-12hz-0.6b-customvoice-q8_0.gguf)
- **Qwen3 TTS 12Hz 0.6B CustomVoice BF16 GGUF**: [`Qwen3-TTS-12Hz-0.6B-CustomVoice-GGUF/qwen3-tts-12hz-0.6b-customvoice-bf16.gguf`](https://huggingface.co/estebanstifli/audio.cpp-gguf/resolve/main/Qwen3-TTS-12Hz-0.6B-CustomVoice-GGUF/qwen3-tts-12hz-0.6b-customvoice-bf16.gguf)
- **Qwen3 TTS 12Hz 0.6B CustomVoice Safetensors (native)**: [repo root](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice/tree/main), 8 files
- **Qwen3 TTS 12Hz 0.6B NPU Speech Decoder RKNN Pair (RK3588) (f16)**: [`rk3588/qwen3-tts/vocoder_stateful_16_fp16.rknn`](https://huggingface.co/wOvANAI/rknn-tts-engines/resolve/main/rk3588/qwen3-tts/vocoder_stateful_16_fp16.rknn), [`rk3588/qwen3-tts/vocoder_stateful_64b_fp16.rknn`](https://huggingface.co/wOvANAI/rknn-tts-engines/resolve/main/rk3588/qwen3-tts/vocoder_stateful_64b_fp16.rknn)

</details>

### VoxCPM2 (`voxcpm2`) - supported

OpenBMB tokenizer-free TTS model supporting 30 languages and 9 Chinese dialects, with 48 kHz output, natural-language voice design, controllable short-reference voice cloning, and expressive style guidance.

<details>
<summary>5 packages</summary>

- **VoxCPM2 Q8_0 GGUF** **(default)**: [`VoxCPM2-GGUF/voxcpm2-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/VoxCPM2-GGUF/voxcpm2-q8_0.gguf)
- **VoxCPM2 BF16 GGUF**: [`VoxCPM2-GGUF/voxcpm2-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/VoxCPM2-GGUF/voxcpm2-bf16.gguf)
- **VoxCPM2 Original-Dtype GGUF**: [`VoxCPM2-GGUF/voxcpm2-orig.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/VoxCPM2-GGUF/voxcpm2-orig.gguf)
- **VocalRender-Pro (VoxCPM2) Original-Dtype GGUF**: [`VoxCPM2-GGUF/finetune/vocalrender-pro-orig.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/VoxCPM2-GGUF/finetune/vocalrender-pro-orig.gguf)
- **VoxCPM2 Safetensors (native)**: [`config.json`](https://huggingface.co/OpenBMB/VoxCPM2/resolve/main/config.json), [`model.safetensors`](https://huggingface.co/OpenBMB/VoxCPM2/resolve/main/model.safetensors), [`tokenizer.json`](https://huggingface.co/OpenBMB/VoxCPM2/resolve/main/tokenizer.json), [`tokenizer_config.json`](https://huggingface.co/OpenBMB/VoxCPM2/resolve/main/tokenizer_config.json)

</details>

### MOSS-VoiceGenerator (`moss_voicegen`) - community

MOSS voice design model: creates a speaker from a written instruction instead of a reference recording, then speaks the supplied text in that voice.

<details>
<summary>1 package</summary>

- **MOSS-VoiceGenerator BF16 GGUF** **(default)**: [`MOSS-VoiceGenerator-GGUF/moss_voicegen_bf16_codec_f16_decode.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/MOSS-VoiceGenerator-GGUF/moss_voicegen_bf16_codec_f16_decode.gguf)

</details>

### FireRedAudio (`firered_audio`) - experimental

FireRedAudio native GGUF package for generation paths backed by a Qwen3.5 hybrid backbone, FireRed RedAE conditioning, RedPatchEncoder, RedDiT latent flow, and RedAE waveform decoding.

<details>
<summary>2 packages</summary>

- **FireRedAudio Orig GGUF**: [`FireRedAudio-GGUF/firered-audio-orig.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/FireRedAudio-GGUF/firered-audio-orig.gguf)
- **FireRedAudio Q8_0 GGUF** **(default)**: [`FireRedAudio-GGUF/firered-audio-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/FireRedAudio-GGUF/firered-audio-q8_0.gguf)

</details>

### FireRedTTS3 (`fireredtts3`) - experimental

FireRedTTS3 family for Base zero-shot voice cloning and Instruct instruction-conditioned TTS, voice design, semantic edit, and acoustic edit with Qwen3 autoregressive hidden-state generation, FireRed DiT latent patch flow, and RedAE waveform decoding.

<details>
<summary>4 packages</summary>

- **FireRedTTS3 Instruct Orig GGUF**: [`FireRedTTS3-Instruct-GGUF/fireredtts3-instruct-orig.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/FireRedTTS3-Instruct-GGUF/fireredtts3-instruct-orig.gguf)
- **FireRedTTS3 Instruct Q8_0 GGUF** **(default)**: [`FireRedTTS3-Instruct-GGUF/fireredtts3-instruct-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/FireRedTTS3-Instruct-GGUF/fireredtts3-instruct-q8_0.gguf)
- **FireRedTTS3 Base Orig GGUF**: [`FireRedTTS3-Base-GGUF/fireredtts3-base-orig.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/FireRedTTS3-Base-GGUF/fireredtts3-base-orig.gguf)
- **FireRedTTS3 Base Q8_0 GGUF**: [`FireRedTTS3-Base-GGUF/fireredtts3-base-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/FireRedTTS3-Base-GGUF/fireredtts3-base-q8_0.gguf)

</details>

### Irodori-TTS v5 (`irodori_tts_v5`) - experimental

Japanese TTS with RF and MeanFlow v5 checkpoints: voice and style captions, annotation tags, zero-shot voice cloning, automatic duration prediction and continuation of preceding speech.

<details>
<summary>4 packages</summary>

- **Irodori-TTS v5 Small RF Q8_0 GGUF** **(default)**: [`Irodori-TTS-v5-Small-GGUF/irodori-tts-v5-small-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Irodori-TTS-v5-Small-GGUF/irodori-tts-v5-small-q8_0.gguf)
- **Irodori-TTS v5 Small RF F16 GGUF**: [`Irodori-TTS-v5-Small-GGUF/irodori-tts-v5-small-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Irodori-TTS-v5-Small-GGUF/irodori-tts-v5-small-f16.gguf)
- **Irodori-TTS v5 Small MeanFlow Q8_0 GGUF**: [`Irodori-TTS-v5-Small-GGUF/irodori-tts-v5-small-mf-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Irodori-TTS-v5-Small-GGUF/irodori-tts-v5-small-mf-q8_0.gguf)
- **Irodori-TTS v5 Small MeanFlow F16 GGUF**: [`Irodori-TTS-v5-Small-GGUF/irodori-tts-v5-small-mf-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Irodori-TTS-v5-Small-GGUF/irodori-tts-v5-small-mf-f16.gguf)

</details>

## Source separation


### BS-RoFormer (`bs_roformer`) - supported

Band-Split RoFormer music source-separation model using explicit non-overlapping frequency bands. Supports checkpoint-defined stems; single-vocal packages also derive accompaniment from the input mixture.

<details>
<summary>3 packages</summary>

- **BS-RoFormer ep368 Q8_0 GGUF** **(default)**: [`BS-RoFormer-ep368-GGUF/bs-roformer-ep368-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/BS-RoFormer-ep368-GGUF/bs-roformer-ep368-q8_0.gguf)
- **BS-RoFormer-SW six-stem Q8_0 GGUF**: [`BS-RoFormer-SW-GGUF/bs-roformer-sw-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/BS-RoFormer-SW-GGUF/bs-roformer-sw-q8_0.gguf)
- **BS-RoFormer-SW six-stem F32 GGUF**: [`BS-RoFormer-SW-GGUF/bs-roformer-sw-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/BS-RoFormer-SW-GGUF/bs-roformer-sw-f32.gguf)

</details>

### DBS (`dbs`) - supported

Dynamic Band Splitting cinematic audio separation with DBS-BSRNN and DBS-TIGER backbones. Separates mono soundtracks into music, sound effects and speech.

<details>
<summary>2 packages</summary>

- **DBS-TIGER DnR F32 GGUF** **(default)**: [`DBS-GGUF/dbs-tiger-dnr-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/DBS-GGUF/dbs-tiger-dnr-f32.gguf)
- **DBS-BSRNN DnR F32 GGUF**: [`DBS-GGUF/dbs-bsrnn-dnr-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/DBS-GGUF/dbs-bsrnn-dnr-f32.gguf)

</details>

### DialogueSidon2 (`dialogue_sidon2`) - supported

Two-speaker dialogue separation and restoration with 24 kHz output.

<details>
<summary>2 packages</summary>

- **DialogueSidon2 F16 GGUF**: [`DialogueSidon2-GGUF/dialogue-sidon2-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/DialogueSidon2-GGUF/dialogue-sidon2-f16.gguf)
- **DialogueSidon2 Q8_0 GGUF** **(default)**: [`DialogueSidon2-GGUF/dialogue-sidon2-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/DialogueSidon2-GGUF/dialogue-sidon2-q8_0.gguf)

</details>

### HTDemucs (`htdemucs`) - supported

Hybrid Transformer Demucs music source-separation model that combines waveform and spectrogram processing with Transformer layers to split mixtures into vocals, drums, bass, and accompaniment.

<details>
<summary>2 packages</summary>

- **HTDemucs Q8_0 GGUF** **(default)**: [`HTDemucs-GGUF/htdemucs-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/HTDemucs-GGUF/htdemucs-q8_0.gguf)
- **HTDemucs F16 GGUF**: [`HTDemucs-GGUF/htdemucs-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/HTDemucs-GGUF/htdemucs-f16.gguf)

</details>

### HTDemucs 6-stem (`htdemucs_6stems`) - supported

Hybrid Transformer Demucs 6-stem source-separation model that combines waveform and spectrogram processing with Transformer layers to split mixtures into drums, bass, vocals, other, guitar, and piano.

<details>
<summary>2 packages</summary>

- **HTDemucs 6-stem Q8_0 GGUF** **(default)**: [`HTDemucs-6stems-GGUF/htdemucs-6stems-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/HTDemucs-6stems-GGUF/htdemucs-6stems-q8_0.gguf)
- **HTDemucs 6-stem F16 GGUF**: [`HTDemucs-6stems-GGUF/htdemucs-6stems-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/HTDemucs-6stems-GGUF/htdemucs-6stems-f16.gguf)

</details>

### Mel-Band RoFormer (`mel_band_roformer`) - supported

Music source-separation model that uses mel-scaled overlapping frequency bands and RoFormer attention to estimate stems such as vocals, drums, and accompaniment.

<details>
<summary>3 packages</summary>

- **Mel-Band RoFormer Q8_0 GGUF** **(default)**: [`Mel-Band-RoFormer-GGUF/mel-band-roformer-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Mel-Band-RoFormer-GGUF/mel-band-roformer-q8_0.gguf)
- **Mel-Band RoFormer F16 GGUF**: [`Mel-Band-RoFormer-GGUF/mel-band-roformer-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Mel-Band-RoFormer-GGUF/mel-band-roformer-f16.gguf)
- **Mel RoFormer Safetensors (native)**: [`config.json`](https://huggingface.co/mlx-community/mel-roformer-mlx/resolve/main/config.json), [`model.safetensors`](https://huggingface.co/mlx-community/mel-roformer-mlx/resolve/main/model.safetensors)

</details>

### MossFormer2 (`mossformer2`) - supported

MossFormer2 two-speaker separation at 16 kHz, speech enhancement and super-resolution at 48 kHz.

<details>
<summary>4 packages</summary>

- **MossFormer2 SS 16K F32** **(default)**: [`MossFormer2-GGUF/mossformer2-ss-16k-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/MossFormer2-GGUF/mossformer2-ss-16k-f32.gguf)
- **MossFormer2 SS 16K F16**: [`MossFormer2-GGUF/mossformer2-ss-16k-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/MossFormer2-GGUF/mossformer2-ss-16k-f16.gguf)
- **MossFormer2 Speech Enhancement 48K F32**: [`MossFormer2-GGUF/mossformer2-se-48k-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/MossFormer2-GGUF/mossformer2-se-48k-f32.gguf)
- **MossFormer2 Speech Super-Resolution 48K F16**: [`MossFormer2-GGUF/mossformer2-sr-48k-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/MossFormer2-GGUF/mossformer2-sr-48k-f16.gguf)

</details>

### TF-GridNet (`tf_gridnet`) - supported

Time-frequency GridNet overlapping speech separation.

<details>
<summary>1 package</summary>

- **TF-GridNet WSJ0-2mix F32** **(default)**: [`TF-GridNet-GGUF/tf-gridnet-wsj0-2mix-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/TF-GridNet-GGUF/tf-gridnet-wsj0-2mix-f32.gguf)

</details>

### DeFormer (`deformer`) - community

Meta FAIR DeFormer latent-based music source separation. Separates a 44.1 kHz stereo mixture into twelve instrument-family stems: drums, bass, vocals, piano, acoustic guitar, electric guitar, wind, pitched percussion, keys, sitar, sound effects and strings.

<details>
<summary>6 packages</summary>

- **DeFormer-M F32 GGUF** **(default)**: [`DeFormer-GGUF/deformer-m-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/DeFormer-GGUF/deformer-m-f32.gguf)
- **DeFormer-S F32 GGUF**: [`DeFormer-GGUF/deformer-s-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/DeFormer-GGUF/deformer-s-f32.gguf)
- **DeFormer-M F16 GGUF**: [`DeFormer-GGUF/deformer-m-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/DeFormer-GGUF/deformer-m-f16.gguf)
- **DeFormer-S F16 GGUF**: [`DeFormer-GGUF/deformer-s-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/DeFormer-GGUF/deformer-s-f16.gguf)
- **DeFormer-M BF16 GGUF**: [`DeFormer-GGUF/deformer-m-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/DeFormer-GGUF/deformer-m-bf16.gguf)
- **DeFormer-S BF16 GGUF**: [`DeFormer-GGUF/deformer-s-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/DeFormer-GGUF/deformer-s-bf16.gguf)

</details>

### MT-Sidon (`mt_sidon`) - experimental

Multi-speaker separation with Sortformer activity masks and 24 kHz output.

No downloadable packages in the spec.

## Audio editing


### ACE-Step (`ace_step`) - supported

Open-source ACE-Step 1.5 music generation model for text-to-music and lyrics-to-song workflows across 50+ languages, with editing routes such as cover generation, repainting, continuation, stem extraction, and vocal-to-BGM conversion.

<details>
<summary>8 packages</summary>

- **ACE-Step 1.5 Turbo Q8_0 GGUF**: [`ACE-Step1.5-GGUF/turbo/ace-step-1.5-turbo-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/ACE-Step1.5-GGUF/turbo/ace-step-1.5-turbo-q8_0.gguf)
- **ACE-Step 1.5 Turbo BF16 GGUF** **(default)**: [`ACE-Step1.5-GGUF/turbo/ace-step-1.5-turbo-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/ACE-Step1.5-GGUF/turbo/ace-step-1.5-turbo-bf16.gguf)
- **ACE-Step 1.5 Base Q8_0 GGUF**: [`ACE-Step1.5-GGUF/base/ace-step-1.5-base-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/ACE-Step1.5-GGUF/base/ace-step-1.5-base-q8_0.gguf)
- **ACE-Step 1.5 Base BF16 GGUF**: [`ACE-Step1.5-GGUF/base/ace-step-1.5-base-bf16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/ACE-Step1.5-GGUF/base/ace-step-1.5-base-bf16.gguf)
- **ACE-Step 1.5 XL Turbo BF16 GGUF**: [`ACE-Step1.5-GGUF/xl-turbo/ace-step-1.5-xl-turbo-bf16.gguf`](https://huggingface.co/CaptainArni/audio.cpp-gguf/resolve/main/ACE-Step1.5-GGUF/xl-turbo/ace-step-1.5-xl-turbo-bf16.gguf)
- **ACE-Step 1.5 XL SFT BF16 GGUF**: [`ACE-Step1.5-GGUF/xl-sft/ace-step-1.5-xl-sft-bf16.gguf`](https://huggingface.co/CaptainArni/audio.cpp-gguf/resolve/main/ACE-Step1.5-GGUF/xl-sft/ace-step-1.5-xl-sft-bf16.gguf)
- **ACE-Step 1.5 XL Turbo Q8_0 DiT GGUF (BF16 planner)**: [`ACE-Step1.5-GGUF/xl-turbo-q8dit/ace-step-1.5-xl-turbo-q8dit.gguf`](https://huggingface.co/CaptainArni/audio.cpp-gguf/resolve/main/ACE-Step1.5-GGUF/xl-turbo-q8dit/ace-step-1.5-xl-turbo-q8dit.gguf)
- **ACE-Step 1.5 XL SFT Q8_0 DiT GGUF (BF16 planner)**: [`ACE-Step1.5-GGUF/xl-sft-q8dit/ace-step-1.5-xl-sft-q8dit.gguf`](https://huggingface.co/CaptainArni/audio.cpp-gguf/resolve/main/ACE-Step1.5-GGUF/xl-sft-q8dit/ace-step-1.5-xl-sft-q8dit.gguf)

</details>

### Stable Audio 3 (`stable_audio`) - supported

Stability AI generative audio model family for text-to-music, sound effects, audio-to-audio editing, inpainting, continuation, variable-length generation, and LoRA personalization.

<details>
<summary>9 packages</summary>

- **Stable Audio 3 Medium Q8_0 GGUF** **(default)**: [`Stable-Audio-3-Medium-GGUF/stable-audio-3-medium-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Stable-Audio-3-Medium-GGUF/stable-audio-3-medium-q8_0.gguf)
- **Stable Audio 3 Medium F16 GGUF**: [`Stable-Audio-3-Medium-GGUF/stable-audio-3-medium-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Stable-Audio-3-Medium-GGUF/stable-audio-3-medium-f16.gguf)
- **Stable Audio 3 Small Music Q8_0 GGUF**: [`Stable-Audio-3-Small-Music-GGUF/stable-audio-3-small-music-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Stable-Audio-3-Small-Music-GGUF/stable-audio-3-small-music-q8_0.gguf)
- **Stable Audio 3 Small Music F16 GGUF**: [`Stable-Audio-3-Small-Music-GGUF/stable-audio-3-small-music-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Stable-Audio-3-Small-Music-GGUF/stable-audio-3-small-music-f16.gguf)
- **Stable Audio 3 Small SFX Q8_0 GGUF**: [`Stable-Audio-3-Small-SFX-GGUF/stable-audio-3-small-sfx-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Stable-Audio-3-Small-SFX-GGUF/stable-audio-3-small-sfx-q8_0.gguf)
- **Stable Audio 3 Small SFX F16 GGUF**: [`Stable-Audio-3-Small-SFX-GGUF/stable-audio-3-small-sfx-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Stable-Audio-3-Small-SFX-GGUF/stable-audio-3-small-sfx-f16.gguf)
- **Stable Audio 3 Medium Safetensors (native)**: [`model_config.json`](https://huggingface.co/stabilityai/stable-audio-3-medium/resolve/main/model_config.json), [`model.safetensors`](https://huggingface.co/stabilityai/stable-audio-3-medium/resolve/main/model.safetensors) **(gated: accept the repo license first)**
- **Stable Audio 3 Small Music Safetensors (native)**: [`model_config.json`](https://huggingface.co/stabilityai/stable-audio-3-small-music/resolve/main/model_config.json), [`model.safetensors`](https://huggingface.co/stabilityai/stable-audio-3-small-music/resolve/main/model.safetensors) **(gated: accept the repo license first)**
- **Stable Audio 3 Small SFX Safetensors (native)**: [`model_config.json`](https://huggingface.co/stabilityai/stable-audio-3-small-sfx/resolve/main/model_config.json), [`model.safetensors`](https://huggingface.co/stabilityai/stable-audio-3-small-sfx/resolve/main/model.safetensors) **(gated: accept the repo license first)**

</details>

### Vevo2 (`vevo2`) - supported

Unified controllable framework for English and Chinese speech and singing voice generation, voice conversion, and editing, with tokenizers that disentangle content, prosody, melody, style, and timbre.

<details>
<summary>3 packages</summary>

- **Vevo2 Q8_0 GGUF** **(default)**: [`Vevo2-GGUF/vevo2-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Vevo2-GGUF/vevo2-q8_0.gguf)
- **Vevo2 F16 GGUF**: [`Vevo2-GGUF/vevo2-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Vevo2-GGUF/vevo2-f16.gguf)
- **Vevo2 Original-Dtype GGUF**: [`Vevo2-GGUF/vevo2-orig.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Vevo2-GGUF/vevo2-orig.gguf)

</details>

### AuK (`auk`) - experimental

Tencent AuK base and AuK-Flash speech generation and editing models.

<details>
<summary>9 packages</summary>

- **AuK Base F32** **(default)**: [repo root](https://huggingface.co/audio-cpp/AuK-Base-and-Flash-GGUF/tree/main), 5 files
- **AuK Base F16**: [repo root](https://huggingface.co/audio-cpp/AuK-Base-and-Flash-GGUF/tree/main), 5 files
- **AuK Base Q8_0**: [repo root](https://huggingface.co/audio-cpp/AuK-Base-and-Flash-GGUF/tree/main), 5 files
- **AuK-Flash F32**: [repo root](https://huggingface.co/audio-cpp/AuK-Base-and-Flash-GGUF/tree/main), 5 files
- **AuK-Flash F16**: [repo root](https://huggingface.co/audio-cpp/AuK-Base-and-Flash-GGUF/tree/main), 5 files
- **AuK-Flash Q8_0**: [repo root](https://huggingface.co/audio-cpp/AuK-Base-and-Flash-GGUF/tree/main), 5 files
- **AuK Qwen BF16**: [repo root](https://huggingface.co/audio-cpp/AuK-Base-and-Flash-GGUF/tree/main), 5 files
- **AuK Qwen Q8_0**: [repo root](https://huggingface.co/audio-cpp/AuK-Base-and-Flash-GGUF/tree/main), 5 files
- **AuK VAE F32**: [repo root](https://huggingface.co/audio-cpp/AuK-Base-and-Flash-GGUF/tree/main), 5 files

</details>

### FireRedAudio (`firered_audio`) - experimental

FireRedAudio native GGUF package for generation paths backed by a Qwen3.5 hybrid backbone, FireRed RedAE conditioning, RedPatchEncoder, RedDiT latent flow, and RedAE waveform decoding.

<details>
<summary>2 packages</summary>

- **FireRedAudio Orig GGUF**: [`FireRedAudio-GGUF/firered-audio-orig.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/FireRedAudio-GGUF/firered-audio-orig.gguf)
- **FireRedAudio Q8_0 GGUF** **(default)**: [`FireRedAudio-GGUF/firered-audio-q8_0.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/FireRedAudio-GGUF/firered-audio-q8_0.gguf)

</details>

## MIDI


### Beat This! (`beat_this`) - supported

Offline beat and downbeat tracking in seconds.

<details>
<summary>2 packages</summary>

- **Beat This! final0 F32** **(default)**: [`beat_this-final0.gguf`](https://huggingface.co/shiwano/beat-this-gguf/resolve/main/beat_this-final0.gguf)
- **Beat This! small0 F32**: [`beat_this-small0.gguf`](https://huggingface.co/shiwano/beat-this-gguf/resolve/main/beat_this-small0.gguf)

</details>

### MuScriptor (`muscriptor`) - supported

MuScriptor is an audio-to-symbolic model that converts music audio into symbolic note events or MIDI files, with instrument constraints, sampling, beam search, batch chunk decoding, and streaming final-result output.

<details>
<summary>3 packages</summary>

- **MuScriptor Small F32 GGUF** **(default)**: [`MuScriptor-Small-GGUF/muscriptor-small-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/MuScriptor-Small-GGUF/muscriptor-small-f32.gguf)
- **MuScriptor Medium F32 GGUF**: [`MuScriptor-Small-GGUF/muscriptor-medium-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/MuScriptor-Small-GGUF/muscriptor-medium-f32.gguf)
- **MuScriptor Large F32 GGUF**: [`MuScriptor-Small-GGUF/muscriptor-large-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/MuScriptor-Small-GGUF/muscriptor-large-f32.gguf)

</details>

### ROSVOT (`rosvot`) - supported

Singing voice transcription into note pitches, durations and word-aligned MIDI using ROSVOT, RWBD and RMVPE.

<details>
<summary>1 package</summary>

- **ROSVOT F32** **(default)**: [`ROSVOT-GGUF/rosvot-f32.gguf`](https://huggingface.co/audio-cpp/SoulX-Singer-GGUF/resolve/main/ROSVOT-GGUF/rosvot-f32.gguf)

</details>

### SheetSage2 (`sheetsage2`) - supported

SheetSage2 audio-to-symbolic transcription. This native path consumes an input recording from a self-contained GGUF and returns an ABC score with timed events by default, or MIDI or JSON on request.

<details>
<summary>1 package</summary>

- **SheetSage2 Original-Dtype GGUF** **(default)**: [`sheetsage2-orig.gguf`](https://huggingface.co/audio-cpp/SheetSage2-GGUF/resolve/main/sheetsage2-orig.gguf)

</details>

### Dettato (`dettato`) - experimental

Experimental multi-instrument audio-to-MIDI transcription with note detection, evidence repair, instrument grouping and drum transcription.

<details>
<summary>1 package</summary>

- **Dettato 28M F16** **(default)**: [`Dettato-GGUF/dettato-f16.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Dettato-GGUF/dettato-f16.gguf)

</details>

## Audio classification


### AST AudioSet (`ast_audioset`) - supported

MIT Audio Spectrogram Transformer for multi-label classification across 527 AudioSet sound classes.

<details>
<summary>1 package</summary>

- **AST AudioSet F32 GGUF** **(default)**: [`AST-AudioSet-GGUF/ast-audioset-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/AST-AudioSet-GGUF/ast-audioset-f32.gguf)

</details>

### CED Audio Tagging (`ced`) - supported

Consistent Ensemble Distillation ViT audio classifiers for 527 AudioSet sound categories.

<details>
<summary>4 packages</summary>

- **CED Tiny F32 GGUF** **(default)**: [`CED-GGUF/ced-tiny-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/CED-GGUF/ced-tiny-f32.gguf)
- **CED Mini F32 GGUF**: [`CED-GGUF/ced-mini-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/CED-GGUF/ced-mini-f32.gguf)
- **CED Small F32 GGUF**: [`CED-GGUF/ced-small-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/CED-GGUF/ced-small-f32.gguf)
- **CED Base F32 GGUF**: [`CED-GGUF/ced-base-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/CED-GGUF/ced-base-f32.gguf)

</details>

### d1-Omni-2B (`lfm_d1_omni`) - supported

Liquid AI d1-Omni-2B audio decisions: calibrated yes/no, choice, score, and numeric estimates from audio and named questions.

<details>
<summary>3 packages</summary>

- **d1-Omni-2B Q8_0** **(default)**: [`d1-omni/d1-omni-2b-q8_0.gguf`](https://huggingface.co/audio-cpp/Audio-Decision/resolve/main/d1-omni/d1-omni-2b-q8_0.gguf)
- **d1-Omni-2B F16**: [`d1-omni/d1-omni-2b-f16.gguf`](https://huggingface.co/audio-cpp/Audio-Decision/resolve/main/d1-omni/d1-omni-2b-f16.gguf)
- **d1-Omni-2B BF16**: [`d1-omni/d1-omni-2b-bf16.gguf`](https://huggingface.co/audio-cpp/Audio-Decision/resolve/main/d1-omni/d1-omni-2b-bf16.gguf)

</details>

### Qwen-Audio-Jev Tiny (`qwen_audio_jev`) - supported

Question-conditioned audio decisions using the Qwen-Audio-3.1-Jev-Tiny encoder, Qwen3.5 backbone and Choice, Noul and Score heads.

<details>
<summary>3 packages</summary>

- **Qwen-Audio-Jev Tiny GGUF BF16**: [`qwen-audio-jev/qwen-audio-3.1-jev-tiny-bf16.gguf`](https://huggingface.co/audio-cpp/Audio-Decision/resolve/main/qwen-audio-jev/qwen-audio-3.1-jev-tiny-bf16.gguf)
- **Qwen-Audio-Jev Tiny GGUF Q8_0** **(default)**: [`qwen-audio-jev/qwen-audio-3.1-jev-tiny-q8_0.gguf`](https://huggingface.co/audio-cpp/Audio-Decision/resolve/main/qwen-audio-jev/qwen-audio-3.1-jev-tiny-q8_0.gguf)
- **Qwen-Audio-Jev Tiny GGUF F16**: [`qwen-audio-jev/qwen-audio-3.1-jev-tiny-f16.gguf`](https://huggingface.co/audio-cpp/Audio-Decision/resolve/main/qwen-audio-jev/qwen-audio-3.1-jev-tiny-f16.gguf)

</details>

## Speaker encoders


### ReDimNet2+ LMFT (`redimnet`) - experimental

192-dimensional speaker embeddings for single-speaker audio.

<details>
<summary>1 package</summary>

- **ReDimNet2+ LMFT F32 GGUF** **(default)**: [`ReDimNet2-Plus-LMFT-GGUF/redimnet2-plus-lmft-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/ReDimNet2-Plus-LMFT-GGUF/redimnet2-plus-lmft-f32.gguf)

</details>

### WeSpeaker ResNet34-LM (`wespeaker`) - experimental

256-dimensional speaker embeddings for single-speaker audio.

<details>
<summary>1 package</summary>

- **WeSpeaker ResNet34-LM F32 GGUF** **(default)**: [`WeSpeaker-ResNet34-LM-GGUF/wespeaker-resnet34-lm-f32.gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/WeSpeaker-ResNet34-LM-GGUF/wespeaker-resnet34-lm-f32.gguf)

</details>
