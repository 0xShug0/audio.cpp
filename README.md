# audio.cpp
<a href="https://trendshift.io/repositories/64983?utm_source=repository-badge&amp;utm_medium=badge&amp;utm_campaign=badge-repository-64983" target="_blank" rel="noopener noreferrer"><img src="https://trendshift.io/api/badge/repositories/64983" alt="0xShug0%2Faudio.cpp | Trendshift" width="250" height="55"/></a>
[![0xShug0/audio.cpp | Trendshift](https://trendshift.io/api/badge/trendshift/repositories/64983/daily?language=C%2B%2B)](https://trendshift.io/repositories/64983?utm_source=trendshift-badge&utm_medium=badge&utm_campaign=badge-trendshift-64983)

`audio.cpp` is a high-performance C++ audio inference framework built on top of `ggml`, designed to make modern local audio models practical, portable, and fast.

Tired of juggling a dozen Conda environments, hundreds of Python packages, and dependency conflicts just to try a few audio models? audio.cpp gives those paths a shared native runtime instead. Runs on Windows, Linux, and macOS, with support for NVIDIA, AMD, Apple Silicon, and CPU-only machines.

Lost in a sea of audio model names, papers, and codebases? Explore **100+ audio models** in the [Audio Model Architecture Atlas](https://huggingface.co/spaces/audio-cpp/Audio-Model-Architecture-Atlas) to see how they're built, what they share, and where they differ, whether you're learning or building your own.

[![Hugging Face](https://img.shields.io/badge/Hugging_Face-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/audio-cpp/audio.cpp-gguf) [![ModelScope](https://img.shields.io/badge/ModelScope-624AFF)](https://www.modelscope.cn/models/HereIsMark/audio.cpp-gguf) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/0xShug0/audio.cpp/blob/main/Notebooks/colab_audio_cpp.ipynb) [![Open Architecture Atlas](https://img.shields.io/badge/Open-Architecture_Atlas-007e70?logo=huggingface&logoColor=white)](https://huggingface.co/spaces/audio-cpp/Audio-Model-Architecture-Atlas)

**Supported backends:** [![CPU](https://img.shields.io/badge/CPU-555555)](#linux-build) [![CUDA](https://img.shields.io/badge/CUDA-76B900?logo=nvidia&logoColor=white)](#linux-build) [![HIP/ROCm](https://img.shields.io/badge/HIP%2FROCm-ED1C24?logo=amd&logoColor=white)](#hiprocm-build) [![Vulkan](https://img.shields.io/badge/Vulkan-AC162C?logo=vulkan&logoColor=white)](#linux-build) [![Metal](https://img.shields.io/badge/Metal-000000?logo=apple&logoColor=white)](#metal-build) [![WebGPU](https://img.shields.io/badge/WebGPU-005A9C?logo=webgpu&logoColor=white)](#webgpu-build) [![SYCL](https://img.shields.io/badge/SYCL-0071C5?logo=intel&logoColor=white)](#sycl-build)


> [!IMPORTANT]
> **2026-12-28 — v0.9.10-preview — Development checkpoint**
>
> This preview lets you try changes since v0.9.9 while work on the next stable release continues. **Model interfaces and configuration options may change before v0.9.10.** If your application depends on a stable interface, stay on [v0.9.9](https://github.com/0xShug0/audio.cpp/releases/tag/v0.9.9).
>
> **Speech and music** — Try streaming speech synthesis and voice cloning with [NeuTTS Mini 1](docs/models/neutts_mini.md), feed text incrementally to [VoXtream3](docs/community_models/voxtream3.md), or explore [ZONOS3-Small](docs/models/zonos3_small.md) and [mesm-tts](docs/models/mesm_tts.md). [MusicGen Small](docs/models/musicgen.md) generates music from text prompts.
>
> **Transcription** — [TinyASR](docs/models/tinyasr.md) supports 23 languages across 12 language packs. Cohere Transcribe 2 adds hotword biasing for names and specialized vocabulary.
>
> **New [model index](docs/models/index.md)** — Browse models by task, check their support status and download available GGUF packages.
>
> **WebUI** — Choose a TinyASR language pack and precision, try NeuTTS Mini 1 and VoXtream3, filter the model library for available updates, and download audio as MP3.
>
> **Performance and portability** — This preview improves the opt-in `optimized_v1` CPU kernels, accelerates Fish Audio on Metal, expands quantized embedding support on CUDA and HIP, and adds a portable Linux ARM64 CPU build.
>
> **[Google Colab](https://colab.research.google.com/github/0xShug0/audio.cpp/blob/main/Notebooks/colab_audio_cpp.ipynb)** — The T4 prebuilt moves from CUDA 12.8 to CUDA 13.0. The notebook downloads the prebuilt from the latest stable release by default.

audio.cpp is built for real end-to-end execution rather than one-off model demos. Its optimized, reusable building blocks support speech generation and recognition, separation, alignment, and multi-model workflows. Shared components make new models easier to integrate and let improvements benefit multiple model families while keeping inference efficient, maintainable, and portable.

## Features

⭐ **191 audio model families and 287+ variants.** Run TTS, ASR, music generation, voice cloning, conversion, separation, and more locally through a shared CLI and server API.

⭐ **Built-in WebUI.** Generate and clone voices in Studio, compare models in Arena, manage models and voice libraries, and assemble narration with reusable speakers and passage editing in the TTS app.

⭐ **Performance.** Reusable sessions, cached graphs, and batched offline inference. Selected TTS paths run **1.8–8×** faster than Python; tested Q8 packages deliver up to **1.53×** speedup and **37%** lower peak VRAM versus 16-bit weights ([report](docs/reports/gguf_q8_performance.md)). Supertonic 3 generates **10 hours** of audio in **3 minutes** on RTX 5090 ([demo](https://www.reddit.com/r/LocalLLaMA/comments/1uwpvt9/audiocpp_10_hours_of_audio_generated_in_3_minutes/)), while Nemotron 3.5 ASR matches WER at roughly **¼** the wall time in the [TranscrIA benchmark](https://github.com/Martossien/transcria/blob/main/docs/STT_BENCHMARK_REAL_MEETINGS.md). audio.cpp is among the fastest inference engines for streaming TTS latency on the [Open TTS Leaderboard](https://huggingface.co/spaces/hf-audio/open_tts_leaderboard).

⭐ **Portability.** A native `ggml` runtime supporting CUDA, HIP/ROCm, Vulkan, Metal, WebGPU, SYCL, and CPU through common CLI and server interfaces.

⭐ **Hardware-specific optimizations.** ARM NEON acceleration, Rockchip RKNN component execution, experimental HIP kernels, and CUDA, Metal, and Vulkan optimizations. Model-specific `perf_mode` presets expose optional fast paths for supported hardware.

⭐ **Parity.** Validation tooling for comparing model outputs against Python reference implementations.

⭐ **Integrations and deployment.** Powers speech, music, and transcription in [Unsloth Studio](https://github.com/unslothai/unsloth#audiocpp-audio-engine). Fun-ASR-Nano and SenseVoice can also be deployed through the [FunASR platform](https://www.funasr.com/en/deploy/audio-cpp.html).

## Contributing

> [!TIP]
> Contributions to the experimental HIP `gfx1151_v1` path, experimental ANE engine, CPU performance, and performance on Mac M5 are especially welcome! Focused contributions with clear boundaries and minimal impact on existing paths are especially valuable: improve backend support, optimize inference, or share reproducible correctness and performance results from your hardware.

audio.cpp would not be moving this quickly without generous contributors bringing in real fixes, new capabilities, and careful polish. See [CONTRIBUTING.md](CONTRIBUTING.md) for how to contribute and for a shout-out to the people already helping shape the project. Before starting a new model port, **check the supported model table because several families are already implemented or under testing**, and read the [New Model PRs section in CONTRIBUTING.md](CONTRIBUTING.md#new-model-prs). New ports should start under the community model source tree, where review is lighter than core models but still needs reproducible validation.

## News

> [!IMPORTANT]
> **2026-12-21 — Release v0.9.9** adds Magenta RealTime 3, ACE Music V1 Flash and YuE2 RS-FTW 4.6B for music generation, Haru for spoken conversation, and LongCat-AudioDiT2 for speech synthesis and voice cloning. DBS separates dialogue, music and effects, while DeFormer splits songs into 12 stems. ACE Music, Fish Drama 3 and Irodori-TTS v5 gain LoRA support. New offline pipelines pair ACE Music with YuE2 and verify cloned voices. The WebUI adds an Audio to subtitles app and editable ACE Music scores. The opt-in `optimized_v1` backend speeds up CPU inference on supported x86 systems. Thanks to everyone who contributed models, optimizations and testing!

**2026-12-08 — Release v0.9.8:** Cohere Transcribe 2.0 and Nano bring multilingual ASR, word timestamps, forced alignment, beam search and chunk-based streaming. YingMusic-Singer-Plus adds melody-conditioned singing with new lyrics, and Qwen-Audio-Jev Tiny adds audio decision-making. New TTS models include GigaEdge TTS, Libra-TTS and Reverb-TTS, while NeMo Conformer-CTC Small expands ASR. CosyVoice3 gains long-form voice conversion, and BS-RoFormer adds SW six-stem separation. Fish Audio receives major improvements, bringing **native batching**, faster inference (up to 1.32× faster) and lower memory use. Faster CosyVoice3 CPU vocoding and CrisperWhisper encoding join request-reuse and timestamp fixes. Streaming transcription details, a machine-readable HTTP API contract, offline output gain, shared multilingual text normalization and WebUI model updates round out the release.

**2026-11-30 — Release v0.9.7:** TalkingHead and DITTO bring speech-driven portrait animation with streaming audio input. New models and variants expand compact TTS, multilingual ASR, music transcription, and instrument generation. The WebUI adds streaming mode, independent auto play, automatic output saving, and clearer model controls. Faster inference and WAV processing, runtime lifecycle fixes, simpler server startup, and expanded framework documentation round out the release.

<details>
<summary><strong>Earlier releases (v0.1–v0.9.6)</strong></summary>

**2026-11-21 — Release v0.9.6:** New SoulX-Singer, Tiny Voca, Inworld Voice Isolator, M5-TTS, VoxMel-TTS, ROSVOT, and Granite Speech 5.0 models. This release expands browser WebGPU coverage, improves CPU inference and streaming reuse, reduces metadata memory reservations, and introduces a standalone MoE engine with independent placement and cache policies. CLI YAML configuration and new conditioning and frontend controls round out the release.

**2026-11-14 — Release v0.9.5:** New Zonos2/3, Kroko XL, Edda ASR, MOSS-SoundEffect v2, and MuLaCover models; MossFormer2 enhancement and super-resolution; SYCL backend support; shared DiT and MoE execution; and WebUI, model-management, and memory improvements.

2026-11-04 — **Release v0.9.4: WebGPU support brings audio inference to the browser with WASM**, and the WebUI gains streaming voice chat with animated SoulX avatars, cross-language dubbing, and voice-library export, import, and sorting. New models include Nemotron 3.5 Transcribe with CPU offload below 7 GB VRAM, LFM3-Audio, LFM D1-Omni, PocketTTS Small, SoulX-FlashHead, Real-time RE-USE, Magenta RealTime 2, Music Flamingo, Haas, and Underdog Bark 3, plus Irodori-TTS v4 Large. Experimental AMD kernel selection, new performance controls, and backend fixes improve speed, memory use, and compatibility. This release brings together community model ports, backend optimizations, and fixes shaped by real deployment reports.

**2026-10-26 — Release v0.9.3:** New speech models including Drama3, Ming 3.0 TTS/Audio Tiny, XTTS v2, Plapre 3, Gradium Phonon, and Earshot VAD, plus experimental LatentSync lip sync. Highlights include **LoRA across 11 models**, a **TTS workspace**, voice-cloning and dubbing recipes, `perf_mode` presets, lower memory use, and expanded HIP, ARM NEON, and Rockchip NPU support.

**2026-10-15 — Release v0.9.2:** New models include Voxtral TTS, TF-GridNet, MossFormer2, Hviske v6, FireRed VAD, AST, CED, and wake-word detection models. This release expands TTS streaming, adds multi-turn LFM2.5-Audio conversations, and improves model performance and compatibility. The WebUI gains a shared Voice Library and layout improvements. Downloadable C API libraries, Windows Vulkan portable builds, and packaged server configuration examples make integration easier.

**2026-09-30 - Release v0.9.0:** **100+ audio models**, an enhancement and denoising WebUI tab, speaker-tagged ASR, and performance and memory improvements. Explore the [Architecture Atlas](https://huggingface.co/spaces/audio-cpp/Audio-Model-Architecture-Atlas).

**2026-06-25 to 2026-09-23 (releases 0.1 to 0.8):** audio.cpp grew to **80+ model families and 120+ variants** across TTS, ASR, music generation, voice conversion, separation, and speech analysis. Major additions included the **native WebUI and Arena**, GGUF packaging, LoRA adapters, streaming, and CUDA/Metal performance improvements, alongside Vulkan and experimental HIP support. The C ABI, Colab integration, MP3/HTTPS frontends, and models such as YuE2 and SheetSage2 expanded integration and audio-to-score workflows.

</details>

## Supported Models

Task tags: `TTS` text to speech, `Clone` voice cloning, `VC` voice conversion, `S2S` speech-to-speech, `ASR` speech recognition, `Classify` audio classification, `Wake` wake-word detection, `Align` forced alignment, `VAD` voice activity detection, `Diar` speaker diarization, `Spk` speaker embedding extraction, `Turn` conversational turn detection, `Codec` audio codec, `Sep` source separation, `MIDI` audio-to-symbolic MIDI/events, `Music` music/song generation, `SFX` sound effects, `Video` video generation, `Edit` audio/music editing, `Design` voice design, `Dialogue` multi-speaker dialogue TTS, `Ctrl` TTS/clone voice control such as emotion, style, instruction, caption, or non-verbal tag control.

Runtime tags summarize the supported loading paths. GGUF package precision varies by model and release; check the [audio.cpp GGUF repo](https://huggingface.co/audio-cpp/audio.cpp-gguf) or [docs/gguf.md](docs/gguf.md) for the exact package list. `Bundled` means the tiny runtime asset ships under `assets/framework/models` and needs no separate model download. `Stream` means the family exposes a streaming server/session path. `LoRA` means adapter loading is supported in audio.cpp; see the [LoRA guide](docs/lora.md) for supported formats and usage.

Model weights keep the license of their original release, which is separate from audio.cpp's own license. [docs/model_licenses.md](docs/model_licenses.md) lists that license per family, and whether it allows commercial use.

**(C) marks a community model;** contributor credits appear below its family name.
Core and community models are grouped by task and listed alphabetically within each group.

### Speech Generation And Conversation

| Family | Task | Lang | Variants | Runtime |
|---|---|---|---|---|
| **audio8_tts** (C)<br>[@jasonchen31](https://github.com/jasonchen31) | TTS, Clone | auto, yue, zh, nl, en, fr, de, it, ja, ko, pl, es | [Audio8 TTS Realistic / Preview 0.6B](docs/models/audio8_tts.md) | GGUF BF16/Q8, Stream |
| **auk** (C) | TTS, audio editing | auto | [AuK Base and AuK-Flash](docs/models/auk.md) | GGUF F32/F16/Q8 |
| **breeze_tts** | TTS, Clone, Design, Ctrl | zh, en | [BreezeTTS 2](docs/models/breeze_tts.md) | GGUF BF16/Q8/Q4_0, Stream |
| **chatterbox** | TTS, Clone, VC | ar, da, de, el, en, es, fi, fr, hi, it, ja, ko, ms, nl, no, pl, pt, sv, sw, tr, zh | [Chatterbox 0.5B](docs/tts.md#chatterbox) | GGUF 16/Q8 |
| **chatterbox_turbo** (C)<br>[@pannagaps](https://github.com/pannagaps) | TTS (testing) | en | [Chatterbox Turbo](docs/models/chatterbox_turbo.md) | GGUF 16/Q8 |
| **chotu_tts** | TTS | en | [Chotu-TTS v0.3](docs/models/chotu_tts.md) | Experimental, CPU, GGUF F32, Stream |
| **confucius4_tts** | TTS, Clone | zh, en, ja, ko, de, fr, es, id, it, th, pt, ru, ms, vi | [Confucius4-TTS](docs/tts.md#confucius4-tts) | GGUF F32, Stream |
| **cosyvoice3** | TTS, Clone | zh, en, ja, ko, de, es, fr, it, ru, yue | [Fun-CosyVoice3](docs/models/cosyvoice3.md) | GGUF F32/Q8, LoRA |
| **dots_tts** | TTS, Clone, Edit, Ctrl | multilingual | [DotTTS SOAR](docs/models/dots_tts.md)<br>DotTTS MeanFlow<br>DotTTS Edit | GGUF 16/Q8, Stream |
| **dramabox** | TTS, Clone | en | [DramaBox](docs/tts.md#dramabox) | GGUF Q8 |
| **echo_tts** (C)<br>[@5uck1ess](https://github.com/5uck1ess) | TTS, Clone | en | [Echo-TTS](docs/models/echo_tts.md) | GGUF 16/Q8 |
| **f5_tts** (C)<br>[@tareko](https://github.com/tareko) | TTS, Clone | en, ar (Habibi) | [F5-TTS / Habibi](docs/models/f5_tts.md) | GGUF, LoRA |
| **firered_audio** | ASR, TTS, Clone, Design, Ctrl | zh, en | [FireRedAudio](docs/models/firered_audio.md) | GGUF original/Q8 |
| **fireredtts3** | TTS, Clone, Design, Ctrl | 24 langs + 21 zh dialects | [FireRedTTS3 Base](docs/models/fireredtts3.md)<br>FireRedTTS3 Instruct/Voicedesign | GGUF original/Q8 |
| **fish_audio** | TTS, Clone, Ctrl | auto, en, zh | [Fish Audio S2 Pro](docs/models/fish_audio.md) | GGUF 16/Q8, Stream, LoRA |
| **fish_drama3** (C)<br>[@JarodMica](https://github.com/JarodMica) (base)<br>[@Th-Underscore](https://github.com/Th-Underscore) (small) | TTS, Clone, Ctrl, Edit | auto | [Drama 3 / Drama3-small](docs/models/fish_drama3.md) | Mixed Q2_K/Q3_K/Q4_K GGUF, IQ3_XXS (small), Stream, LoRA |
| **gigaedge_tts** (C)<br>[@Ruslan](https://github.com/Ruslan) | TTS | ru | [GigaEdge TTS](docs/models/gigaedge_tts.md) | GGUF FP32/F16, Stream |
| **glm_tts** (C)<br>Mirek [@mirek190](https://github.com/mirek190) | TTS, Clone | zh, en | [GLM-TTS](docs/models/glm_tts.md) | GGUF |
| **gradium_phonon** | TTS | en, fr, de, es, pt, ar, nl, fi, hi, it, ja, ko, no, pl, sv | [Phonon 31M EN, 40M per-language/Multilingual](docs/models/gradium_phonon.md) | GGUF Q8, Safetensors, Stream |
| **haru** (C) | Dialogue, S2S · Conversation | en, es, pt, de, fr, zh, ja, ru, ko | [Haru-4B, Haru-122B-A10B-Preview](docs/community_models/haru.md) | GGUF Q8_0, mixed IQ2_S/IQ4_XS, Stream |
| **higgs_audio_tts** | TTS, Clone, Ctrl | auto | [Higgs Audio v3 TTS 4B](docs/models/higgs_audio_tts.md) | GGUF 16/Q8, Stream |
| **index_tts2** | TTS, Clone, Ctrl | zh, en, ja, es, ar | [IndexTTS-2](docs/models/index_tts2.md)<br>IndexTTS-2.5 | GGUF 16/Q8, Stream |
| **inflect_v2** (C)<br>Jan [@JanWerder](https://github.com/JanWerder) | TTS | en | [Inflect Micro v2 and Nano v2](docs/models/inflect_v2.md) | GGUF FP32 |
| **irodori_tts** | TTS, Clone, Design, Ctrl | ja | [Irodori-TTS-v4.1-Small (RF and MF)](docs/models/irodori_tts.md)<br>Irodori-TTS-v4.1-Anime<br>Irodori-TTS-500M-v3<br>Irodori-TTS-600M-v3-VoiceDesign | GGUF 16/Q8, Stream |
| **irodori_tts_v5** | TTS, Clone, Design, Ctrl | ja | [Irodori-TTS-v5-Small (RF and MF)](docs/models/irodori_tts_v5.md) | GGUF 16/Q8, Stream, LoRA |
| **kale_tts** (C)<br>Kale | TTS | en | [kale-tts-1](docs/models/kale_tts.md) | GGUF FP32 |
| **kitten_tts** (C)<br>Community | TTS | en + 15 | [Mini 0.8, TTS2 Mini](docs/models/kitten_tts.md) | GGUF FP32 |
| **kitten_tts2** (C)<br>[@dignome](https://github.com/dignome) | TTS, Clone | en, ar, zh, fr, de, hi, it, pt, ru, es, nl, id, ja, ko, pl, tr | [Kitten TTS 2](docs/models/kitten_tts2.md) | GGUF Q8/Q4; BF16 (previous checkpoint) |
| **kokoro_tts** | TTS | en-us, en-gb, es, fr, hi, it, ja, pt-br, zh | [Kokoro 82M](docs/models/kokoro_tts.md) | Safetensors, local GGUF BF16/Q8, Stream |
| **kugelaudio** | TTS, Clone | European multilingual | [KugelAudio-0-Open](docs/models/kugelaudio.md) | GGUF BF16 / Q8_0 / Q4_K, Stream |
| **lfm2_audio** (C)<br>[@ykhrustalev](https://github.com/ykhrustalev) / Liquid AI | ASR, TTS, S2S · Conversation | en, ja | [LFM2.5-Audio](docs/models/lfm2_audio.md) | GGUF F32/16/Q8/Q4, Stream |
| **lfm3_audio** (C)<br>Community | ASR, TTS, S2S · Conversation | en, ar, da, de, el, es, fi, fr, he, it, ja, ko, nl, pl, pt, sv, tr, zh | [LFM3-Audio](docs/models/lfm3_audio.md) | GGUF BF16/16/Q8/Q4, Safetensors, Stream, experimental |
| **libra_tts** (C) | TTS | en, zh, ja, ko, de, fr, es, it, pt, ru, ar, hi, pa, bn, ur, id | [Libra-TTS](docs/community_models/libra_tts.md) | GGUF BF16/FP16/Q8_0, Safetensors via config, Stream, experimental |
| **longcat_audiodit2** | TTS, Clone | en, zh | [LongCat-AudioDiT2 NAR 3.5B DMDR](docs/models/longcat_audiodit2.md) | GGUF F16/Q8_0 |
| **m5_tts** | TTS, Clone | zh, en, de, fr, ja, ko | [M5-TTS 50M VoiceClone / CustomVoice](docs/models/m5_tts.md) | GGUF F16/Q8, Stream |
| **magpie_tts** | TTS | ar-AE, ar-MSA, ar-SA, de, en, es, fr, hi, it, ko, pt-BR, vi, zh | [MagpieTTS Multilingual 357M (v2607)](docs/models/magpie_tts.md) | GGUF original/Q8 |
| **maya1** | TTS, Design, Ctrl | en | [Maya1](docs/models/maya1.md) | GGUF original/Q8 |
| **mesm_tts** (C) | TTS | en | [mesm-tts: Heart v2f/v2f_lite/v2g + 9 Phonon voices](docs/models/mesm_tts.md) | GGUF FP32/F16/Q8 |
| **ming3_tts** | TTS, Clone, Design, Ctrl | zh, en, ja, ko, de, fr, es | [Ming 3.0 TTS 0.5B](docs/models/ming3_tts.md) | GGUF BF16/Q8, Stream |
| **miotts** | TTS, Clone | en, ja | [MioTTS-1.7B](docs/models/miotts.md) | GGUF 16/Q8 |
| **mira_tts** (C)<br>Mirek [@mirek190](https://github.com/mirek190) | TTS, Clone | en | [MiraTTS](docs/models/mira_tts.md) | Local conversion, Stream |
| **moss_tts_local**<br>[@justinjohn0306](https://github.com/justinjohn0306) | TTS, Clone, Ctrl | auto, optional language hint | [MOSS-TTS-Local-Transformer-v1.5](docs/models/moss_tts_local.md) | GGUF 16/Q8 |
| **moss_tts_nano** | TTS, Clone | auto | [MOSS-TTS-Nano-100M](docs/models/moss_tts_nano.md) | GGUF 16/Q8, Stream |
| **moss_tts_v15** (C)<br>Chris [@christopherthompson81](https://github.com/christopherthompson81) | TTS, Clone | en, zh | [MOSS-TTS-v1.5](docs/models/moss_tts_v15.md) | GGUF |
| **moss_ttsd** (C)<br>Chris [@christopherthompson81](https://github.com/christopherthompson81) | TTS, Clone, Dialogue | en, zh | [MOSS-TTSD](docs/models/moss_ttsd.md) | GGUF BF16/Q8/Q4 |
| **moss_voicegen** (C)<br>Joost [@jrohde](https://github.com/jrohde) | Voice Design | en, zh | [MOSS-VoiceGenerator](docs/models/moss_voicegen.md) | GGUF |
| **neutts** | TTS, Ctrl | en | [NeuTTS 2E](docs/models/neutts.md) | GGUF original precision, Stream |
| **neutts_mini** | TTS, Clone | en, de, es, fr, it, ja, ko, pt, zh | [NeuTTS Mini 1](docs/models/neutts_mini.md) | GGUF Q8_0, Stream |
| **omnivoice** | TTS, Clone, Design, Ctrl | 646+ langs | [OmniVoice](docs/models/omnivoice.md)<br>VoiceTut-TTS (Egyptian Arabic) | GGUF 16/Q8, Stream |
| **outetts** (C)<br>Mirek [@mirek190](https://github.com/mirek190) | TTS, Clone | en, ar, zh, nl, fr, de, it, ja, ko, lt, ru, es, pt, be, bn, ka, hu, lv, fa, pl, sw, ta, uk | [OuteTTS 1.0 1B](docs/models/outetts.md) | GGUF, LoRA |
| **personaplex** | Dialogue, S2S · Conversation | en | [PersonaPlex 7B v1](docs/models/personaplex.md) | GGUF Q4/Q8, Stream |
| **piper_tts** (C)<br>Community | TTS | en | [Piper TTS](docs/models/piper_tts.md) | GGUF FP32 |
| **plapre** | TTS, Clone, Ctrl, Edit | da | [Plapre 3](docs/models/plapre.md) | GGUF F32/BF16, Stream |
| **pocket_tts** | TTS, Clone | en, fr, de, it, pt, es, el | [PocketTTS 100M](docs/tts.md#pockettts) | GGUF 16/Q8, Stream |
| **pocket_tts_small** | TTS, Clone | en | [PocketTTS Small 18M / 7M / 2M](docs/models/pocket_tts_small.md)<br>Base / ReFL | GGUF F32, Stream |
| **pokka_tts** (C) | TTS | en | [Pokka Mini](docs/models/pokka_tts.md) | GGUF FP32/F16/Q8 |
| **qwen3_tts** | TTS, Clone, Design, Ctrl | zh, en, fr, de, it, ja, ko, pt, ru, es | [Qwen3-TTS 0.6B Base / CustomVoice](docs/models/qwen3_tts.md)<br>1.7B Base / CustomVoice / VoiceDesign | GGUF 16/Q8, Stream, LoRA |
| **reverb** (C)<br>[@JRufer](https://github.com/JRufer) | TTS, Clone | en, de, fr, es, it, pl, pt | [Reverb-TTS](docs/models/reverb.md) | GGUF 16/Q8 |
| **sanotts** (C)<br>Ashish [@voidash](https://github.com/voidash) | TTS | en, vi, id, cs, de, es, fr, it, pt, ro, ru, tr, ne, hi | [sanoTTS voice family](docs/models/sanotts.md) | GGUF FP32 |
| **soprano_tts** (C)<br>[@drzsdrtfg](https://github.com/drzsdrtfg) | TTS | en | [Soprano 1.1 80M](docs/models/soprano_tts.md) | GGUF BF16/Q8, Stream |
| **sopro_tts** (C)<br>[@Brioch](https://github.com/Brioch)<br>[@samuel-vitorino](https://github.com/samuel-vitorino) | TTS, Clone | en, pt, fr, de | [Sopro V2 Turbo (2.2.0)](docs/models/sopro_tts.md) | Safetensors, GGUF F16, Stream |
| **supertonic** | TTS | en, ko, ja, ar, bg, cs, da, de, el, es, et, fi, fr, hi, hr, hu, id, it, lt, lv, nl, pl, pt, ro, ru, sk, sl, sv, tr, uk, vi, na | [Supertonic 3](docs/tts.md#supertonic) | GGUF original/F16/Q8, Stream |
| **tiny_voca** (C)<br>Nazeem [@n4ze3m](https://github.com/n4ze3m) | TTS | en | [tiny-voca](docs/models/tiny_voca.md) | GGUF FP32 |
| **vibevoice** | TTS, Dialogue | en, zh | [VibeVoice-1.5B](docs/tts.md#vibevoice)<br>VibeVoice-7B | GGUF 16/Q8, Stream, LoRA |
| **vieneu_v3_turbo** (C)<br>Bảo [@pnnbao97](https://github.com/pnnbao97)<br>[@phuocnguyen90](https://github.com/phuocnguyen90) | TTS, Clone | vi, en | [VieNeu-TTS v3 Turbo](docs/models/vieneu_v3_turbo.md) | GGUF BF16/Q8, Stream |
| **voxcpm1** (C)<br>[@jasonchen31](https://github.com/jasonchen31) | TTS, Clone | zh, en, ja, ko | [VoxCPM1](docs/models/voxcpm1.md) | GGUF Q8, Stream, LoRA |
| **voxcpm2** | TTS, Clone, Design, Ctrl | ar, da, de, el, en, es, fi, fr, he, hi, id, it, ja, km, ko, lo, ms, my, nl, no, pl, pt, ru, sv, sw, th, tl, tr, vi, zh | [VoxCPM2-2B](docs/tts.md#voxcpm2)<br>VocalRender-Pro | GGUF 16/Q8, Stream, LoRA |
| **voxmel_tts** | TTS, Clone | en, zh | [VoxMel 0.6B](docs/models/voxmel_tts.md) | GGUF F16/Q8 |
| **voxtral_tts** | TTS | en, fr, es, de, it, pt, nl, ar, hi | [Voxtral-4B-TTS-2603](docs/models/voxtral_tts.md) | GGUF BF16/Q8, Stream |
| **voxtream3** (C)<br>Community | TTS, Clone | Text in 12 languages, [multilingual IPA](docs/community_models/voxtream3.md#languages-and-phonemes) | [VoXtream3](docs/community_models/voxtream3.md) | GGUF native/F16/Q8, Stream, Live rate |
| **xtts_v2** (C)<br>[@whoreson](https://github.com/whoreson) | TTS, Clone | en, es, fr, de, it, pt, pl, tr, ru, nl, cs, ar, hu, hi; pre-romanized input for zh-cn, ja, ko | [Coqui XTTS v2](docs/community_models/xtts_v2.md) | GGUF original/Q8_0/Q4_K_M |
| **zipvoice** (C)<br>Community | TTS, Clone | zh, en | [ZipVoice](docs/models/zipvoice.md) | GGUF original/Q8, Stream |
| **zonos2** (C)<br>[@Ryu1845](https://github.com/Ryu1845) | TTS, Clone | en, fr, de, es, it, pt, ja, zh, ko | [ZONOS2](docs/models/zonos2.md) | GGUF Q8_0, Stream |
| **zonos3** (C)<br>[@Ryu1845](https://github.com/Ryu1845) | TTS, Clone | en, fr, de, es, it, pt, ja, zh, ko | [ZONOS3-Mini](docs/models/zonos3.md) | GGUF Q4_0/Q8_0, Stream |
| **zonos3_small** (C)<br>[@Ryu1845](https://github.com/Ryu1845) | TTS, Clone, Ctrl, ASR, Translate | multilingual (100+ speech languages) | [ZONOS3-Small](docs/models/zonos3_small.md) | GGUF Q8_0/Q4_0 experts, Stream |

### Speech Recognition And Analysis

| Family | Task | Lang | Variants | Runtime |
|---|---|---|---|---|
| **ast_audioset** | Classify | language agnostic | [AST AudioSet](docs/models/ast_audioset.md) | GGUF F32 |
| **audio8_asr** (C)<br>[@gqf2008](https://github.com/gqf2008) | ASR | en, zh, yue, ja, ko, fr, de | [Audio8-ASR-0.1B](docs/models/audio8_asr.md) (local conversion) | GGUF F16/Q8, Safetensors |
| **audio_flamingo** | ASR, Audio understanding | en | [Audio Flamingo 3 / Next](docs/models/audio_flamingo.md)<br>Music Flamingo 2601<br>SpotSound | GGUF BF16/Q8/Q4, LoRA |
| **canary_asr** | ASR, Translate | en, de, es, fr | [Canary 180M Flash](docs/models/canary_asr.md) | GGUF F32/Q8 |
| **ced** | Classify | language agnostic | [CED Tiny / Mini / Small / Base](docs/models/ced.md) | GGUF F32 |
| **citrinet_asr** | ASR | en | [Citrinet-256](docs/asr.md#citrinet-asr) | GGUF Q8 |
| **cohere_asr** | ASR | en, fr, de, es, it, pt, nl, pl, el, ar, ja, zh, vi, ko | [Cohere Transcribe 03-2026](docs/models/cohere_asr.md) | GGUF BF16/Q8/Q4_0 |
| **cohere_asr2** | ASR, Align | ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh | [Cohere Transcribe 2.0 / Nano](docs/models/cohere_asr2.md) | GGUF BF16/Q8, Stream |
| **confucius4_r2t2** (C)<br>[@davidxifeng](https://github.com/davidxifeng) | ASR | 30 languages | [Confucius4-R2T2](docs/models/r2t2.md) (1.7B & 0.6B) | Safetensors, GGUF F16/Q8/Q6/Q4/Q3/IQ4, Stream |
| **crisperwhisper** | ASR, Align | 99 language codes | [CrisperWhisper 2.0 Large](docs/models/crisperwhisper.md)<br>[Whisper large-v3-turbo, TheWhisper large-v3-turbo](docs/models/crisperwhisper.md#plain-whisper-checkpoints) | GGUF BF16/Q8/Q4_K, Stream |
| **earshot2_vad** (C)<br>[@Etherll](https://github.com/Etherll) | VAD | lang agnostic | [Earshot 2 VAD](docs/models/earshot2_vad.md) | Bundled, Stream |
| **earshot_vad** (C)<br>[@Etherll](https://github.com/Etherll) | VAD | lang agnostic | [Earshot VAD](docs/models/earshot_vad.md) | Bundled, Stream |
| **edda_asr** (C)<br>Lars Karlslund [@lkarlslund](https://github.com/lkarlslund) | ASR | da | [Edda v0.2 large](docs/models/edda_asr.md) | Safetensors, GGUF 16/Q8, Stream |
| **firered_vad** | VAD | lang agnostic | [FireRed VAD / Stream-VAD](docs/models/firered_vad.md) | GGUF F32/F16/Q8, Stream |
| **fish_atd** (C) | Turn | auto | [Fish Realtime1-Mini ATD](docs/community_models/fish_realtime.md#turn-detection) | GGUF, Stream |
| **fish_realtime** (C) | Audio understanding | auto | [Fish Realtime1-Mini Thinker](docs/community_models/fish_realtime.md#thinker) | GGUF, Stream |
| **fluid_speech** (C)<br>FluidVoice Labs | ASR | auto, bg, cs, da, de, el, en, es, et, fi, fr, hr, hu, it, lt, lv, mt, nl, pl, pt, ro, ru, sk, sl, sv, uk | [Fluid Speech Pro / Clean](docs/models/fluid_speech.md) | GGUF F16/Q8, Stream |
| **fun_asr_nano**<br>[@LauraGPT](https://github.com/LauraGPT) (FunASR team) | ASR | auto, zh, en, ja | [Fun-ASR-Nano-2512](docs/models/fun_asr_nano.md) | GGUF 16/Q8 |
| **gigaam_asr** | ASR | 21 languages with Multilingual-v2 | [GigaAM v3 CTC](docs/models/gigaam_asr.md)<br>GigaAM v3 RNN-T<br>GigaAM v3 E2E CTC<br>GigaAM v3 E2E RNN-T<br>GigaAM Multilingual CTC<br>GigaAM Multilingual Large CTC<br>GigaAM-v4 RNN-T<br>GigaAM Multilingual-v2 RNN-T | GGUF F16/F32, Q8 and Stream for Zapformer |
| **gigaam_vad** (C)<br>[@Ruslan](https://github.com/Ruslan) | VAD | lang agnostic | [GigaAM VAD](docs/models/gigaam_vad.md) | GGUF F32 |
| **granite5asr** (C)<br>[@ampersandru](https://github.com/ampersandru) | ASR | en, fr, de, es, pt, it, ja | [IBM Granite Speech 5.0 470M TurboCTC](docs/models/granite5asr.md) | GGUF Q8, Stream |
| **granite_speech5** (C) | ASR | en, fr, de, es, pt, ja | [IBM Granite Speech 5.0 2B](docs/models/granite_speech5.md) | Safetensors, GGUF orig/Q8 |
| **haas_asr** (C)<br>Third Intelligence | ASR | ja | [Haas-ja-v1.0](docs/models/haas.md) | GGUF F16/Q8, Stream |
| **higgs_audio_stt** | ASR | en | [Higgs Audio v3 STT](docs/models/higgs_audio_stt.md) | GGUF 16/Q8, Stream |
| **hviske_asr** | ASR | da | [Hviske v5.3](docs/asr.md#hviske-asr) | GGUF Q8 |
| **hviske_asr_v6** | ASR | da | [Hviske v6](docs/models/hviske_asr_v6.md) | GGUF BF16 / Q8 |
| **index_echo** | ASR, Translate | zh → en, es, ja | [Index-Echo-S2TT 2B](docs/models/index_echo.md)<br>Index-Echo-S2TT 9B | GGUF original/Q8_0/Q4_K |
| **kroko_asr** (C)<br>Mirek [@mirek190](https://github.com/mirek190) | ASR | de, en, es, fr, it, he, nl, pt, sv, tr | [Kroko Community ASR](docs/models/kroko_asr.md) | Safetensors, GGUF Q8, Stream |
| **lfm_d1_omni** | Classify | multilingual | [d1-Omni-2B](docs/models/lfm_d1_omni.md) | GGUF Q8_0/F16/BF16 |
| **marblenet_vad** | VAD | lang agnostic | [MarbleNet VAD](docs/speech_analysis.md#marblenet-vad) | Bundled |
| **micro_wake_word** | Wake | model dependent | [microWakeWord MixedNet](docs/models/micro_wake_word.md) | GGUF F32, Stream |
| **ming3_audio** | ASR, Understanding, TTS, Clone<br>S2S · Conversation | zh, en | [Ming 3.0 Audio Tiny](docs/models/ming3_audio.md) | GGUF BF16/Q8_0/Q4_K |
| **mms_forced_aligner** (C)<br>[@LysanderdeJong](https://github.com/LysanderdeJong) | Align | nl (nld), en (eng); pre-romanized Latin | [MMS-300M-1130 Forced Aligner](docs/models/mms_forced_aligner.md) | Safetensors, GGUF 16/Q8 |
| **moonshine_asr** | ASR | en | [Moonshine Streaming Tiny/Small/Medium](docs/models/moonshine_asr.md) | GGUF Q8, Stream |
| **moss_transcribe_diarize** | ASR | auto, 50+ languages | [MOSS-Transcribe-Diarize](docs/models/moss_transcribe_diarize.md) | GGUF BF16/Q8/Q4_K, Stream |
| **nemo_conformer_ctc** (C)<br>[@tarelerulz](https://github.com/tarelerulz) | ASR | en | [NeMo Conformer-CTC Small](docs/models/nemo_conformer_ctc.md) | GGUF F32 (local conversion) |
| **nemotron_3_diar** | Diar | multilingual | [Nemotron 3 Diarization](docs/models/nemotron_3_diar.md) | GGUF BF16/Q8, Batch, Stream |
| **nemotron_asr** | ASR | 100+ ASR prompt codes incl. auto | [Nemotron 3.5 ASR Streaming 0.6B](docs/asr.md#nemotron-asr) | GGUF 16/Q8, Stream |
| **nemotron_transcribe** (C)<br>[@JarodMica](https://github.com/JarodMica) | ASR, translation, audio Q&A | auto | [NVIDIA Nemotron 3.5 Transcribe 30B-A4B](docs/models/nemotron_transcribe.md) | [IQ4_NL / Q4_K / Q3_K / Q2_K experts](https://huggingface.co/Jmica/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-GGUF) |
| **niagara_asr** | ASR | en | [Niagara 19M Batch English](docs/asr.md#niagara-asr)<br>Niagara 38M Batch English | GGUF F32 |
| **open_wake_word** | Wake | en | [OpenWakeWord Alexa](docs/models/open_wake_word.md) | GGUF F32, Stream |
| **owsm** | ASR, Translate | 151 language codes | [OWSM v4 Base 102M](docs/models/owsm.md)<br>OWSM v4 Small 370M<br>OWSM v4 Medium 1B | GGUF F32 / Q8_0 / Q4_K (Small, Medium), Stream |
| **owsm_ctc** | ASR, Translate | 151 language codes | [OWSM-CTC v4 1B](docs/models/owsm_ctc.md) | GGUF F32 / Q8_0, Stream |
| **parakeet_tdt** (C)<br>[@dleiferives](https://github.com/dleiferives) | ASR | auto, bg, cs, da, de, el, en, es, et, fi, fr, hr, hu, it, lt, lv, mt, nl, pl, pt, ro, ru, sk, sl, sv, uk | [Parakeet-TDT 0.6B v3 / Orukeet r3 / Parakeet Ultra](docs/models/parakeet_tdt.md) | GGUF F32/16/Q8, Stream |
| **phonon2_asr** (C)<br>Mirek [@mirek190](https://github.com/mirek190) | ASR | en | [Phonon-2](docs/models/phonon2_asr.md) | GGUF F32/16/BF16/Q8, Stream |
| **pulsevad** | VAD | lang agnostic | [PulseVAD 2.1K Student / 81K Teacher](docs/models/pulsevad.md) | GGUF F32 |
| **qwen3_asr** | ASR | zh, en, yue, ar, de, fr, es, pt, id, it, ko, ru, th, vi, ja, tr, hi, ms, nl, sv, da, fi, pl, cs, fil, fa, el, ro, hu, mk | [Qwen3-ASR 0.6B / 1.7B](docs/models/qwen3_asr.md)<br>QwenCleo-ASR (Egyptian Arabic)<br>Fourier 2B (English) | GGUF 16/Q8, Safetensors, Stream, LoRA |
| **qwen3_forced_aligner** | Align | zh, yue, en, de, es, fr, it, pt, ru, ko, ja | [Qwen3-ForcedAligner-0.6B](docs/models/qwen3_forced_aligner.md) | GGUF 16/Q8 |
| **qwen_audio_jev** | Classify, Audio understanding | multilingual | [Qwen-Audio-Jev Tiny](docs/models/qwen_audio_jev.md) | [GGUF](https://huggingface.co/audio-cpp/Audio-Decision/tree/main/qwen-audio-jev), Safetensors, Stream |
| **redimnet** (C)<br>[@skammer](https://github.com/skammer) | Spk | lang agnostic | [ReDimNet2+ LMFT](docs/models/speaker_encoders.md) | GGUF F32, 192D |
| **samsone** | Audio understanding | en | [SAMSONE 99M](docs/models/samsone.md)<br>SAMSONE 134M<br>SAMSONE 356M | GGUF BF16/Q8 |
| **sense_asr** (C)<br>Jason Chen [@jasonchen31](https://github.com/jasonchen31)<br>[@LauraGPT](https://github.com/LauraGPT) / FunASR | ASR | auto, zh, en, yue, ja, ko, pt, ru, es, it, fr, de, nl, pl, tr, ar, hi, vi, th, id, ms, fa, nospeech | [SenseVoice-Small](docs/models/sense_asr.md) | GGUF Q8, Stream |
| **sherpa_kws** | Wake | model dependent | [sherpa-onnx Zipformer](docs/models/sherpa_kws.md) | GGUF F32, Stream |
| **silero_vad** | VAD | lang agnostic | [Silero VAD](docs/speech_analysis.md#silero-vad) | Bundled, Stream |
| **smart_turn** | Turn | auto | [Smart Turn v3.2](docs/models/smart_turn.md) | GGUF F32 |
| **sortformer_diar** | Diar | en | [Sortformer-4spk-v1](docs/speech_analysis.md#sortformer-diarization) | - |
| **sortformer_diar_v2** (C)<br>[@LysanderdeJong](https://github.com/LysanderdeJong) | Diar | multilingual | [Sortformer v2.1](docs/models/sortformer_diar_v2.md) (local conversion) | GGUF F32/mixed F16, Stream |
| **tinyasr** (C)<br>[@Ruslan](https://github.com/Ruslan) | ASR | 23 languages | [TinyASR](docs/models/tinyasr.md) (GPL weights, distributed separately) | GGUF Q4/Q8/F16/F32 |
| **underdog_bark3** (C)<br>Mirek [@mirek190](https://github.com/mirek190) | ASR | en | [Underdog Bark 3 Standard/Plus/Pro](docs/models/underdog_bark3.md) | GGUF F32/16/BF16/Q8, Stream |
| **vibeasr** (C)<br>[@XsquirrelC](https://github.com/XsquirrelC) / VibeASR | ASR | en | [VibeASR](docs/models/vibeasr.md) (CPU only) | GGUF I8_S + I2_S |
| **vibevoice_asr** | ASR | auto | [VibeVoice ASR](docs/models/vibevoice_asr.md) | GGUF 16/Q8 |
| **vibevoice_asr_streaming** | ASR | en, zh, es, pt, de, ja, ko, fr, ru, it | [VibeVoice ASR Streaming 7B / 1.5B](docs/models/vibevoice_asr.md#vibevoice-asr-streaming-7b) | GGUF BF16/Q8/Q4, Stream |
| **voxtral_realtime** | ASR | auto | [Voxtral-Mini-4B-Realtime-2602](docs/models/voxtral_realtime.md) | GGUF 16/Q8/Q4, Stream |
| **wespeaker** (C)<br>[@skammer](https://github.com/skammer) | Spk | lang agnostic | [WeSpeaker ResNet34-LM](docs/models/speaker_encoders.md) | GGUF F32, 256D |
| **whistle_asr** (C)<br>[@bumpyclock](https://github.com/bumpyclock) | ASR | en, de, fr, es, it, nl, pl | [Whistle ASR](docs/models/whistle_asr.md) | GGUF F32, Safetensors F32 |

### Audio Conversion And Processing

| Family | Task | Lang | Variants | Runtime |
|---|---|---|---|---|
| **apollo** | S2S · Music restoration | lang agnostic | [Apollo](docs/models/apollo.md) | GGUF F32 |
| **audiosr** | S2S · Super-resolution | lang agnostic | [AudioSR Basic](docs/models/audiosr.md) | GGUF F32 |
| **beat_this** (C) | MIDI · Beat tracking | music | [Beat This! final0 / small0](docs/models/beat_this.md) | GGUF F32 |
| **bs_roformer**<br>[@mirek190](https://github.com/mirek190) | Sep | lang agnostic | [BS-RoFormer ep368 / SW six-stem](docs/audio_tools.md#bs-roformer) | GGUF Q8; F32 (SW) |
| **builtin_audio_utils** | S2S · Denoising / Enhancement | lang agnostic | [RNNoise](docs/audio_tools.md#built-in-audio-utilities)<br>DeepFilterNet2<br>ZipEnhancer<br>GTCRN Streaming<br>GTCRN DNS3<br>GTCRN VCTK<br>FlashSR | Safetensors |
| **controlfoley** | SFX | auto | [ControlFoley](docs/models/controlfoley.md) | GGUF F32/Q8 |
| **dbs** | Sep · Cinematic soundtrack separation | lang agnostic | [DBS](docs/models/dbs.md) | GGUF F32 |
| **deformer** (C)<br>[@ChuxiJ](https://github.com/ChuxiJ) | Sep · 12-stem music separation | lang agnostic | [DeFormer-M / DeFormer-S](docs/models/deformer.md) | GGUF F32 |
| **dettato** (C) | MIDI | music | [Dettato · Experimental](docs/models/dettato.md) | GGUF F16 |
| **dialogue_sidon2** | Sep · Dialogue restoration | lang agnostic | [DialogueSidon2](docs/models/dialogue_sidon2.md) | GGUF F16 / Q8_0 |
| **gigaedge_enhance** (C) | S2S · Speech enhancement | lang agnostic | [GigaEdge Enhance quality48 / hybrid48 / fast8](docs/models/gigaedge_enhance.md) | GGUF F32, RKNN (quality48), Stream, experimental |
| **htdemucs** | Sep | lang agnostic | [HTDemucs](docs/audio_tools.md#htdemucs)<br>HTDemucs_ft | GGUF 16/Q8 |
| **htdemucs_6stems** | Sep | lang agnostic | [HTDemucs 6-stem](docs/audio_tools.md#htdemucs-6-stem) | GGUF 16/Q8 |
| **meanvc2** | VC | lang agnostic | [MeanVC2 120 ms / 40 ms](docs/models/meanvc2.md) | GGUF F32/Q4, Stream |
| **mel_band_roformer** | Sep | lang agnostic | [Mel-Band RoFormer](docs/audio_tools.md#mel-band-roformer) | GGUF 16/Q8 |
| **miocodec** | Codec, VC | lang agnostic | [MioCodec v2](docs/audio_tools.md#miocodec) | GGUF 16/Q8 |
| **mossformer2** | Sep, S2S · Enhancement / Super-resolution | lang agnostic | [MossFormer2 SS 16K / SE 48K / SR 48K](docs/models/mossformer2.md) | GGUF F32/F16 |
| **mt_sidon** (C)<br>[@skammer](https://github.com/skammer) | Sep · Multi-speaker restoration · Experimental | lang agnostic | [MT-Sidon](docs/models/mt_sidon.md) | GGUF Q8_0 |
| **muscriptor** | MIDI | music | [MuScriptor Small/Medium/Large](docs/models/muscriptor.md) | GGUF F32, Stream |
| **overtone** (C) | S2S · Bandwidth extension | lang agnostic | [Overtone base / small](docs/models/overtone.md) | GGUF F16 |
| **realtime_reuse** (C) | S2S · Speech enhancement | lang agnostic | [Real-time RE-USE](docs/models/realtime_reuse.md) | GGUF F32, Stream |
| **reuse** (C) | S2S · Speech restoration | lang agnostic | [RE-USE](docs/models/reuse.md) | GGUF F32/F16/Q8_0 |
| **rosvot** | MIDI | music | [ROSVOT singing transcription](docs/models/rosvot.md) | GGUF F32 |
| **rvc** | VC | lang agnostic | [RVC v1 / v2](docs/audio_tools.md#rvc) | GGUF 16 |
| **sam_audio** | S2S · Sound separation | lang agnostic | [SAM Audio Small](docs/models/sam_audio.md)<br>SAM Audio Base<br>SAM Audio Large | GGUF F32/BF16/Q8 |
| **seed_vc** | VC | lang agnostic | [SeedVC XLS-R + HiFT](docs/models/seed_vc.md)<br>SeedVC Whisper-small + BigVGAN | GGUF 16/Q8 |
| **sheetsage2** | MIDI | music | [SheetSage2](docs/audio_tools.md#sheetsage2) | GGUF orig |
| **sidon** | S2S · Speech restoration | lang agnostic | [Sidon v0.1](docs/models/sidon.md) | GGUF F32 |
| **tf_gridnet** | Sep | lang agnostic | [TF-GridNet WSJ0-2mix](docs/models/tf_gridnet.md) | GGUF F32 |
| **tone_color_vc** | VC | lang agnostic | [Tone Color VC](docs/models/tone_color_vc.md) | GGUF F32/F16 |
| **universr** | S2S · Super-resolution | lang agnostic | [UniverSR Audio / Speech](docs/models/universr.md) | GGUF F32 |
| **voice_isolator** (C)<br>[@Etherll](https://github.com/Etherll) | S2S · Voice isolation | lang agnostic | [Voice Isolator v1 offline / realtime](docs/models/voice_isolator.md) | GGUF F32, Stream |

### Music, Media, And Editing

| Family | Task | Lang | Variants | Runtime |
|---|---|---|---|---|
| **ace_music** | Music | multilingual | [ACE Music V1 Flash](docs/models/ace_music.md) | GGUF F16/Q8_0/Q4_0, Stream, LoRA |
| **ace_step** | Music, Edit | 50+ langs | [ACE-Step 1.5 Turbo](docs/models/ace_step.md)<br>ACE-Step 1.5 Base<br>ACE-Step 1.5 XL Turbo<br>ACE-Step 1.5 XL SFT | GGUF 16/Q8, LoRA |
| **ditto** (C) | Talking portrait | lang agnostic | [DITTO](docs/models/ditto.md) | GGUF F16 / Q8, Stream |
| **foundation_1** | Music, instrument samples | en | [Foundation-1](docs/models/foundation_1.md) | GGUF F16/Q8, Experimental |
| **groovamusic** | Music | auto | [GroovaMusic Producer](docs/models/groovamusic.md) | [GGUF F16/Q8_0/Q4_K](https://huggingface.co/audio-cpp/GroovaMusic-GGUF), non-commercial academic research only |
| **heartmula** | Music | zh, en, ja, ko, es | [HeartMuLa-oss-3B](docs/music_generation.md#heartmula) | GGUF 16/Q8 |
| **latentsync** (C) | Video lip sync | lang agnostic | [LatentSync 1.6](docs/models/latentsync.md) | GGUF F32/F16/Q8, experimental |
| **liveavatar** (C) | Audio-to-video | auto | [LiveAvatar](docs/models/liveavatar.md) | GGUF NVFP4, Stream |
| **magenta_realtime_2** | Music | music | [Magenta RealTime 2 Small / Base](docs/models/magenta_realtime_2.md) | GGUF F16/Q8_0, Stream |
| **magenta_realtime_3** | Music accompaniment | music | [Magenta RealTime 3 Base](docs/models/magenta_realtime_3.md) | GGUF F16/Q8_0, Stream |
| **midashenglm_gen** | Music, SFX | auto | [MiDashengLM-Gen](docs/models/midashenglm_gen.md) | GGUF F32/Q8 |
| **minimax_h3** (C) | Video, Music, TTS/Dialogue | auto | [MiniMax-H3](docs/models/minimax_h3.md) | GGUF Q4/INT8 |
| **minimax_music3** (C)<br>[@0xShug0](https://github.com/0xShug0)<br>[@JoeMattie](https://github.com/JoeMattie) | Music | auto | [MiniMax Music 3](docs/models/minimax_music3.md) | GGUF BF16/Q4/Q8 |
| **moss_soundeffect** | SFX | en, zh | [MOSS-SoundEffect v2](docs/models/moss_soundeffect.md) | GGUF BF16/Q8 |
| **mulacover** | Music | multilingual | [MuLaCover](docs/models/mulacover.md) | GGUF 16/Q8 |
| **musicgen** (C) | Music | en | [MusicGen Small](docs/models/musicgen.md) | GGUF F16/Q8_0/Q4_K |
| **soulx_flashhead** | Audio-to-video | lang agnostic | [SoulX-FlashHead Lite](docs/models/soulx_flashhead.md) | GGUF Q8/BF16, Stream |
| **soulx_singer** | Singing synthesis / voice conversion | zh, en, yue; SVC lang agnostic | [SoulX-Singer SVS/SVC](docs/models/soulx_singer.md) | GGUF F16/Q8 |
| **stable_audio** | Music, SFX, Edit | en | [Stable Audio 3 Small Music](docs/models/stable_audio.md)<br>Stable Audio 3 Small SFX<br>Stable Audio 3 Medium | GGUF 16/Q8 |
| **talkinghead** (C) | Audio-to-video | lang agnostic | [TalkingHead Realtime / Full](docs/models/talkinghead.md) | GGUF F32/F16, Stream |
| **vevo2** | TTS, Music, VC, Edit | en, zh | [Vevo2](docs/models/vevo2.md) | GGUF original/F16/Q8 |
| **yingmusic_singer_plus** | Singing, lyric replacement | zh, en | [YingMusic-Singer-Plus](docs/models/yingmusic_singer_plus.md) | GGUF F16/Q8 |
| **yue2** | Music | en | [YuE2-3B](docs/models/yue2.md) | GGUF BF16/Q8/Q4, LoRA |

## Prebuilt Binaries

Official packages for every release are attached to the [Releases page](https://github.com/0xShug0/audio.cpp/releases):

| Platform | Backends |
|---|---|
| Windows x64 | CPU, Vulkan, CUDA (12.4 / 13.3), HIP/ROCm (test) |
| Ubuntu x64 | CPU, Vulkan, HIP/ROCm (test) |
| macOS arm64 | Metal |
| macOS x64 | CPU |

The Windows CUDA packages ship the CUDA runtime in a separate `cudart` archive. Extract it next to the binaries so the CUDA backend can load `ggml-cuda.dll` and the CUDA runtime DLLs (`cudart`, cuBLAS, cuFFT).

- **HIP/ROCm (AMD GPUs):** Official Windows and Ubuntu **test builds** are available on the [Releases page](https://github.com/0xShug0/audio.cpp/releases). GPU compatibility and model coverage are still being validated; please report issues with your GPU, driver version, and reproduction command.
- **Older community Windows HIP packages:** [@IIIIIllllIIIIIlllll's fork Releases](https://github.com/IIIIIllllIIIIIlllll/audio.cpp/releases) provides v0.9.0 packages with the ROCm runtime bundled, in ROCm 6.4 and 7.1 tracks. See [docs/build/windows-hip-distribution.md](docs/build/windows-hip-distribution.md) for packaging details.


### Homebrew Install

On macOS, audio.cpp can be installed from the Homebrew tap:

```bash
brew tap 0xShug0/audio-cpp
brew trust 0xShug0/audio-cpp
brew install audio-cpp
```

## WebUI
![Maintained by contributors](https://img.shields.io/badge/maintained%20by-contributors-brightgreen)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/0xShug0/audio.cpp/blob/main/Notebooks/colab_audio_cpp.ipynb)

`audiocpp_server` includes an embedded SvelteKit/TypeScript WebUI for running local TTS, cloning, ASR,
generation, conversion, separation, VAD, diarization, and alignment workflows. The production UI is compiled
into the server binary, so using it requires neither Python nor separate frontend files:

```bash
audiocpp_server --ui --ui-management --backend cuda
```

Open `http://127.0.0.1:8080`. `--ui-management` enables catalog browsing, downloads, temporary
uploads, and dynamic model switching, so this is the easiest way to try audio.cpp without writing a
server config first. For a locked-down config-driven instance, start with `--ui` and a server config
instead; in that mode the UI only offers models declared by the config unless management is enabled.

For Docker UI downloads, mount a writable models directory at `/app/models` and
use `--ui-management`. See [docker.md](docs/docker.md#native-webui).

The native UI also provides background model downloads, long-text split-and-merge synthesis,
a browser-local saved voice library, microphone recording, and near-live ASR input. Normal managed
browser downloads use the native C++ package manager and require no Python. Legacy checkpoint
conversion remains available separately through the deprecated Python manager. See
[webui/README.md](webui/README.md) for launch commands and frontend instructions.


## Docker

Docker CUDA and CPU images are available for both CLI and server use. See [docker.md](docs/docker.md) for
available images, build commands and working Docker examples.

## Model Manager and GGUF Downloads

Download packages from the WebUI's **Models** tab or use a command-line manager.
`model_specs/*.json` declares each package's source, precision and complete file set.

Native builds with `-DAUDIOCPP_BUILD_NATIVE_MODEL_MANAGER=ON` provide
`audiocpp_model_manager`, which shares the C++ downloader used by the managed WebUI
and requires no Python. Select an exact package ID from `list`:

```bash
audiocpp_model_manager list
audiocpp_model_manager install qwen3_asr_0_6b_q8_0 --models-root models
```

From the source checkout, Python 3 users can alternatively run:

```bash
python3 tools/model_manager_v2.py install qwen3_asr_0_6b_q8_0 --models-root models
```

Python v2 also supports family defaults and precision filters. Check the install
root: CLI `models` is relative to the working directory, while the server's default
is beside its executable. Use the same explicit folder to share downloads.
The separate `tools/model_manager_deprecated.py` is only for legacy conversions.

GGUF downloads:

- Official model packages: [audio-cpp on Hugging Face](https://huggingface.co/audio-cpp)
- Community-hosted model packages: see the individual model guides linked in the supported model tables for repositories and download instructions.

See the [Model Manager guide](docs/model_manager.md) for model-manager usage and
package notes.



## Build yourself

The commands below enable deployment builds so CLI/server binaries include the
model-spec catalog for standalone loading and legacy GGUF contracts. This avoids
depending on the working directory to locate those specs. It does not rewrite
metadata already embedded in a GGUF.

| OS | Requirements |
|---|---|
| Linux | GCC 13 or newer, CMake, plus the backend toolchain for the build you want: NVIDIA CUDA Toolkit for CUDA, Vulkan SDK for Vulkan, ROCm for HIP |
| Windows | Visual Studio Build Tools 2022 or newer with C++ desktop workload, MSVC x64 compiler, Windows SDK, CMake, Ninja, MSVC OpenMP components; official NVIDIA CUDA Toolkit for CUDA builds, Vulkan SDK for Vulkan builds, AMD HIP SDK for HIP builds |
| macOS | Xcode or Xcode Command Line Tools, plus CMake. Metal builds also require the Metal compiler available through `xcrun` |

<a id="composite-builds"></a>
<details>
<summary><strong>Composite Builds</strong></summary>

Composite builds let you compile only the model families you need. `full` is the default and is what release/Docker builds should use. `custom` registers only the requested loaders while still linking required internal dependencies; `core` builds the runtime without the optional model-family set.

The helper scripts expose this as `--model-set` and `--models` on Linux/macOS, and `-ModelSet` and `-Models` on Windows:

```bash
scripts/build_linux.sh --deployment-build --backend cuda --model-set custom --models qwen3_tts,pocket_tts,qwen3_asr --target audiocpp_cli
```

Direct CMake builds use the same underlying variables:

```bash
cmake -S . -B build/debug -DCMAKE_BUILD_TYPE=Debug -DAUDIOCPP_MODEL_SET=custom -DAUDIOCPP_MODELS=qwen3_tts,pocket_tts,qwen3_asr -DAUDIOCPP_DEPLOYMENT_BUILD=ON
cmake --build build/debug --target audiocpp_cli -j 8
```

</details>

<a id="linux-build"></a>
<details>
<summary><strong>Linux Build</strong></summary>

Use the Linux helper script for CPU, CUDA, Vulkan, or HIP builds:

```bash
scripts/build_linux.sh --deployment-build --backend cuda --target audiocpp_cli --target audiocpp_server
scripts/build_linux.sh --deployment-build --backend vulkan --target audiocpp_cli --target audiocpp_server
scripts/build_linux.sh --deployment-build --backend hip --target audiocpp_cli --target audiocpp_server
scripts/build_linux.sh --deployment-build --backend cpu --target audiocpp_cli --target audiocpp_server
```

The script writes to aligned build directories such as `build/linux-cuda-release`, `build/linux-vulkan-release`, `build/linux-hip-release`, and `build/linux-cpu-release`.

Without `--cuda-arch`, CUDA builds use the portable arch list (works on many
GPUs, slower to build). For a faster build targeting only the local GPU, pass
`--cuda-arch native` (CMake >= 3.24; on older CMake this falls back to the
portable list) or an explicit arch list:

```bash
scripts/build_linux.sh --deployment-build --backend cuda --cuda-arch native --target audiocpp_cli --target audiocpp_server
scripts/build_linux.sh --deployment-build --backend cuda --cuda-arch "86;89" --target audiocpp_cli --target audiocpp_server
```

Nothing caches compiler output by default. `--ccache` wires ccache up as the
compiler launcher, which leaves a cold build about as slow as it already is and
makes a rebuild roughly 14x faster. A `CMAKE_<LANG>_COMPILER_LAUNCHER` already
set in the environment is left alone.

```bash
scripts/build_linux.sh --deployment-build --backend cuda --cuda-arch native --ccache --target audiocpp_cli
```

Composite examples:

```bash
scripts/build_linux.sh --deployment-build --backend cuda --model-set full --target audiocpp_cli
scripts/build_linux.sh --deployment-build --backend cuda --model-set custom --models qwen3_tts,pocket_tts,qwen3_asr --target audiocpp_cli
scripts/build_linux.sh --deployment-build --backend cpu --model-set core --target audiocpp_cli
```

For portable CPU kernels on machines where native ISA flags are not suitable:

```bash
scripts/build_linux.sh --deployment-build --backend cuda --native-cpu OFF --target audiocpp_cli --target audiocpp_server
```

For native WebUI model downloads, enable the native model manager:

```bash
scripts/build_linux.sh --deployment-build --backend cuda --native-model-manager --target audiocpp_server
```

For direct CMake commands, see [docs/build/linux.md](docs/build/linux.md).
For the opt-in Rockchip NPU (RKNN) decoder path, see
[docs/build/rockchip-npu.md](docs/build/rockchip-npu.md).

</details>

<a id="windows-build"></a>
<details>
<summary><strong>Windows Build</strong></summary>

Use the Windows PowerShell build script:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\build_windows.ps1 -DeploymentBuild
```

Common presets:

If PowerShell says that running scripts is disabled, run a preset through `powershell.exe -NoProfile -ExecutionPolicy Bypass -File`, as in the command above.

```powershell
.\scripts\build_windows.ps1 -Preset windows-cuda-release -Target audiocpp_cli -DeploymentBuild
.\scripts\build_windows.ps1 -Preset windows-vulkan-release -Target audiocpp_cli -DeploymentBuild
.\scripts\build_windows.ps1 -Preset windows-cpu-release -Target audiocpp_cli -DeploymentBuild
.\scripts\build_windows.ps1 -Target audiocpp_server -Jobs 16 -DeploymentBuild
.\scripts\build_windows.ps1 -Preset windows-cuda-release -ModelSet custom -Models "qwen3_tts,pocket_tts,qwen3_asr" -Target audiocpp_cli -DeploymentBuild
```

From `cmd.exe`, use the wrapper:

```bat
scripts\build_windows.cmd -DeploymentBuild
```

For native WebUI model downloads, enable the native model manager:

```powershell
.\scripts\build_windows.ps1 -NativeModelManager -Target audiocpp_server -DeploymentBuild
```

For requirements, CPU profiles, CUDA packaging, and release zips, see [docs/build/windows.md](docs/build/windows.md).

</details>

<a id="macosmetal-build"></a>
<a id="macos-cpu-build"></a>
<a id="metal-build"></a>
<details>
<summary><strong>macOS/Metal Build</strong></summary>

#### CPU-only Build

Apple builds enable Metal by default. To build a CPU-only binary, disable Metal explicitly:

```bash
cmake -S . -B build/macos-cpu-release -DAUDIOCPP_DEPLOYMENT_BUILD=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DENGINE_ENABLE_CUDA=OFF \
  -DENGINE_ENABLE_VULKAN=OFF \
  -DENGINE_ENABLE_METAL=OFF \
  -DENGINE_ENABLE_OPENMP=OFF \
  -DGGML_OPENMP=OFF
cmake --build build/macos-cpu-release \
  --parallel "$(sysctl -n hw.logicalcpu)" \
  --target audiocpp_cli audiocpp_server audiocpp_gguf
```

Confirm that the resulting CLI sees the host CPU backend:

```bash
build/macos-cpu-release/bin/audiocpp_cli --list-devices
```

#### Metal Build

On macOS, use the Metal helper script to build against ggml's Metal backend:

```bash
scripts/build_metal.sh --deployment-build --target audiocpp_cli
```

The script configures `build/macos-metal-release` by default, enables `ENGINE_ENABLE_METAL=ON`, disables CUDA and Vulkan, embeds the Metal shader library, and builds static libraries plus the requested target.

Useful variants:

```bash
scripts/build_metal.sh --deployment-build --target audiocpp_server
scripts/build_metal.sh --deployment-build --build-type Release --archs arm64 --target audiocpp_cli
scripts/build_metal.sh --deployment-build --model-set custom --models qwen3_tts,pocket_tts --target audiocpp_cli
scripts/build_metal.sh --deployment-build --with-tests --target audio_dsp_test
scripts/build_metal.sh --deployment-build --openmp auto --target audiocpp_cli
scripts/build_metal.sh --deployment-build --native-cpu OFF --target audiocpp_cli
```

The built CLI is written to:

```bash
build/macos-metal-release/bin/audiocpp_cli
```

</details>

<a id="hiprocm-build"></a>
<details>
<summary><strong>HIP/ROCm Build</strong></summary>

On Linux and Windows, HIP builds compile ggml's CUDA backend sources as HIP code for AMD GPUs. `ENGINE_ENABLE_HIP` and `ENGINE_ENABLE_CUDA` are mutually exclusive — configure with exactly one of them.

Linux (the helper script auto-detects ROCm via `ROCM_PATH`/`HIP_PATH`/hipconfig and local GPU targets via `amdgpu-arch`, falling back to `rocminfo`; pass `--gpu-targets` to build for other architectures, or when no AMD GPU is visible, e.g. in a VM or container):

```bash
scripts/build_linux.sh --deployment-build --backend hip --target audiocpp_cli --target audiocpp_server
scripts/build_linux.sh --deployment-build --backend hip --gpu-targets "gfx1100;gfx1103" --target audiocpp_cli
```

Direct CMake:

```bash
cmake -S . -B build_hip -DAUDIOCPP_DEPLOYMENT_BUILD=ON \
  -DENGINE_ENABLE_HIP=ON \
  -DGPU_TARGETS=gfx1151 \
  -DCMAKE_C_COMPILER="$(hipconfig -l)/clang" \
  -DCMAKE_CXX_COMPILER="$(hipconfig -l)/clang++" \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build_hip -j$(nproc)
```

Windows (the helper script auto-detects ROCm, GPU targets, cmake, and ninja):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build_windows_hip.ps1 -DeploymentBuild
```

Run with `--backend hip` (`rocm` is accepted as an alias). For GPU target selection, hipBLASLt GEMM notes, iGPU tuning, and known limitations, see [docs/build/HIP.md](docs/build/HIP.md).

</details>

<a id="webgpu-build"></a>
<details>
<summary><strong>WebGPU Build</strong></summary>

Native WebGPU builds use Dawn. Enable the backend explicitly and point CMake to the directory containing `DawnConfig.cmake`:

```bash
cmake -S . -B build/debug -DAUDIOCPP_DEPLOYMENT_BUILD=ON \
  -DCMAKE_BUILD_TYPE=Debug \
  -DENGINE_ENABLE_WEBGPU=ON \
  -DDawn_DIR=/path/to/dawn/lib/cmake/Dawn
cmake --build build/debug --target audiocpp_cli -j 8
```

Run with `--backend webgpu`. Browser builds use Emscripten to run the C++ CLI and load GGUF models inside a Web Worker, with playable/downloadable outputs. They require a browser with WebGPU, `shader-f16`, and JSPI support.

For native and browser build commands, WASM32/WASM64 memory limits, and Kokoro/eSpeak setup, see [docs/build/webgpu.md](docs/build/webgpu.md).

</details>

<a id="sycl-build"></a>
<details>
<summary><strong>SYCL Build (Intel GPUs)</strong></summary>

SYCL builds use the Intel oneAPI DPC++ compiler. Load the oneAPI environment, then enable the backend:

```bash
source /opt/intel/oneapi/setvars.sh
cmake -S . -B build/sycl -G Ninja -DAUDIOCPP_DEPLOYMENT_BUILD=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
  -DENGINE_ENABLE_SYCL=ON
cmake --build build/sycl --target audiocpp_cli -j 8
```

Run with `--backend sycl`. For requirements and device selection, see [docs/build/sycl.md](docs/build/sycl.md).

</details>

<a id="nix-nixos-build"></a>
<details>
<summary><strong>Nix / NixOS Build</strong></summary>

For Nix and NixOS builds, see the [build guide](docs/build/nixos.md).

</details>

<a id="server-frontend-modules"></a>
<details>
<summary><strong>Server Frontend Modules</strong></summary>

Optional server adapters are built from the `external/audio.cpp-server-frontends`
submodule. They are separate from the embedded WebUI. From the repository root,
fetch the package (using HTTPS here so no GitHub SSH key is required):

```bash
git -c 'url.https://github.com/.insteadOf=git@github.com:' submodule update --init external/audio.cpp-server-frontends
```

For example, build a server with audio decoding and MP3 encoding adapters:

```bash
cmake -S . -B build/debug -DAUDIOCPP_DEPLOYMENT_BUILD=ON \
  -DCMAKE_BUILD_TYPE=Debug \
  -DAUDIOCPP_BUILD_SERVER_FRONTENDS=ON \
  -DAUDIOCPP_SERVER_FRONTENDS_DIR=external/audio.cpp-server-frontends \
  -DAUDIOCPP_SERVER_FRONTEND_MODULES="audio_decode;mp3_encode"
cmake --build build/debug --target audiocpp_server --parallel 8
```

The example uses the default backend settings of a fresh build directory; add
the backend flags from the platform build instructions when needed. Module-specific
dependencies and available adapters are documented in the
[frontend package](https://github.com/0xShug0/audio.cpp-server-frontends).
See the [server guide](app/server/README.md) for configuration and usage.

</details>

<a id="build-options"></a>
<details>
<summary><strong>Build Options</strong></summary>

| Option | Meaning | Default |
|---|---|---|
| `ENGINE_ENABLE_CUDA` | Enable the ggml CUDA backend. Required for `--backend cuda`. | `OFF` |
| `ENGINE_ENABLE_HIP` | Enable the ggml HIP backend (AMD GPUs). Required for `--backend hip`; mutually exclusive with `ENGINE_ENABLE_CUDA`. | `OFF` |
| `ENGINE_ENABLE_VULKAN` | Enable the ggml Vulkan backend. Required for `--backend vulkan`. | `OFF` |
| `ENGINE_ENABLE_METAL` | Enable the ggml Metal backend. Required for `--backend metal`. | `OFF` on most platforms, `ON` on Apple |
| `ENGINE_ENABLE_SYCL` | Enable the ggml SYCL backend (Intel GPUs, oneAPI DPC++ compiler). Required for `--backend sycl`. | `OFF` |
| `ENGINE_ENABLE_LLAMAFILE` | Enable llamafile SGEMM support in ggml CPU builds. | `ON` |
| `ENGINE_ENABLE_CUDA_GRAPHS` | Enable ggml CUDA graphs support when CUDA is enabled. | `ON` |
| `ENGINE_ENABLE_NATIVE_CPU` | Build ggml CPU kernels with native host ISA flags such as `-march=native`. Disable this for portable CPU kernels or toolchains that reject generated CPU instructions. | `ON` |
| `ENGINE_ENABLE_OPENMP` | Enable OpenMP for host-side parallel work. | `ON` |
| `ENGINE_BUILD_EXAMPLES` | Build example binaries. | `OFF` |
| `AUDIOCPP_BUILD_SERVER_FRONTENDS` | Enable optional in-process server frontend adapters, separate from the embedded WebUI. | `OFF` |
| `AUDIOCPP_SERVER_FRONTEND_MODULES` | Semicolon-separated adapter modules to build. Requires `AUDIOCPP_BUILD_SERVER_FRONTENDS=ON` and an external frontend package. | empty |
| `AUDIOCPP_SERVER_FRONTENDS_DIR` | External frontend package directory containing `server_frontends.cmake`, which registers the requested modules. | empty |
| `ENGINE_BUILD_TESTS` | Build framework unit tests. | `OFF` |
| `ENGINE_BUILD_EXTENDED_TESTS` | Build extended non-model tests and probes, such as server/app/package-manager checks and backend graph tests. | `OFF` |
| `ENGINE_BUILD_MODEL_TESTS` | Build model-specific tests and probes. Other test options do not enable them. | `OFF` |
| `AUDIOCPP_BUILD_NATIVE_MODEL_MANAGER` | Build the standalone native model manager and enable server-side WebUI downloads/install management. This opt-in feature builds the HTTP/TLS dependency. | `OFF` |
| `AUDIOCPP_USE_SYSTEM_OPENSSL` | Use system OpenSSL instead of bundled BoringSSL when native model management is enabled. | `OFF` |
| `AUDIOCPP_DEPLOYMENT_BUILD` | Compile package specs into CLI/server binaries for standalone GGUF and package-spec fallback loading. Script builds expose this as `--deployment-build` on Linux/macOS and `-DeploymentBuild` on Windows. | `OFF` |
| Native model manager script flag | Build scripts expose `AUDIOCPP_BUILD_NATIVE_MODEL_MANAGER` as `--native-model-manager` on Linux/macOS and `-NativeModelManager` on Windows. `--system-openssl` / `-SystemOpenSsl` and `--boringssl-archive` / `-BoringSslArchive` configure its TLS backend. | disabled |
| `AUDIOCPP_MODEL_SET` | Model composite to build: `full`, `core`, or `custom`. Script builds expose this as `--model-set` on Linux/macOS and `-ModelSet` on Windows. | `full` |
| `AUDIOCPP_MODELS` | Comma or semicolon separated model target names when `AUDIOCPP_MODEL_SET=custom`, such as `qwen3_tts,pocket_tts,qwen3_asr`. Script builds expose this as `--models` on Linux/macOS and `-Models` on Windows. | empty |

</details>

## Usage

> [!IMPORTANT]
> Please read your model's documentation: open the [model-docs index](docs/usage.md#model-docs), choose your task category, then find your model. Also read the dedicated [CLI usage guide](docs/usage.md) and [server guide](app/server/README.md). The examples below are quick starts; model requirements, supported options, and setup details vary.

### CLI

The main CLI binary is:

```bash
build/bin/audiocpp_cli
```

High-level command shape:

```bash
audiocpp_cli --task <task> --model <path> --family <family> [--backend <backend>] [--mode <mode>] [options]
```

> **Always specify `--family` for model commands, including model-specific help.** Treat it as required; omission is supported only for backward compatibility. Automatic loader discovery without it can substantially slow startup and `--model ... --help`.

Core selectors:

- `--task vad|asr|diar|sep|gen|tts|clon|vc|s2s|align|vdes|spk|svc|midi|wake|cls|turn`
- `--model <path>`
- `--family <name>` explicitly selects the model family
- `--backend cpu|cuda|vulkan|metal|best`
- `--mode offline|streaming`; streaming is available for models whose docs list streaming support

Common interface options:

- `--load-option key=value` passes model-load options, such as PocketTTS language selection
- `--session-option key=value` passes session/runtime options, such as backend-specific weight controls
- `--request-option key=value` passes per-request model options
- `--config <id>` selects a discovered config asset
- `--weight <id>` selects a discovered weight asset
- `--device <n>` selects the backend device by index
- `--device-name <name>` selects the backend device by ggml name (e.g. `CUDA0`, `Vulkan1`) or unique description substring (mutually exclusive with `--device`)
- `--threads <n>` sets backend and OpenMP worker threads

CLI options can also be loaded from a YAML file with `--config-file`. Use the option name
without its leading dashes; scalar values map to one option, sequences repeat an option, and
boolean values enable/disable valueless flags. For scalar options supplied in both places, the
command-line value takes precedence:

```yaml
task: tts
family: pocket_tts
model: /path/to/model
backend: cuda
text: "Hello from YAML"
voice-id: alba
request-option:
  - temperature=0.7
metrics: true
do-sample: false
```

```bash
build/bin/audiocpp_cli --config-file run.yaml --text "CLI text overrides YAML"
```

Examples:

Text-to-speech:

```bash
build/bin/audiocpp_cli \
  --task tts \
  --family pocket_tts \
  --model /path/to/model \
  --backend cuda \
  --text "audio.cpp is running PocketTTS locally." \
  --voice-ref assets/resources/sample.wav \
  --out build/out/pocket_tts.wav
```

PocketTTS with another language and a built-in voice:

```bash
build/bin/audiocpp_cli \
  --task tts \
  --family pocket_tts \
  --model /path/to/models/pocket-tts \
  --backend cuda \
  --load-option language=spanish \
  --text "Hola, esta es una prueba corta de Pocket TTS." \
  --voice-id alba \
  --out build/out/pocket_tts_spanish.wav
```

ASR:

```bash
build/bin/audiocpp_cli \
  --task asr \
  --family qwen3_asr \
  --model /path/to/model \
  --backend cuda \
  --audio assets/resources/sample_16k.wav
```

Voice conversion:

```bash
build/bin/audiocpp_cli \
  --task vc \
  --family seed_vc \
  --model /path/to/model \
  --backend cuda \
  --audio assets/resources/a.wav \
  --voice-ref assets/resources/b.wav \
  --out build/out/seed_vc.wav
```

Useful CLI features:

- `--help` with `--task` shows task-oriented help
- `--help` with `--model <path>` and `--family <family>` shows model-owned request, session, and load options
- `--inspect` prints discovered configs, weights, and capabilities
- `--list-loaders` prints registered model families (`--json` for the machine-readable contract)
- `--list-devices` prints backend devices and the `--backend`/`--device` values that select them (`--json` adds [PCI ids and free/total memory](docs/usage.md#listing-devices))
- `python tools/model_manager_v2.py list --json` prints installable packages from `model_specs/*.json`
- `--batch-text-file <txt>` runs one offline request per non-empty line
- `--batch-text-dir <dir>` runs one offline request per `.txt`, `.md`, or `.json` file, normalizing each file as one paragraph
- `--batch-audio-dir <dir>` runs one offline request per `.wav`
- `--audio-chunk-mode auto` lets ASR/alignment models choose their safe long-audio policy; expert users can override with `fixed`, `vad`, or `none` where supported
- `--request-sequence <json>` runs a multi-request offline session
- `--batch-merge-audio none|concat` controls batch audio merge behavior
- `--batch-manifest-out <json>` writes a batch output manifest
- `--metrics` prints compact offline wall time, audio duration, RTF, realtime speed, sample rate, and channel metrics
- Use `--request-sequence <json> --metrics` for per-request metrics from one long-lived offline session
- `--pipeline <json>` runs a workflow instead of a raw task
- `--list-pipelines` prints registered workflows
- `--workflow-input key=value` overrides pipeline inputs
- `--recipe <name>` runs a built-in multi-model composition without a workflow file; see [Built-in recipes](docs/recipes.md)
- `--log` streams framework logs to stdout
- `--log-file <path>` streams framework logs to a file in real time
- `--segments-out`, `--turns-out`, and `--words-out` write structured JSON outputs
- `--vad-chunks-out` writes offline VAD-based chunk windows; tune them with `--vad-chunk-max-seconds`, `--vad-chunk-merge-gap-seconds`, and `--vad-chunk-padding-seconds`


### Server

The server binary is:

```bash
build/bin/audiocpp_server
```

Build:

```bash
cmake --build build -j$(nproc) --target audiocpp_server
```

Create a config file with your own model paths:

```bash
cat > server.json <<'JSON'
{
  "host": "127.0.0.1",
  "port": 8080,
  "backend": "cuda",
  "device": 0,
  "threads": 4,
  "lazy_load": true,
  "models": [
    {
      "id": "pocket-tts",
      "family": "pocket_tts",
      "path": "/path/to/models/pocket-tts",
      "task": "tts",
      "mode": "offline",
      "load_options": {
        "language": "english"
      },
      "session_options": {
        "language": "english"
      }
    },
    {
      "id": "qwen3-asr",
      "family": "qwen3_asr",
      "path": "/path/to/models/Qwen3-ASR-0.6B",
      "task": "asr",
      "mode": "offline"
    }
  ]
}
JSON
```

Set `"lazy_load": true` to register configured model ids at startup while loading each model only on first use. Use per-model `"lazy": true` or `"lazy": false` to override that default.

Set top-level `"backend"` to `"cuda"`, `"cpu"`, `"vulkan"`, `"metal"`, or `"hip"`. CUDA is the optimized path for audio.cpp; CPU, Vulkan, Metal, and HIP are intended for portability and testing when the binary is built with that backend, but performance and model coverage may be lower.

> [!WARNING]
> Lazy loading does not unload models after a request. Once a model is first used, the server keeps that model and session in memory for reuse until the server exits, unless `max_loaded_models` limits residency.

Set top-level `"max_loaded_models"` (or start with `--max-loaded-models <n>`) to bound how many models stay resident in memory at once: loading one more past the limit first unloads the least recently used idle model, and `1` enforces a single loaded model at a time. The default `0` keeps every used model in memory. See [app/server/README.md](app/server/README.md) for details.

Start:

```bash
build/bin/audiocpp_server --config server.json
```

The server exposes:

- `GET /health`
- `GET /v1/models`
- `POST /v1/audio/speech`
- `POST /v1/audio/transcriptions`
- `POST /v1/audio/transcriptions/details`
- `POST /v1/audio/alignments`
- `POST /v1/tasks/run`
- `POST /v1/tasks/batch`

More server examples are in [app/server/README.md](app/server/README.md).


<details>
<summary>Experimental pipelines</summary>

Pipelines are an experimental JSON workflow feature for chaining multiple model and audio-processing steps behind one CLI command. A pipeline can define default inputs, let users override them with `--workflow-input key=value`, split long media into model-sized chunks, merge text or audio outputs back together, write intermediate artifacts under `--out-dir`, and copy the declared `final_audio` to `--out`.

This is the higher-level layer for production-style audio jobs: redubbing, batch cleanup, long-form narration, voice conversion, source-separation workflows, transcription-plus-alignment, and future workflows that combine translation, diarization, denoise, enhancement, or review steps as those model surfaces are wired into the framework.

For batch voice cloning, [verify speaker similarity](docs/models/speaker_encoders.md#batch-voice-cloning) and pass only accepted clips to later steps.

To reuse one offline session across steps, give the first step a literal `session_id` and set its model, task and session settings there. Later steps with that ID supply their own requests and outputs. For example, these two steps load the ASR model once.

```json
{
  "steps": [
    {"id":"first", "type":"model", "session_id":"asr", "family":"qwen3_asr", "model":"asr.gguf", "task":"asr",
     "request":{"audio":"first.wav"}, "text_out":"${out_dir}/first.txt"},
    {"id":"second", "type":"model", "session_id":"asr",
     "request":{"audio":"second.wav"}, "text_out":"${out_dir}/second.txt"}
  ]
}
```

A session stays resident through intervening steps and is released after its last use in that run. Both `model` and `chunked_model` can reuse it, including with `foreach`. Declare the session before a `chunked_model` loop. Omit `session_id` when steps need independent model state.

Use a step's `inputs` map to pass results directly from an earlier single `model` step. For example, an ASR step can use `"inputs":{"audio":"clone.audio"}` alongside `"request":{"language":"en"}`. Supply each input only once.

| Destination | Source |
| --- | --- |
| `model` audio or voice_ref | `clone.audio` or a named output such as `separate.outputs.vocals` |
| `model` artifacts | `encode.artifacts` (all artifacts) |
| `format_subtitles` words | `transcribe.words` (requests timestamps automatically) |

A referenced producer skips automatic file output unless you specify `audio_out` or `out_dir`. Explicit `text_out` and `words_out` still work. Results remain in memory until the last consuming step finishes. Use `${step.text}` for text and the existing path references for file-based steps.

**Bounded batches**

Set `"batch_size": 4` at the top level of a pipeline JSON file to process up to four inputs through consecutive linked `foreach` steps before starting the next group. Omit the field or set it to zero to finish each step across all inputs before moving on.

Items run sequentially in input order. Steps sharing a named model session run in separate groups. A step that needs a completed count, report or whole batch waits for its producer to finish. The manifest reports totals across all groups. The cap limits work in progress. Input discovery, reports, batches needed by later branches and files on disk can still scale with the full input set. Model sessions stay loaded across groups, which can increase peak VRAM when several models share a GPU.

**Adding a pipeline or step type**

Compose existing steps in a JSON file and pass it to `--pipeline`. New pipelines require no C++ registration.

For a new built-in step type, make two changes in [workflow.cpp](app/workflow/workflow.cpp).

1. Implement `void handle_example(const engine::io::json::Value & step, WorkflowContext & context)` inside `namespace handlers`. Read the step's parameters there.
2. Add `{"example", {handle_example}}` to `builtin_step_handlers` and rebuild. JSON steps can now use `"type": "example"`.

[WorkflowHandler](app/workflow/workflow.h) accepts these fields in order. Only `run` is required.

| Field | When to use it |
| --- | --- |
| `run` | Execute the step. The runner calls it once per item for `foreach` by default. |
| `plan` | Validate raw parameters or plan shared resources before any step runs. |
| `produces_result` | Allow later steps to reference a single result. If `context.outputs` contains the step ID, store the result in that entry. |
| `handles_foreach` | Take control of iteration or reject it. By default the runner calls `run` once for the whole step. |
| `finish` | Run once after the step succeeds and last-use inputs are released. Use RAII for resources that must also be released on failure. |
| `supports_slices` | For handlers that own iteration, allow one `run` per group. Use `context.slice_state(local)` for per-step state and `context.last_slice` to finalize reports. |

**When to use `plan`**

The runner calls each step's optional `plan` callback once in JSON order, before it expands workflow inputs or executes any step. Use it to check the raw configuration or count shared resources. Leave checks that need expanded values or earlier results to `run`.

For example, if three steps share a `session_id`, their `plan` callbacks count three uses and reject conflicting session settings. The first `run` loads the model and creates the session. Each successful step's `finish` subtracts one use. The third releases the session. A `foreach` step counts as one use regardless of its item count.

The included same-language speech redub pipeline transcribes long speech in chunks with Qwen3 ASR, merges the transcript, then regenerates the speech in a target reference voice with Qwen3 TTS. The default test input `assets/resources/speech.wav` is about 418 seconds long and was generated from an 8,091-character speech text, so it exercises long-audio split and merge behavior rather than a short one-shot request:

```bash
build/bin/audiocpp_cli \
  --pipeline assets/pipeline/speech_redub.json \
  --backend cuda \
  --out-dir build/out/speech_redub_pipeline \
  --out build/out/speech_redub_pipeline.wav
```

Override the source speech or target voice without editing the JSON:

```bash
build/bin/audiocpp_cli \
  --pipeline assets/pipeline/speech_redub.json \
  --backend cuda \
  --workflow-input source_audio=/path/to/speech.wav \
  --workflow-input target_voice=/path/to/voice.wav \
  --workflow-input language=English \
  --out-dir build/out/speech_redub_pipeline \
  --out build/out/speech_redub_pipeline.wav
```

</details>

<details>
<summary>Tests</summary>

The repository includes both framework-level parity validation and app-level end-to-end path checks. At a high level, the flow is:

<p align="center">
  <img src="assets/figure/parity_test_flow.png" alt="Parity test flow" width="720" />
</p>

The `tests/` tree contains framework and model component checks, including comparisons against independent Python references.

The pre-cleanup tests, tools and fixtures are preserved in the backup tag [`checkpoint/before-tests-cleanup`](https://github.com/0xShug0/audio.cpp/tree/checkpoint/before-tests-cleanup), including the removed warmbench system and its original instructions.

The main app-facing test tooling under `tools/` is `tools/audiocpp_cli/run_audiocpp_cli_path_tests.py`. It drives `audiocpp_cli` through cataloged offline and streaming cases, verifies expected outputs such as audio or JSON artifacts, and is useful for checking real user-facing request paths rather than just lower-level model components. Streaming coverage is model-specific and applies to models documented with streaming support.

The Python-reference side of these tests usually requires more time-consuming setup than the C++ path because different models rely on different Python reference repos and dependency stacks. In practice, the framework-side tooling is fast to iterate on once models are installed, while Python parity runs often need extra environment preparation before they are ready.

</details>

## Projects

Last update: 2026-09-23

Have a project using audio.cpp? Submit a PR or let me know, and I’ll be happy to add it here.
- [Ebook2Audiobook](https://github.com/DrewThomasson/ebook2audiobook): Generate audiobooks from e-books, 50+ TTS engines with voice cloning and 1696+ languages!
- [AIRI Audio Server](https://github.com/dasilva333/airi-audio-server): A lightweight, zero-Python Node.js microservice wrapper providing OpenAI-compatible `/v1/audio/speech` (with real-time SSE streaming), `/v1/audio/transcriptions` (Citrinet/Whisper), dynamic voice catalog discovery, and serialized GPU queueing for `audio.cpp`.
- [Project AIRI](https://github.com/moeru-ai/airi): An open-source, next-generation AI companion and desktop frontend featuring interactive Voice Studio curation, zero-shot voice cloning dropzones, and real-time audio pipeline integration powered by `airi-audio-server` and `audio.cpp`.
- [TranscrIA](https://github.com/Martossien/transcria) is a self-hosted meeting transcription platform with diarization and local LLM correction. audio.cpp is integrated as a first-class STT engine in the product.
- [Pocket TTS Browser Engine](https://github.com/jjmlovesgit/pocket-tts-browser-engine) uses audio.cpp to bring fully local PocketTTS voices into Chrome and Edge through the browser TTS API.
- [GuideAnts](https://github.com/Elumenotion/GuideAnts) uses audio.cpp as the default local AI stack path for basic ASR and TTS, with planned reusable skills for audio.cpp scenarios and model configurations.
- [audio.cpp-webui](https://github.com/kigner/audio.cpp-webui) provides a full-task Python/Gradio WebUI for audio.cpp, focused on browser-based model downloads and common TTS, ASR, voice conversion, diarization, music, and audio workflows.
- [audio.cpp-hub](https://github.com/IIIIIllllIIIIIlllll/audio.cpp-hub) is a Web GUI for audio.cpp that packages model-oriented workflows around the native runtime.
- [Delusion](https://github.com/BrokenSource/Delusion) provide Pythonic, strongly typed wrapper classes around audio.cpp usage, including model download/cache helpers and typed request surfaces.
- [AudioCppTray](https://github.com/spicchio72/AudioCppTray) is a Windows tray management tool for `audiocpp_server.exe`, with start/stop/restart controls, notifications, log viewing, log rotation, and server configuration shortcuts.
- [AudioCpp.NET](https://github.com/dongfangzhizhu/AudioCpp.NET) provides .NET 10 bindings for audio.cpp behind a small versioned C ABI shim, shipped as managed, CPU runtime, and CUDA runtime NuGet packages for Windows and Linux.
- [yovoice](https://github.com/leemysw/yovoice) is a desktop voiceover app for macOS and Windows, built on audio.cpp with support for local text-to-speech, voice cloning, and emotion control.
- [AudioCpp-Bindings](https://github.com/christopherthompson81/AudioCpp-Bindings) provides .NET bindings over the C ABI merged in #530, an Avalonia desktop app for Linux, macOS and Windows that mirrors the web UI's seven workflows and model manager (with its interface strings imported from the web UI's own language files, so the two read alike in English, Italian, Polish, Russian and Simplified Chinese), and a C# reimplementation of the HTTP API that an existing client can be pointed at unchanged.
- [Remiqora](https://github.com/inikolax/remiqora) is an open-source (MIT) local music studio for Windows, macOS and Linux that runs YuE2-3B on audio.cpp's native server (plus MuScriptor for audio-to-MIDI) next to ACE-Step 1.5, swapping the two engines on a single GPU. It adds one-click Demucs stem splitting, a browser multitrack editor with an effects rack and WAV/MP3 export, and a LoRA training UI.
- [tts-audiobook-tool](https://github.com/zeropointnine/tts-audiobook-tool) is an audiobook creation app focused on high-quality output. It supports multiple TTS models using local generation or via audio.cpp, with voice cloning, speech-to-text verification, and automatic retries for reliable long-form narration.
- [ComeCut](https://github.com/juntaosun/ComeCut) A Lightweight Video Editor. Free for the web, desktop, and more, with features inspired by editors like CapCut..  
- [OpenDub](https://github.com/estebanstifli/OpenDub) is an open-source desktop video dubbing studio for Windows, Linux, and macOS. It uses audio.cpp for dialogue separation, transcription, alignment, speaker diarization, and IndexTTS2.5 speech generation, with editable segments, voice and emotion references, synchronized playback, and video/audio export.
- [pyVideoTrans](https://github.com/jianchang512/pyvideotrans): A one-stop video translation and dubbing tool that integrates audio.cpp as one of its built-in dubbing options.
- [LocalText2Voice](https://github.com/estebanstifli/LocalText2Voice) is a free, open-source desktop app for long-form audiobooks, podcasts and narrated videos. Features include multi-voice scripts, voice cloning and design, emotion controls, segment editing and regeneration, optional Whisper verification, M4B/MP3 export, subtitles, music mixing, a Video Storyboard beta and MCP automation.
- [Woogles-TV](https://github.com/jgbrwn/woogles-tv) is an open-source (AGPL) crossword board game for the living room: the board shows on a TV (Android TV, Chromecast or any browser) while each player's tiles stay private on their phone. It runs audio.cpp's server with Pocket TTS in Docker as an optional announcer voice, streaming moves, scores and word definitions to the TV with a choice of 15 voices.
- [TTS Audio Suite](https://github.com/diodiogod/TTS-Audio-Suite) brings audio.cpp models to ComfyUI for text-to-speech, SRT-to-speech, transcription, and voice conversion.
- [explorOS](https://exploros.techpique.com) is a free puzzle game about a command-line operating system that never existed: every machine is generated from a seed, with its own invented language to work out, solo or in a crew. Each machine speaks in its own cloned voice with Pocket TTS on audio.cpp, in the browser through audio.cpp's Emscripten build in a web worker (WebGPU, or a WASM SIMD CPU build), and in the desktop terminal app (Linux, macOS, Windows) through audio.cpp's CLI, cross-compiled for six targets.
- [Knovum](https://github.com/madebyzan/knovum) is a local-first desktop knowledge base for macOS and Windows (MIT) that links audio.cpp through a vendored C ABI for Qwen3-ASR transcription, forced alignment, voice cloning and stem separation, so a cited answer can jump back to the exact second of a recording.
- [Pandrator](https://github.com/lukaszliniewicz/Pandrator) is a free, open-source (MIT) app for Windows and Linux for making audiobooks from books and documents, and for subtitling, translating and dubbing videos. It installs audio.cpp and uses it for speech and voice cloning, Qwen3 transcription and alignment, vocal separation, sound effects and music. AI assistants can run it through MCP.
- [Guppy](https://github.com/1wm9k/Guppy) is a local web interface for audio.cpp that lets you write dialogue, compare voice takes line by line, and export a scene or individual clips.

For supported precisions, memory-saving options and performance presets, see each model’s usage guide and the [GGUF guide](docs/gguf.md).

Historical measurements are preserved in the [initial-release performance report](docs/reports/initial_release_performance.md).

## Notes

- The repo supports multiple backends, but backend and model coverage are model-dependent.
- GGUF is a container, not a universal architecture adapter. Existing llama.cpp or
  whisper.cpp GGUF files are not automatically compatible unless their tensor names and
  model metadata are mapped to the audio.cpp family implementation.
- `Build_xcframework.sh` is outdated; Metal and Apple XCFramework packaging still need to be retested after the framework refactor.
