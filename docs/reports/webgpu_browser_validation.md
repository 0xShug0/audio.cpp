# Browser WebGPU validation

## Test configuration

Measured in Chrome 150 on an NVIDIA RTX 5090 with driver 595.84, using Emscripten 6.0.13, Debug builds with `-O3 -g`, WASM SIMD, `--backend webgpu`, one model thread (eight for MR3) and logging enabled. Requests run sequentially.

**Warmed** rows report the mean of three requests in the same model session after one excluded warmup request. Other rows report a single first request. Timing excludes model loading and WASM initialization. First-request timings include graph/shader setup performed during inference.

RTF is request time divided by generated audio duration for synthesis, or input duration for ASR, alignment, separation, enhancement, restoration and note transcription, using canonical `session.wall_ms`. **RTF below 1 means faster than real time.** Audio seconds and request seconds are per request, including for warmed rows.

Peak VRAM is the observed NVML graphics-memory peak of a dedicated Chrome GPU process, sampled every 20 ms across loading, warmup and inference. It includes the browser baseline and may miss short peaks. MR3 reports whole-GPU usage sampled every 100 ms, including browser and desktop memory.

## Results

Measurement dates are approximate and reflect when each result was added to this report.

| Model | Task | GGUF format | Input | Audio seconds | Request seconds | RTF | Peak VRAM (MiB) | WASM | Measured (approx.) |
|---|---|---|---|---:|---:|---:|---:|---|---|
| Inflect Micro v2 | TTS | F32 | 245 chars; warmed | 14.026 | 0.137 | 0.0098 | 571.9 | 64 | 2026-12-28 |
| Irodori-TTS Small MF | TTS | Q8_0 | 205 chars | 41.800 | 4.766 | 0.1140 | 3581.3 | 32 | 2026-11-01 |
| Irodori-TTS Small RF | TTS | Q8_0 | 205 chars | 41.800 | 13.736 | 0.3286 | 3708.9 | 32 | 2026-11-01 |
| Irodori-TTS v5 Small MF | TTS | Q8_0 | 205 chars; warmed | 47.467 | 3.468 | 0.0731 | 4046.9 | 64 | 2026-12-28 |
| Irodori-TTS v5 Small RF | TTS | Q8_0 | 205 chars; warmed | 47.467 | 11.315 | 0.2384 | 4057.7 | 64 | 2026-12-28 |
| Kale-TTS Nano | TTS | F32 | 245 chars; warmed | 13.923 | 0.597 | 0.0429 | 152.7 | 64 | 2026-12-28 |
| KittenTTS Mini 0.8 | TTS | F32/F16 | 245 chars; warmed | 17.667 | 0.727 | 0.0411 | 1923.2 | 64 | 2026-12-28 |
| Kokoro-82M | TTS | Q8_0 | 245 chars; warmed | 15.158 | 1.050 | 0.0693 | 1600.6 | 64 | 2026-12-28 |
| LFM3-Audio-2B | TTS | Q8_0 + F16 codec | 245 chars; warmed | 15.360 | 5.150 | 0.3353 | 2146.4 | 64 | 2026-11-03 |
| M5-TTS CustomVoice | TTS | Q8_0 + F32 codec | 245 chars; warmed | 15.080 | 42.384 | 2.8106 | 2342.5 | 64 | 2026-11-20 |
| Irodori-TTS v5 Small MF | Clone | Q8_0 | 205 chars + reference; warmed | 39.827 | 2.901 | 0.0728 | 4500.7 | 64 | 2026-12-28 |
| Irodori-TTS v5 Small RF | Clone | Q8_0 | 205 chars + reference; warmed | 39.827 | 11.421 | 0.2868 | 4487.4 | 64 | 2026-12-28 |
| M5-TTS VoiceClone | Clone | Q8_0 + F32 codec | 245 chars + reference; warmed | 25.480 | 73.328 | 2.8779 | 4611.9 | 64 | 2026-11-20 |
| Magpie Multilingual | TTS | Q8_0 | 245 chars; warmed | 13.204 | 17.161 | 1.2996 | 1941.5 | 64 | 2026-12-28 |
| mesm-tts Heart v2g | TTS | Q8_0 | 245 chars; warmed | 15.142 | 0.190 | 0.0125 | 297.2 | 64 | 2026-12-28 |
| Ming3-TTS-0.5B | TTS | Q8_0 | 245 chars | 12.500 | 20.262 | 1.6210 | 1385.1 | 32 | 2026-11-01 |
| MOSS-TTS Nano | TTS | Q8_0 | 245 chars | 14.000 | 15.075 | 1.0768 | 561.6 | 32 | 2026-11-01 |
| NeuTTS Mini 1 | TTS | Q8_0 | 245 chars; warmed | 14.080 | 2.440 | 0.1733 | 406.6 | 64 | 2026-12-28 |
| OmniVoice | TTS | Q8_0 | 245 chars | 15.000 | 5.027 | 0.3351 | 1776.1 | 32 | 2026-11-01 |
| Piper Lessac Medium | TTS | F32 | 245 chars; warmed | 12.411 | 0.071 | 0.0057 | 1360.7 | 64 | 2026-12-28 |
| PocketTTS | TTS | Q8_0 | 245 chars | 11.600 | 2.062 | 0.1778 | 735.4 | 32 | 2026-11-01 |
| PocketTTS Small 18M | TTS | F32 | 245 chars; warmed | 11.547 | 1.067 | 0.0924 | 324.1 | 64 | 2026-12-28 |
| Qwen3-TTS 1.7B CustomVoice | TTS | Q8_0 | 245 chars; warmed | 19.547 | 22.101 | 1.1307 | 6510.1 | 64 | 2026-12-28 |
| Supertonic 3 | TTS | Q8_0 | 245 chars; warmed | 16.139 | 0.182 | 0.0113 | 350.9 | 64 | 2026-12-28 |
| Tiny Voca | TTS | F32 | 245 chars; warmed | 12.299 | 0.219 | 0.0178 | 138.1 | 64 | 2026-11-20 |
| VibeVoice 1.5B | TTS | Q8_0 | 256 chars | 13.200 | 21.878 | 1.6574 | 4501.0 | 64 | 2026-11-01 |
| VoxCPM-0.5B | TTS | Q8_0 | 245 chars | 15.360 | 15.783 | 1.0276 | 2432.9 | 32 | 2026-11-01 |
| NeuTTS Mini 1 | Clone | Q8_0 | 245 chars + reference; warmed | 12.533 | 2.357 | 0.1881 | 703.2 | 64 | 2026-12-28 |
| VoxMel-TTS 0.6B | Clone | Q8_0 + F32 vocoder | 245 chars + reference; warmed | 15.179 | 25.317 | 1.6679 | 1592.1 | 64 | 2026-11-20 |
| VoXtream3 | Clone | Q8_0 | 245 chars + reference; warmed | 16.053 | 11.070 | 0.6896 | 1145.1 | 64 | 2026-12-28 |
| Cohere Transcribe | ASR | Q4_0 | 40 s audio | 40.000 | 1.548 | 0.0387 | 2138.8 | 32 | 2026-11-01 |
| Fun-ASR Nano | ASR | Q8_0 | 40 s audio | 40.000 | 2.609 | 0.0652 | 1795.4 | 32 | 2026-11-01 |
| GigaAM Multilingual Large | ASR | F16 | 40 s audio | 40.000 | 0.329 | 0.0082 | 1216.2 | 32 | 2026-11-01 |
| Kroko XL English Offline | ASR | Q8_0 | 40 s audio; warmed | 40.000 | 0.131 | 0.0033 | 682.5 | 64 | 2026-11-20 |
| LFM3-Audio-2B | ASR | Q8_0 + F16 codec | 40 s audio; warmed | 40.000 | 1.601 | 0.0400 | 2358.9 | 64 | 2026-11-03 |
| Moonshine Streaming Medium | ASR | Q8_0 | 40 s audio | 40.000 | 1.628 | 0.0407 | 730.2 | 32 | 2026-11-20 |
| MOSS Transcribe Diarize | ASR | Q4_K | 40 s audio | 40.000 | 4.748 | 0.1187 | 1642.2 | 32 | 2026-11-01 |
| Nemotron-3.5-ASR-Streaming-0.6B | ASR | Q8_0 | 40 s audio | 40.000 | 32.524 | 0.8131 | 1111.0 | 32 | 2026-11-01 |
| OWSM-CTC-v4-1B | ASR | Q8_0 | 40 s audio | 40.000 | 1.115 | 0.0279 | 2891.5 | 32 | 2026-11-01 |
| Parakeet-TDT-0.6B-v3 | ASR | Q8_0 | 40 s audio | 40.000 | 1.742 | 0.0436 | 2079.5 | 32 | 2026-11-01 |
| Qwen3-ASR-0.6B | ASR | Q8_0 | 40 s audio | 40.000 | 2.334 | 0.0584 | 2359.9 | 32 | 2026-11-01 |
| SenseVoice-Small | ASR | Q8_0 | 40 s audio | 40.000 | 0.425 | 0.0106 | 369.3 | 32 | 2026-11-01 |
| TinyASR EN/ES/IT/PT | ASR | Q4_0 | 40 s speech; warmed | 40.000 | 1.628 | 0.0407 | 230.7 | 64 | 2026-12-28 |
| Qwen3 forced aligner | ALIGN | Q8_0 | 40 s audio | 40.000 | 0.365 | 0.0091 | 1978.7 | 32 | 2026-11-01 |
| Sortformer 4spk v1 | Diarization | Q8_0 | 40 s dialogue; warmed | 40.000 | 0.117 | 0.0029 | 803.8 | 64 | 2026-12-28 |
| microWakeWord Okay Nabu | Wake word | F32 | 40 s speech; warmed | 40.000 | 7.281 | 0.1820 | 130.6 | 64 | 2026-12-28 |
| OpenWakeWord Alexa | Wake word | F32 | 40 s speech; warmed | 40.000 | 4.996 | 0.1249 | 141.1 | 64 | 2026-12-28 |
| Sherpa KWS ZH/EN 3M | Keyword spotting | F32 | 40 s speech; warmed | 40.000 | 2.256 | 0.0564 | 190.9 | 64 | 2026-12-28 |
| CED Tiny | Classification | F32 | 14.07 s speech; warmed | 14.072 | 0.022 | 0.0015 | 161.4 | 64 | 2026-12-28 |
| GigaAM VAD | VAD | F32 | 40 s speech; warmed | 40.000 | 0.045 | 0.0011 | 139.8 | 64 | 2026-12-28 |
| Fish Realtime1-Mini ATD | Turn detection | Q8_0 | 40 s speech; warmed | 40.000 | — | — | 7583.1 | 64 | 2026-12-28 |
| Smart Turn v3.2 | Turn detection | F32 | 8 s speech; warmed | 8.000 | 0.014 | 0.0018 | 170.2 | 64 | 2026-12-28 |
| ReDimNet2+ LMFT | Speaker embedding | F32 | 14.07 s speech; warmed | 14.072 | 0.059 | 0.0042 | 650.4 | 64 | 2026-12-28 |
| WeSpeaker ResNet34-LM | Speaker embedding | F32 | 14.07 s speech; warmed | 14.072 | 0.052 | 0.0037 | 328.7 | 64 | 2026-12-28 |
| Beat This! Small0 | Beat tracking | Native | 40 s music; warmed | 40.000 | 0.162 | 0.0041 | 465.7 | 64 | 2026-12-28 |
| BS-RoFormer | SEP | Q8_0 | 40 s audio | 40.000 | 37.927 | 0.9482 | 2133.7 | 32 | 2026-11-01 |
| DBS-BSRNN DnR | SEP | F32 | 40 s music; warmed | 40.000 | 16.282 | 0.4071 | 605.4 | 64 | 2026-12-28 |
| DBS-TIGER DnR | SEP | F32 | 40 s music; warmed | 40.000 | 6.768 | 0.1692 | 1248.9 | 64 | 2026-12-28 |
| DialogueSidon2 | SEP | Q8_0 | 40 s dialogue; warmed | 40.000 | 2.985 | 0.0746 | 8047.7 | 64 | 2026-12-28 |
| HTDemucs | SEP | Q8_0 | 40 s audio | 40.000 | 1.689 | 0.0422 | 502.0 | 32 | 2026-11-01 |
| TF-GridNet WSJ0-2mix | SEP | F32 | 40 s mixture; warmed | 40.000 | 32.734 | 0.8184 | 334.6 | 64 | 2026-12-28 |
| MossFormer2 SE 48K | S2S enhancement | F32 | 14.07 s audio; warmed | 14.072 | 0.188 | 0.0134 | 424.0 | 64 | 2026-11-20 |
| MossFormer2 SR 48K | S2S restoration | F16 | 14.07 s audio; warmed | 14.072 | 1.120 | 0.0796 | 2081.0 | 64 | 2026-11-20 |
| Overtone Small | S2S restoration | F16 | 14.07 s speech; warmed | 14.072 | 3.406 | 0.2420 | 1386.9 | 64 | 2026-12-28 |
| NVIDIA NemotronLabs RE-USE | S2S enhancement | F32 | 14.07 s audio; offline | 14.072 | 4.335 | 0.3080 | 3090.0 | 32 | 2026-11-03 |
| Realtime RE-USE | S2S enhancement | F32 | 14.07 s audio; streaming | 14.072 | 1.569 | 0.1115 | 522.5 | 32 | 2026-11-03 |
| Inworld Voice Isolator | S2S enhancement | F32 | 10.77 s speech; offline, warmed | 10.770 | 1.738 | 0.1614 | 905.4 | 64 | 2026-11-20 |
| Inworld Voice Isolator Realtime | S2S enhancement | F32 | 10.77 s speech; streaming | 10.770 | 4.820 | 0.4475 | 835.5 | 64 | 2026-11-20 |
| MOSS-SoundEffect v2 | Sound effects | Q8_0 | Dog barks, 10 steps; warmed | 10.000 | 16.289 | 1.6289 | 5160.5 | 64 | 2026-11-20 |
| Magenta RealTime 3 | GEN | Q8_0 | Text prompt; offline | 20.000 | 29.826 | 1.4913 | 4080 | 64 | 2026-12-09 |
| Magenta RealTime 3 | GEN | F16 | 20 s music + audio style; streaming | 19.960 | 36.653 | 1.8363 | 5884 | 64 | 2026-12-09 |
| MusicGen Small | GEN | Q4_K | Text prompt; warmed | 10.000 | 11.475 | 1.1475 | 1599.7 | 64 | 2026-12-28 |
| YuE2 | GEN | Q4_0 + F16 VAE | Instrumental; 1,500-token cap | 59.999 | 37.021 | 0.6170 | 3014.4 | 64 | 2026-11-20 |
| SoulX-Singer SVC | Singing voice conversion | Q8_0 | 8.29 s vocal + reference; warmed | 8.294 | 6.037 | 0.7279 | 2086.7 | 64 | 2026-11-20 |
| SoulX-Singer SVS | Singing synthesis | Q8_0 | English score + reference; warmed | 6.900 | 5.231 | 0.7581 | 1396.9 | 64 | 2026-11-20 |
| ROSVOT | Singing-note transcription | F32 | 8.29 s vocal; warmed | 8.294 | 0.392 | 0.0472 | 800.5 | 64 | 2026-11-20 |

## Workload and configuration

- **Speech synthesis** uses 245 English characters, 205 Japanese characters for Irodori or 256 characters including VibeVoice’s `Speaker 0:` label. Irodori RF/MF uses `codec_decode_chunk_steps=256` across both versions.
- **KittenTTS, Piper and Inflect** use the packaged eSpeak data via the model’s `espeak_data_path` session option. Inflect timings sum the three chunks per prompt.
- **Kale-TTS Nano** uses Amy with text and prosody on the WASM CPU and decoding on WebGPU.
- **Voice cloning** uses five-second references in Mandarin for M5-TTS and VoxMel, and English for NeuTTS Mini, Irodori v5 and VoXtream3. M5-TTS, VoxMel and NeuTTS Mini also receive matching transcripts.
- **Speech analysis** uses 40 seconds of speech for ASR, alignment, GigaAM VAD and Fish ATD. Sortformer uses 40 seconds of dialogue with `sortformer_diar.session_len_sec=40`. Smart Turn uses eight-second windows. CED, ReDimNet2+ and WeSpeaker use 14.07 seconds.
- **Restoration and enhancement** use 14.07 seconds of speech for MossFormer2, Overtone and RE-USE, and 10.77 seconds for Voice Isolator. RE-USE uses 10-second chunks with one-second overlap offline and exit layer 8 with zero lookahead when streaming. Voice Isolator Realtime uses four-frame blocks and two frames of lookahead.
- **Separation and beat tracking** use 40 seconds of stereo music for BS-RoFormer, HTDemucs, both DBS models and Beat This! DialogueSidon2 uses 40 seconds of dialogue and TF-GridNet uses a 40-second two-voice mixture at 8 kHz.
- **Generation** uses three ten-second music prompts for MusicGen, 20 seconds of music for Magenta RealTime 3 and a 1,500-token cap for YuE2 (`cot=off`, eight NAR steps, `vae_tile_frames=256`). MOSS-SoundEffect generates ten seconds of dog barks with ten Euler steps, guidance 4 and sigma shift 5.
- **Singing** uses the official SoulX English examples. ROSVOT and SVC share the 8.29-second target vocal. SVC inputs are resampled to 16 kHz before timing. SVS uses 32 steps and guidance 3.

## Output checks

Generated audio was finite and nonconstant. Independent ASR checks assess speech content only. Streaming checks cover collected audio, excluding browser playback and time to first audio.

- **English speech.** Whisper Small matched all three normalized prompts for each of Inflect Micro v2, Kale-TTS Nano, KittenTTS Mini, Kokoro, Magpie, Piper, PocketTTS Small, Qwen3-TTS and Supertonic 3. Whisper Small matched normalized references for LFM3-Audio, M5-TTS, mesm-tts, NeuTTS Mini, MossFormer2, Overtone, SoulX-Singer, Tiny Voca and VoxMel. VoXtream3 had one substitution in 129 words. Its streamed WAV matched the corresponding offline WAV byte for byte.
- **Other synthesis checks.** SenseVoice matched VoxCPM, OmniVoice, Ming3, Irodori v4 RF and VibeVoice. Differences were small for PocketTTS and Irodori v4 MF, and larger for MOSS Nano. For Irodori v5, Whisper Small differed from the Japanese prompts by 1–3 characters for RF and 5–12 for MF per request, including spelling differences.
- **Recognition and alignment.** TinyASR matched Qwen3-ASR on all three English runs after ignoring case and punctuation. Kroko reproduced 101 word timestamps across four requests. The forced aligner returned 101 ordered words within the recording.
- **Keyword detection.** Each 40-second recording includes a keyword clip. microWakeWord detected Okay Nabu in all three. OpenWakeWord returned five detections for three Alexa mentions per recording. Sherpa detected both English clips but returned no detection on the Mandarin clip.
- **Speech analysis.** CED ranked speech first, Smart Turn returned both decision classes and Sortformer identified two speakers in each dialogue. GigaAM found 13 speech intervals and Fish ATD returned 124 turn decisions. ReDimNet2+ and WeSpeaker produced unit-length embeddings of 192 and 256 dimensions respectively.
- **Separation and music.** BS-RoFormer returned two stems, HTDemucs four and both DBS models three each. DialogueSidon2 and TF-GridNet each returned two distinct 40-second tracks. Beat This! detected 60 beats and 15 downbeats. ROSVOT returned 24 ordered notes.
- **Native CUDA comparison.** Waveform cosine similarity exceeded 0.9999997 for both RE-USE modes. Voice Isolator reached 0.99999999 offline and 0.99924 streaming.

## Backend operation checks

WebGPU operations passed the GGML harness against its independent CPU reference: 268 pooling cases, 14 transposed-convolution cases and ten BF16 matmul cases. Coverage includes F32/F16 pooling, average/max padding semantics, offset and padded-row views, transposed-convolution overlap and stride gaps, odd channel/tile tails, batched matmul and BF16 values beyond F16's range. Existing tolerances were not relaxed.

Pooling uses a single dispatch with no scratch buffer. Transposed convolution uses shared-memory tiles without inserting zeros or using floating-point atomics. BF16 matrix–matrix multiplication reuses the existing tiled F32-accumulation path, preserving BF16 range. Existing F32/F16 matmul dispatch is unchanged. The upstream 30-second queue-wait timeout is unchanged; the ten-step MOSS-SoundEffect run completed within it. No model code or inference precision was changed.

See the [WebGPU build guide](../build/webgpu.md) to run models with your own weights and inputs.
