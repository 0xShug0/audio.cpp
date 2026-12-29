# CosyVoice3

CosyVoice3 is a GGUF family for zero-shot voice cloning, cross-lingual
speech, instruction-conditioned speech, and audio-to-audio voice conversion.
The default package is Q8_0.

## Quick Start

Download the default Q8_0 package:

```bash
python3 tools/model_manager_v2.py install cosyvoice3_q8_0 --models-root models
```

Zero-shot voice cloning:

```bash
audiocpp_cli \
  --task clon \
  --family cosyvoice3 \
  --model models/CosyVoice3-GGUF/cosyvoice3-q8_0.gguf \
  --backend cuda \
  --text "This is a local CosyVoice3 voice cloning test." \
  --voice-ref assets/resources/b.wav \
  --reference-text "Some call me nature. Others call me Mother Nature. I have been here for over four and a half billion years." \
  --request-option template_name=zero_shot \
  --out cosyvoice3_clone.wav
```

Instruction-conditioned speech:

```bash
audiocpp_cli \
  --task tts \
  --family cosyvoice3 \
  --model models/CosyVoice3-GGUF/cosyvoice3-q8_0.gguf \
  --backend cuda \
  --text "Please read this with a calm and friendly tone." \
  --voice-ref assets/resources/b.wav \
  --reference-text "Some call me nature. Others call me Mother Nature. I have been here for over four and a half billion years." \
  --request-option template_name=instruct \
  --request-option instruct="Speak warmly with clear articulation." \
  --out cosyvoice3_instruct.wav
```

## Model

| Field | Value |
|---|---|
| Family | `cosyvoice3` |
| Default GGUF | `models/CosyVoice3-GGUF/cosyvoice3-q8_0.gguf` |
| Tasks | `tts`, `clon`, `vc` |
| Modes | `offline` |
| Languages | `zh`, `en`, `ja`, `ko`, `de`, `es`, `fr`, `it`, `ru`, `yue` |
| Voice input | Required reference WAV through `--voice-ref` |

## Voice Conversion

Convert source speech into the reference speaker's voice without a transcript:

```bash
audiocpp_cli \
  --task vc --family cosyvoice3 \
  --model models/CosyVoice3-GGUF/cosyvoice3-q8_0.gguf \
  --backend cuda \
  --audio source.wav --voice-ref target.wav \
  --out converted.wav
```

VC uses source speech tokens directly, bypassing the text tokenizer and AR model.
It reuses the existing GGUF's speech tokenizer, reference conditioning, flow decoder
and HiFT vocoder; no new weights or reference transcript are needed. Source audio
is mixed to mono and resampled internally. Clips up to 30 seconds use one-shot
conversion. Longer recordings are automatically converted in 25-second windows
with 400 ms overlap and crossfaded into one output, using the same target reference.
The `speed` multiplier also applies to long-form output.

For server use, configure this family with `"task": "vc"`, then send source audio
as `request.audio` and the target reference as `request.voice_ref` to
`POST /v1/tasks/run`. `seed`, `num_inference_steps` and `speed` apply to VC;
text templates and AR sampling options do not.

## Templates

| `template_name` | Use |
|---|---|
| `zero_shot` | Voice cloning with prompt audio and transcript. |
| `cross_lingual` | Cross-lingual voice cloning from prompt audio. |
| `instruct` | Instruction-conditioned speech with prompt audio. |

Templates apply to text-to-speech and cloning, not voice conversion.

## Common Options (use directly)

| Option | Values | Default | Meaning |
|---|---|---:|---|
| `--voice-ref` | WAV path | required | Prompt/reference speaker audio. |
| `--reference-text` | text | empty | Transcript for prompt audio. |

## Request Options (use with `--request-option`)

| Option | Values | Default | Meaning |
|---|---|---:|---|
| `reference_text` | text | empty | Transcript for prompt audio. |
| `template_name` | `zero_shot`, `cross_lingual`, `instruct` | `zero_shot` | Request template. |
| `instruct` | text | empty | Instruction text for `instruct` mode. Legacy `instruction` remains accepted. |
| `language` | code or name | empty | Language of the text, a code or a name; used only by text normalization. `--language` and the `language` field of a server request set it too. |
| `text_normalization` | bool | `false` | Rewrite numbers, dates, money and units of the text as words with the [shared text normalization](../framework/text_normalization.md) of the request `language`. The text is unchanged when the language is not set, is `auto` or has no pack (Cantonese). Control tokens (`[breath]`, `<strong>`), everything up to `<\|endofprompt\|>` and `reference_text` are not touched. |
| `text_chunk_size` | integer > 0 | `600` | Long-form text chunk size. |
| `text_chunk_mode` | `default`, `tag_aware`, `japanese`, `endline` | `default` | Framework text chunk mode. |
| `max_tokens` | `-1` or integer > 0 | `-1` | Automatic maximum: 20 times the target text token count. |
| `min_tokens` | `-1` or integer >= 0 | `-1` | Automatic minimum: twice the target text token count; must not exceed the resolved maximum. |
| `top_k` | integer > 0 | `25` | AR speech-token top-k sampling limit. |
| `num_inference_steps` | integer > 0 | `10` | Flow decoder Euler steps. |
| `seed` | integer >= 0 | `1986` | Generation seed. |
| `speed` | finite number > 0 | `1.0` | Speech speed multiplier: above 1 is faster, below 1 is slower. Resizes mel before HiFT, matching upstream offline inference. |

For example, add `--request-option speed=1.2` for faster speech. Speed does not set an exact target duration or change AR sampling.

## Session Options (use with `--session-option`)

| Option | Values | Default | Meaning |
|---|---|---:|---|
| `cosyvoice3.graph_arena_mb` | integer > 0 | `64` | Host metadata budget per AR/flow graph; not a VRAM limit. |
| `cosyvoice3.weight_context_mb` | integer > 0 | `4` | Host metadata budget per AR/flow weight context; tensor storage is separate. |
| `cosyvoice3.reference_cache_slots` | integer >= 0 | `4` | Prepared reference-audio cache slots. |
| `cosyvoice3.lora` | adapter directory or file | not set | PEFT LoRA, or a native checkpoint containing `lora_weights.pt`, `config.json`, `speech_embedding.pt`, and `llm_decoder.pt`. Only LLM weights are adapted. |
| `cosyvoice3.lora_scale` | finite float | `1` | Multiplier for alpha/r. Full embedding/head replacements are not scaled. |
| `cosyvoice3.mem_saver` | bool | `false` | Release cached runtime graphs after request phases. |
| `cosyvoice3.exec_plan` | JSON object | `{}` | Component execution plans. The only component is `flow`; see the RKNN section. |
| `cosyvoice3.conv1d_direct` | `auto`, `off`, `scalar`, `avx2`, `avx512` | `auto` | HiFT vocoder convolutions through the direct CPU kernels; see "HiFT vocoder on CPU". |

## HiFT vocoder on CPU

On a CPU session the HiFT vocoder runs its stride-1 convolutions (`conv_pre`, the nearest-upsampling convolutions,
the resblocks and source resblocks, `conv_post`) through `conv1d_direct`
([neural_modules.md](../framework/neural_modules.md)) instead of `ggml_conv_1d`. With 64-512 channels and tens of
thousands of samples, `ggml_conv_1d` builds an im2col matrix of `[T, IC × kernel]` per convolution and falls into
ggml-cpu's per-element `ggml_vec_dot_f32` when `IC × kernel` is not a multiple of 16 or the output length not a
multiple of 4. The F0 predictor stays on `ggml_conv_1d`: its output is integrated into the phase of the sine source,
so a different summation order would drift the waveform over a long utterance.

`cosyvoice3.conv1d_direct=auto` (default) uses AVX-512F or AVX2+FMA when the CPU has them and keeps the ggml graphs
on other CPUs and on every non-CPU backend; `off` always keeps them (the previous output bit for bit); `scalar`,
`avx2` and `avx512` force one kernel and are rejected on a non-CPU session or a CPU without it. The waveform differs
from the ggml path only by float rounding (summation order).

Measured with the Q8_0 GGUF, voice cloning from `assets/resources/b.wav`, seed 1, 2 flow steps, 6 sentences (3 English,
3 Russian; 43-53 s of audio, the length depends on the thread count), second pass in one process, median of 3.
"Vocoder" is the request time minus reference, LM and flow; it does not depend on the flow steps.

| CPU | threads | vocoder `off` -> `auto` | synthesis `off` -> `auto` |
|---|---:|---|---|
| AMD Ryzen 9 5950X (AVX2) | 4 | 13.8 s -> 5.9 s | 85.2 s -> 78.0 s |
| AMD Ryzen 9 5950X (AVX2) | 14 | 10.1 s -> 2.7 s | 47.2 s -> 40.0 s |
| Intel Xeon Gold 5412U (AVX-512) | 4 | 13.3 s -> 4.5 s | 112.7 s -> 107.5 s |
| Intel Xeon Gold 5412U (AVX-512) | 16 | 7.0 s -> 1.6 s | 39.6 s -> 33.9 s |
| Intel Xeon Gold 5412U (AVX-512) | 24 | 7.8 s -> 1.8 s | 36.9 s -> 31.9 s |

## Troubleshooting background hiss on Vulkan

If speech is clear on CPU but has persistent background hiss on Vulkan, try
disabling Vulkan async execution. A user reported that this reduced or removed
the hiss with CosyVoice3 Q8_0 on Windows 10 and a Radeon RX 6600
([#1953](https://github.com/0xShug0/audio.cpp/issues/1953)).

In PowerShell, run this before starting the CLI or server from the same window.
Restart any running server for the change to take effect.

```powershell
$env:GGML_VK_DISABLE_ASYNC = "1"
```

This affects all models using Vulkan in that process and may reduce performance.
To restore the default, remove the variable and restart the application. Setting
it to `0` still disables async execution.

```powershell
Remove-Item Env:GGML_VK_DISABLE_ASYNC
```

## Rockchip NPU (RKNN) estimator

The flow decoder is the expensive half of this family: the DiT estimator runs once per Euler step
(`num_inference_steps`, default 10) over the whole utterance, and on an RK3588 it is ~79% of
synthesis. `cosyvoice3.exec_plan` voices that one stage through `librknnrt` and leaves the AR LLM
and the HiFT vocoder on the host, which is the split the reference RKNN port of this model
measured best: a quantized NPU LLM degrades the speech tokens, and a quantized HiFT adds
high-frequency artifacts.

RKNN has no runtime graph builder, so each engine is compiled offline for one fixed sequence
length. Build them on an x86_64 host from the same checkpoint the GGUF was converted from:

```bash
python3 tools/rknn/prepare_cosyvoice3_rknn_flow.py \
    --estimator-onnx flow.decoder.estimator.fp32.onnx \
    --seq-len 200 --seq-len 500 --seq-len 900 --seq-len 1100 \
    --output-dir models/CosyVoice3-RKNN
```

Then point the session at the ladder (order does not matter; the smallest engine that fits is
used, and an utterance longer than the largest engine runs the CPU graph). The ladder travels as
the `flow` component's `main` artifact, comma-separated — see
[component execution plans](../build/rockchip-npu.md#component-execution-plans):

```bash
audiocpp_cli --task clon --family cosyvoice3 --model models/CosyVoice3-GGUF/cosyvoice3-q8_0.gguf \
    --backend cpu --session-option 'cosyvoice3.exec_plan={"flow":{"impl":"rknn","artifacts":{"main":"models/CosyVoice3-RKNN/flow_estimator_seq200.rknn,models/CosyVoice3-RKNN/flow_estimator_seq900.rknn"}}}' \
    --text "..." --voice-ref assets/resources/b.wav --reference-text "..." --out out.wav
```

Build with `-DENGINE_ENABLE_RKNN=ON` (plus `ENGINE_RKNN_LIBRARY` / `ENGINE_RKNN_INCLUDE_DIR`
pointing at the board's `librknnrt`); a plan selecting `impl: rknn` throws at load in a build
without it rather than falling back silently. Each engine is ~700 MB and an utterance is padded up
to the engine's
length, so the ladder is a time trade: the estimator costs about `S^2`, and the padding is exact
(measured bit-identical to an unpadded run), not a quality one.

### What it measures on an RK3588

Measured on an Orange Pi 5 Plus (RK3588, 32 GB, `librknnrt` 2.3.2, `--backend cpu --threads 4`,
10 Euler steps, same text/seed/reference on both paths), `dit_ms` for the whole ODE loop:

| mel frames | engine (pad) | ggml CPU | RKNN |
|---|---|---|---|
| 102 | seq200 (98) | 8.48 s | 11.49 s |
| 212 | seq500 (288) | 19.14 s | 57.10 s |
| 102 | seq110 (8) | 8.48 s | 6.14 s |
| 212 | seq250 (38) | 19.29 s | 18.51 s |
| 402 | seq400 (2) | 38.87 s | 38.84 s |

The estimator on the NPU is at parity with four A76 cores running the ggml graph, so the padding is
what decides: a coarse ladder loses by 3x, a dense one breaks even above 200 frames and wins 1.38x
only at the shortest lengths. Peak RSS is 3.8-6.8 GB against 2.3-2.6 GB.

Two ceilings bound the ladder. The flow's frame count includes the prompt mel, so a 4-second
reference puts every utterance above 700 frames. And the driver's IOVA arena is 32-bit on this
kernel: one engine asks 0.7 GB at seq110 and 4.71 GB at seq900, and above about 4 GB `rknn_init`
fails with `-4` (`RKNPU: failed to allocate IOVA: -12`), which is why the ladder is loaded lazily,
one engine resident. Engines above ~700 frames are therefore unusable on this board, and long
utterances — where the estimator is 79% of synthesis — run on the ggml graph.

The fp16 cost of the graph, measured on the PC simulator against the fp32 ONNX (seq200, 106 real
frames): snr 44.0 dB, tail snr 60.5 dB, `max_abs 0.5544`, mean `-3.83689` against `-3.83806`. There
is no systematic mel bias, so no offset knob is needed.

Legacy `cosyvoice3.conv_weight_type` remains accepted but has no consumer and
does not change convolution storage. The implementation uses the shared
`cosyvoice3.weight_type` setting with its existing component storage rules.
