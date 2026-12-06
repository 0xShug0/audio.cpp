# Qwen-Audio-Jev Tiny

[Qwen-Audio-3.1-Jev-Tiny](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny)
answers a question about audio with a probability, a choice among supplied labels,
or a rating over ordered levels. It combines a five-layer Qwen3 audio encoder,
an audio adaptor, a Qwen3.5-0.8B backbone and three decision heads.

| Field | Value |
|---|---|
| Family | `qwen_audio_jev` (core, supported) |
| Task | `cls` |
| Modes | Offline and streaming |
| Inputs | Audio and a question through `--text` |
| Output | Structured JSON through `custom_schema_output` |
| Weights | [BF16 / F16 / Q8 GGUF](https://huggingface.co/audio-cpp/Audio-Decision/tree/main/qwen-audio-jev) or native BF16 safetensors |
| License | [CC BY-NC-SA 4.0](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny/blob/main/LICENSE), non-commercial |

## Usage

Ask whether a proposition is true with the `noul` head:

```bash
build/debug/bin/audiocpp_cli --task cls --family qwen_audio_jev \
  --model /path/to/qwen-audio-3.1-jev-tiny-bf16.gguf \
  --backend cuda --threads 8 --audio speech.wav \
  --text "Has the speaker finished their current conversational turn?" --log
```

Choose among labels:

```bash
build/debug/bin/audiocpp_cli --task cls --family qwen_audio_jev \
  --model /path/to/qwen-audio-3.1-jev-tiny-bf16.gguf \
  --backend cuda --threads 8 --audio speech.wav \
  --text "What language is being spoken?" \
  --request-option decision_type=choice \
  --request-option 'criteria=["English","French","German","Japanese"]' --log
```

For `decision_type=score`, supply an ordered JSON array of level descriptions.
The returned score is the expected zero-based level index. Choice returns the
selected label and its distribution; Noul returns the probability that the
proposition is true. The question ID defaults to `q1`; set `question_id` to preserve an upstream
request identifier. Choice also accepts an ordered object mapping option names
to descriptions or null, preserving the supplied option order.

An optional `--voice-ref comparison.wav` supplies a second recording as
`audio_1`; the main recording is `audio_0`. Refer to those IDs in the question
for comparisons such as speaker verification. Set
`audio_roles=["reference","comparison"]` when the first recording is a reference
and the second is the comparison recording. Roles otherwise default to `input`.

## Streaming

```bash
build/debug/bin/audiocpp_cli --task cls --mode streaming --family qwen_audio_jev \
  --model /path/to/qwen-audio-3.1-jev-tiny-bf16.gguf \
  --backend cuda --threads 8 --audio speech-16k-mono.wav \
  --text "Is anyone speaking in this audio?" \
  --request-option pad_final_chunk=true --log
```

Streaming accepts mono 16 kHz PCM and produces one decision per 2,560 samples
(160 ms). C++ callers use `start_stream()`, `process_audio_chunk()` and
`finish_stream()`. Decisions are custom output artifacts with schema
`qwen_audio_jev.stream_step.v1`; the final result contains the complete step list
under `qwen_audio_jev.streaming.v1`. Incoming packets may contain partial or
multiple 160 ms windows.

The audio encoder processes independent windows, while the framework Qwen3.5
decode session retains causal state. A new stream resets that state. A final
partial window is rejected unless `pad_final_chunk=true`; padded results retain
the original input's end sample and report the padding count.

Question tokens and audio tokens share the configured context. Increasing
`qwen_audio_jev.context_size` increases the streaming KV allocation. Start a new
stream when the context is full. Streaming accepts one recording per stream.

## Options

| Request option | Default | Meaning |
|---|---|---|
| `decision_type` | `noul` | `choice`, `noul` or `score` |
| `question` | None | Alternative to `--text`, used by the WebUI question field |
| `criteria` | Noul true/false descriptions | Choice array or ordered label-to-description/null object; Score level array; Noul `[0,1]` or true/false descriptions |
| `question_id` | `q1` | Identifier retained in the prompt and returned answers |
| `audio_roles` | All `input` | JSON array of `input`, `reference` or `comparison`, one per recording |
| `score_values` | None | Increasing numerical values for Score levels; adds `mapped_score` |
| `pad_final_chunk` | `false` | Explicitly zero-pad the last partial streaming window |

| Session option | Default | Meaning |
|---|---|---|
| `qwen_audio_jev.weight_type` | `native` | `native`, `f32`, `f16`, `bf16` or `q8_0` |
| `qwen_audio_jev.context_size` | `2048` | Combined question/audio context, 256–8192 tokens |

Offline audio is converted to mono 16 kHz. Its frontend uses 128-bin Whisper
log-Mel features. Audio beyond 60 seconds is encoded in the checkpoint's
6,000-frame windows, then combined into one question context.

## Conversion

Download the complete upstream checkpoint, including the tokenizer, config,
shard index, weights and license files. Then run:

```bash
python tools/gguf/qwen_audio_jev_convert.py --source /path/to/Qwen-Audio-3.1-Jev-Tiny \
  --output /path/to/qwen-audio-3.1-jev-tiny-bf16.gguf
```

The default `--type orig` preserves native weight precision. `--type q8_0`
produces a quantized package. Configuration, tokenizer and license notices are
embedded for standalone loading. GGUF conversions retain the upstream
non-commercial, attribution and share-alike terms.

## Reference validation

`tests/qwen_audio_jev/reference.py` exports prepared inputs and decision logits
through the official Hugging Face implementation. The `qwen_audio_jev_reference`
model-test target compares those inputs against native inference. Both require
external weights; generated fixtures stay outside the source tree.

Source: [QwenAudio/Qwen-Audio-Jev](https://github.com/QwenAudio/Qwen-Audio-Jev).

## Measured accuracy

Measured **2026-12-03**, on an **RTX 5090 / CUDA**, using a Debug build and
8 CPU threads. The comparison covers all **150 available upstream labelled
examples across 30 tasks**: 140 offline requests and 10 streaming requests.
The five intelligibility examples were not tested because their publisher audio
is not bundled.

| Metric | Official Python BF16 | audio.cpp F16 | audio.cpp Q8 |
|---|---:|---:|---:|
| Choice accuracy (65 clips) | 53/65 (81.54%) | 54/65 (83.08%) | 53/65 (81.54%) |
| Yes/no accuracy (35 clips) | 28/35 (80.00%) | 28/35 (80.00%) | 28/35 (80.00%) |
| Rating normalized MAE (40 clips, lower is better) | 0.2110 | 0.2106 | 0.2151 |
| Streaming VAD accuracy (1,000 windows) | 97.50% | 97.80% | 97.00% |
| Streaming SNR-level accuracy (70 labelled windows) | 50.00% | 48.57% | 50.00% |

Choice uses exact labels; yes/no and VAD use a 0.5 probability threshold.
Rating error uses each request's explicit numerical mapping, normalized by its
range. SNR uses the most probable level and excludes upstream's undefined
`-100` windows.

Q8 agrees with Python on all 100 offline classification decisions; F16 agrees
on 99/100. These are tutorial-example results, not a full dataset benchmark.
F16 uses FP32 projection accumulation. Python uses SDPA and the official Torch
fallback without optional FLA/causal-conv1d kernels.

Reference source: `144576d77fe302426c5bb5edc6acbcd68ccd1635`;
weights: `63057b786f90c0faf5a98ffaa285e05c9bb76a5d`.
Further performance and VRAM results are in the
[HF README](https://huggingface.co/audio-cpp/Audio-Decision/blob/main/qwen-audio-jev/README.md#validation).
