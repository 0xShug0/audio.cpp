# ZONOS3-Small

`zonos3_small` is a community port of Zyphra's ZONOS3-Small, a 61B-parameter speech and text model, from the
[ZONOS3-Small runtime](https://github.com/Zyphra/ZONOS3-Small) (PyTorch + CuTe DSL). It covers text-to-speech,
cloning from reference audio, transcription (optionally with speaker labels or pause marks) and speech translation.

## Model

| Field | Value |
|---|---|
| Family | `zonos3_small` |
| Tasks | `tts`, `clon`, `asr` |
| Modes | `offline`; `streaming` for `tts` and `clon` |
| Languages | Multilingual. Tested with `en`, `es`, `ja`. `language` only selects the text normalizer. |
| Default package | `zonos3_small_q8_0` |
| Output | 44.1 kHz mono |

## Build

```bash
cmake -S . -B build/zonos3 -DCMAKE_BUILD_TYPE=Release \
  -DAUDIOCPP_MODEL_SET=custom -DAUDIOCPP_MODELS=zonos3_small
cmake --build build/zonos3 -j 8 --target audiocpp_cli audiocpp_server
# CUDA: add -DENGINE_ENABLE_CUDA=ON (and, for example, -DCMAKE_CUDA_ARCHITECTURES=90 on H100)
```

`zonos3_small` is an alias of the `zonos3` target; the build also contains ZONOS3-Mini.

## Weights

```bash
python3 tools/model_manager_v2.py install zonos3_small_q8_0 --models-root models
```

| Package | Backbone | Size | Use |
|---|---|---:|---|
| `zonos3_small_q8_0` (default) | `backbone-q8_0.gguf` (65.2 GB): Q8_0 experts and matrices | 68 GB | Closest to the reference |
| `zonos3_small_q4_0` | `backbone-q4_0.gguf` (35.6 GB): Q4_0 experts, Q8_0 matrices | 39 GB | Less memory |

Both packages also hold `refcomp.gguf` (0.51 GB), the wave encoder `wave-encoder.gguf` (0.44 GB) and the full-size
MR-iSTFT decoder `zac.gguf` (2.2 GB, the ZONOS3-Mini file). A session loads all four.

Pass the backbone file as `--model`; the other files are found next to it. The backbones embed
`model_specs/zonos3_small.json`, so the CLI and server run from any directory.

For a smaller download, replace the package ID with `zonos3_small_q4_0` and use `backbone-q4_0.gguf` below.
In the [original measurements](../reports/zonos3_small_validation.md), a resident Q8_0 session used 61–64 GiB of VRAM on an H100. Q4_0 used about 36 GiB. Staging experts reduced VRAM use at the cost of slower decoding.

## Quick Start

```bash
M=models/ZONOS3-Small-GGUF/backbone-q8_0.gguf

# Text to speech (no voice: the model picks one)
build/zonos3/bin/audiocpp_cli --task tts --family zonos3_small --model $M --backend cpu --threads 32 \
  --text "Hello from audio.cpp." --seed 7 --out out.wav

# Cloning from reference audio (1-240 s); the transcript is optional
build/zonos3/bin/audiocpp_cli --task clon --family zonos3_small --model $M --backend cpu --threads 32 \
  --text "Hello from audio.cpp." --voice-ref voice.wav --reference-text "What the voice says." --out clone.wav

# Streaming
build/zonos3/bin/audiocpp_cli --task tts --family zonos3_small --model $M --mode streaming \
  --text "Hello from audio.cpp." --out stream.wav

# Transcription, with speaker labels, with pause marks, or translated
build/zonos3/bin/audiocpp_cli --task asr --family zonos3_small --model $M --audio speech.wav
build/zonos3/bin/audiocpp_cli --task asr --family zonos3_small --model $M --audio meeting.wav \
  --request-option speaker_labels=true
build/zonos3/bin/audiocpp_cli --task asr --family zonos3_small --model $M --audio speech.wav \
  --request-option target_language=French
```

Output is 44.1 kHz mono. Input and reference audio are mixed to mono and resampled to 44.1 kHz.

### Text

- Non-speech tags are respelled the way training spelled them: `[laughs]`, `<laugh>` and `[LAUGHING]` become
  `[Laughter]`, `[door slams]` becomes `[Door Slams]`, and markup such as `**bold**` or `<b>` is removed.
- With `language` set, the text between `[speaker:k]` / `[pause:x]` tags goes through the
  [shared text normalizer](../framework/text_normalization.md) of [ZONOS3-Mini](zonos3.md) (or zyphra-textnorm when
  linked), which writes numbers and symbols as words. Without it the text is read as typed.
- `[pause:x]` tags under 0.35 s are dropped, and a quotation mark enclosing the whole text is removed.
- A `[pause:x]` tag of 0.35 s or more (or `pauses=true`) turns on pause mode: the model pauses at the tags and
  nowhere else. A paused text with `[speaker:k]` tags must open with one; each speaker turn is then its own exchange.
- `instruction` (the server's OpenAI-style `instructions` field) adds free text to the system turn, such as a
  speaking style.

Text longer than `text_chunk_size` code points (1000) is split with the framework chunker. Each chunk keeps the
voice: without `--voice-ref`, later chunks clone the first chunk's speech with its text as the transcript. A text
with speaker tags is never split.

### Voices

ZONOS3-Small has no built-in voices. `--voice-ref` audio is encoded by the wave encoder into 15 Hz latents, which the
reference compressor turns into prompt rows; a session caches the latents of its most recent clips
(`zonos3_small.voice_cache_slots`). To encode a voice once, write its latents and reuse them:

```bash
build/zonos3/bin/audiocpp_cli --task clon --family zonos3_small --model $M \
  --voice-ref voice.wav --request-option encode_reference_only=true --out-dir voice/
# voice/zonos3_small_reference_latents.npy, float32 [T,1024]
build/zonos3/bin/audiocpp_cli --task clon --family zonos3_small --model $M --text "..." \
  --request-option reference_latents_file=voice/zonos3_small_reference_latents.npy --out out.wav
```

Use wave-encoder latents from ZONOS3-Small. Codec codes from ZONOS3-Mini are incompatible.

### Transcription

Audio longer than 300 s is transcribed in windows cut at the quietest half second of each window's last 30 s; each
window receives the most recent words of the transcript so far, within a 256-token instruction budget shared with
`instruction` and `speaker_labels`. The request text (`--text`, or the server's `prompt` / `text` field) is the speech
just before the recording and starts that context. `speaker_labels` and `pauses` exclude each other. Translation takes
up to 600 s in one prompt. Transcripts are decoded greedily unless `temperature` is set.

## Request Options (use with `--request-option`)

| Option | Type / values | Default | Description |
|---|---|---|---|
| `language` | `auto`, `en_us`, `en_gb`, `fr_fr`, `de`, `es`, `it`, `pt_br`, `ja`, `cmn`, `ko` (aliases `en`, `fr`, `pt`, `zh`) | `auto` | TTS text normalizer; `auto` reads the text as typed. |
| `text_normalization` | `bool` | `true` | Apply the normalizer when `language` is set. |
| `seed` | `int` | random | Sampler seed. Chunk or window `i` uses `seed + i`. |
| `max_tokens` | `int` | see description | TTS: 15 Hz frames per chunk, default `15 * (5 + 0.3 * code points)`, at most 9000 (the cap on all turns of a paused dialogue). ASR: tokens per window, default `64 + 12` per second. |
| `temperature` | `float` | 0.75 speech, 0 text | Sampling temperature; 0 decodes greedily. |
| `top_k` | `int` | 80 speech, 0 text | Candidates per codebook, capped at 128 (ties keep the lowest id); 0 = no limit. |
| `top_p` | `float` | 0.69 speech, 1 text | Nucleus probability (mass before each candidate). |
| `repetition_penalty` | `float` | `2.4` | Penalty on codes of codebooks 0-5 seen in the last 96 frames. |
| `instruction` | `string` | - | Free text in the system turn. |
| `pauses` | `bool` | `false` | TTS: pause mode. ASR: mark gaps of 0.35 s or more as `[pause:x]`. |
| `reference_text` | `string` | - | Transcript of the reference clip or latents. |
| `reference_latents_file` | path | - | `.npy` wave-encoder latents `[T,1024]` instead of `--voice-ref`; the first 3600 frames (240 s) are used. |
| `encode_reference_only` | `bool` | `false` | Return the `--voice-ref` latents as an `.npy` artifact without generating speech. |
| `speaker_labels` | `bool` | `false` | ASR: label speaker turns as `[speaker:k]`. |
| `target_language` | `string` | - | ASR: translate into this language (a name such as `French`) instead of transcribing. |
| `headroom_db` | `float` 0..24 | `3.0` | Output attenuation in dB (the codec's headroom). |
| `text_chunk_size` | `int` | `1000` | Maximum code points per long-form chunk. |
| `text_chunk_mode` | `word_budget`, `tag_aware`, `japanese`, `endline` | `word_budget` | Framework chunking policy. |

## Session Options (use with `--session-option`)

| Option | Type / values | Default | Description |
|---|---|---|---|
| `zonos3_small.exec_plan` | JSON | `{}` | Placement of the wave encoder (`wave_encoder`) and reference compressor (`refcomp`): `impl` is `ggml`, and `backend` is `cpu` (the default) or the session backend. For a CUDA session, use `{"wave_encoder":{"backend":"cuda"},"refcomp":{"backend":"cuda"}}` to speed up long recordings at the cost of about 1 GiB more VRAM. |
| `zonos3_small.voice_cache_slots` | `int` | `4` | Clips whose latents a session keeps; 0 disables the cache. |
| `zonos3_small.reuse_prefill` | `bool` | `false` | Keep one exact cloning prefill in CPU memory for repeated requests in the same session. |
| `zonos3_small.stream_chunk_frames` | `int` 1..64 | `16` | Maximum frames per streamed decoder chunk. |

The [shared MoE session controls](../usage.md#shared-moe-session-controls) (`moe_disk_experts`,
`moe_cpu_expert_layers`, ...) apply to the 47 MoE layers. The staged expert cache needs at least 16 slots (twice
top-8).

### Repeated cloning prompts

To try different seeds for one line, run [a request sequence](../usage.md#batch-inputs) with
`--task clon --backend cpu --session-option zonos3_small.reuse_prefill=true`. Each request still compresses
its reference, samples fresh codes and decodes the audio. If the token rows, override mask and compressed
reference match the saved prompt byte for byte, the backbone restores its state and first audio logits.
With `--log`, `zonos3_small.prefill_reused` is 1 on a hit and 0 on a miss. The staged expert cache resets at
the start of every generation, including on a hit.

The snapshot stays in the session's RAM until replaced, until the backbone grows its state allocation, or
until the session closes. Its payload is limited to 160 MiB per session, independently of the voice latent
cache. Even if `voice_cache_slots` is zero, an enabled snapshot retains prompt tokens and the
compressed voice in memory. Leave reuse off for sessions shared across callers.

Reuse requires 2–256 prompt rows and an allocated capacity of at most 1024 rows. Capacity includes
the generation budget, rounds up in blocks of 256 and never shrinks within a session. Larger prompts,
larger allocations and non-CPU backends use the ordinary prefill path.

## Limitations

- The wave encoder and reference compressor require Flash Attention on their assigned backend.
- Repetitive text can cause repeated speech at chunk boundaries.
- Without a reference voice, some seeds produce silence. Try another seed or supply a recording.
- Streaming supports speech output only. Transcription is offline.
- Chat, captioning, sound generation, continuation, incremental text input and multiple reference voices in one request are unsupported.

## Conversion

`tools/gguf/zonos3_small_convert.py` converts an artifact directory of the ZONOS3-Small runtime (the `zonos3/` folder
of the model repository, or the output of `python -m zonos3.convert`) on the CPU, in one to three minutes per backbone
on a many-core host. The packages were converted from the step-307900 artifact of this revision:

```bash
pip install numpy gguf
hf download Zyphra/ZONOS3-Small --revision 39209811e793187767dc8cd633aee2314c5b44ae --include "zonos3/*" \
  --exclude zonos3/lm_experts_q8.safetensors zonos3/lm_experts_nvfp4.safetensors --local-dir ZONOS3-Small
python tools/gguf/zonos3_small_convert.py --artifact ZONOS3-Small/zonos3 \
  --out-dir models/ZONOS3-Small-GGUF --model-spec model_specs/zonos3_small.json
python tools/gguf/zonos3_small_convert.py --artifact ZONOS3-Small/zonos3 \
  --out-dir models/ZONOS3-Small-GGUF --only backbone --experts q4_0 --model-spec model_specs/zonos3_small.json
# then place zac.gguf from Zyphra/ZONOS3-Mini (gguf/) next to them
```

The first command writes `refcomp.gguf`, `wave-encoder.gguf` (the encoder's F32 weights and its 44.1 to 44.16 kHz
resampling kernel) and `backbone-q8_0.gguf`.

`--experts` takes `q8_0`, `q4_0`, `f16` or `bf16`, `--dense` `q8_0`, `f16` or `bf16`. An artifact with only 8-bit
experts (`lm_experts_q8.safetensors`) is dequantized before re-quantizing.

## License

The weights are Apache-2.0 ([model card](https://huggingface.co/Zyphra/ZONOS3-Small)). The runtime code is ported
from [Zyphra/ZONOS3-Small](https://github.com/Zyphra/ZONOS3-Small) at commit `99ff37c7be17` (Apache-2.0); the codec
files are those of [Zyphra/ZONOS3-Mini](https://huggingface.co/Zyphra/ZONOS3-Mini) (Apache-2.0). The optional
zyphra-textnorm normalizer (MIT) is linked only with `AUDIOCPP_ZONOS3_TEXTNORM`.
