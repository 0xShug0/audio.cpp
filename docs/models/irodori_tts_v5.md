# Irodori-TTS v5

`irodori_tts_v5` runs the Japanese
[Irodori-TTS-v5-Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small) and
[Irodori-TTS-v5-Small-MF](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF)
checkpoints. It is a separate family from [`irodori_tts`](irodori_tts.md),
which runs v3 and v4: v5 adds a style caption, annotation tags, continuation
of preceding audio and a Duration Predictor that reads the captions. Requests
follow Python Irodori-TTS `InferenceRuntime` with one candidate.

| Checkpoint | Tasks | Sampling |
|---|---|---|
| v5 Small | `tts`, `clon`, `vdes` | Rectified flow, 40 steps, classifier-free guidance |
| v5 Small MF | `tts`, `clon` | MeanFlow, 4 steps, no runtime guidance |

## GGUF packages

Choose one file from [Irodori-TTS-v5-Small-GGUF](https://huggingface.co/audio-cpp/audio.cpp-gguf/tree/main/Irodori-TTS-v5-Small-GGUF).
Each package includes the tokenizer, text encoder and codec.

| Checkpoint | Q8_0 | F16 |
|---|---|---|
| RF | `irodori-tts-v5-small-q8_0.gguf` (default) | `irodori-tts-v5-small-f16.gguf` |
| MeanFlow | `irodori-tts-v5-small-mf-q8_0.gguf` | `irodori-tts-v5-small-mf-f16.gguf` |

## Convert

To build a package locally, convert the downloaded checkpoint together with
the Semantic-DACVAE codec; the converter embeds the model and text encoder
configurations stored in the checkpoint's metadata and the
`tokenizer/tokenizer.json` next to `model.safetensors`:

```bash
python tools/gguf/irodori_tts_v5/irodori_tts_v5_convert.py \
  --converter build/release/bin/audiocpp_gguf \
  --model models/Irodori-TTS-v5-Small/model.safetensors \
  --codec models/Semantic-DACVAE-Japanese-32dim/weights.safetensors \
  --type q8_0 \
  --output models/Irodori-TTS-v5-Small-GGUF/irodori-tts-v5-small-q8_0.gguf
```

`--type` also takes `orig` (source precision), `f16`, `bf16`, `q6_k`, `q5_k`
and `q4_k`. The k-quants need input widths that are multiples of 256, so the
3680-wide inputs of the DiT MLP outputs are stored as Q8_0.

## Quick Start

No-reference speech:

```bash
audiocpp_cli --task tts --family irodori_tts_v5 \
  --model models/Irodori-TTS-v5-Small-GGUF/irodori-tts-v5-small-q8_0.gguf \
  --backend cuda --language ja \
  --text "今日は短い確認です。やさしく、聞き取りやすい声でお願いします。" \
  --out out.wav
```

Voice cloning with a style caption:

```bash
audiocpp_cli --task clon --family irodori_tts_v5 \
  --model models/Irodori-TTS-v5-Small-GGUF/irodori-tts-v5-small-q8_0.gguf \
  --backend cuda --language ja \
  --text "どうしてもっと早く教えてくれなかったの？[ため息]私、ずっと待ってたのに。" \
  --voice-ref reference.wav \
  --request-option style_instruct="少し拗ねた様子で、ゆっくり話す。" \
  --out out.wav
```

Voice design:

```bash
audiocpp_cli --task vdes --family irodori_tts_v5 \
  --model models/Irodori-TTS-v5-Small-GGUF/irodori-tts-v5-small-q8_0.gguf \
  --backend cuda --language ja \
  --text "本日はお越しいただき、誠にありがとうございます。" \
  --request-option instruct="落ち着いた大人の男性。深く響く声。" \
  --out out.wav
```

## Request behaviour

- **Voice:** reference audio, a Speaker Inversion embedding
  (`speaker_embedding_file`, or a voice id naming `<name>.safetensors` in an
  `embeddings` directory next to the model, as for
  [`irodori_tts`](irodori_tts.md#speaker-inversion-embeddings)), or a voice
  caption (`instruct`, encoded as `Voice: <caption>`), at most one of them.
  Without any of them the voice is unconditioned and speaker guidance is off.
  A request with `no_ref=true` and reference audio or a speaker embedding is
  rejected.
- **Style:** `style_instruct` (encoded as `Style: <caption>`) combines with any
  voice source.
- **Length:** the Duration Predictor estimates the length from the text and the
  speaker, voice and style conditions; `duration_sec` overrides it and
  `duration_scale`, `min_duration_sec` and `max_duration_sec` adjust it. A
  request is generated in one pass of at most 60 seconds (1500 codec frames)
  unless `text_chunk_size` splits the text. A checkpoint trained without a
  Duration Predictor needs `duration_sec`.
- **Text limits:** up to 1024 text tokens and 256 tokens per caption; longer
  input is rejected, not truncated.
- **Reference:** the `--voice-ref` clip is mixed to mono, resampled to 48 kHz,
  loudness-normalized to -16 LUFS and cut to `reference_duration_sec` (the
  checkpoint's `ref_max_seconds` by default; `0` keeps the whole clip) before
  it is encoded. Python's list of several reference clips has no equivalent.
- **Noise:** the initial noise matches PyTorch for the same seed: the CPU
  generator on the CPU backend and the CUDA generator on GPU backends, so a CPU
  run reproduces Python's CPU output and a CUDA run Python's CUDA output.

### Annotation tags

Complete `[...]` and `<...>` annotations are kept verbatim; text normalization
applies only to the rest. `[...]` describes a non-verbal sound or an event
(`[笑い]`); its tokens are timed as one unit by the Duration Predictor.
`<name>...</name>` scope tags of the checkpoint (`<whisper>`, `<slow>`, ...)
are tokenized as single tokens and change the pace of the text they enclose.

On RF checkpoints, text guidance is split into the words and the tags: the
tags take `tag_guidance_scale` from `max(tag_guidance_min_t, guidance_min_t)`
up to `guidance_max_t` and no guidance below it. That needs one more velocity
evaluation per step, of the text with its annotations removed, which runs only
when the split changes the result: the tag scale differs from the text scale,
or the tag interval starts later than the text interval. Otherwise tags follow
the text.

### Continuation

`continuation_audio` (a WAV file) and `continuation_text` (its transcript)
continue preceding speech; the request text is what is said next. The model is
conditioned on the normalized continuation transcript followed by the new text
and on the last 1500 frames of the preceding audio, cut further so that
history and target fit the 60-second clip together. The Duration Predictor
reads the new text only, the target is limited to 59 seconds, and the output
holds only the new audio: one second of the history is decoded in front of it
as codec context and removed, also from streamed audio events. Continuation
cannot be combined with `text_chunk_size`.

### MeanFlow

v5 Small MF samples in four steps without runtime guidance; the guidance
options have no effect. The published checkpoint was distilled without voice
captions, so it rejects `instruct`; reference audio, speaker embeddings and
`style_instruct` work.

## Request Options (use with `--request-option`)

| Option | Default | Meaning |
|---|---:|---|
| `instruct` | empty | Voice caption. `caption` and `instruction` are accepted as aliases. |
| `style_instruct` | empty | Style caption: speaking style, emotion, pace. |
| `no_ref` | `true` unless a reference is given | Generate without reference audio. |
| `speaker_embedding_file` | unset | Speaker Inversion embedding used instead of reference audio; `speaker_embedding_path` is accepted as an alias. |
| `reference_duration_sec` | checkpoint | Reference length in seconds; `0` keeps the whole clip. `max_ref_sec` is accepted as an alias. |
| `continuation_audio`, `continuation_text` | unset | Preceding audio and its transcript; see [Continuation](#continuation). |
| `num_inference_steps` | `40` RF, `4` MF | Sampling steps. |
| `t_schedule_mode`, `sway_coeff` | `linear`, `-1.0` | RF Euler timestep schedule, as for [`irodori_tts`](irodori_tts.md#rf-sampling-linear-and-sway). |
| `duration_sec` | predicted | Target duration in seconds; `duration_seconds` is accepted as an alias. |
| `duration_scale` | `1.0` | Multiplier for the predicted duration. |
| `min_duration_sec`, `max_duration_sec` | `0.5`, `60` | Bounds of the generated duration; 60 seconds is also the cap. |
| `text_chunk_size`, `text_chunk_mode` | unset, `endline` | Split long text into chunks generated one after another. |
| `text_guidance_scale` | `3.0` | Text guidance; nonpositive disables the branch. |
| `speaker_guidance_scale` | `5.0` | Speaker guidance. |
| `caption_guidance_scale` | `3.0` | Voice caption guidance. |
| `style_guidance_scale` | `5.0` | Style caption guidance. |
| `tag_guidance_scale` | `5.0` | RF: annotation tag guidance; see [Annotation tags](#annotation-tags). |
| `guidance_scale` | unset | Overrides every guidance scale above. |
| `guidance_mode` | `independent` | `independent` or `alternating`. |
| `guidance_min_t`, `guidance_max_t` | `0.5`, `1.0` | Timestep interval of text and speaker guidance. |
| `caption_guidance_min_t`, `style_guidance_min_t`, `tag_guidance_min_t` | `0.7` | Lower timestep bound of caption, style and tag guidance. |
| `seed` | random | Unsigned 32-bit seed. |
| `trim_tail` | `true` | Trim trailing silence. |
| `stream_frames_per_event` | `12` | Streaming: latent frames per audio event. |

## Session Options (use with `--session-option`)

| Option | Default | Meaning |
|---|---:|---|
| `irodori_tts_v5.lora` | unset | PEFT LoRA adapter directory or `adapter_model.safetensors`; see [LoRA adapters](#lora-adapters). |
| `irodori_tts_v5.lora_scale` | `1` | Multiplier for the adapter's low-rank updates. |
| `irodori_tts_v5.weight_type` | `native` | Model weight storage type: `native`, `f32`, `f16`, `bf16`, `q8_0`. |
| `irodori_tts_v5.codec_weight_type` | `native` | DACVAE codec weight storage type. |
| `irodori_tts_v5.codec_backend` | `same` | `cpu` runs the codec on the CPU. |
| `irodori_tts_v5.mem_saver` | `true` | Release staged graphs after each request phase. |
| `irodori_tts_v5.codec_decode_chunk_steps` | `0` | Decode in windows of this many latent frames; `0` decodes at once. |
| `irodori_tts_v5.codec_encode_chunk_steps` | `0` | Encode the reference in windows of this many latent frames. |
| `irodori_tts_v5.codec_decode_overlap_steps`, `irodori_tts_v5.codec_encode_overlap_steps` | `16` | Context frames on each side of a window. |
| `irodori_tts_v5.condition_graph_arena_mb`, `irodori_tts_v5.rf_graph_arena_mb`, `irodori_tts_v5.codec_graph_arena_mb` | `256`, `768`, `512` | Graph arena sizes in MiB. |
| `irodori_tts_v5.condition_weight_context_mb`, `irodori_tts_v5.rf_weight_context_mb`, `irodori_tts_v5.codec_weight_context_mb` | `32` | Weight metadata context sizes in MiB. |

The codec decodes the whole latent and encodes the whole reference in one
graph, so its activation memory grows with the audio length; the chunk options
bound it as described for
[`irodori_tts`](irodori_tts.md#bounding-codec-memory).

## LoRA adapters

Session option `irodori_tts_v5.lora` loads a PEFT LoRA adapter written by the
Irodori-TTS trainer: a directory holding `adapter_config.json` and
`adapter_model.safetensors`, or that safetensors file with its config beside it.
The adapter must come from the same v5 checkpoint family as the model file. The
trainer's `lora_r`, `lora_alpha`, `lora_bias` `none` or `all`, every
`lora_target_modules` preset, regular expression or suffix list, and
`lora_modules_to_save` (the Duration Predictor by default) are supported; DoRA,
QALoRA, a PEFT `lora_bias` inside the LoRA layer and transposed
(`fan_in_fan_out`) factors are rejected. The v5 Small MF checkpoint takes the
same adapters as v5 Small.

```bash
audiocpp_cli --task tts --family irodori_tts_v5 \
  --model models/irodori-tts-v5-small-q8_0.gguf \
  --backend cuda --language ja \
  --text "こんにちは、これは学習した声です。" \
  --session-option irodori_tts_v5.lora=adapters/my-voice \
  --out out.wav
```

The adapter is merged into the weights while the session loads them, before
the conversion to `irodori_tts_v5.weight_type`, and the model file is not
changed. A session therefore holds one adapter: use another adapter, or none,
by creating a new session.

`irodori_tts_v5.lora_scale` (default `1`) multiplies the low-rank updates only.
The modules the adapter saved whole (`modules_to_save`, including bare
parameters such as `duration_predictor.null_speaker`) always replace the base
ones, whatever the scale, and so do the biases of `lora_bias` `all`; leave the
adapter out to get the base model. Python Irodori-TTS has no strength setting,
so `1` is what it runs.

An adapter whose tensors are missing from the checkpoint or have other shapes,
one that leaves part of a saved module out, and one whose saved
`duration_predictor.bracket_codes` table differs from the model's are
rejected as invalid session options.

## Validation

End-to-end outputs are compared with Python Irodori-TTS on the CPU backend,
using the original-precision GGUF and the same seed, for no-reference,
reference, voice and style caption, explicit and scaled duration, annotation
tag, continuation and MeanFlow requests: lengths match and the waveforms differ
only by floating-point accumulation over the sampling steps. CUDA output
differs from CPU output for the same seed, because the initial noise follows
torch's CUDA generator and the kernels accumulate differently. The text,
duration and guidance unit tests compare against values from the Python
implementation and need no checkpoint. `irodori_tts_v5_session_test` takes the
RF and MF GGUFs and a reference clip: streamed continuation and synthesis emit
several audio events that add up to the returned audio, and `no_ref=true` with
reference audio is rejected on both checkpoints. Streamed audio is decoded in
codec windows, so it differs from offline output by float rounding.

## Limitations

- No published package; convert locally.
- No reference cache across requests.
- One LoRA adapter per session; it is merged at load.
- A request returns a single waveform; Python's `num_candidates` has no
  equivalent.
