# CrisperWhisper 2.0

> [!WARNING]
> If SOXR is unavailable, a built-in resampler is used. Output may differ from the SOXR path.

[CrisperWhisper 2.0 Large](https://huggingface.co/nyralabs/CrisperWhisper2.0_large)
is a Whisper encoder-decoder model for verbatim and intended transcription.
The model weights and generated outputs use the upstream non-commercial research
license. See the checkpoint's license before using or redistributing them.

| Field | Value |
|---|---|
| Family | `crisperwhisper` |
| Tasks | `asr`, `align` |
| Modes | ASR: `offline`, `streaming`; alignment: `offline` |
| Output | Transcript and optional word timestamps |
| Long-form audio | Continuation windows up to 30 seconds; each starts where the previous one's last kept word ends |
| Languages | Explicit Whisper language codes; English by default |

The BF16, Q8_0 and Q4_K GGUF packages contain the tokenizer and configuration. Use
`crisperwhisper-2-large-q8_0.gguf` or `crisperwhisper-2-large-q4_k.gguf` for smaller packages; no external tokenizer
files are required.

## Plain Whisper checkpoints

The family also runs plain Whisper checkpoints, such as
[openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo)
and its fine-tunes. When the tokenizer has no CrisperWhisper mode tokens
(`[verbatim_1]`), the prompt skips them and puts the previous window's text after
`<|startofprev|>`, as Whisper was trained. `verbatim` and `intended` then give the
same prompt, and `verbatimize` is refused. Token suppression (`suppress_tokens`)
and the word-timestamp heads (`alignment_heads`) come from each checkpoint's
`generation_config.json`, as for CrisperWhisper. On audio longer than one window,
a plain checkpoint commits only the words that start before the next window:
CrisperWhisper skips the audio its context prompt already covers, while Whisper
transcribes every window from its start. The loader log still shows the family's
display name, "CrisperWhisper 2.0".

| Package | Checkpoint | License |
|---|---|---|
| `whisper_large_v3_turbo_q8_0` | [openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) | MIT |
| `thewhisper_large_v3_turbo_q8_0` | [TheStageAI/thewhisper-large-v3-turbo](https://huggingface.co/TheStageAI/thewhisper-large-v3-turbo), a fine-tune of turbo | CC BY 4.0 (base model MIT) |

Both packages are Q8_0 GGUFs converted from the original safetensors.

Convert them like CrisperWhisper (see [Conversion](#conversion)), for example with
`--type q8_0`. The converter keeps the tensors it does not quantize (convolutions,
norms, biases) in the source type, so cast a checkpoint stored in FP32 (such as
TheWhisper large-v3-turbo) to F16 first to get the layout and size of turbo, whose
weights are F16: 587 tensors, 232 of them Q8_0, about 934 MB.

## CLI

```bash
audiocpp_cli --task asr --family crisperwhisper \
  --model models/CrisperWhisper2.0-GGUF/crisperwhisper-2-large-bf16.gguf \
  --backend cuda --audio speech.wav \
  --request-option language=en \
  --text-out transcript.txt --words-out words.json --log
```

Use `transcription_mode=intended` for cleaned transcription, including normalized
numbers. The default `verbatim` mode preserves disfluencies and vocal events.
Language is supplied explicitly; it is not automatically detected.

To restore disfluencies in a known clean transcript, use
`--request-option transcription_mode=verbatimize --text "Your clean transcript"`.
This mode requires audio no longer than 30 seconds.

To align an existing transcript, use `--task align --text "The words spoken"`
with `--audio` and `--words-out`. Alignment first transcribes the recording,
then maps the supplied words onto those timestamps. Unmatched words are
interpolated between neighboring anchors; they are not independently detected
in the audio. Alignment supports long recordings in offline mode.

Long recordings are processed in continuation windows of up to 30 seconds. Each
window receives the last confirmed words as context. With the default
`audio_chunk_mode=auto`:

- The next window starts where the last word kept from the previous one ends,
  as openai/whisper `transcribe()` does with word timestamps, so a window that
  ends early does not drop the rest of its audio.
- Words that end within 1 second of the window edge, words that could not be
  aligned and the last word of a window that ran out of tokens are left to the
  next window. Each window starts at least 1 second after the previous one.
  Shorter chunk settings shrink both margins: the edge margin is at most
  `audio_chunk_overlap_sec` and a quarter of `audio_chunk_duration_sec`, the
  minimum advance at most a quarter of it. If a window ends with end-of-text,
  every word of it reaches into the margin and the next window could not start
  at the first one, the window steps like `fixed`: it commits the words that
  start before the margin and the next window starts at the margin.
- If the last window stops with at least 2 seconds left and 1 second of speech
  energy after its last word, the rest is decoded too.

`audio_chunk_mode=auto_overlap` plans the windows like `auto`, but each one
starts `audio_chunk_overlap_sec` before the previous one's last kept word ends.
The context ends with those words and the model transcribes only what follows
its context; as with the overlapping `fixed` windows, the window hears those
words again. A window that starts right after them can make the `intended`
mode resume after a later repeat of the context's last words and skip the
speech in between. The overlap costs extra windows (about 10 % at the default
30 s / 4 s; with short windows, lower `audio_chunk_overlap_sec`). Plain Whisper
checkpoints transcribe each window from its start, so they keep the `auto`
plan.

`audio_chunk_mode=fixed` keeps the constant plan: overlapping windows every
`audio_chunk_duration_sec - audio_chunk_overlap_sec` seconds. Audio of at most
one window is decoded the same way in every mode.

`--mode streaming` emits newly committed text
after each window. It requires the complete input recording; it is not live PCM
or causal streaming. Concatenate text deltas to obtain the final transcript.

## Server

Register separate model IDs for transcription and alignment in the server config:

```json
{
  "host": "127.0.0.1",
  "port": 8080,
  "backend": "cuda",
  "lazy_load": true,
  "models": [
    {
      "id": "crisperwhisper",
      "family": "crisperwhisper",
      "path": "/path/to/crisperwhisper-2-large-q8_0.gguf",
      "task": "asr",
      "mode": "streaming"
    },
    {
      "id": "crisperwhisper-align",
      "family": "crisperwhisper",
      "path": "/path/to/crisperwhisper-2-large-q8_0.gguf",
      "task": "align",
      "mode": "offline"
    }
  ]
}
```

```bash
audiocpp_server --config server.json --log

curl http://127.0.0.1:8080/v1/audio/transcriptions \
  -F model=crisperwhisper -F file=@speech.wav -F language=en -F stream=true

curl http://127.0.0.1:8080/v1/audio/alignments \
  -F model=crisperwhisper-align -F file=@speech.wav \
  -F language=en -F 'text=The words spoken in the recording.'
```

Omit `stream=true` for a final transcription response. Streaming emits ordinary
`transcript.text.delta` events after each continuation window; it does not accept
live microphone chunks. See [usage](../usage.md) for server options.

## Common Options

| Option | Default | Meaning |
|---|---|---|
| `--audio` | Required | Input recording. |
| `--text-out` | None | Save the transcript. |
| `--words-out` | None | Save word timestamps as JSON; also enables timestamp output. |
| `--mode` | `offline` | `offline` or window-based `streaming`. |

## Request Options (use with `--request-option`)

| Option | Default | Meaning |
|---|---|---|
| `language` | `en` | Whisper language code, such as `de`, `fr`, `es`, or `ja`. |
| `transcription_mode` | `verbatim` | `verbatim`, `intended`, or `verbatimize` with a clean transcript supplied through `--text`. |
| `return_timestamps` | `false` | Return word timestamps. |
| `max_tokens` | `256` | Maximum generated tokens per window, up to 439 and limited by remaining decoder context. |
| `audio_chunk_mode` | `auto` | `auto` starts each window at the last kept word of the previous one; `auto_overlap` starts it `audio_chunk_overlap_sec` earlier (CrisperWhisper checkpoints; plain Whisper uses `auto`); `fixed` steps by duration minus overlap; `none` requires at most 30 seconds. |
| `audio_chunk_duration_sec` | `30` | Encoder window length, at most 30 seconds. |
| `audio_chunk_overlap_sec` | `4` | Overlap between `fixed` windows; in `auto` and `auto_overlap`, caps the margin at the window edge; `auto_overlap` starts each window this far before the previous one's last kept word ends. Must be less than window length. |

On the CPU backend the encoder GELUs use the vectorized approximate erf
(`ggml_gelu_erf_approx`) instead of the scalar `erff` loop; other backends,
which have no kernel for it, keep exact erf.

## Session Options (use with `--session-option`)

| Option | Default | Meaning |
|---|---|---|
| `crisperwhisper.weight_type` | `native` | Matmul weight storage override. |
| `crisperwhisper.attention` | `auto` | Encoder self-attention: `flash` runs it through `ggml_flash_attn_ext`, so the `[heads, 1500, 1500]` score matrix is never stored; `eager` keeps explicit matmul + softmax; `auto` takes `flash` where the backend supports it (not on Volta/Turing CUDA, see the shared attention policy). Rounding differs between the two, so a word can occasionally change. |

## Conversion

Convert the original checkpoint with the standard GGUF tool. Configuration,
tokenizer, license, and model spec are embedded in the resulting file.

```bash
audiocpp_gguf --input /path/to/checkpoint/model.safetensors \
  --root /path/to/checkpoint --family crisperwhisper \
  --model-spec model_specs/crisperwhisper.json --type orig \
  --output crisperwhisper-2-large-bf16.gguf
```
