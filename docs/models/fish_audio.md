# Fish Audio S2 Pro

Fish Audio S2 Pro is wired as `--family fish_audio` for offline and streaming
text to speech (`--task tts`) and reference voice cloning (`--task clon`). The
integration supports standalone GGUF packages, session-level reference caching,
framework text chunking for long-form text, and Fish-style multi-reference
conditioning.

## Install

```bash
python3 tools/model_manager_v2.py install fish_audio_s2_pro_q8_0
```

The default package installs:

```text
models/Fish-Audio-S2-Pro-GGUF/fish-audio-s2-pro-q8_0.gguf
```

> [!TIP]
> **Quantization:** Need to run on 6 GB or 8 GB consumer GPUs? See the [Fish Audio S2 Pro GGUF Quantization Recipe (Q6_K & Q4_K)](../proposals/fish_audio_quantization_recipe.md) to save up to **1.82 GB VRAM** while maintaining crystal clear speech synthesis.

## Quick Start

Text-to-speech:

```bash
audiocpp_cli --task tts --family fish_audio \
  --model models/Fish-Audio-S2-Pro-GGUF/fish-audio-s2-pro-q8_0.gguf \
  --backend cuda \
  --text "Hello from Fish Audio." \
  --out out.wav
```

Reference voice clone:

```bash
audiocpp_cli --task clon --family fish_audio \
  --model models/Fish-Audio-S2-Pro-GGUF/fish-audio-s2-pro-q8_0.gguf \
  --backend cuda \
  --text "The final render is ready for review." \
  --voice-ref assets/resources/b.wav \
  --reference-text "Some call me nature. Others call me Mother Nature." \
  --out out_ref.wav
```

## Directions in the text

S2 Pro follows directions written in square brackets in the text, such as
`[whispering]`, `[laughing]` or `[warm and happy]`. They are not limited to a
fixed list; see Fish Audio's
[emotion reference](https://docs.fish.audio/api-reference/emotion-reference).
The text reaches the model as written.

Long text is chunked in `tag_aware` mode by default: the same word and CJK
budget splitting as `word_budget`, but a chunk never ends inside a bracket, as
in fish-speech, which splits only between speaker turns.
`word_budget` splits at spaces and can cut a direction such as
`[whisper in small voice]` in two; the model then reads the second half aloud.

## Streaming

Add `--mode streaming` to either CLI example to emit audio while the AR model
generates codes. The codec retains its causal attention and convolution state
within each text chunk and resets that state at chunk and request boundaries.
The streaming graph is reused between requests; offline decoding is unchanged.

For HTTP streaming, configure the model with `"mode": "streaming"` and send
`"stream_format": "sse"` to `/v1/audio/speech`. Each `speech.audio.delta` contains
only new PCM audio, not a growing prefix. See the [server API](../../app/server/README.md)
for the streaming response format. The complete text is supplied up front;
this is output streaming, not incremental text input.

## Native Batching

Offline Fish Audio sessions implement native batching
(`IBatchedOfflineVoiceTaskSession::run_batch`), so the server's
[`/v1/tasks/batch`](../../app/server/api.md#post-v1tasksbatch) generates up to
four requests together: each slow-AR step and each fast-AR codebook step runs
once for all of them, which reads the weights once instead of once per
request. The model must be configured with `mode=offline`.

- Batches run at 2 or 4 sequences (CUDA graphs are captured per shape); three
  requests run as a batch of 4 with one idle lane, and more than four are split
  into batches of up to four, longest text first. A lone request takes the
  single-request path, so `run_batch` of one request equals `run`.
- Each request keeps its own prompt (prefilled into its own KV lane), seed,
  sampling options and repetition window. A request ends at `im_end` or its
  `max_new_tokens`; its audio is decoded and reported at once, by request
  index, while the others go on.
- Requests above `text_chunk_size` are split as in `run()`; chunk *k* of
  every request in a batch is generated together.
- Batched sequences are not token-identical to `run()`: the batched slow step
  rounds attention differently, as any change of attention shape does. A batch
  gives the same audio for the same requests, seeds and batch composition; the
  attention length is the batch's longest prompt plus its `max_new_tokens`.
- Batching needs the device fast-AR sampler (CUDA or HIP) and `top_k` up to
  256. Other backends, and requests outside that, run one after another.
- Each extra sequence adds its own slow-AR KV cache (36 layers x K/V x attention
  rows x 8 heads x 128, F16 on CUDA): about 220 MiB at 1,500 rows. The weights
  are shared.

## Model

| Field | Value |
|---|---|
| Family | `fish_audio` |
| Tasks | `tts`, `clon` |
| Modes | `offline`, `streaming` |
| Model path | `models/Fish-Audio-S2-Pro-GGUF/fish-audio-s2-pro-q8_0.gguf` |
| Languages | Model auto-handles language; tested paths cover English and Chinese-style prompts |
| Voice input | Optional reference WAV through `--voice-ref`; transcript through `--reference-text` when known |
| Built-in voices | Not exposed |

## Common Options (use directly)

| Option | Values | Default | Meaning |
|---|---|---:|---|
| `--voice-ref` | WAV path | not set | Reference speaker audio for voice cloning. |
| `--reference-text` | text | empty string | Reference transcript; required with inline reference audio. |
| `--max-tokens` | integer | `1024` | Maximum generated semantic tokens per chunk. `0` uses the default. |
| `--text-chunk-size` | integer chars | `200` | Long-form chunk size. |
| `--text-chunk-mode` | `default`, `tag_aware`, `japanese`, `endline` | `tag_aware` | Framework text chunking mode. See [Directions in the text](#directions-in-the-text). |
| `--temperature` | `(0, 2)` | `0.8` | Sampling temperature. |
| `--top-k` | integer | `30` | Top-k sampling limit. |
| `--top-p` | `(0, 1]` | `0.8` | Nucleus sampling limit. |
| `--seed` | integer | random when omitted | Sampling seed for reproducible output. |

## Request Options (use with `--request-option`)

| Option | Values | Default | Meaning |
|---|---|---:|---|
| `multi_reference_cond` | JSON array | not set | Ordered Fish Audio reference conditioning pairs. Each entry requires `audio` and `text`. |

## Session Options (use with `--session-option`)

| Option | Values | Default | Meaning |
|---|---|---:|---|
| `fish_audio.mem_saver` | bool | `false` | Release cached AR runtime graphs after each request. |
| `fish_audio.lora` | checkpoint file | not set | Prepared Fish Speech adapter. Slow/fast decoder projections and embeddings are supported; codec weights are unchanged. |
| `fish_audio.lora_scale` | finite float | `1` | Multiplier for the adapter's alpha/r scaling. |
| `fish_audio.reference_cache_slots` | integer | `1` | Prepared reference-audio cache slots. |
| `fish_audio.reference_cache_dir` | directory | not set | Directory where encoded reference codes are kept across restarts, keyed by the build, the codec checkpoint, the encoder options, the device and the waveform. Unset: in-memory cache only. |
| `fish_audio.weight_type` | `native`, `f32`, `f16`, `bf16`, `q8_0` | `native` | AR matmul weight storage type. |
| `fish_audio.codec_weight_type` | `native`, `f32`, `f16`, `q8_0` | `native` | Codec conv/matmul weight storage type. |
| `fish_audio.codec_encoder_bf16_compute` | bool | `false` | Use BF16 reference-encoder arithmetic on CUDA with F16/BF16 codec weights. Does not change codec decoding. |
| `fish_audio.codec_fused_snake` | bool | `true` on CUDA, `false` elsewhere | Load the codec decoder's snakes with 1/alpha, so the CUDA backend fuses each snake (mul, sin, sqr, mul, add) into one kernel. Multiplying by 1/alpha differs from dividing by alpha by rounding only. Codes are unchanged. |
| `fish_audio.ar_graph_arena_mb` | integer MiB >= 1 | `512` | AR graph arena size. |
| `fish_audio.ar_weight_context_mb` | integer MiB >= 1 | `32` | AR weight context size. |
| `fish_audio.codec_graph_arena_mb` | integer MiB >= 1 | `512` | Codec graph arena size. |
| `fish_audio.codec_weight_context_mb` | integer MiB >= 1 | `32` | Codec weight context size. |
| `fish_audio.codec_window_frames` | integer >= 0 | `0` | Offline codec decode window in frames. `0` decodes the whole generation in one graph, released after each request; that graph needs about 5 MiB of device memory per frame (about 4.5 GB for a 600-character take). With a window, device memory for the decode is bounded by the window (about 0.5 GB at 32 frames on CUDA) and the window graph is reused by the next request. Turn it on (`32`) where the whole decode does not fit beside the model, for example long takes on a 12 GB card, where it otherwise fails or, on WSL2, spills into shared system memory. Audio differs from whole-generation decoding by GEMM rounding only. |
| `fish_audio.codec_overlap` | bool | `false` | With a decode window, decode each window on a worker thread while the AR model generates, so only the last window is decoded after generation. The codec runs on its own backend stream; codes are unchanged. `fish_audio.codec_decode_ms` then reports only the wait after generation. It adds a worker thread that shares the device with the AR model, so where the whole decode fits it is not expected to be faster; turn it on together with `codec_window_frames` to hide the window decodes behind generation. |

To prepare a Fish Speech Lightning checkpoint, use its training alpha (not alpha/r):

```bash
python tools/lora/prepare_fish_audio_adapter.py --input lora.ckpt --alpha 16 --output adapter.safetensors
```

The exporter transposes embedding factors to the runtime's matrix convention and
stores alpha with every target. Use an adapter trained for the exact base checkpoint.

## Multi-Reference Conditioning

`multi_reference_cond` is a Fish Audio request option. It takes an ordered JSON
array of reference pairs:

```json
[
  {
    "audio": "assets/resources/a.wav",
    "text": "First reference transcript."
  },
  {
    "audio": "assets/resources/b.wav",
    "text": "Second reference transcript."
  }
]
```

Each entry must include:

| Field | Meaning |
|---|---|
| `audio` | Reference WAV path. |
| `text` | Transcript for that reference audio. |

The option has two useful cases.

### Case 1: One Generated Voice

Use multiple references without speaker tags when you want them to condition one
generated voice/style.

```bash
audiocpp_cli --task clon --family fish_audio \
  --model models/Fish-Audio-S2-Pro-GGUF/fish-audio-s2-pro-q8_0.gguf \
  --backend cuda \
  --text "The review is ready, and I will check the final numbers." \
  --request-option 'multi_reference_cond=[{"audio":"assets/resources/a.wav","text":"First reference transcript."},{"audio":"assets/resources/b.wav","text":"Second reference transcript."}]' \
  --out out_multi_ref.wav
```

In this mode the references are packed into the prompt context. The target text
does not assign individual lines to reference speakers.

### Case 2: Speaker-Tagged Turns

Use Fish speaker tags in the target text when you want the generated output to
follow a speaker order. Reference array index `0` maps to `<|speaker:0|>`, index
`1` maps to `<|speaker:1|>`, and so on. Speaker ids should stay within the
provided reference indexes.

```bash
audiocpp_cli --task clon --family fish_audio \
  --model models/Fish-Audio-S2-Pro-GGUF/fish-audio-s2-pro-q8_0.gguf \
  --backend cuda \
  --text "<|speaker:0|>The review is ready. <|speaker:1|>I will check the final numbers. <|speaker:0|>Please send me the final summary." \
  --request-option 'multi_reference_cond=[{"audio":"assets/resources/a.wav","text":"First reference transcript."},{"audio":"assets/resources/b.wav","text":"Second reference transcript."}]' \
  --request-option max_new_tokens=220 \
  --out out_speakers.wav
```

The reference transcripts may already contain speaker tags. If they do not, the
runtime tags them by reference order before packing the prompt.
