# Cohere Transcribe 2.0

[Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
and [Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)
are multilingual speech recognition models released under Apache-2.0.

| Field | Value |
|---|---|
| Family | `cohere_asr2` |
| Tasks | `asr`, `align` |
| Mode | `offline`; `streaming` for ASR |
| Variants | 2B and Nano 450M |
| Packages | BF16 and Q8_0; Nano Q8_0 is the default |
| Output | Transcript text and opt-in word timestamps; forced alignment of supplied text |
| Long-form audio | Automatic quiet-energy chunks, up to 35 seconds each |
| Languages | Arabic, Chinese, Dutch, English, French, German, Greek, Italian, Japanese, Korean, Polish, Portuguese, Spanish and Vietnamese |

This family implements the v2 architecture. The original Cohere Transcribe
03-2026 checkpoint continues to use `cohere_asr`.
Word timestamps use the checkpoint's CTC and boundary heads, with 10 ms timing
resolution. Chinese and Japanese return tokenizer-piece timestamps rather than
space-delimited words. Transcription uses greedy decoding by default; set
`num_beams` above 1 for beam search.

## CLI

```bash
audiocpp_cli --task asr --family cohere_asr2 \
  --model models/Cohere-Transcribe-2-GGUF/cohere-transcribe-2.0-nano-q8_0.gguf \
  --backend cuda --threads 8 --audio speech.wav --language en --log
```

Omit `--language` for automatic language detection. Use
`--request-option transcript_mode=clean` to remove spoken fillers and repetitions.
Both variants use the same interface; select their respective GGUF files.

For beam search, add `--request-option num_beams=4`. The default
`length_penalty=1` divides each hypothesis's accumulated log probability by its
generated length. Set `length_penalty=0` to compare unnormalized scores. Beam
search uses the checkpoint's existing weights and also supports word timestamps.
Its KV capacity is bounded by the current prompt and `max_tokens`; beam count
increases memory and decoding work. The default greedy path is unchanged.

## Hotwords

```bash
--request-option 'hotwords=["Tailscale","GGUF"]' \
--request-option hotwords_score=3
```

Hotwords accept a JSON list of strings or comma/newline/semicolon-separated
terms; without separators, whitespace separates terms. At most 512 distinct
terms are accepted. Biasing is applied inside decoding (greedy, beam, native
batching and streaming ASR): a token that starts a term receives
`hotwords_score` as a log-probability bonus and a token that continues an open
term receives twice that bonus. A bonus is earned only when the token extends
the matched prefix, so completing a term does not re-bias the start of a term
nested in its suffix (for example `the` after `the tents` with hotwords
`["the tents", "tents the"]`); overlapping terms therefore cannot sustain a
repetition loop on bonus alone. A first token with fewer than two letters or
digits (such as `▁G` of "GGUF" or `▁T` of "Tailscale") receives no start bonus,
so ordinary words sharing that first letter are not rewritten; the
continuation bonus still applies once such a token is emitted. Terms are not
inserted into the prompt context, and hotwords do not affect forced alignment.
Explicit hotwords, including an empty list, take precedence over
recognition-context text; multipart and live requests otherwise use the
existing `prompt` field as hotwords, except that bracket-led prompt prose
such as `[Music] A quiet conversation` is left uninterpreted (as before
hotwords) instead of being parsed as a JSON list, and malformed prompt values
yield no biasing rather than an error. Malformed explicit hotwords, and terms
whose automaton exceeds the state limit, are client errors. Hotwords bias
token selection and do not guarantee correction of a named entity;
`hotwords_score=0` disables biasing.

Add `--words-out words.json` to return word timestamps with transcription. This
sets `return_timestamps=true`; ordinary transcription skips the alignment heads.

For forced alignment, supply the transcript with `--text`:

```bash
audiocpp_cli --task align --family cohere_asr2 \
  --model models/Cohere-Transcribe-2-GGUF/cohere-transcribe-2.0-nano-q8_0.gguf \
  --backend cuda --threads 8 --audio speech.wav --text "The words spoken in the recording." \
  --language en --words-out words.json --log
```

Forced alignment runs the encoder and alignment heads without autoregressive
decoding. For long recordings, it aligns the whole transcript across the audio
chunks; callers do not need to divide the transcript. Output sample positions
use the input audio's sample rate, including resampled inputs.

If the supplied text runs past the audio, aligned words are returned and the
custom output `cohere_asr2.alignment.v1` reports `alignment_error` and
`unaligned_words`. Infeasible boundary refinement retains the CTC times and
reports the reason in the same output. Punctuation without CTC labels is omitted.

## Native offline batching

Both variants implement `IBatchedOfflineVoiceTaskSession::run_batch()`. The
encoder processes recordings together; decoder steps process independent
recordings, with separate KV state, valid lengths, prompts and completion.
Beam hypotheses stay within their own recording. The result callback publishes
each recording when its final chunk finishes.

Requests may use different languages, transcript modes, timestamp settings,
token limits and chunking. Requests with different beam counts are grouped by
decoder shape; long recordings advance through chunk rounds. Forced alignment
also supports native batching. Batch-of-one uses the existing single-request path.
This is fixed offline batching, not continuous admission of new requests.
Graphs are session-owned and reused through a bounded two-entry batch cache,
separate from the single-request graph cache. Batch memory grows with the number
of recordings, padded audio length, beam count and requested KV capacity.

The existing server `POST /v1/batches/transcriptions` endpoint accepts repeated
multipart `file` fields and returns indexed results as SSE. Its request options
apply to all uploaded files. Native C++ callers can supply different options for
each request. Streaming sessions continue to process one stream at a time.

## Streaming

Use `--mode streaming` for chunk-based transcription. Both uploaded audio and
live audio chunks use the same session-owned encoder/decoder graphs. Each completed
window emits committed text and, when requested, word timestamps on the input
sample clock. The final partial window is decoded when the stream ends.

`audio_chunk_duration_sec` controls the maximum window duration (default 35 s).
`auto` and `quiet_energy` use the framework's quiet-energy boundary selection;
`fixed` uses fixed windows. `vad` uses the framework VAD chunker. Offline mode
decodes detected speech regions. Streaming uses detected speech ends as cuts and
skips silent windows, preserving the prefix when a window starts during speech.
Both retain source-relative timestamps. VAD processes each buffered window;
it does not add silence-triggered early flushing.
Live input does not support `none`. A 20 ms tail is
retained to avoid an undecodable final fragment. The encoder is not causal:
output starts after a complete window, not after each incoming audio packet.
Smaller windows reduce latency but can split speech and change recognition.
Beam search is supported; forced alignment remains offline.

The WebUI offers streaming output for uploaded audio. Native C++ streaming
accepts continuous audio packets within one session.

## Request options

| Option | Default | Meaning |
|---|---|---|
| `language` | Automatic | A supported language code, such as `en`, `ja` or `zh`. |
| `transcript_mode` | `verbatim` | `verbatim` retains spoken fillers; `clean` requests a cleaned transcript. |
| `max_tokens` | `512` | Maximum generated tokens per chunk, up to 4090. |
| `num_beams` | `1` | Beam count; 1 uses the existing greedy path. |
| `length_penalty` | `1` | Generated-length exponent used to normalize beam scores. |
| `hotwords` | empty | Decoder hotword biasing terms (JSON list or separated terms); up to 512. |
| `hotwords_score` | `3` | Hotword start bonus (0–10); continuations receive twice this bonus. |
| `return_timestamps` | `false` | Return word timestamps; always enabled for `align`. |
| `audio_chunk_mode` | `auto` | `auto`/`quiet_energy`, `vad`, `fixed`, or `none`. |
| `audio_chunk_duration_sec` | `35` | Maximum chunk duration; `none` requires the input to fit in 35 seconds. |

For `audio_chunk_mode=vad`, the session lazily loads the bundled Silero VAD.
Override it with `--session-option cohere_asr2.vad_model_path=/path/to/vad`.
Missing or invalid VAD assets fail explicitly; other chunk modes do not load VAD.

## Conversion

The converter normalizes NeMo tensor names and removes singleton axes from
pointwise convolution weights offline. Each GGUF embeds its configuration and
tokenizers, normalization map and processor configuration; the original
checkpoint directory is unnecessary at inference time.

```bash
python tools/gguf/cohere_asr2_convert.py \
  --source /path/to/cohere-transcribe-2.0-nano \
  --type q8_0 --output cohere-transcribe-2.0-nano-q8_0.gguf
```

Use `--type bf16` to preserve BF16 matrix weights. Convolution and normalization
operations use the framework's supported compute types.
Alignment-head weights remain F32 in both packages, matching official inference.
Packages converted before timestamp support must be updated or reconverted.

### Provisional low-latency updates

Opt in with `streaming_partial_interval_sec=0.5` for provisional transcript
snapshots every 500 ms of received audio. The existing chunk duration remains
the retained decoding context and commit policy, not the partial-update interval.
The interval accepts zero (off), or 0.02 to 5 seconds; intervals shorter than
one source sample are rejected. Snapshots can revise unfinished words; committed
text and the final result keep the existing chunk-based behavior. No future audio is used. The default zero
disables partial decoding and retains existing behavior. More frequent snapshots
require additional encoder/decoder execution on the buffered audio.

For an older GGUF whose embedded spec predates this option, explicitly select
`--model-spec-override model_specs/cohere_asr2.json` from the updated checkout.
The default path continues to accept existing GGUFs without an override.
