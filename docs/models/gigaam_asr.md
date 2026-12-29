# GigaAM ASR

[GigaAM v3](https://huggingface.co/ai-sage/GigaAM-v3),
[GigaAM Multilingual](https://huggingface.co/ai-sage/GigaAM-Multilingual),
[GigaAM-v4](https://huggingface.co/ai-sage/GigaAM-v4), and
[GigaAM Multilingual-v2](https://huggingface.co/ai-sage/GigaAM-Multilingual-v2)
use the `gigaam_asr` family. All are released under the MIT license.

| Field | Value |
|---|---|
| Task | `asr` |
| Mode | `offline`; `streaming` for v4 and Multilingual-v2 RNN-T |
| Output | Transcript text, longform segments, optional word timestamps |
| Long-form audio | Automatic quiet-energy chunking |
| Languages | v3: Russian; Multilingual: Russian, Kazakh, Kyrgyz, Uzbek, English; v4: Russian, English; Multilingual-v2: `ru en kk ky uz be fr es ba ka hy ro tk az tg de it nl pl pt tt` |

## Variants

| Upstream repository | Revision | GGUF filename |
|---|---|---|
| `ai-sage/GigaAM-v3` | `ctc` | `gigaam-v3-ctc-f16.gguf` |
| `ai-sage/GigaAM-v3` | `rnnt` | `gigaam-v3-rnnt-f16.gguf` |
| `ai-sage/GigaAM-v3` | `e2e_ctc` | `gigaam-v3-e2e-ctc-f16.gguf` |
| `ai-sage/GigaAM-v3` | `e2e_rnnt` | `gigaam-v3-e2e-rnnt-f16.gguf` |
| `ai-sage/GigaAM-Multilingual` | `ctc` | `gigaam-multilingual-ctc-f32.gguf` |
| `ai-sage/GigaAM-Multilingual` | `ctc` | `gigaam-multilingual-ctc-f16.gguf` |
| `ai-sage/GigaAM-Multilingual` | `large_ctc` | `gigaam-multilingual-large-ctc-f32.gguf` |
| `ai-sage/GigaAM-Multilingual` | `large_ctc` | `gigaam-multilingual-large-ctc-f16.gguf` |
| `ai-sage/GigaAM-v4` | `rnnt` | `gigaam-v4-rnnt-f16.gguf` (encoder F16 as stored, heads F32: `--type orig`) |
| `ai-sage/GigaAM-v4` | `rnnt` | `gigaam-v4-rnnt-q8_0.gguf` (encoder matrices Q8_0, heads F32: `--type q8_0`) |
| `ai-sage/GigaAM-Multilingual-v2` | `rnnt` | [gigaam-multilingual-v2-rnnt-f16.gguf](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/GigaAM-ASR-GGUF/gigaam-multilingual-v2-rnnt-f16.gguf) (checkpoint precision: `--type orig`) |
| `ai-sage/GigaAM-Multilingual-v2` | `rnnt` | [gigaam-multilingual-v2-rnnt-q8_0.gguf](https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/GigaAM-ASR-GGUF/gigaam-multilingual-v2-rnnt-q8_0.gguf) (`--type q8_0`) |

GigaAM-v4 and Multilingual-v2 use a Zapformer
encoder shared by two RNN-T heads in one package: `e2e` (punctuation and
capitalization, default) and `raw` (normalized lowercase text); select one with
`--session-option gigaam_asr.head=raw`. Both the full-context mode and streaming
(160/320/640 ms future context, see [Streaming](#streaming)) are available for both RNN-T checkpoints.
GigaAM-v4 packages are not published for the model manager yet; convert them locally as shown below,
or download converted F16 and Q8_0 files from
[amx-community/GigaAM-v4-GGUF](https://huggingface.co/amx-community/GigaAM-v4-GGUF). Select the checkpoint by
passing its GGUF file directly.

Multilingual-v2 uses the automatic language prior by default. To condition the
encoder on a known language, pass `--language es` (or `"language": "es"` in the
server JSON request). A hyphen-separated mix such as `ru-en` gives each
listed language equal weight. The hint applies to the whole request or stream.

The Multilingual-v2 F16 and Q8_0 packages are published in
[audio-cpp/audio.cpp-gguf](https://huggingface.co/audio-cpp/audio.cpp-gguf/tree/main/GigaAM-ASR-GGUF)
and available through the model manager as `gigaam_multilingual_v2_rnnt_f16`
and `gigaam_multilingual_v2_rnnt_q8_0`. Each package includes both heads,
both tokenizers and the language-conditioning weights; no sidecar downloads
are required. Both packages support offline and streaming recognition.

## Convert

Download a fine-tuned ASR checkpoint, not the SSL-only encoder:

```bash
hf download ai-sage/GigaAM-v3 --revision ctc --local-dir models/GigaAM-v3-ctc
python tools/gguf/gigaam_asr_convert.py models/GigaAM-v3-ctc \
  models/GigaAM-ASR-GGUF/gigaam-v3-ctc-f16.gguf \
  --staging-dir models/GigaAM-v3-ctc/converted
```

The converter requires PyTorch, safetensors, and `build/debug/bin/audiocpp_gguf`
(pass another binary with `--converter`). Zapformer conversion needs only NumPy and
safetensors on the Python side and does not import the checkpoint's model code:

```bash
hf download ai-sage/GigaAM-v4 --revision rnnt \
  config.json model.safetensors e2e_tokenizer.model raw_tokenizer.model \
  --local-dir models/GigaAM-v4-rnnt
python tools/gguf/gigaam_asr_convert.py models/GigaAM-v4-rnnt \
  models/GigaAM-ASR-GGUF/gigaam-v4-rnnt-f16.gguf \
  --staging-dir models/GigaAM-v4-rnnt/converted --converter build/bin/audiocpp_gguf
```

Convert Multilingual-v2 locally:

```bash
hf download ai-sage/GigaAM-Multilingual-v2 --revision c21483b5e185ff32f6fb2e2c801f92f4e7fbfee8 \
  config.json model.safetensors e2e_tokenizer.model raw_tokenizer.model modeling_gigaam.py \
  --local-dir models/GigaAM-Multilingual-v2-rnnt
python tools/gguf/gigaam_asr_convert.py models/GigaAM-Multilingual-v2-rnnt \
  models/GigaAM-ASR-GGUF/gigaam-multilingual-v2-rnnt-f16.gguf \
  --staging-dir models/GigaAM-Multilingual-v2-rnnt/converted --converter build/bin/audiocpp_gguf
```

Add `--type q8_0` and use `-q8_0.gguf` for the Q8_0 package: only encoder
matrices are quantized, the frontend, depthwise convolutions and both heads keep
their checkpoint precision. One GGUF holds both heads and both tokenizers.
The embedded config stores the v4 encoder settings (`encoder_dim`, `num_heads`,
`downsampling_factor` and the other per-stack values, `frontend_channels`) as
integer arrays; v4 GGUFs converted before this normalization must be re-converted.
It preserves checkpoint tensor dtypes and embeds configuration, model spec, and
the SentencePiece tokenizer where needed. In v3 packages, the encoder is F16
while frontend and decoder tensors retain their original precision.
Use the repository, revision, and filename from the table for other variants.
For an F16 multilingual package, add `--type f16` and use `-f16.gguf` as the
filename suffix. The frontend, normalization weights, and biases remain F32.

## CLI

```bash
audiocpp_cli --task asr --family gigaam_asr \
  --model models/GigaAM-ASR-GGUF/gigaam-v3-ctc-f16.gguf \
  --backend cuda --audio speech.wav --text-out transcript.txt --log
```

For CPU inference, use `--backend cpu --threads 8`. Long recordings are split
automatically and the chunk transcripts are joined in order.
Add `--words-out words.json` to enable and save word timestamps. Add
`--segments-out segments.json` to save the longform chunk boundaries and text.
Word timestamps come from decoder token emission frames, not forced alignment.

For VAD-based segmentation, set `--request-option audio_chunk_mode=vad`. The
audio is then cut into chunks at the speech segments of a VAD, and stretches
without speech longer than about a second are not transcribed; a shorter quiet
start or end of the input stays in its chunk. This is a trade-off, so it is not
the default. Without a VAD, GigaAM-v4 (both heads, and the CTC revision even
more) often turns music, street noise or a room's background into a short word
such as `Да.` or `Okay.`; the checkpoint's own PyTorch code does the same, and
its long-form pipeline segments with a VAD as well. With the VAD that text is
gone, but so is speech the VAD does not detect: with the bundled Silero VAD,
very quiet speech (30 dB below a normal level) can lose words or give an empty
transcript. The VAD is `gigaam_asr.vad_model_path`, by default the bundled
Silero VAD (`assets/framework/models/silero_vad`, looked up in the working
directory and then beside the library, like the other families' default);
another VAD must support the input sample rate. With the VAD, `--segments-out`
(the result's speech segments) lists the VAD chunks, and an input in which the
VAD hears no speech gives an empty transcript and no segments. The VAD is loaded
only when requested. With Silero this uses the framework VAD chunker and does not
reproduce the official Python pipeline's segment boundaries. GigaAM's own VAD, the
[`gigaam_vad`](gigaam_vad.md) family, does: with
`--session-option gigaam_asr.vad_model_path=models/GigaAM-VAD-GGUF/gigaam-vad-f32.gguf`
the chunks are `transcribe_longform`'s segments, and quiet speech that Silero drops
is kept ([measurements](gigaam_vad.md#measured)). It is offline only; streaming
endpoints keep using a streaming VAD such as Silero.

Use `--session-option weight_type=<type>` only to override the packaged tensor
storage type at load time.

## Native offline batches

GigaAM-v4 and Multilingual-v2 RNN-T (Zapformer) expose
`IBatchedOfflineVoiceTaskSession::run_batch` for one to eight requests.
The server accepts these models on `/v1/batches/transcriptions`. The caller
supplies a batch explicitly. Streaming sessions and Conformer checkpoints
do not expose this interface.

Each round packs one chunk per active recording along the time axis for
the encoder projections and feed-forward layers. Attention, convolution,
language conditioning and RNN-T state stay local to each recording.
Requests may have different lengths, languages and timestamp settings.
Results retain input order. Peak memory depends on total frames per round.

## Streaming

GigaAM-v4 and Multilingual-v2 checkpoints are trained for both full context and chunked streaming. With `--mode streaming` the
session follows the checkpoint's own `GigaAMStreaming`: audio is cut into encoder chunks of
`future_context_ms` (160, 320 or 640 ms, from `streaming.contexts` in the config; 640 by default, like
upstream), attention sees its own chunk plus 32 encoder frames (1.28 s) of history, and the convolutions see no
frames past the chunk. Each chunk is decoded as soon as its audio has arrived, so text lags speech by at most
one chunk plus the compute time; a smaller chunk reacts faster and is slightly less accurate.

```bash
audiocpp_cli --task asr --family gigaam_asr --mode streaming \
  --model models/GigaAM-ASR-GGUF/gigaam-multilingual-v2-rnnt-f16.gguf \
  --language es \
  --session-option gigaam_asr.future_context_ms=320 \
  --backend cpu --threads 4 --audio speech.wav --text-out transcript.txt
```

Use `--audio -` to read live PCM from stdin. Streaming sessions take any sample rate and channel count in
packets of any size: channels are averaged and the audio is resampled to 16 kHz with the same linear resampler
as the offline path, sample for sample, so the result does not depend on the packet size.

Word timestamps: `--request-option return_timestamps=true` (CLI `--words-out words.json` adds it). As in
`GigaAMStreaming(word_timestamps=True)`, a word is published once the next word has started, and the last one
with the final result; times are token emission frames (40 ms), in samples of the input.

End of phrase: with 640 ms chunks the model often emits the last syllable of a phrase only with the next
chunk, about a second after the speech ended. A streaming VAD can end the segment instead:

```bash
audiocpp_cli --task asr --family gigaam_asr --mode streaming \
  --model models/GigaAM-ASR-GGUF/gigaam-v4-rnnt-q8_0.gguf \
  --session-option gigaam_asr.vad_model_path=assets/framework/models/silero_vad/silero_vad_16k.safetensors \
  --request-option endpoint_silence_ms=300 \
  --backend cpu --threads 4 --audio speech.wav
```

After `endpoint_silence_ms` of silence the rest of the current chunk is decoded at once, exactly as
`GigaAMStreaming.flush()` does at the end of a stream, and the speech that follows starts a fresh stream; the
text of each segment equals what `GigaAMStreaming` gives for that stretch of audio. The cost is the left context
(1.28 s) at each cut, so keep the pause long enough not to split phrases.

GGUFs that embed a model spec older than these options reject them; pass `--model-spec-override model_specs`
or use re-converted files.

## Server Timestamps

Send JSON to `/v1/audio/transcriptions/details` with the configured model ID:

```json
{
  "model": "gigaam",
  "audio_path": "/path/to/speech.wav",
  "options": {"return_timestamps": true}
}
```

The response contains `words`, and `segments` for chunked longform audio.
Their `start_sample` and `end_sample` values use the response's `sample_rate`.
For non-streaming multipart requests to `/v1/audio/transcriptions/details`, send
`model`, a WAV `file`, and an `options` field containing a JSON object (for example,
`{"return_timestamps": true}`).

## Request Options (use with `--request-option`)

| Option | Default | Meaning |
|---|---|---|
| `language` | `auto` | Multilingual-v2 language hint. Accepts a language code, `auto`, or a mix such as `ru-en`. |
| `return_timestamps` | `false` | Include word start/end times; enabled automatically by CLI `--words-out`. |
| `audio_chunk_mode` | `auto` | `auto` and `quiet_energy` split near quiet points; `fixed` uses equal-duration chunks; `vad` uses the selected VAD; `none` processes the whole recording at once. |
| `endpoint_silence_ms` | `0` | Streaming only: end the segment after this much silence, detected by the streaming VAD in `gigaam_asr.vad_model_path`; `0` disables. |
| `audio_chunk_duration_sec` | `25` | Maximum chunk duration, from 0.02 to 25 seconds. Ignored by `none`; disabling chunking increases memory use on long recordings. |

## Session Options (use with `--session-option`)

| Option | Default | Meaning |
|---|---|---|
| `weight_type` | `native` | Weight storage override. |
| `gigaam_asr.head` | `e2e` | Zapformer head: `e2e` or `raw`. Single-head v3 and Multilingual packages ignore it. |
| `gigaam_asr.future_context_ms` | `640` | Zapformer streaming future context in milliseconds (160, 320, 640). |
| `gigaam_asr.vad_model_path` | `assets/framework/models/silero_vad` | VAD model for `audio_chunk_mode=vad` and for `endpoint_silence_ms` (the model must support streaming, e.g. Silero). Defaults to the bundled Silero VAD; the default chunking (`auto`) does not use it. A [`gigaam_vad`](gigaam_vad.md) GGUF gives `transcribe_longform`'s segments (offline only). Legacy unprefixed `vad_model_path` remains accepted. |

## Validation

`tests/gigaam_asr/python_reference.py` runs the checkpoint's own
`modeling_gigaam.py` (Transformers 4.57.1, PyTorch CPU, float32). For Zapformer
the snapshot directory needs `modeling_gigaam.py` next to the files above; pick
the head with `--head e2e|raw`:

```bash
hf download ai-sage/GigaAM-v4 --revision rnnt --local-dir models/GigaAM-v4-rnnt
python tests/gigaam_asr/python_reference.py --model models/GigaAM-v4-rnnt \
  --audio assets/resources/sample_16k.wav --backend cpu --threads 8 --repeat 1 \
  --head e2e --out-dir build/logs/gigaam_asr/v4-e2e --log
python tools/audiocpp_cli/run_audiocpp_cli_path_tests.py \
  --cases tests/gigaam_asr/path_cases.json --backend cpu --threads 8
```

The path cases cover both Zapformer heads, language hints and repeated requests.

Streaming was checked against `GigaAMStreaming.transcribe_partial` from the same `modeling_gigaam.py`
(PyTorch CPU, float32) at 160, 320 and 640 ms: the F16 package gives byte-identical text for both heads on
`sample_16k.wav`, the GigaAM `example.wav`, four LibriSpeech files and two Russian recordings of 45 s and 5 min,
and the same text for packets of 7 ms to 60 s. The encoder output differs from PyTorch by a relative L2 of
5–8e-4 (F16), 1.2–1.5e-4 with `weight_type=f32`, and 2.3–2.9e-2 with Q8_0 (0.3–1.6 % of the words of the 5 min
recording differ, mostly punctuation and endings).
