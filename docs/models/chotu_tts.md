# Chotu-TTS v0.3

Experimental native CPU TTS for the pinned
[KingNish checkpoint](https://huggingface.co/KingNish/Chotu-TTS-v0.3/tree/1af3810a58e16ab40b0585a3601f8b1fe97d27fd).
The encoder, duration predictor, decoder and vocoder run in C++ with GGML and
the framework FFT. Inference requires neither Python nor ONNX Runtime.
Output is mono 24 kHz. Offline and streaming sessions use the normal registry,
CLI and server routes. GPU backends, browser builds, quantization and cloning
are not supported by this integration yet.

## Build and convert

The ready-to-use [FP32 GGUF](https://huggingface.co/estebanstifli/Chotu-TTS-v0.3-GGUF)
is available as package `chotu_tts_v0_3_f32`. Install it with:

```powershell
python tools/model_manager_v2.py install chotu_tts_v0_3_f32 --models-root models
```

The catalog pins Hugging Face revision `4bac501eaae9134ea196d81b868121ca2e665a93`.
The published file is 3,691,648 bytes, SHA256
`0d99610252c3f4a46e4ca758e3d87ed17ff2f0ae69a767a7d52b11e7c10ca317`.
Use `models/Chotu-TTS-v0.3-GGUF/chotu-tts-v0.3-f32.gguf` as the model path
in the CLI/server examples below. Local conversion is optional.

Include `chotu_tts` in a custom model build (`AUDIOCPP_MODEL_SET=custom`,
`AUDIOCPP_MODELS=chotu_tts`). Build `audiocpp_cli`, `audiocpp_server` and
`audiocpp_gguf` using the repository's platform build instructions.
For example, on Windows:

```powershell
scripts/build_windows.ps1 -Preset windows-cpu-release -ModelSet custom `
  -Models chotu_tts -Target audiocpp_cli -Jobs 12
```

Download the pinned checkpoint, config, vocabulary and eight `voices/*.bin`
files using [the reference setup](../../tests/chotu_tts/README.md#setup).
Install `tests/chotu_tts/requirements-native.txt` in the reference Python
environment and build the native converter before running:

```powershell
.venv/Scripts/python.exe tools/gguf/chotu_tts_convert.py `
  --onnx models/Chotu-TTS-v0.3/chotu_tts_v0_3_fp32.onnx `
  --assets models/Chotu-TTS-v0.3 `
  --output models/chotu-f32.gguf `
  --converter build/windows-cpu-release/bin/audiocpp_gguf.exe
```

Conversion uses Python once. The resulting GGUF embeds Model Spec v1, the
weights, config, vocabulary and voices. It can be moved without those source
files. Omitting `--assets` produces a component-test archive,
which cannot be loaded as a public TTS model. The converter verifies hashes of
the pinned source assets and preserves an existing output on conversion failure.

## Quick Start

```powershell
build/windows-cpu-release/bin/audiocpp_cli.exe `
  --model models/chotu-f32.gguf --family chotu_tts --task tts `
  --backend cpu --threads 1 --request-option voice_id=af_heart `
  --text 'Hello! This is Chotu speaking from audio dot C plus plus.' --out chotu.wav
```

## Text and voices

Text input uses the shared native [eSpeak-ng phonemizer](../espeak_phonemizer.md)
and a model-local mapping to the checkpoint's English alphabet. Install native
eSpeak-ng and its data using that guide. Explicit paths can be set with
`AUDIOCPP_ESPEAK_LIBRARY` and `AUDIOCPP_ESPEAK_DATA`; the latter must point to
the directory named `espeak-ng-data` containing `phontab`.

This frontend implements the Python Misaki **eSpeak fallback**. It does not
include Misaki's Python lexicon/POS pipeline, so text normalization,
pronunciation and prosody can differ from the upstream demo. For an exact
token-level comparison, supply reference phonemes with
`--request-option 'phonemes=["PHONEMES"]'`. This `string_list` takes precedence
over text: each entry is a separate sentence with fresh state, bypassing G2P
and text chunking. Text is optional at the session API level. Empty lists,
empty entries and unsupported symbols are rejected before audio is emitted.
The former `input_type` option is no longer accepted.
Regenerate older runtime GGUFs with the converter to embed the updated spec.
Long text is split into chunks with fresh state, which can also change pauses
and prosody relative to a single upstream phoneme stream. The
[listening comparison pack](../../tests/chotu_tts/LISTENING.md) provides both
matched-phoneme and original-text examples so these effects can be reviewed
separately. Numerical parity does not imply identical text pronunciation.

| Voice IDs | Pronunciation |
|---|---|
| `af_heart` (default), `af_bella`, `af_nicole`, `am_adam`, `am_fenrir`, `am_michael` | American English |
| `bf_emma`, `bm_lewis` | British English |

## Request Options (use with `--request-option`)

| Option | Default | Meaning |
|---|---|---|
| `voice_id` | `af_heart` | Built-in voice. The voice selects American or British pronunciation. |
| `phonemes` | unset | JSON array of English phoneme strings, one per sentence. Overrides text and bypasses chunking. |
| `language` | `en` | English only: en, en-us, en-gb or English. Pronunciation follows the selected voice. |
| `text_chunk_mode` | `default` | Long-form text chunking mode; ignored for prephonemized input. |
| `text_chunk_size` | `400` | Maximum Unicode codepoints per text chunk; ignored for prephonemized input. |

Each chunk has fresh recurrent state. Within it, eight phonemes are committed
per step with up to eight lookahead phonemes. The final overlap-add tail is not
flushed, matching the upstream graph. Unsupported speed/style options fail
explicitly. There is no model-specific session/load option or mem-saver toggle.

## Server

Use the [normal server configuration](../../app/server/README.md), registering
the GGUF with `family: "chotu_tts"`, `task: "tts"` and backend `cpu`.
Register separate model IDs with modes `offline` and `streaming` to serve both.
Send `/v1/audio/speech` a JSON body such as:

```json
{"model":"chotu","input":"Hello from the native server.","voice":"af_heart"}
```

For a streaming entry, use `response_format: "pcm"`, `stream: true` and
`stream_format: "sse"`. Each event contains committed PCM; the concatenated
output matches the offline session. The current session also retains the full
audio for the framework's final result, so output memory grows with duration.

See [session validation](../../tests/chotu_tts/SESSION.md) for reuse, long-form,
memory, frontend and route checks, and [vocoder validation](../../tests/chotu_tts/VOCODER.md)
for the measured numerical differences from ONNX. The checkpoint's reported
parameter count is 806,015; this FP32 GGUF is not the upstream 0.95 MB INT8 file.
