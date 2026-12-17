# LongCat-AudioDiT2 NAR 3.5B DMDR

LongCat-AudioDiT2 is a Chinese and English diffusion speech model from Meituan
LongCat. This integration supports the merged NAR 3.5B DMDR checkpoint and its
trained two-pass schedule. It combines a UMT5 text encoder, a diffusion
transformer and a waveform VAE. AR and NFT checkpoints are not supported.

## Quick Start

Speech synthesis:

```bash
build/debug/bin/audiocpp_cli --family longcat_audiodit2 --task tts \
  --model longcat-audiodit2-nar-3.5b-dmdr-f16.gguf --backend cuda --threads 8 \
  --text "The station is just across the bridge." --seed 1024 --out speech.wav --log
```

Voice cloning:

```bash
build/debug/bin/audiocpp_cli --family longcat_audiodit2 --task clon \
  --model longcat-audiodit2-nar-3.5b-dmdr-f16.gguf --backend cuda --threads 8 \
  --text "The station is just across the bridge." \
  --voice-ref reference.wav --reference-text "Transcript of the reference recording" \
  --seed 1024 --out clone.wav --log
```

## Model

| Field | Value |
|---|---|
| Family | `longcat_audiodit2` |
| Tasks | `tts`, `clon` |
| Mode | `offline` |
| Languages | English, Chinese; inferred from the text |
| Output | 24 kHz mono audio |
| Packages | F16, Q8_0; each GGUF is self-contained |
| Default package | `longcat-audiodit2-nar-3.5b-dmdr-f16.gguf` |
| Downloads and demos | [LongCat-AudioDiT2-GGUF](https://huggingface.co/audio-cpp/LongCat-AudioDiT2-GGUF) |

## Common Options (use directly)

| Option | Values | Default | Meaning |
|---|---|---|---|
| `--text` | text | required | Text to synthesize. |
| `--voice-ref` | WAV path | not set | Reference voice; required for cloning. |
| `--reference-text` | text | empty | Transcript matching the reference audio; required with `--voice-ref`. |
| `--seed` | integer, 0–4294967295 | `1024` | Sampling seed. |

## Request Options (use with `--request-option`)

| Option | Values | Default | Meaning |
|---|---|---|---|
| `text_normalization` | bool | `true` | Expand numbers, dates and units using shared TN before upstream cleanup, tokenization and duration estimation. Applies to synthesis text and the reference transcript. |
| `text_normalization_language` | `auto`, `en`, `zh` | `auto` | TN grammar only. Auto selects Chinese when Han characters are present, otherwise English, independently for each text. Does not select the spoken language or convert characters to Pinyin. |
| `duration_sec` | float, 0.1–60 | estimated | Generated duration per text chunk; otherwise estimated from text and the reference. Bounded by the remaining checkpoint context. |
| `text_chunk_size` | integer, at least 1 | `200` | Maximum Unicode code points per chunk; reduced when the reference leaves less context. |
| `text_chunk_mode` | `word_budget`, `tag_aware`, `japanese`, `endline` | `word_budget` | Framework text splitting policy. |

TN is enabled by default with automatic language selection. To disable it, use
`--request-option text_normalization=false`.

## Session Options (use with `--session-option`)

The unprefixed `weight_type` is also accepted. Use only one spelling per session.

| Option | Values | Default | Meaning |
|---|---|---|---|
| `longcat_audiodit2.weight_type` | `native`, `f32`, `f16`, `bf16`, `q8_0` | `native` | Text-encoder and DiT weight storage. Native preserves GGUF precision; the VAE keeps its packaged precision. |

## Long-form Synthesis

Long text is split automatically and generated audio is concatenated. The
reference is encoded once per request and reused across chunks. Each chunk,
including reference audio, must fit the checkpoint's 60-second context.
Inference is offline; there is no streaming output.

## Conversion

```bash
python tools/gguf/longcat_audiodit2_convert.py \
  --source /path/to/LongCat-AudioDiT2-NAR-3.5B-source/dmdr \
  --staging /path/to/LongCat-AudioDiT2-NAR-3.5B-native \
  --type f16 --output longcat-audiodit2-nar-3.5b-dmdr-f16.gguf
```

Use `--type q8_0` for Q8_0. The converter folds waveform-VAE weight
normalization offline and embeds configuration, tokenizer and weights in one
GGUF. C++ inference does not require Python or ONNX Runtime.

## License

The model and code are MIT licensed. The bundled Google UMT5 components and
tokenizer use Apache-2.0. Retain both license files and the upstream third-party
notices with redistributed packages.

[Upstream code](https://github.com/meituan-longcat/LongCat-AudioDiT2) · [Checkpoint](https://huggingface.co/meituan-longcat/LongCat-AudioDiT2-NAR-3.5B/tree/main/dmdr)
