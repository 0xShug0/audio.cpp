# Cohere Transcribe 2

[Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
and [Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)
are multilingual speech recognition models released under Apache-2.0.

| Field | Value |
|---|---|
| Family | `cohere_asr_v2` |
| Task | `asr` |
| Mode | `offline` |
| Variants | 2B and Nano 450M |
| Packages | BF16 and Q8_0; Nano Q8_0 is the default |
| Output | Transcript text |
| Long-form audio | Automatic quiet-energy chunks, up to 35 seconds each |
| Languages | Arabic, Chinese, Dutch, English, French, German, Greek, Italian, Japanese, Korean, Polish, Portuguese, Spanish and Vietnamese |

This family implements the v2 architecture. The original Cohere Transcribe
03-2026 checkpoint continues to use `cohere_asr`.
Word timestamps and forced alignment are not currently exposed by this family.

## CLI

```bash
audiocpp_cli --task asr --family cohere_asr_v2 \
  --model models/Cohere-Transcribe-2-GGUF/cohere-transcribe-2.0-nano-q8_0.gguf \
  --backend cuda --threads 8 --audio speech.wav --language en --log
```

Omit `--language` for automatic language detection. Use
`--request-option transcript_mode=clean` to remove spoken fillers and repetitions.
Both variants use the same interface; select their respective GGUF files.

## Request options

| Option | Default | Meaning |
|---|---|---|
| `language` | Automatic | A supported language code, such as `en`, `ja` or `zh`. |
| `transcript_mode` | `verbatim` | `verbatim` retains spoken fillers; `clean` requests a cleaned transcript. |
| `max_tokens` | `512` | Maximum generated tokens per chunk, up to 4090. |
| `audio_chunk_mode` | `auto` | `auto`/`quiet_energy`, `fixed`, or `none`. |
| `audio_chunk_duration_sec` | `35` | Maximum chunk duration; `none` requires the input to fit in 35 seconds. |

## Conversion

The converter normalizes NeMo tensor names and removes singleton axes from
pointwise convolution weights offline. Each GGUF embeds its configuration and
tokenizer; the original checkpoint directory is unnecessary at inference time.

```bash
python tools/gguf/cohere_asr_v2_convert.py \
  --source /path/to/cohere-transcribe-2.0-nano \
  --type q8_0 --output cohere-transcribe-2.0-nano-q8_0.gguf
```

Use `--type bf16` to preserve BF16 matrix weights. Convolution and normalization
operations use the framework's supported compute types.
