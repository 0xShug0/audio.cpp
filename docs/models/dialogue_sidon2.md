# DialogueSidon2

DialogueSidon2 separates a two-person conversation into two restored 24 kHz
speaker tracks. It uses a w2v-BERT 2.0 encoder, a feed-forward latent predictor
and a DAC decoder. There is no autoregressive or diffusion sampling loop.

## Quick Start

```bash
audiocpp_cli --task sep --family dialogue_sidon2 \
  --model /path/to/DialogueSidon2-GGUF/dialogue-sidon2-q8_0.gguf \
  --backend cuda --threads 8 --audio conversation.wav \
  --out-dir separated --log
```

Outputs are `speaker_1.wav` and `speaker_2.wav`, each mono at 24 kHz.
Inputs are mixed to mono, peak-normalized to 0.9 and resampled as in upstream.
Speaker numbers are arbitrary track labels, not identities.

## Common Options (use directly)

| Option | Description |
| --- | --- |
| `--audio` | Recording containing two speakers. |
| `--out-dir` | Destination directory for both speaker tracks. |
| `--backend` | Execution backend. |
| `--threads` | CPU thread count. |
| `--out-format` | `pcm16`, `pcm24` or `float32`. |

## Request Options (use with `--request-option`)

| Option | Default | Description |
| --- | --- | --- |
| `audio_chunk_duration_sec` | `30` | Separation window length, up to 120 seconds. |
| `audio_chunk_overlap_sec` | `5` | Overlap for matching speaker order and crossfading. Must be shorter than the window. |

Supported decoder convolutions automatically use implicit GEMM. On CUDA, this loads temporal convolution filters in F16. The two
speakers are processed as separate batch entries. CPU uses standard Conv1D.

## Long Recordings

Long inputs use overlapping windows. Each window is normalized independently,
then restored to its relative level before stitching. Waveform correlation chooses
the speaker order, and a linear crossfade joins overlapping outputs. The final
window ends at the recording's end, matching upstream's window placement. Its
overlap can therefore be longer than the configured overlap.

> [!WARNING]
> Exactly two speaker tracks are produced. If a speaker is silent throughout an
> overlap, the tracks may swap from that window onward.

## Conversion

Download `model.safetensors` and `config.json` from
[sarulab-speech/DialogueSidon2](https://huggingface.co/sarulab-speech/DialogueSidon2).

```bash
python tools/gguf/dialogue_sidon2_convert.py \
  --source /path/to/DialogueSidon2 \
  --staging /path/to/DialogueSidon2-native \
  --output /path/to/DialogueSidon2-GGUF/dialogue-sidon2-q8_0.gguf \
  --type q8_0 --log
```

Use `--type f16` for the F16 package. The converter folds weight normalization,
keeps decoder and normalization tensors in F32, and excludes the training-only
SSL-VAE encoder. Each GGUF embeds its configuration and model spec.

## License

The weights are **CC BY-NC 4.0**, for non-commercial use. See the
[upstream model card](https://huggingface.co/sarulab-speech/DialogueSidon2) and
[model licenses](../model_licenses.md).
