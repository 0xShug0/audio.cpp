# MusicGen Small

[MusicGen Small](https://huggingface.co/facebook/musicgen-small) generates instrumental music from an English text description.

| Field | Value |
|---|---|
| Family | `musicgen` (experimental community model) |
| CLI task | `gen` |
| Mode | `offline` |
| Input | English text prompt |
| Output | Mono 32 kHz audio, up to 30 seconds |

## Weights

[Convert the upstream checkpoint](#conversion) to a single F16, Q8_0 or Q4_K GGUF. The example uses Q8_0.

## Quick Start

```bash
audiocpp_cli --task gen --family musicgen \
  --model models/musicgen-small-GGUF/musicgen-small-q8_0.gguf \
  --backend cpu --threads 8 \
  --text "a funky house track with 80s hip hop vibes and a deep bassline" \
  --duration-seconds 10 --out funky.wav --log
```

## Request Options (use with `--request-option`, or the matching CLI flags)

| Option | Default | Meaning |
|---|---|---|
| `duration_sec` | `10` | Output duration in seconds (0.1–30, rounded to EnCodec frames at 50 fps). |
| `guidance_scale` | `3` | Classifier-free guidance. `0` runs the unconditional branch; `1` runs conditional only; above `1` combines both. An empty prompt always runs unconditional, matching AudioCraft. |
| `temperature` | `1` | Sampling temperature; `0` selects greedy decoding. |
| `top_k` | `250` | Top-k cutoff over the 2048 codes per codebook; `0` disables it. |
| `seed` | `42` | Sampling seed. Seeds are reproducible within audio.cpp; they do not reproduce PyTorch takes. |

## Session Options (use with `--session-option`)

| Option | Default | Meaning |
|---|---|---|
| `musicgen.weight_type` | `native` | LM/text-encoder weight storage. EnCodec decoder weights always load at their stored F32 precision. |

## Limitations

- Only the Small mono model supports this workflow. Audio continuation and melody or style conditioning are unavailable.
- A fixed seed can produce different music across backends or package precisions. Set `temperature=0` for greedy decoding.
- Audio that exceeds full scale is normalized to its peak. Quieter audio retains its original level.

## Conversion

Download the `facebook/musicgen-small` snapshot (`model.safetensors`, `config.json`,
`spiece.model`) — the checkpoint bundles the language model, the T5 text encoder and the
EnCodec codec. Build `audiocpp_gguf`, then run:

```bash
python tools/gguf/musicgen_convert.py \
  --source models/musicgen-small \
  --type q8_0 \
  --output models/musicgen-small-GGUF/musicgen-small-q8_0.gguf
```

Use `--type f16` or `--type q4_k` to choose a different precision. The smaller Q4_K package keeps some projections and embeddings at Q6_K and the text encoder at Q8_0. The audio decoder always uses F32.

## License

MusicGen and its bundled EnCodec weights are released by Meta under
[CC-BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) — non-commercial use only.
The T5-base text encoder originates from `google-t5/t5-base` (Apache-2.0). These weight
licenses are separate from audio.cpp's code license.
