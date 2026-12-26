# MusicGen Small

[MusicGen Small](https://huggingface.co/facebook/musicgen-small) (Meta, 0.4B) generates
music from a text description. A T5-base text encoder conditions an autoregressive
transformer over interleaved 32 kHz EnCodec codes (four codebooks, delay pattern), and the
EnCodec decoder renders the codes to mono audio. This is a community port
(`src/community_models/musicgen/`); inference needs no Python installation.

Text-to-music is the supported path. Audio-prompt continuation, melody/style conditioning,
and the medium/large/stereo variants are not implemented yet.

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

Use `--type q4_k` for the smaller package. The Q4 recipe keeps codebook embeddings, output
heads, packed cross-attention K/V and FFN down-projections at Q6_K and the text encoder at
Q8_0; EnCodec decoder weights stay F32 in every package. The GGUF embeds the configuration,
the SentencePiece model and the schema-v1 contract; the EnCodec encoder half and the T5
decoder are excluded.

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

## Generation Notes

Guided generation runs two decoder streams (conditional and null) with separate KV caches,
sequentially through one shared weight set. The null stream's cross-attention context is
zeroed after the `cond_proj` projection (bias included), exactly as AudioCraft does;
feeding zeros into the projection instead would leave the bias behind and change the model.
Cross-attention attends over the (zero-padded) T5 rows, also as in AudioCraft.

EnCodec output is not bounded to [-1, 1]. When the generated waveform peaks above full
scale it is divided by its peak before writing; quieter takes are left untouched.

Matching seeds do not guarantee identical waveforms across backends or package precisions:
autoregressive token choice is discontinuous in the logits, so small numeric differences
compound. Greedy (`temperature=0`) CPU runs are the configuration used for parity checks
against the Python reference.

## License

MusicGen and its bundled EnCodec weights are released by Meta under
[CC-BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) — non-commercial use only.
The T5-base text encoder originates from `google-t5/t5-base` (Apache-2.0). These weight
licenses are separate from audio.cpp's code license.
