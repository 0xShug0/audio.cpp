# Pokka TTS

[Pokka](https://github.com/bgub/pokka) is a prefix language model that generates continuous Mimi latents with a flow head, followed by a causal Vocos vocoder. This family runs Pokka Mini (Apache-2.0) with its English built-in voices.

| Field | Value |
|---|---|
| Family | `pokka_tts` (experimental community model) |
| Task | `tts` |
| Mode | `offline` |
| Language | English (`en`, `en-US`, `en-GB`, `en-AU`) |
| Voices | 11 English built-in voices |
| Output | Mono 24 kHz audio |

## Weights

[Convert the checkpoint](#conversion) locally. The model manager does not offer prebuilt packages yet. One GGUF holds the backbone, flow head, Vocos, tokenizer, lexicons and voices. Inference runs without Python.

| Package | Size | Notes |
|---|---:|---|
| `pokka-mini-f32.gguf` | 470 MB | Reference precision. |
| `pokka-mini-f16.gguf` | 250 MB | F16 matrices. |
| `pokka-mini-q8_0.gguf` | 175 MB | Q8_0 backbone and flow matrices, F16 Vocos. |

## Quick Start

```bash
audiocpp_cli --task tts --family pokka_tts \
  --model models/pokka/pokka-mini-q8_0.gguf \
  --backend cpu --voice-id en-us-f \
  --text "The quick brown fox jumps over the lazy dog." \
  --out fox.wav --metrics
```

Use `--backend cuda` for a CUDA build. Long text is split into sentence chunks of up to 240 code points, and each chunk is generated separately with a 0.22 s pause between chunks. A chunk that still encodes to more than 280 model tokens is split again.

## Voices

Select a voice with `--voice-id` or the `voice_id` request option. Without one, `en` and `en-US` use `en-us-f`, `en-GB` uses `en-gb-m` and `en-AU` uses `en-au-m`. The voice does not set the language.

| Voice | Variety | Gender | License |
|---|---|---|---|
| `en-us-f` | en-US | F | CC0-1.0 |
| `en-us-f2` | en-US | F | CC-BY-4.0 |
| `en-us-m` | en-US | M | CC-BY-4.0 |
| `en-us-m2` | en-US | M | CC-BY-4.0 |
| `en-gb-m` | en-GB | M | CC-BY-4.0 |
| `en-gb-f` | en-GB | F | CC-BY-4.0 |
| `en-gb-m2` | en-GB | M | CC0-1.0 |
| `en-gb-m3` | en-GB | M | CC-BY-4.0 |
| `en-au-m` | en-AU | M | CC-BY-4.0 |
| `en-intl-f` | en-US | F | CC0-1.0 |
| `en-intl-m` | en-US | M | CC0-1.0 |

The package carries upstream's `voices/ATTRIBUTION.md` with the source recording of each voice. Keep it with redistributed packages.

## Request Options (use with `--request-option`)

| Option | Default | Meaning |
|---|---|---|
| `voice_id` | Per language | Built-in voice id. |
| `language` | `en` | `en`, `en-US`, `en-GB` or `en-AU` (case-insensitive). A variety adds its variety token; `en-GB` and `en-AU` use the UK lexicon. Falls back to `--language`. |
| `temperature` | `0.25` | Flow noise temperature. The noise standard deviation is its square root. `0` is deterministic. |
| `seed` | `470` | Seed of the first chunk; chunk `i` uses `seed + i`. The noise generator matches upstream, so a seed gives the same audio as the reference runtime. |
| `max_frames` | `0` | Frame cap per chunk (80 ms each). `0` uses `clamp(4 * tokens + 20, 32, 300)`. |
| `eos_threshold` | `-4` | EOS logit that ends a chunk, checked from frame 6 on. |
| `frames_after_eos` | `2` | Frames generated after the EOS frame. |
| `text_chunk_size` | `240` | Maximum code points per long-form chunk. |
| `text_chunk_mode` | `default` | `default` (sentence aware) or `endline` (one chunk per line). |

Session option `pokka_tts.weight_type` (`native`, `f32`, `f16`, `bf16`, `q8_0`) changes the matrix storage type at load time.

## Text Frontend

English text goes through Unicode NFC and the shared English text normalizer. Words found in the misaki lexicon become phoneme tokens. Other text stays as byte-level BPE, as in upstream. Inline pronunciations use upstream's syntax: `[tomato](/təmˈAtO/)`.

Two parts of upstream's frontend are not ported yet:

- The part-of-speech tagger (`en_pos.bin.gz`). Words whose pronunciation depends on the tag, such as "read" or "live", stay as BPE. This is what upstream does when the tagger asset is missing. On a 25-sentence check, 21 match upstream's token ids exactly without the tagger, and 17 with it.
- intone's English normalizer. Numbers, dates, abbreviations and acronyms can be written out differently, for example "Dr." stays as is instead of "Doctor", and "FBI" is not spelled out.

## Validation

`tests/pokka_tts/reference.py` is a NumPy F32 reimplementation of upstream's runtime. Its waveform matches upstream `pokka-tts` 1.2.0 to 4.9e-5 max abs on the sentence above. `pokka_tts_parity_probe` runs the same stages and `tests/pokka_tts/compare.py` compares them (max abs, F32 package, RTX 4050 Laptop and 8 CPU threads):

| Stage | CPU | CUDA (`NVIDIA_TF32_OVERRIDE=0`) | CUDA (default TF32) |
|---|---:|---:|---:|
| Frontend token ids | exact | exact | exact |
| EOS logits, 37 frames | 7.6e-6 | 6.7e-6 | 5.3e-3 |
| Backbone output `[37, 640]` | 4.1e-6 | 5.2e-6 | 4.6e-3 |
| Latents `[37, 32]` | 7.8e-6 | 8.3e-6 | 7.5e-3 |
| Vocos on reference latents | 3.9e-6 | 1.4e-6 | 6.2e-3 |
| Waveform, 71,040 samples | 4.0e-5 | 1.4e-4 | 3.4e-2 |

The waveform row uses reference noise. With the seeded noise generator, the CPU output written by `audiocpp_cli` (16-bit PCM) matches upstream's waveform to 4.2e-5. GGML's CUDA backend runs F32 matrix products in TF32 by default; set `NVIDIA_TF32_OVERRIDE=0` to compare at F32.

Reduced-precision packages, as mean log-spectral distance to upstream's F32 waveform (dB, 60 dB floor): F16 0.12 on CPU and 0.11 on CUDA; Q8_0 2.07 on CPU and 2.49 on CUDA. Upstream's own int8 package scores 1.70 on the same sentence.

```bash
build/bin/pokka_tts_parity_probe --model models/pokka/pokka-mini-f32.gguf \
  --text "The quick brown fox jumps over the lazy dog." --tokens-only --out-prefix ref/fox
python3 tests/pokka_tts/reference.py --checkpoint SRC/pokka-mini-pytorch/model.safetensors \
  --vocos SRC/pokka-vocos/pokka-vocos.safetensors --vocos-config SRC/pokka-vocos/config.json \
  --tokens ref/fox.tokens.i32 --voice SRC/pokka-mini-q8/voices/presets/en-us-f.safetensors --out-dir ref
build/bin/pokka_tts_parity_probe --model models/pokka/pokka-mini-f32.gguf --backend cpu \
  --tokens-file ref/tokens.i32 --noise-file ref/noise.f32 --latents-file ref/latents.f32 --out-prefix out/cpu
python3 tests/pokka_tts/compare.py --ref-dir ref --prefix out/cpu
```

`SRC` is the downloaded `bgub/pokka` snapshot. To check the frontend as well, overwrite `ref/token_ids.npy` after the reference run with upstream's ids for the sentence (`pokka._native.PokkaEngine.encode`), and add `--text` to the second probe run.

## Performance

`audiocpp_cli --metrics`, RTX 4050 Laptop GPU and 8 CPU threads (WSL2):

| Input | Package | CPU RTF | CUDA RTF |
|---|---|---:|---:|
| 1 sentence, 3.0 s audio | F32 | 0.19 | 0.09 |
| 951 characters, 6 chunks, 61 s audio | F32 | 0.165 | 0.041 |
| 951 characters, 6 chunks, 62 s audio | Q8_0 | 0.107 | 0.025 |

Over six repeated requests, device memory in use stays flat from the second request on: 1,570 MiB for F32 and 1,310 MiB for Q8_0, measured for the whole device. Peak host RSS is 772 MB for F32 on CPU.

## Limitations

- Voice cloning (Mimi encoder), streaming and the 421M Pokka model are not supported yet.
- Only English. Upstream's other languages need their own frontends.

## Conversion

Build `audiocpp_gguf` with the full model set or include `pokka_tts` in a custom build. The converter needs `numpy` and `safetensors`, but not PyTorch.

```bash
hf download bgub/pokka --revision 1d01f1defb43f71f35869675f0dd00be3a366ed1 \
  --include "pokka-mini-pytorch/*" "pokka-vocos/*" "pokka-mini-q8/*" --local-dir models/pokka-source
python3 tools/gguf/pokka_tts_convert.py \
  --checkpoint models/pokka-source/pokka-mini-pytorch/model.safetensors \
  --vocos models/pokka-source/pokka-vocos \
  --frontend models/pokka-source/pokka-mini-q8 \
  --variant pokka-mini --type q8_0 \
  --source-revision 1d01f1defb43f71f35869675f0dd00be3a366ed1 \
  --converter build/bin/audiocpp_gguf \
  --output models/pokka/pokka-mini-q8_0.gguf
```

`pokka-mini-q8` supplies the tokenizer, lexicons and voices. Their SHA-256 values are checked against its `frontend-pin.json`. `--type` accepts `f32`, `f16` and `q8_0`. The token embedding table is F16 in every package, as in upstream's runtime.

## License

The weights, lexicons (from hexgrad/misaki) and tokenizer use Apache-2.0. Voices use CC0-1.0 or CC-BY-4.0; retain `voices/ATTRIBUTION.md`. See [model licenses](../model_licenses.md).
