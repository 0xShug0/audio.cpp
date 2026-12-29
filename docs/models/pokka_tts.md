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

Install Pokka Mini with the model manager, download a [GGUF from Hugging Face](https://huggingface.co/audio-cpp/audio.cpp-gguf/tree/main/Pokka-TTS-GGUF), or [convert the checkpoint](#conversion) locally. One GGUF holds the backbone, flow head, Vocos, tokenizer, lexicons and voices. Inference runs without Python.

| Model manager ID | Package | Size | Notes |
|---|---|---:|---|
| `pokka_mini_f32` | `pokka-mini-f32.gguf` | 470 MB | Reference precision. |
| `pokka_mini_f16` | `pokka-mini-f16.gguf` | 250 MB | F16 matrices. |
| `pokka_mini_q8_0` | `pokka-mini-q8_0.gguf` | 175 MB | Q8_0 backbone and flow matrices, F16 Vocos. |

## Quick Start

```bash
python3 tools/model_manager_v2.py install pokka_tts --models-root models

audiocpp_cli --task tts --family pokka_tts \
  --model models/Pokka-TTS-GGUF/pokka-mini-q8_0.gguf \
  --backend cpu --voice-id en-us-f \
  --text "The quick brown fox jumps over the lazy dog." \
  --out fox.wav --metrics
```

Use `--backend cuda` for a CUDA build. Long text is split into sentence chunks of up to 240 code points by the shared text chunker, and each chunk is generated separately with a 0.22 s pause between chunks. A chunk that encodes to more than 280 model tokens, upstream's chunk budget, is cut between words at the last sentence end or clause break that fits; a single word over the budget is cut between characters. Every chunk fits the budget, and inline pronunciations are never cut.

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
| `language` | `en` | `en`, `en-US`, `en-GB` or `en-AU`, resolved with the shared language map (`en_gb`, `EN-GB` and `english` also work). A variety adds its variety token; `en-GB` and `en-AU` use the UK lexicon. Falls back to `--language`. |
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

The frontend has four stages: lexicon loading, lexical resolution (inline pronunciations, then 3- and 2-word phrases, then words with upstream's contraction and compound rules), phoneme conversion to `<en:X>` tokens, and token emission.

On a 25-sentence check, 21 sentences match upstream's token ids exactly, for `en`, `en-US`, `en-GB` and `en-AU`. The other 4 differ in normalization: upstream normalizes with intone, so some dates, abbreviations, times and acronyms are written out differently (for example "Dr." and "FBI"). Upstream's part-of-speech tagger (`en_pos.bin.gz`) is not ported. Words whose pronunciation depends on the tag, such as "read" or "live", stay as BPE, which is what upstream does when the tagger asset is missing.

## Validation

`tests/pokka_tts/reference.py` is a NumPy F32 reimplementation of upstream's runtime. Its waveform matches upstream `pokka-tts` 1.2.0 to 4.9e-5 max abs on the sentence above. `pokka_tts_parity_probe` runs the same stages and `tests/pokka_tts/compare.py` compares them (max abs, F32 package, RTX 4050 Laptop and 8 CPU threads). The probe drives the flow LM step by step for reference noise and per-frame values, and checks that the production path reproduces its waveform with seeded noise.

| Stage | CPU | CUDA (`NVIDIA_TF32_OVERRIDE=0`) | CUDA (default TF32) |
|---|---:|---:|---:|
| Frontend token ids | exact | exact | exact |
| EOS logits, 37 frames | 7.6e-6 | 6.7e-6 | 5.3e-3 |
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
| 1 sentence, 3.0 s audio, first request | F32 | 0.18 | 0.08 |
| 951 characters, 6 chunks, 61 s audio | F32 | 0.17 | 0.041 |
| 951 characters, 6 chunks, 62 s audio | Q8_0 | 0.101 | 0.025 |
| 6,026 characters, 34 chunks, 379 s audio | F32 | 0.169 | 0.038 |

The last row is the shared long-form text (`voxtral_tts_longform` in `tools/audiocpp_cli/audiocpp_cli_longform_tts_clone_cases.json`) in one `--request-sequence` session, between two copies of a short request. The largest chunk has 210 tokens. Peak host RSS is 813 MB on CPU and 641 MB with CUDA. The two short requests give byte-identical WAVs on CPU. On CUDA they differ slightly (9.9e-3 max abs), because the graphs grew for the long chunks and the matrix products run with other shapes; repeated requests of one size are byte-identical. Graphs only grow, so on CPU a short request after a long one also runs slower (0.36 s before, 0.75 s after).

Over six repeated requests, device memory in use stays flat after the first: 1,574 MiB for F32 and 1,314 MiB for Q8_0, measured for the whole device. Each request after the first takes 0.114 s (F32) and 0.069 s (Q8_0) on CUDA. Peak host RSS for the 951-character text is 782 MB for F32 on CPU.

## Implementation

Weights are bound with `modules::binding` into typed module weights at load time. The flow LM uses `RMSNormModule`, `LinearModule`, `RoPEModule`, `GatedFeedForwardModule` (packed `[gate | up]` SwiGLU) and `TimedConditionedFlowMLPModule`. Vocos uses `Conv1dModule`, `DepthwiseConv1dModule`, `LayerNormModule`, `LinearModule` and `FeedForwardModule`. Both graphs live in session-owned `PreparedGraph`s with a persistent KV cache, reused across frames, chunks and requests. Each frame reads back only the next latent and the EOS logit. The speaker prefix rows are computed once per voice and session.

Model-local parts:

- Attention: the prefix-LM mask (bidirectional over voice and text, causal over frames), the per-head value residual from layer 0 and the sigmoid output gate.
- Prefix assembly on the host, as upstream does: voice rows and embedding rows go into one bucketed input.
- Causal Vocos padding (per-block right pads) and the iSTFT head on the host.
- The Misaki lexicon resolution. The shared `PronunciationLexicon` splits words on whitespace and looks up one key form; Pokka needs upstream's Latin-run segmentation, exact-then-lowercase lookup with `'s`/`'ll`/`'d`/`'ve` peeling, 2- and 3-word phrases and BPE for unknown words to reproduce its token ids.
- The token-budget split after the shared chunker, since the shared chunker measures code points and Pokka's budget is in tokens.

## Limitations

- On CUDA, a longer request can expand the cached graphs. Repeating an earlier request in the same session with identical text, voice and seed can then produce a different waveform and occasionally a slightly different duration.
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
