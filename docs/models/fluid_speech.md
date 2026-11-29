# Fluid Speech Pro

[Fluid Speech Pro](https://huggingface.co/FluidVoice-Labs/fluid-speech-pro)
(FluidVoice Labs) is a 0.63B fine-tune of NVIDIA's Parakeet-TDT 0.6B v3 for 25
European languages with automatic language detection, punctuation and
capitalization. It adds one small residual block between the encoder's
subsampling and its first FastConformer layer and otherwise keeps the stock
architecture, tokenizer and frontend. Use `--family fluid_speech`. It runs on the
shared [Parakeet-TDT](parakeet_tdt.md) runtime, which registers the block for
this family, and supports offline full-context, bounded-window long-form,
VAD-chunked and buffered streaming.

## Quick Start

The GGUF packages are published at
[Etherll/Fluid-Speech-Pro-GGUF](https://huggingface.co/Etherll/Fluid-Speech-Pro-GGUF); the model manager
installs them under `models/Fluid-Speech-Pro-GGUF/`:

```bash
python tools/model_manager_v2.py install fluid_speech_pro_q8_0
```

```bash
build/<preset>/bin/audiocpp_cli --task asr --family fluid_speech \
  --model models/Fluid-Speech-Pro-GGUF/fluid-speech-pro-q8_0.gguf \
  --backend cuda --audio assets/asr_validation/librispeech/librispeech_test_clean_6930-75918-0000.wav
```

Long-form and streaming use the same options as Parakeet-TDT, under the
`fluid_speech.` prefix:

```bash
# Offline bounded-window long-form
build/<preset>/bin/audiocpp_cli --task asr --family fluid_speech \
  --model models/Fluid-Speech-Pro-GGUF/fluid-speech-pro-q8_0.gguf --backend cuda \
  --session-option fluid_speech.offline_mode=long_form --audio long.wav

# Buffered streaming
build/<preset>/bin/audiocpp_cli --task asr --family fluid_speech \
  --model models/Fluid-Speech-Pro-GGUF/fluid-speech-pro-q8_0.gguf --backend cuda \
  --mode streaming --audio input.wav
```

## Clean mode

By default the model writes exactly what was said. The publisher's clean mode
gives edited text instead, dropping repeated words ("I I think") and filler
words ("um", "uh"). The adapter ships inside the `.nemo` checkpoint and is
folded into the weights at conversion time, so clean mode is a separate GGUF
(`fluid-speech-pro-clean-q8_0.gguf`, package `fluid_speech_pro_clean_q8_0`, installed under
`models/Fluid-Speech-Pro-Clean-GGUF/`)
rather than a runtime switch. Use the verbatim package when you need a
word-for-word record.

## Model

| Field | Value |
|---|---|
| Family | `fluid_speech` |
| Tasks | `asr` |
| Modes | `offline`, `streaming` |
| Languages | `bg`, `cs`, `da`, `de`, `el`, `en`, `es`, `et`, `fi`, `fr`, `hr`, `hu`, `it`, `lt`, `lv`, `mt`, `nl`, `pl`, `pt`, `ro`, `ru`, `sk`, `sl`, `sv`, `uk` |
| Default package | `fluid_speech_pro_q8_0` |
| Input | Speech audio |
| Output | Transcript text and optional timestamps |

“Model/session default” means no explicit override. The runtime uses the
checkpoint or session setting, or leaves the optional value unset as described.

## Common Options (use directly)

| Option | Meaning |
|---|---|
| `--model` | Model file or directory shown in the examples. |
| `--backend` | Select an available backend supported by this model. |
| `--threads` | CPU thread count. |
| `--log` | Enable runtime logging. |
| `--audio` | Input audio, where required by the selected task. |

## Request Options (use with `--request-option`)

| Option | Type / values | Default | Description |
|---|---|---|---|
| `return_timestamps` | `bool` | Model/session default | Accepted for CLI --words-out compatibility. Word timestamps are always returned, including when false or omitted. |
| `max_tokens` | `int` | `0` | Maximum TDT generated tokens; 0 or omitted uses the model-derived limit. Declared range: minimum 0. |
| `keep_language_tags` | `bool` | `false` | Keep language tag tokens in decoded text; default false. |
| `audio_chunk_mode` | `auto`, `fixed`, `vad`, `none` | `auto` | Offline audio chunking mode. fixed selects overlapping long-form windows regardless of offline_mode; vad uses the configured VAD model (Silero by default) to skip silence; auto follows offline_mode. Offline input is downmixed and resampled as needed. |
| `audio_chunk_duration_sec` | `float` | Model/session default | VAD maximum chunk duration; omitted inherits the session duration. Fixed/long_form windows use the session setting, not this request override. Declared range: minimum 0.001. |

## Session Options (use with `--session-option`)

| Option | Type / values | Default | Description |
|---|---|---|---|
| `fluid_speech.weight_type` | `native`, `f32`, `f16`, `bf16`, `q8_0` | `native` | Shared matmul weight storage type; default native. |
| `fluid_speech.matmul_weight_type` | `native`, `f32`, `f16`, `bf16`, `q8_0` | Model/session default | Encoder and decoder matmul weight storage type; defaults to weight_type, which defaults to native. |
| `fluid_speech.conv_weight_type` | `native`, `f32`, `f16` | `native` | Convolution weight storage type; default native. |
| `fluid_speech.perf_mode` | `off`, `flash_attention` | `off` | Encoder attention implementation. Default off uses the relative-attention path validated against NeMo; flash_attention enables the fused implementation. |
| `fluid_speech.weight_context_mb` | `int` | `8` | Weight context arena size in MiB; default 8. Declared range: minimum 1. |
| `fluid_speech.encoder_graph_arena_mb` | `int` | `32` | Encoder graph arena size in MiB; default 32. Declared range: minimum 1. |
| `fluid_speech.decoder_graph_arena_mb` | `int` | `32` | Decoder graph arena size in MiB; default 32. Declared range: minimum 1. |
| `fluid_speech.audio_chunk_duration_sec` | `float` | `2` | Center-region duration for buffered streaming in seconds; default 2. Fixed context windows are re-encoded rather than cache-aware. Also sizes offline fixed/long_form windows. Declared range: minimum 0.001. |
| `fluid_speech.left_context_sec` | `float` | `10` | Past context included when re-encoding each buffered-streaming window in seconds; default 10. Also applies to offline fixed/long_form windows. Declared range: minimum 0. |
| `fluid_speech.right_context_sec` | `float` | `2` | Future lookahead included when re-encoding each buffered-streaming window in seconds; default 2 and adds equivalent partial-result latency. Also applies to offline fixed/long_form windows. Declared range: minimum 0. |
| `fluid_speech.streaming_attention_mode` | `full_context` | `full_context` | Attention policy inside each buffered window. full_context preserves bidirectional attention over the bounded window. |
| `fluid_speech.offline_mode` | `full_context`, `long_form`, `auto` | `full_context` | Offline encoder scheduling. full_context encodes the whole utterance, long_form uses bounded overlapping windows, and auto selects long_form beyond audio_chunk_threshold_sec. |
| `fluid_speech.audio_chunk_threshold_sec` | `float` | `30.0` | Duration threshold used by offline_mode=auto before switching to bounded-window long-form execution; default 30 seconds. Declared range: minimum 0.001. |
| `fluid_speech.vad_model_path` | `path` | `assets/framework/models/silero_vad` | VAD model path used by audio_chunk_mode=vad (any built-in VAD family); default assets/framework/models/silero_vad. |

## Architecture

```
Frontend: 16kHz -> 128 mel bins, preemphasis=0.97, NeMo per-feature normalization
Encoder:  3-stage Conv2D subsampling (8x)
          -> FrameCleaner: x + Linear(GELU(DepthwiseConv1d_k15(Linear(LayerNorm(x)))))
          -> 24-layer FastConformer -> 1024-dim
Decoder:  2-layer LSTM predictor + joint network (TDT: 5 duration classes [0..4])
```

The block is the upstream `FrameCleaner` (`encoder.fv_insert` in the `.nemo`,
`encoder.frame_cleaner.*` in audio.cpp packages; width 1024, kernel 15). The
converted `config.json` declares it with `encoder_config.frame_cleaner_dim` and
`frame_cleaner_kernel`; the `fluid_speech` family requires both.

The `fluid_speech` registration in the Parakeet routing table adds the block
through an optional encoder input-block hook; other Parakeet families leave it
unset and build the same graph as before. The block lives in
`src/community_models/parakeet_tdt/frame_cleaner.cpp`.

The checkpoint is trained with NeMo `xscaling: false`, but the Parakeet loader
always folds a sqrt(1024) = 32 input scale into the subsampling projection. The
converter divides that projection by 32 (exact in floating point) to cancel the
fold, as the Phonon-2 conversion does, so the block sees NeMo's unscaled
subsampling output. Leaving the factor in lowers the encoder-output cosine
against NeMo from 0.999999 to 0.994 even without the block.

Runtime notes:

- The LayerNorm affine is folded into the block's first projection at load
  time, so the graph runs a plain normalization followed by one matmul.
- The depthwise temporal convolution uses the framework's
  `DepthwiseConv1dModule`. Alternatives were benchmarked and rejected:
  `ggml_ssm_conv` was 50% slower in the whole encoder on CPU, and per-tap
  multiply-adds gave no gain on CUDA. The padded tail of a reused graph is
  masked before the convolution so it matches the convolution's zero padding.
- On a 60 s clip, encoder compute matched stock Parakeet-TDT 0.6B v3 running
  the same weights (26.0 ms each on a shared B200, F32).

## Convert Weights

The publisher's Transformers `model.safetensors` leaves out the extra block, so
convert from the reference `.nemo`. Download the pinned revision
(`46027a3bffc5817ce8f9b29add0a062610134a90`) into one directory: the
`fluid-speech-pro.nemo` file plus `config.json`, `processor_config.json` and
`tokenizer.json`. Then run:

```bash
hf download FluidVoice-Labs/fluid-speech-pro \
  fluid-speech-pro.nemo config.json processor_config.json tokenizer.json \
  --revision 46027a3bffc5817ce8f9b29add0a062610134a90 --local-dir models/fluid-speech-pro-src

cmake --build build/<preset> --target audiocpp_gguf

uv run --python 3.12 --with torch --with pyyaml --with safetensors --with numpy \
  tools/gguf/fluid_speech_convert.py \
    --checkpoint models/fluid-speech-pro-src/fluid-speech-pro.nemo \
    --converter build/<preset>/bin/audiocpp_gguf \
    --gguf-output models/Fluid-Speech-Pro-GGUF/fluid-speech-pro-q8_0.gguf \
    --type q8_0

# Clean mode
uv run --python 3.12 --with torch --with pyyaml --with safetensors --with numpy \
  tools/gguf/fluid_speech_convert.py \
    --checkpoint models/fluid-speech-pro-src/fluid-speech-pro.nemo --clean-mode \
    --converter build/<preset>/bin/audiocpp_gguf \
    --gguf-output models/Fluid-Speech-Pro-Clean-GGUF/fluid-speech-pro-clean-q8_0.gguf \
    --type q8_0
```

`--type` accepts `orig` (F32), `f16`, `bf16` and `q8_0`; `--output-dir` keeps the
staged safetensors package, which also loads directly. The converter checks
the checkpoint's SHA-256 against the pinned revision, verifies that
`tokenizer.json` matches the `.nemo` vocabulary, and needs no NeMo
installation. The tested files are about 2.4 GB for F32, 1.2 GB for F16 and
875 MB for Q8_0.

## Validation

Checked on CPU and CUDA (NVIDIA B200) against the publisher's NeMo reference
(`fluid_speech.load`, greedy decoding):

- Transcripts on the 4 bundled LibriSpeech clips plus 12 FLEURS clips (de, fr,
  es, ru, pl, it), run back to back in one session, are byte-identical to
  NeMo for F32, F16 and Q8_0, on CPU and CUDA.
- On the LibriSpeech clips, F32 transcripts are byte-identical to NeMo on CPU
  and CUDA with `offline_mode=long_form`, `audio_chunk_mode=vad` and buffered
  streaming. Clean-mode Q8_0 matches NeMo's clean mode.

These checks cover port correctness on a small set of clips, not the
publisher's leaderboard results; beam search (the leaderboard setting) is not
implemented, and the runtime decodes greedily like the Transformers port.

## License

Fluid Speech Pro is CC BY 4.0. Attribution, from the upstream
[NOTICE](https://huggingface.co/FluidVoice-Labs/fluid-speech-pro/blob/main/NOTICE):
"Fluid Speech Pro by FluidVoice. Built on NVIDIA Parakeet TDT 0.6B v3 and
Moondream Parakeet Ultra." The converter records the license and source hash in
the staging `provenance.json`.
