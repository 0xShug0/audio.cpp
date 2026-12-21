# DBS

DBS separates a soundtrack into **music**, **sound effects** and **speech** using learned, input-dependent frequency bands. Both DBS-BSRNN and DBS-TIGER use the same `dbs` family; the package configuration selects the backbone.

| Package | Backbone | Input | Output |
|---|---|---|---|
| DBS-BSRNN DnR | Bidirectional LSTMs along time and band axes | 44.1 kHz mono | Music, SFX, speech |
| DBS-TIGER DnR | Multiscale convolutions and frequency/frame attention | 44.1 kHz mono | Music, SFX, speech |

Stereo input is mixed down to mono. Long recordings use the upstream uniform overlap-add protocol: BSRNN uses 3-second windows with a 1.5-second hop; TIGER uses 6-second windows with a 3-second hop. The final window is zero-padded. Output stems retain the input duration.

## Packages

Weights are packaged as self-contained F32 GGUFs under [audio-cpp/audio.cpp-gguf/DBS-GGUF](https://huggingface.co/audio-cpp/audio.cpp-gguf/tree/main/DBS-GGUF):

- `dbs-bsrnn-dnr-f32.gguf`
- `dbs-tiger-dnr-f32.gguf`

## Quick Start

```bash
build/debug/bin/audiocpp_cli --task sep --family dbs \
  --model /path/to/dbs-tiger-dnr-f32.gguf --backend cuda --threads 8 \
  --audio soundtrack.wav --out-dir output --log
```

The output directory contains named music, SFX and speech stems. Separation is offline; processing overlapping windows does not expose a live streaming interface.

## Session Options (use with `--session-option`)

| Option | Default | Meaning |
|---|---|---|
| `dbs.exec_plan` | `{}` | Set `lstm.impl` to `ggml` or `cudnn` for both backbones. |

CUDA builds with `GGML_CUDA_CUDNN_CONV2D=ON` use the linked cuDNN library for
bidirectional LSTMs. Other builds use the framework's GGML LSTM implementation.
Both paths use the checkpoint's F32 weights.

Select the framework GGML LSTM explicitly with:

```bash
--session-option 'dbs.exec_plan={"lstm":{"impl":"ggml"}}'
```

Use `"impl":"cudnn"` to request cuDNN explicitly. It fails if cuDNN was not
compiled in or the session does not use CUDA. The selection applies to all
bidirectional LSTMs in both backbones.

CPU sessions automatically use the framework's direct F32 Conv1D implementation
for pointwise projections when supported by the build and CPU (AVX2/FMA or
AVX-512). Packed weights and execution parameters are retained for reuse.
Other CPUs and GPU backends
keep their existing GGML projections; no extra library is required.

## Conversion

```bash
hf download JusperLee/DBS-TIGER-DnR --local-dir models/DBS-TIGER-DnR
python tools/gguf/dbs/dbs_convert.py --variant tiger \
  --model-dir models/DBS-TIGER-DnR \
  --output /path/to/audio.cpp-gguf/DBS-GGUF/dbs-tiger-dnr-f32.gguf \
  --log conversion.log
```

Use `--variant bsrnn` and `JusperLee/DBS-BSRNN-DnR` for the recurrent backbone.

## License

Original DBS code and the released DBS-BSRNN/DBS-TIGER checkpoints use Apache-2.0. Third-party components retain their licenses. See the [upstream repository](https://github.com/JusperLee/Dynamic-Band-Splitting), [BSRNN model card](https://huggingface.co/JusperLee/DBS-BSRNN-DnR) and [TIGER model card](https://huggingface.co/JusperLee/DBS-TIGER-DnR).
