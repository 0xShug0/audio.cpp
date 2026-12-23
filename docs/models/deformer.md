# DeFormer

`deformer` ports Meta FAIR's [DeFormer](https://github.com/facebookresearch/DeFormer) ("Latent-Based Music Source Separation Beyond Four Stems", [arXiv:2612.27220](https://arxiv.org/abs/2612.27220)). It separates a stereo music mixture into twelve instrument-family stems, in this order:

`drums`, `bass`, `vocals`, `piano`, `ac_guitar`, `e_guitar`, `wind`, `pitched_perc`, `keys`, `sitar`, `sfx`, `strings`

## Model

| Package | Checkpoint | Parameters | De-Mix layers × width |
|---|---|---|---|
| `deformer_m_f32` (default), `deformer_m_f16`, `deformer_m_bf16` | `deformer_m.pt` | 152.5M | 12 × 768 |
| `deformer_s_f32`, `deformer_s_f16`, `deformer_s_bf16` | `deformer_s.pt` | 46.0M | 6 × 512 |

### Choosing a package

> [!WARNING]
> **On Linux with a Radeon 890M and Mesa RADV, use [HIP](../build/HIP.md) (`--backend hip`) or CPU (`--backend cpu`) for DeFormer.** [Issue #1839](https://github.com/0xShug0/audio.cpp/issues/1839) reports Vulkan compute timeouts with DeFormer-S and DeFormer-M F32. A single window can produce corrupted stems even when the command exits successfully. Longer runs may report `ErrorDeviceLost`. If the kernel log shows an `amdgpu` ring timeout, discard the output and switch backends before retrying. Repeated timeouts can freeze the system.

- **F32** is the default and the reference for comparing output with upstream CPU inference.
- **F16** is recommended on HIP, Vulkan and Metal. On the Radeon 8060S, F16 execution was faster and closer to upstream CPU FP32 than BF16. Vulkan and Metal already convert BF16 projections to F16 at load time. Starting from the F16 package avoids rounding the weights to BF16 first.
- **BF16** is recommended on CUDA when speed and VRAM are the priority. On the RTX 5090 it was faster and used less memory than F16. Choose F16 for closer agreement with upstream CPU FP32 at the same package size.

## License

The code and the weights are CC-BY-NC-4.0: research and other non-commercial use only. The weights are gated on [Hugging Face](https://huggingface.co/facebook/DeFormer); accept the terms there before downloading. See [model licenses](../model_licenses.md).

## Quick Start

Use a mono or stereo recording at any sample rate. All twelve output stems are stereo and match the input sample rate and duration.

```bash
build/debug/bin/audiocpp_cli --task sep --family deformer \
  --model models/DeFormer-GGUF/deformer-m-f32.gguf \
  --backend metal --audio song.wav --out-dir stems --log
```

The output directory gets one WAV per stem, named as above. Add `--out-format float32` to keep the full precision (the default is 16-bit PCM).

## Request Options (use with `--request-option`)

| Option | Default | Effect |
|---|---|---|
| `audio_chunk_overlap_sec` | `2.0` | Overlap in seconds between 4-second windows. Set to `0` to disable crossfading. |

## Session Options (use with `--session-option`)

| Option | Default | Effect |
|---|---|---|
| `deformer.weight_type` | `native` | Uses each projection and merge tensor’s stored precision, with BF16 mapped to F16 on Vulkan and Metal. Override with `f32`, `f16` or `bf16`. |

F16 and BF16 packages retain some weights in F32. Selecting `f32` at runtime cannot recover precision lost during conversion.

## Long Recordings

DeFormer processes whole songs offline in 4-second windows with a 2-second overlap by default. It pads shorter clips and aligns the last window with the end of the recording. Setting `audio_chunk_overlap_sec=0` roughly halves the number of windows for long songs but can make transitions audible.

## Limitations

- DeFormer supports offline separation only. The 4-second window size is fixed. Only the overlap is configurable.
- Only the S and M release checkpoints are supported. The paper checkpoints `deformer_paper.pt` and `deformer_paper_adv.pt` are incompatible.

### Memory Requirements

Workspace is reused across windows. Allow for the following approximate memory use, which varies by backend.

| Model | Workspace | F32 weights |
|---|---:|---:|
| S | 5.5–6.2 GB | 0.17 GB |
| M | 8.2–10.5 GB | 0.57 GB |

## Conversion

```bash
hf download facebook/DeFormer deformer_m.pt deformer_s.pt --local-dir models/DeFormer
python tools/gguf/deformer_convert.py --checkpoint models/DeFormer/deformer_m.pt \
  --output models/DeFormer-GGUF/deformer-m-f32.gguf --audiocpp-gguf build/debug/bin/audiocpp_gguf
python tools/gguf/deformer_convert.py --checkpoint models/DeFormer/deformer_s.pt \
  --output models/DeFormer-GGUF/deformer-s-f32.gguf --audiocpp-gguf build/debug/bin/audiocpp_gguf
```

For F16 or BF16, add `--type f16` or `--type bf16` and match the filename suffix to the precision (for example, `deformer-m-f16.gguf`). The converter defaults to F32 and verifies each stored tensor byte for byte against its target precision.

## Validation

Near-silent stems can show larger relative differences from the [upstream reference](https://github.com/facebookresearch/DeFormer/tree/5adac7a), even with F32 weights. See [validation results and commands](../../tests/deformer/README.md) for per-stem comparisons.
