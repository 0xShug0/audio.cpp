# DeFormer reference comparison

audio.cpp's `deformer` family is compared with the official PyTorch implementation,
[facebookresearch/DeFormer](https://github.com/facebookresearch/DeFormer) at revision
`5adac7a7b51dab825457565a207fcfaae3d838cd`, running on the CPU. Attribution and license
terms are in [NOTICE.md](NOTICE.md).

Checkpoints, GGUFs, WAVs and numerical dumps are external inputs and outputs, not
repository fixtures.

## Setup

The weights are gated: accept the terms at
[facebook/DeFormer](https://huggingface.co/facebook/DeFormer), then download and convert them.
The Python environment needs `torch`, `torchaudio`, `soundfile`, `numpy`, `safetensors` and `gguf`.

```bash
git clone https://github.com/facebookresearch/DeFormer
git -C DeFormer checkout 5adac7a7b51dab825457565a207fcfaae3d838cd
hf download facebook/DeFormer deformer_m.pt deformer_s.pt --local-dir models/DeFormer
python tools/gguf/deformer_convert.py --checkpoint models/DeFormer/deformer_m.pt \
  --output models/DeFormer-GGUF/deformer-m-f32.gguf --audiocpp-gguf build/bin/audiocpp_gguf
python tools/gguf/deformer_convert.py --checkpoint models/DeFormer/deformer_s.pt \
  --output models/DeFormer-GGUF/deformer-s-f32.gguf --audiocpp-gguf build/bin/audiocpp_gguf
```

## CTest

`deformer_pytorch_parity` runs [parity.py](parity.py): it separates a deterministic
6-second synthetic stereo mixture (two overlapping 4-second windows, so the overlap-add
path is covered) with upstream's `Separator` on the CPU and with `audiocpp_cli` on each
configured backend, then compares all twelve stems sample by sample. It is skipped until
the paths are set.

```bash
cmake -S . -B build -DENGINE_BUILD_MODEL_TESTS=ON -DENGINE_ENABLE_METAL=ON \
  -DAUDIOCPP_DEFORMER_TEST_CHECKPOINT=$PWD/models/DeFormer/deformer_s.pt \
  -DAUDIOCPP_DEFORMER_TEST_MODEL=$PWD/models/DeFormer-GGUF/deformer-s-f32.gguf \
  -DAUDIOCPP_DEFORMER_TEST_SOURCE=$PWD/DeFormer \
  -DAUDIOCPP_DEFORMER_TEST_BACKENDS=cpu,metal \
  -DAUDIOCPP_DEFORMER_TEST_PYTHON=/path/to/python
cmake --build build --target audiocpp_cli
ctest --test-dir build -R deformer_pytorch_parity --output-on-failure
```

The test fails if any stem's maximum absolute error exceeds `1e-5` on the CPU backend or
`1e-3` on a GPU backend. On GPU backends, flash attention uses F16 K/V and the De-Mix
matmuls take F16 inputs (TF32 on CUDA), which raises the error floor by about two orders
of magnitude. Upstream PyTorch on CUDA is further from its own CPU result than any
audio.cpp backend (see below).

## Manual comparison on a real recording

```bash
python tests/deformer/reference.py --deformer-src DeFormer \
  --checkpoint models/DeFormer/deformer_m.pt --audio clip.wav --out-dir ref --threads 16
build/bin/audiocpp_cli --task sep --family deformer \
  --model models/DeFormer-GGUF/deformer-m-f32.gguf --backend metal \
  --audio clip.wav --out-dir cpp --out-format float32 --log
python tests/deformer/compare.py --reference ref --candidate cpp
```

`compare.py` prints each stem's reference RMS, SNR against the reference and maximum
absolute error. `parity.py --audio clip.wav` runs the same comparison for several
backends at once.

## Results

Reference: upstream at `5adac7a` with PyTorch on the CPU, `Separator(overlap=0.5)`. SNR in
dB against the reference, maximum absolute sample error in parentheses (float32 WAV output).
"PyTorch CUDA" is upstream itself on the H100, compared with the same CPU reference.

Machines:

- CPU, CUDA, Vulkan (NVIDIA), PyTorch CUDA: one H100 80GB, Ubuntu 24.04, CUDA 13.4, NVIDIA
  Vulkan driver with Vulkan SDK 1.4.370 headers and `glslc`; one Release build per backend
  (`-DENGINE_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=90`, `-DENGINE_ENABLE_VULKAN=ON`),
  16 CPU threads; PyTorch 2.14 (CUDA 13.0) for the reference and for PyTorch CUDA.
- HIP: one AMD Instinct MI350X, ROCm/HIP 7.15 (`-DENGINE_ENABLE_HIP=ON -DGPU_TARGETS=gfx950`).
- Metal: Apple M5 Max (48 GB), macOS 26.3 (`-DENGINE_ENABLE_METAL=ON -DENGINE_ENABLE_OPENMP=OFF`).

Low SNR on a GPU backend appears only on near-silent stems (reference RMS about 3e-4),
where an absolute error of 1e-4 is already 25-30 dB below the stem.

### DeFormer-S, synthetic 6 s mixture (CTest input, 2 windows)

| Stem | Ref RMS | CPU | Metal | CUDA | Vulkan (NVIDIA) | HIP (MI350X) | PyTorch CUDA |
|---|---:|---:|---:|---:|---:|---:|---:|
| drums | 0.0337 | 116.0 (6.0e-07) | 75.5 (1.1e-04) | 62.0 (3.4e-04) | 67.3 (2.6e-04) | 66.0 (3.4e-04) | 37.5 (5.0e-03) |
| bass | 0.0718 | 123.7 (4.3e-07) | 87.1 (7.0e-05) | 71.2 (2.9e-04) | 78.8 (1.7e-04) | 80.0 (2.1e-04) | 47.6 (2.2e-03) |
| vocals | 0.0003 | 76.9 (1.9e-07) | 52.5 (1.6e-05) | 26.9 (8.8e-05) | 41.4 (2.5e-05) | 41.5 (2.8e-05) | 5.2 (1.0e-03) |
| piano | 0.0007 | 86.5 (1.9e-07) | 55.8 (1.6e-05) | 33.3 (1.1e-04) | 36.2 (8.5e-05) | 36.5 (7.6e-05) | 14.6 (9.1e-04) |
| ac_guitar | 0.0004 | 81.2 (1.9e-07) | 54.1 (1.8e-05) | 29.0 (1.2e-04) | 31.8 (8.7e-05) | 33.0 (7.4e-05) | 9.4 (1.1e-03) |
| e_guitar | 0.0003 | 75.7 (2.9e-07) | 49.5 (2.6e-05) | 25.3 (1.3e-04) | 38.4 (3.6e-05) | 38.6 (3.6e-05) | 2.1 (1.8e-03) |
| wind | 0.0003 | 79.0 (2.1e-07) | 53.7 (1.7e-05) | 29.0 (9.4e-05) | 42.8 (4.5e-05) | 43.0 (3.2e-05) | 7.0 (1.1e-03) |
| pitched_perc | 0.0100 | 102.8 (3.7e-07) | 39.6 (3.6e-04) | 40.4 (3.2e-04) | 43.3 (2.9e-04) | 40.7 (3.1e-04) | 12.8 (8.5e-03) |
| keys | 0.0501 | 119.0 (7.5e-07) | 75.2 (1.1e-04) | 63.0 (2.9e-04) | 62.1 (2.6e-04) | 62.4 (2.9e-04) | 43.4 (2.4e-03) |
| sitar | 0.0006 | 81.0 (4.1e-07) | 51.6 (4.7e-05) | 29.9 (1.4e-04) | 41.9 (7.1e-05) | 42.1 (4.5e-05) | 6.6 (1.9e-03) |
| sfx | 0.0003 | 76.2 (2.4e-07) | 51.6 (1.8e-05) | 26.2 (1.1e-04) | 40.3 (3.4e-05) | 40.2 (3.0e-05) | 3.7 (1.8e-03) |
| strings | 0.0003 | 77.6 (2.6e-07) | 52.9 (1.0e-05) | 27.8 (8.3e-05) | 41.9 (2.8e-05) | 42.0 (2.6e-05) | 6.0 (9.7e-04) |
| worst / max | | **75.7** (7.5e-07) | **39.6** (3.6e-04) | **25.3** (3.4e-04) | **31.8** (2.9e-04) | **33.0** (3.4e-04) | **2.1** (8.5e-03) |

### DeFormer-M, 6 s excerpt of a real song (stereo, resampled to 44.1 kHz, 2 windows)

| Stem | Ref RMS | CPU | Metal | CUDA | Vulkan (NVIDIA) | HIP (MI350X) | PyTorch CUDA |
|---|---:|---:|---:|---:|---:|---:|---:|
| drums | 0.0708 | 121.0 (5.4e-07) | 73.1 (1.6e-04) | 63.2 (5.5e-04) | 64.2 (5.1e-04) | 65.6 (4.3e-04) | 44.2 (3.2e-03) |
| bass | 0.0327 | 114.5 (4.1e-07) | 69.2 (7.6e-05) | 57.6 (5.5e-04) | 58.8 (4.4e-04) | 60.9 (4.4e-04) | 38.8 (1.9e-03) |
| vocals | 0.0665 | 121.3 (5.7e-07) | 72.6 (1.7e-04) | 63.4 (4.8e-04) | 63.6 (3.8e-04) | 65.5 (3.4e-04) | 45.4 (2.7e-03) |
| piano | 0.0023 | 94.8 (2.8e-07) | 48.8 (1.4e-04) | 41.5 (2.0e-04) | 47.3 (1.6e-04) | 45.3 (2.1e-04) | 20.2 (1.2e-03) |
| ac_guitar | 0.0021 | 93.8 (2.8e-07) | 53.5 (6.7e-05) | 41.8 (1.1e-04) | 47.8 (1.2e-04) | 49.9 (6.5e-05) | 19.5 (1.0e-03) |
| e_guitar | 0.0253 | 105.1 (1.2e-06) | 58.7 (2.8e-04) | 52.0 (4.6e-04) | 49.5 (7.1e-04) | 53.8 (4.5e-04) | 35.5 (3.1e-03) |
| wind | 0.0003 | 77.2 (2.2e-07) | 45.8 (2.0e-05) | 24.9 (1.5e-04) | 35.9 (4.4e-05) | 36.1 (5.0e-05) | 2.1 (1.4e-03) |
| pitched_perc | 0.0006 | 80.6 (2.7e-07) | 49.6 (2.5e-05) | 27.8 (1.6e-04) | 40.0 (6.0e-05) | 39.5 (8.0e-05) | 5.5 (1.6e-03) |
| keys | 0.0055 | 93.8 (1.0e-06) | 50.0 (1.2e-04) | 39.2 (6.2e-04) | 36.9 (7.0e-04) | 40.3 (5.2e-04) | 27.0 (1.4e-03) |
| sitar | 0.0007 | 79.8 (3.3e-07) | 47.3 (3.6e-05) | 25.5 (2.2e-04) | 37.5 (5.8e-05) | 37.8 (5.4e-05) | 2.0 (2.6e-03) |
| sfx | 0.0010 | 86.9 (2.3e-07) | 53.8 (4.6e-05) | 34.9 (1.2e-04) | 41.9 (1.1e-04) | 46.2 (6.2e-05) | 11.3 (1.4e-03) |
| strings | 0.0009 | 87.2 (2.5e-07) | 50.3 (5.0e-05) | 34.6 (1.2e-04) | 39.2 (1.2e-04) | 42.1 (6.7e-05) | 11.6 (1.7e-03) |
| worst / max | | **77.2** (1.2e-06) | **45.8** (2.8e-04) | **24.9** (6.2e-04) | **35.9** (7.1e-04) | **36.1** (5.2e-04) | **2.0** (3.2e-03) |

### Speed and memory

Time per window is the second (warm) window of the 6 s runs; "Graph" is the prepared
graph workspace; "Peak VRAM" is the process maximum from `nvidia-smi`, sampled every second.
The H100 was shared with another job during some runs, so its times vary by about 10%.

| Backend | Model | Time per window | Graph |
|---|---|---:|---:|
| CUDA (H100) | S | 1.0 s | 5.5 GB |
| CUDA (H100) | M | 2.9 s | 8.2 GB |
| Vulkan (H100) | S | 1.8 s | 6.2 GB |
| Vulkan (H100) | M | 4.3 s | 10.5 GB |
| HIP (MI350X) | S | 0.8 s | 5.6 GB |
| HIP (MI350X) | M | 2.2 s | 8.2 GB |
| Metal (M5 Max) | S | 5.5 s | 6.1 GB |
| Metal (M5 Max) | M | 22.1 s | 9.8 GB |

The first window on HIP takes about 15 s (kernel loading). Weights are 176 MB (S) and
582 MB (M). On the CPU backend a DeFormer-M window takes about 215 s with 16 threads.

Whole 3:05 song (48 kHz stereo, 92 windows), DeFormer-M:

| Run | Wall | RTF | Peak VRAM |
|---|---:|---:|---:|
| audio.cpp CUDA (H100) | 266 s | 1.44 | 9.5 GB |
| audio.cpp Vulkan (H100) | 357 s | 1.93 | 12.6 GB |
| upstream PyTorch CUDA (H100, `expandable_segments`) | 138 s | 0.75 | 30.1 GB |

On CUDA and Vulkan the stems of the song agree with each other at 50-66 dB SNR on the
loud stems.
