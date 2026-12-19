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
matmuls take F16 inputs, which raises the error floor by about two orders of magnitude.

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

Apple M5 Max (48 GB), macOS 26.3, Metal and CPU backends from one build
(`-DENGINE_ENABLE_METAL=ON -DENGINE_ENABLE_OPENMP=OFF`, Release), 16 CPU threads;
PyTorch 2.16 on the CPU as the reference. SNR in dB, maximum absolute error in parentheses.

### DeFormer-S, synthetic 6 s mixture (CTest input, 2 windows)

| Stem | Ref RMS | CPU | Metal |
|---|---:|---:|---:|
| drums | 0.0337 | 115.8 (6.6e-7) | 77.1 (1.1e-4) |
| bass | 0.0718 | 123.6 (4.2e-7) | 89.4 (4.9e-5) |
| vocals | 0.0003 | 76.9 (1.9e-7) | 52.8 (1.3e-5) |
| piano | 0.0007 | 86.3 (1.9e-7) | 51.8 (2.0e-5) |
| ac_guitar | 0.0004 | 81.1 (1.8e-7) | 52.6 (1.5e-5) |
| e_guitar | 0.0003 | 75.7 (2.7e-7) | 51.0 (1.3e-5) |
| wind | 0.0003 | 79.0 (2.2e-7) | 53.8 (1.8e-5) |
| pitched_perc | 0.0100 | 98.0 (5.3e-7) | 47.3 (1.5e-4) |
| keys | 0.0501 | 118.3 (7.5e-7) | 78.4 (8.1e-5) |
| sitar | 0.0006 | 80.9 (4.2e-7) | 54.1 (2.9e-5) |
| sfx | 0.0003 | 76.1 (2.6e-7) | 52.5 (1.1e-5) |
| strings | 0.0003 | 77.6 (2.2e-7) | 52.6 (1.1e-5) |

### DeFormer-M, 6 s excerpt of a real song (stereo, resampled to 44.1 kHz, 2 windows)

| Stem | Ref RMS | CPU | Metal |
|---|---:|---:|---:|
| drums | 0.0708 | 121.0 (4.8e-7) | 75.7 (1.6e-4) |
| bass | 0.0327 | 114.5 (3.7e-7) | 72.4 (6.7e-5) |
| vocals | 0.0665 | 121.3 (4.9e-7) | 75.4 (1.1e-4) |
| piano | 0.0023 | 94.5 (3.9e-7) | 62.4 (2.1e-5) |
| ac_guitar | 0.0021 | 93.9 (2.8e-7) | 58.4 (4.1e-5) |
| e_guitar | 0.0253 | 105.7 (1.1e-6) | 66.3 (9.2e-5) |
| wind | 0.0003 | 77.2 (2.4e-7) | 47.6 (1.3e-5) |
| pitched_perc | 0.0006 | 80.6 (2.9e-7) | 53.4 (1.3e-5) |
| keys | 0.0055 | 94.4 (9.4e-7) | 55.6 (6.5e-5) |
| sitar | 0.0007 | 79.7 (3.8e-7) | 49.5 (1.8e-5) |
| sfx | 0.0010 | 86.9 (2.3e-7) | 54.3 (4.6e-5) |
| strings | 0.0010 | 87.0 (3.1e-7) | 58.3 (2.5e-5) |

### Speed and memory (Metal)

| Model | Input | Windows | Time per window | Wall | RTF | Weights | Graph buffer |
|---|---|---:|---:|---:|---:|---:|---:|
| DeFormer-S | 6 s | 2 | 5.9 s | 11.8 s | 1.97 | 176 MB | 5.1 GB |
| DeFormer-M | 6 s | 2 | 15.3 s | 30.6 s | 5.10 | 582 MB | 7.5 GB |
| DeFormer-M | 3:05 song, 48 kHz | 92 | 15.9–21.6 s | 1594 s | 8.63 | 582 MB | 7.5 GB |

The long run slowed down as the machine heated up. For comparison, upstream PyTorch
took 158 s (S) and 340 s (M) for the 6 s clip on the CPU and 520 s for M on MPS. The
CPU backend of audio.cpp takes about 100 s per window for S.
