# GigaEdge Enhance

`gigaedge_enhance` runs the offline/streaming speech-enhancement checkpoints of
[ai-sage/GigaEdge-Enhance](https://huggingface.co/ai-sage/GigaEdge-Enhance) on ggml:

| Checkpoint | Internal type | Output | Runtime |
|---|---|---|---|
| `quality48` | `denoiser_discr_web_model` | Compressed complex cIRM mask | GGUF F32; optional RK3588 RKNN suffix |
| `hybrid48` | `denoiser_hybrid_web_model` | Enhanced complex spectrum | GGUF F32 |
| `fast8` | `denoiser_discr_hq_model` | 8 kHz compressed magnitude mask | GGUF F32 with Q/DQ metadata (CPU) |

The 48 kHz checkpoints use 32 ms frames (1536-point FFT, periodic Hann window) and a 16 ms
hop (768 samples, 769 bins). `fast8` uses 8 kHz, 32 ms frames (256-point FFT, periodic Hann
window, 129 bins) and a 16 ms hop (128 samples). Input may be mono or multichannel at any
sample rate; channels are averaged and audio is resampled to the checkpoint rate (48 kHz
or 8 kHz). Output is mono at that rate trimmed to the input duration. This port implements
the `s2s` task only; AEC, loudness and dynamics processing from the GigaEdge Enhance SDK
are separate.

The weights are MIT licensed. The converter reads exported ONNX graphs; inference is native
ggml, with no ONNX Runtime or TFLite dependency.

## What is inside

- **quality48:** mel projection and normalization, SNR embeddings with causal noise-PSD
  state, a two-layer GRU mask estimator, full-band subband blender with causal convolution
  buffers, and masked complex-spectrum synthesis. The graph predicts a compressed cIRM;
  the session decompresses it and caps its magnitude at one before complex multiplication.
- **hybrid48:** the same discriminative front end plus a residual spectral generator:
  mel analysis/projection, three depthwise frequency blocks with per-band MLP, two
  per-band GRU blocks with their own recurrent states, and mel-to-FFT output projection.
  Its enhanced complex spectrum bypasses the outer quality48 mask application.
- **fast8:** a 129-bin magnitude input passes through a 1x1 aligner convolution and
  sigmoid to 128 features, LayerNorm, two forward LSTM layers with hidden size 96,
  quantized-dequantized projection and LayerNorm, and two four-frame causal history
  branches. One branch runs `conv1` then `conv2`; the other joins the LSTM output
  directly. They concatenate with the LSTM branch first, then pass through five grouped
  pointwise/depthwise convolution pairs (group size 8) and a final group-2 convolution
  producing 258 values. The compressed output mask is decompressed to real/imaginary
  parts, reduced to magnitude capped at one, and applied equally to both noisy spectrum
  components. The two LSTM hidden/cell states and both convolution-history buffers are
  owned by each session; the SDK's 272-row state shape is stored compactly as 256 rows.
- **Spectral streaming:** periodic Hann STFT, pairwise overlap-add iSTFT and normalization
  as in the SDK, including its first-frame input preparation, one-hop warm-up and
  `model_input_ctx_len + 1` zero-hop flush. Recurrent GRU, LSTM, convolution and SNR
  state is owned by each session and cleared between requests. `fast8` carries
  `skip_zeroed_chunks=true`: an input hop containing only zeros returns zeros without
  running inference or updating recurrent/history state; the final flush explicitly
  disables that shortcut.

## Convert

Download the checkpoint directories from the Hub, then convert locally:

```bash
hf download ai-sage/GigaEdge-Enhance \
  --include "quality48/onnx/*" --include "hybrid48/onnx/*" \
  --include "fast8/onnx/*" --local-dir GigaEdge-Enhance

python tools/gguf/gigaedge_enhance_convert.py \
  --input GigaEdge-Enhance/quality48/onnx \
  --output gigaedge-enhance-quality48-f32.gguf \
  --staging-dir /tmp/gigaedge-enhance-staging \
  --spec model_specs/gigaedge_enhance.json \
  --converter build/bin/audiocpp_gguf

python tools/gguf/gigaedge_enhance_convert.py \
  --input GigaEdge-Enhance/hybrid48/onnx \
  --output gigaedge-enhance-hybrid48-f32.gguf \
  --staging-dir /tmp/gigaedge-enhance-staging \
  --spec model_specs/gigaedge_enhance.json \
  --converter build/bin/audiocpp_gguf

python tools/gguf/gigaedge_enhance_convert.py \
  --input GigaEdge-Enhance/fast8/onnx \
  --output gigaedge-enhance-fast8-f32.gguf \
  --staging-dir /tmp/gigaedge-enhance-fast8-staging \
  --spec model_specs/gigaedge_enhance.json \
  --converter build/bin/audiocpp_gguf
```

The converter needs `numpy`, `onnx` and `safetensors`. It restores the GRU gate order from
the ONNX export, splits `b_ih`/`b_hh`, validates all learnable tensors, and embeds the
architecture metadata and model spec in the GGUF. For `fast8` it dequantizes the INT8
convolution, projection and LSTM weights and bias integers to F32, preserves every input
and output scale/zero point, reorders LSTM gates from ONNX `[i,o,f,c]` to ggml
`[i,f,c,o]`, and records the convolution, projection and dynamic-LSTM quantization
contract in `config.json`. Dequantized weights alone are not numerically equivalent to
the quantized ONNX graph; the runtime retains activation Q/DQ and dynamic LSTM
quantization emulation. ONNX Runtime AVX2 QGEMM uses saturating int16 pair products,
so comparison with that CPU reference is tolerance-based as documented below.

Published GGUF packages are in
[wOvANAI/GigaEdge-Enhance-GGUF](https://huggingface.co/wOvANAI/GigaEdge-Enhance-GGUF).
Install them through the model manager instead of converting locally:

```bash
python3 tools/model_manager_v2.py install gigaedge_enhance --models-root models
python3 tools/model_manager_v2.py install gigaedge_enhance_hybrid48_f32 --models-root models
python3 tools/model_manager_v2.py install gigaedge_enhance_fast8_f32 --models-root models
```

The packages unpack under `models/GigaEdge-Enhance-GGUF/`.

## Run

```bash
audiocpp_cli --task s2s --family gigaedge_enhance \
  --model models/GigaEdge-Enhance-GGUF/gigaedge-enhance-quality48-f32.gguf \
  --backend cpu --threads 4 --audio noisy.wav --out enhanced.wav --log
```

Select `hybrid48` or `fast8` by passing its GGUF with the same command; output uses the
checkpoint rate (48 kHz or 8 kHz). For incremental processing add
`--mode streaming`; live PCM can be supplied through the standard CLI stdin interface:

```bash
cat microphone.s16le | audiocpp_cli --task s2s --mode streaming --family gigaedge_enhance \
  --model models/GigaEdge-Enhance-GGUF/gigaedge-enhance-quality48-f32.gguf \
  --backend cpu --threads 4 --audio - --input-format s16le \
  --input-rate 16000 --input-channels 1 --out enhanced.wav --log
```

`--out-format float32` writes F32 WAV output.

| Option | Where | Default | Meaning |
|---|---|---|---|
| `gigaedge_enhance.exec_plan` | session | `{}` | JSON component plan for `network`: `ggml` (default) or `rknn` with required `artifacts.main`; RKNN is quality48-only and has no backend field |

## Rockchip RK3588 RKNN (quality48)

`quality48` has an optional model-local RKNN path that offloads the 2-layer GRU
`fb_model` and `blender` convolution stack to the RK3588 NPU while leaving the
precision-sensitive mel/SNR/Fourier/film prefix on the CPU in FP32. Putting the whole
ONNX graph on RKNN is not viable: it contains Loop/sequence/`If`/`ReduceL2` constructs,
and a non-quantized FP16 Fourier phase has a ~0.031 spacing near magnitude 42, producing
~0.03 cosine/sine error and ~0.02 mask error. The trimmed suffix avoids that prefix and
consumes four 160-element host feature vectors per hop together with explicit hidden and
two convolution-history states.

Install the prebuilt RK3588 engine beside the GGUF and select it with the session option:

```bash
python3 tools/model_manager_v2.py install gigaedge_enhance_quality48_rk3588 --models-root models

audiocpp_cli --task s2s --family gigaedge_enhance \
  --model models/GigaEdge-Enhance-GGUF/gigaedge-enhance-quality48-f32.gguf \
  --backend cpu --threads 4 \
  --session-option 'gigaedge_enhance.exec_plan={"network":{"impl":"rknn","artifacts":{"main":"gigaedge-enhance-quality48-rk3588-f16.rknn"}}}' \
  --audio noisy.wav --out enhanced.wav --log
```

The engine is a non-quantized FP16 RKNN image with 7 inputs and 4 outputs compiled for
RK3588. It is rejected for `hybrid48` and `fast8`. Explicit RKNN selection in a build
without `ENGINE_ENABLE_RKNN` fails without falling back to ggml; the default ggml path is
unchanged. Conversion needs the training source checkout and an RKNN Toolkit 2.x venv:

```bash
python3 tools/rknn/prepare_gigaedge_enhance_rknn.py \
  --onnx GigaEdge-Enhance/quality48/onnx/model.onnx \
  --train-src giga-edge-enhance/train \
  --output gigaedge-enhance-quality48-rk3588-f16.rknn
```

The tool validates the quality48 topology, strict-maps the ONNX weights into the
streaming PyTorch model (full-model and trimmed checks within `1e-4`), exports only the
suffix, rejects unsupported operators/custom domains, and builds with
`do_quantization=False`. `--skip-rknn` stops after ONNX export/checks. The converter needs
Python >= 3.10 because it imports the training streaming model modules. The runtime
enforces the shipped quality48 topology (`fb_hidden_size=256`) and exact engine I/O
shapes/types; use the engine with the matching checkpoint weights.

On an Orange Pi 5 Plus (RK3588, librknnrt 2.3.2, RKNPU driver 0.9.8, 1000 MHz OPP),
offline and streaming outputs are identical and finite. Against the FP32 ONNX reference
with one thread:

| Fixture | Max abs difference | RMSE | Correlation |
|---|---|---|---|
| 4800 samples, 48 kHz | 7.93e-4 | 1.90e-4 | 0.999894856 |
| 5 s, 48 kHz synthetic | 6.91e-4 | 8.09e-5 | 0.996307740 |
| quiet tones, 5 s | 3.12e-4 | 3.55e-5 | 0.971532434 |
| loud tones, 5 s | 2.84e-3 | 1.86e-4 | 0.996354816 |
| random noise, 5 s | 7.37e-3 | 5.14e-4 | 0.999990377 |
| tones, 30 s | 1.66e-3 | 9.75e-5 | 0.970929548 |

The parity checker uses `--tolerance 1e-2` and optional `--session-option` forwarding for
this path. The residual is FP16 recurrent state/accumulation drift, not an exact FP32
match; the stress fixtures above set the margin for the `1e-2` gate. If an inference error
occurs during a stream, the session marks that stream failed and resets its processor and
RKNN states; restart/reset it before reuse. Median of three complete CLI runs on the 5 s
fixture with `--threads 4`:

| Path | Wall | CPU user + sys |
|---|---|---|
| CPU offline | 1.008 s | 3.207 s |
| RKNN offline | 0.834 s | 1.409 s |
| CPU streaming | 1.035 s | 3.324 s |
| RKNN streaming | 0.907 s | 1.424 s |

The NPU path cuts CPU time by roughly 2.3x while also lowering wall time; exact figures
vary with cold cache runs and board load. The engine is compiled per SoC and this path is
not validated on other Rockchip targets.

## Validation

`tests/gigaedge_enhance/run_python_reference.py` is an ONNX Runtime reference
(needs `numpy`, `onnxruntime` and `PyYAML`) that reproduces
the SDK's framing, warm-up, complexity mask cap, `fast8` magnitude cap, hybrid bypass and
final flush. It accepts either a mono WAV at the checkpoint sample rate or a deterministic
synthetic signal and writes NPZ arrays for offline and streaming output. Its README
documents the arrays and invocation.

The native CLI and the reference are compared on fixed synthetic fixtures by
`tests/gigaedge_enhance/check_native_parity.py`. On a local CUDA build
(RTX 4070 Ti, compute capability 8.9), passing `--backend cuda` gave max |Δ| 7.41e-7
for `quality48` and 6.18e-7 for `hybrid48` on the 4800-sample fixture; `fast8`
is rejected on CUDA because its CPU custom ops (`MAP_CUSTOM1`) are unsupported.
On a local ROCm/HIP build for RX 6800 (`gfx1030`) and RX 5700 XT (`gfx1010`)
with `GGML_HIP_HIPBLASLT=OFF` (the installed ROCm lacked gfx1030 hipBLASLt
Tensile libraries, so rocBLAS is used), passing `--backend hip` and selecting
either device gave offline and streaming max |Δ| at most 1.11e-6 for `quality48`
and 8.87e-7 for `hybrid48`; `fast8` is rejected on HIP for the same CPU custom
op. HIP lacks the `GGML_OP_GRU_SCAN` dispatch, so the 48 kHz `gru_step` uses an
equivalent single-step sequence of standard elementwise GRU ops on that backend.
On a Vulkan build (Mesa RADV) for RX 6800 (`RADV NAVI21`) and RX 5700 XT
(`RADV NAVI10`), passing `--backend vulkan` and selecting either device gave offline
and streaming max |Δ| 6.69e-5 / 4.69e-5 on RX 6800 and 8.88e-5 / 5.92e-5 on
RX 5700 XT for `quality48`/`hybrid48`; `fast8` is rejected on Vulkan for the same
CPU custom op. Vulkan lacks the `GGML_OP_GRU_SCAN` dispatch, so the 48 kHz `gru_step`
uses the same equivalent elementwise GRU fallback as HIP. The Vulkan residual is larger than CUDA/HIP,
is deterministic across runs, and offline and streaming outputs agree.
Using the F32 GGUFs and one CPU thread:

| Model | Input | Max abs difference | RMSE | Correlation |
|---|---|---|---|---|
| `quality48` offline / streaming | 4800 samples, 48 kHz | 1.12e-6 | 1.76e-7 | 1.0 |
| `hybrid48` offline / streaming | 4800 samples, 48 kHz | 9.46e-7 | 1.02e-7 | 1.0 |
| `fast8` offline / streaming | 8000 samples, 8 kHz, two silent hops | 0.0100436034 | 0.00165187928 | 0.992439633670 |

The 48 kHz residual is FP32 FFT rounding and matmul summation order. `fast8` additionally
uses dynamic uint8 activation quantization for LSTM inputs/hidden state and fixed Q/DQ for
convolution and projection activations. Its residual is dominated by a kernel difference:
ONNX Runtime's AVX2 U8xS8 QGEMM saturates adjacent int8 products to signed 16-bit before
int32 accumulation, while the native runtime emulates the same quantization parameters with
full integer-equivalent accumulation, so the output is tolerance-based rather than bit-exact.
On the same 8000-sample WAV without a silent gap the difference is max |Δ| 0.00935918093,
RMSE 0.0016520631, correlation 0.992117702607. The CTest fast8 parity case uses two silent
input hops to exercise the `skip_zeroed_chunks` bypass. The streaming session
returns delay-compensated audio trimmed to the input length; warm-up hops and the final
zero-context flush are consumed internally, and the CLI emits hop-sized pieces as input
arrives. The Python reference retains the raw SDK warm-up/flush arrays separately. Odd
lengths (4801 and 1000 samples) and a 16 kHz stereo input resampled to 48 kHz were also
checked; offline and streaming output lengths and samples match, with 16 kHz resampling
matching bit-for-bit in F32.

The implementation was also checked with a temporary `model_input_ctx_len` of 1: both
offline and streaming match the reference after dropping `ctx + 1` warm-up hops. The
`quality48` graph state starts at the ONNX sentinel values (noise PSD replaced from the
first mel frame, previous gamma 1) and all states are reset between requests. A C++
concurrency test creates two offline sessions from one loaded model in parallel and
checks finite, identical output for quality48, hybrid48 and `fast8` checkpoints; malformed
GGUFs with context length above 64, an unsupported generator topology or a reversed
`fast8` branch order are rejected before graph construction; the converter validates the
complete exporter graph topology digest and RNN attributes, and rejects mismatched
activation Q/DQ parameters and swapped history-buffer slices. The optional
`check_tflite_parity.py` script compares the shipped 48 kHz ONNX and TFLite exports on
4800 direct synthetic samples: max |Δ| 4.55e-7 for `quality48` and 3.21e-7 for `hybrid48`.
It can be registered as `gigaedge_enhance_tflite_parity` when an `ai-edge-litert` Python
environment is configured; TFLite remains outside the native runtime.

CLI, HTTP server (`/v1/tasks/run`) and C API smoke passes were run for all three GGUF
checkpoints. A 16 kHz stereo input resampled to 48 kHz matches between offline and
streaming output and matches bit-for-bit in F32. All four published packages were
installed into a temporary models root with `tools/model_manager_v2.py` and loaded with
their embedded model specs; the three GGUF packages were regenerated after removing the
redundant `weight_type` option.

## Known limits

- `fast8` is supported from ONNX only; the repository ships no TFLite `fast8` export, the
  optional TFLite parity check covers `quality48`/`hybrid48`, and the runtime has no
  TFLite path.
- Streaming returns delay-compensated audio (same length as input), not the SDK's raw
  per-call zero-padded stream; the raw SDK frames remain available in the Python reference.
- The runtime uses F32 weights only. `fast8` INT8 source weights are dequantized to F32
  during conversion, and its activation quantization uses CPU custom ops. F16 and
  quantized GGUF weight storage are not enabled for this family yet.
- Offline non-native-rate input uses the shared SOXR-or-linear resampling helper.
  Streaming non-native-rate input requires libsoxr and reports initialization errors
  instead of silently switching algorithms.
- The 48 kHz graphs were validated on CPU, CUDA, HIP and Vulkan. CUDA uses `ggml_gru_scan`;
  HIP and Vulkan expand the single-step GRU cell with standard elementwise ops because
  those ggml backends have no `GGML_OP_GRU_SCAN` dispatch. `quality48` additionally has an
  optional RK3588 RKNN suffix engine whose host mel/SNR/film prefix stays on the CPU;
  RKNN uses non-quantized FP16 and is tolerance-based (`1e-2` parity threshold), supports
  only `quality48`, and does not cover `hybrid48` or `fast8`. `fast8` uses CPU-only custom
  ops for half-to-even Q/DQ and dynamic uint8 LSTM quantization, so CUDA/HIP/Vulkan reject
  its graph; other backends and RKNN targets are not validated.
- `s2s` only. Loudness, dynamics and AEC are not part of this model port.
- `model_input_ctx_len` in the embedded config is limited to 0..64 hops; the supplied
  checkpoints use 0.
