# GigaEdge Enhance Python reference

`run_python_reference.py` is an ONNX Runtime-only replica of the SDK's 48 kHz
`quality48`/`hybrid48` and 8 kHz `fast8` processing paths. It uses NumPy for
STFT/iSTFT and PyYAML for configuration; it does not import Torch.

The configuration determines the DSP sizes. For the 48 kHz models this is a
1536-sample periodic Hann window and FFT, 769 bins, and a 768-sample input hop
(not a 768-sample FFT); for `fast8` it is a 256-sample periodic Hann window and
FFT, 129 bins, and a 128-sample hop.

## Usage

```bash
PY=python3
MODELS=/path/to/GigaEdge-Enhance

$PY tests/gigaedge_enhance/run_python_reference.py \
  --model "$MODELS/quality48/onnx/model.onnx" \
  --config "$MODELS/quality48/onnx" \
  --synthetic 4800 --mode both --out /tmp/gigaedge-enhance/quality48.npz

$PY tests/gigaedge_enhance/run_python_reference.py \
  --model "$MODELS/hybrid48/onnx/model.onnx" \
  --config "$MODELS/hybrid48/onnx/config.yaml" \
  --synthetic 4800 --mode both --out /tmp/gigaedge-enhance/hybrid48.npz

$PY tests/gigaedge_enhance/run_python_reference.py \
  --model "$MODELS/fast8/onnx/model.onnx" \
  --config "$MODELS/fast8/onnx/config.yaml" \
  --synthetic 8000 --mode both --out /tmp/gigaedge-enhance/fast8.npz
```

`--audio` accepts a mono, uncompressed PCM WAV at the model sample rate.
`--synthetic` instead generates a deterministic two-tone signal with the given
number of samples. Input is zero-padded to a complete hop on the final chunk.

## Native CLI parity check

`check_native_parity.py` runs the ONNX Runtime reference and `audiocpp_cli` on the
same quantized WAV input and compares CLI offline and streaming output with the
delay-compensated reference offline waveform:

```bash
python3 tests/gigaedge_enhance/check_native_parity.py \
  --model /path/to/GigaEdge-Enhance/quality48/onnx/model.onnx \
  --gguf build/gigaedge-enhance-quality48-f32.gguf \
  --cli build/bin/audiocpp_cli \
  --synthetic 4800 --mode both

python3 tests/gigaedge_enhance/check_native_parity.py \
  --model /path/to/GigaEdge-Enhance/fast8/onnx/model.onnx \
  --gguf build/gigaedge-enhance-fast8-f32.gguf \
  --cli build/bin/audiocpp_cli \
  --synthetic 8000 --mode both --zero-gap-hops 2
```

The output uses F32 WAV so output-WAV quantization does not mask model
differences; it does not remove `fast8` model/activation quantization drift. With
the F32 GGUFs, 4800-sample synthetic input and one thread, both `quality48` and
`hybrid48` match the reference within max |Δ| < 1.2e-6 and RMSE < 1.8e-7 for
offline and streaming. The residual comes from FP32 FFT rounding and matmul
summation order. `fast8` uses dequantized weights with Q/DQ convolution and
projection activations plus dynamic uint8 LSTM activation quantization. On an
8000-sample 8 kHz synthetic WAV with two silent hops, offline and streaming give
max |Δ| 0.0100436034, RMSE 0.00165187928 and correlation 0.992439633670. Without
the silent gap they give max |Δ| 0.00935918093, RMSE 0.0016520631 and
correlation 0.992117702607. The residual is dominated by ONNX Runtime's AVX2
U8xS8 QGEMM int16 pair saturation; native uses full integer-equivalent
accumulation. The script fails when max absolute difference exceeds `--tolerance`
(default `1e-5` for 48 kHz CPU/CUDA/HIP models, `2e-4` for Vulkan, `0.02` for
`fast8`); RMSE and correlation are reported for information only. `--zero-gap-hops`
inserts silent hops in the middle of a synthetic signal to exercise the
`skip_zeroed_chunks` bypass. `--backend cuda`, `--backend hip` or `--backend vulkan`
selects the matching GPU build for `quality48`/`hybrid48`; `fast8` is intentionally
rejected there because its quantized CPU custom ops are not available on CUDA/HIP/Vulkan.
On a Vulkan build (Mesa RADV) for RX 6800 (RADV NAVI21) and RX 5700 XT (RADV NAVI10),
passing `--backend vulkan` and selecting either device gave offline/streaming max |Δ|
6.69e-5 / 4.69e-5 on RX 6800 and 8.88e-5 / 5.92e-5 on RX 5700 XT for
`quality48`/`hybrid48`; Vulkan lacks `GGML_OP_GRU_SCAN` and uses the same equivalent
elementwise GRU fallback as HIP. The native
streaming session returns delay-compensated audio trimmed to the input length;
the NPZ `streaming` and `streaming_tail` arrays retain the raw SDK call output for
inspection.

With `-DENGINE_BUILD_MODEL_TESTS=ON`, set `AUDIOCPP_GIGAEDGE_ENHANCE_TEST_SOURCE`,
`AUDIOCPP_GIGAEDGE_ENHANCE_QUALITY48_GGUF`,
`AUDIOCPP_GIGAEDGE_ENHANCE_HYBRID48_GGUF`,
`AUDIOCPP_GIGAEDGE_ENHANCE_FAST8_GGUF` and optionally
`AUDIOCPP_GIGAEDGE_ENHANCE_TEST_PYTHON` (Python with numpy, onnx, onnxruntime
and PyYAML) at configure time to register the CLI parity checks as
`gigaedge_enhance_quality48_parity`, `gigaedge_enhance_hybrid48_parity` and
`gigaedge_enhance_fast8_parity` CTest cases. The same binary also registers
`gigaedge_enhance_concurrent_sessions_test`,
`gigaedge_enhance_hybrid48_concurrent_sessions_test` and
`gigaedge_enhance_fast8_concurrent_sessions_test` when the corresponding GGUF is
set; each runs two offline sessions from one loaded model in parallel. With the
test source checkout configured, `gigaedge_enhance_converter_guards` mutates
copies of the fast8 and quality48 graphs in memory and asserts that topology
digest, history/join, RNN attribute and Q/DQ parameter guards reject them. An
optional `gigaedge_enhance_tflite_parity` CTest is registered when
`AUDIOCPP_GIGAEDGE_ENHANCE_TFLITE_PYTHON` points to a Python with
`ai_edge_litert` (optionally via `AUDIOCPP_GIGAEDGE_ENHANCE_TFLITE_PYTHONPATH`).
Run all checks with `ctest --test-dir build -R gigaedge_enhance`.

The optional RK3588 RKNN path for `quality48` can be checked through the same script by
passing the execution plan as a session option; the engine is compiled by
`tools/rknn/prepare_gigaedge_enhance_rknn.py` and the tool's strict ONNX-weight/self-checks
run during conversion (Python >= 3.10). On an Orange Pi 5 Plus the 4800-sample fixture gave max |Δ| 7.93e-4,
RMSE 1.90e-4, correlation 0.999894856 (offline/streaming), and a 5 s fixture gave max |Δ|
6.91e-4, RMSE 8.09e-5, correlation 0.996307740; stress fixtures gave up to max |Δ|
7.37e-3 (random noise 5 s), so use tolerance `1e-2`:

```bash
python3 tests/gigaedge_enhance/check_native_parity.py \
  --model /path/to/GigaEdge-Enhance/quality48/onnx/model.onnx \
  --gguf /path/to/gigaedge-enhance-quality48-f32.gguf \
  --cli /path/to/audiocpp_cli --backend cpu --synthetic 4800 --mode both --tolerance 1e-2 \
  --session-option 'gigaedge_enhance.exec_plan={"network":{"impl":"rknn","artifacts":{"main":"/path/to/gigaedge-enhance-quality48-rk3588-f16.rknn"}}}'
```

Set `AUDIOCPP_GIGAEDGE_ENHANCE_QUALITY48_RKNN_ENGINE` at configure time (with an
`ENGINE_ENABLE_RKNN=ON` build, the test source and quality48 GGUF) to register
`gigaedge_enhance_quality48_rknn_parity`; the default `ggml` test is unchanged.

To run the TFLite comparison manually:

```bash
python3 tests/gigaedge_enhance/check_tflite_parity.py \
  --source /path/to/GigaEdge-Enhance --samples 4800 --tolerance 1e-5
```

## NPZ arrays

- `input`: original float32 waveform.
- `offline`: delay-compensated waveform at the original input length, matching
  the SDK's whole-recording `Denoiser.process` delay removal.
- `offline_chunked`: the same delay-compensated result as `(input_hops, hop)`
  rows, including zero padding in the last row.
- `streaming`: raw stream output, including warm-up and final zero-context
  flush samples.
- `streaming_chunks`: all raw processing-call outputs as `(input_hops +
  latency_frames, hop)` rows. The first row is the warm-up zero hop; the last
  `latency_frames` rows are the flush.
- `streaming_tail`: concatenated final flush output.
- Scalar metadata: `sample_rate`, `frame_size`, `hop`, `n_fft`, `num_bins`,
  `model_type`, `latency_frames`, and `input_chunk_count`.
- For `fast8` only: `predicted_mask` holds every inference output as
  `[calls, 1, num_bins, 1, 2]`; `fb_h_history`/`fb_c_history`,
  `fb_conv1_buf_history`/`fb_conv3_buf_history`, and their `final_*` arrays
  retain per-call LSTM and convolution-buffer states.

The first SDK input waveform is `[0, reverse(first_hop), first_hop[1:]]`.
Later calls use `[previous_hop, current_hop]`. The first call warms up with a
zero hop. Finalization processes `model_input_ctx_len + 1` zero hops (one for
the supplied configurations). The 48 kHz discriminative output is decompressed
as a complex cIRM mask, capped to unit magnitude, and multiplied with the input
spectrum; `fast8` decompresses the mask and applies only its magnitude capped at
one; hybrid output is already an enhanced complex spectrum and bypasses mask
application. Initial GRU, convolution, and stage-2 states are zero; SNR noise
PSD states start at -1, and previous-gamma states start at +1 (the equivalent
of the graph's -1 sentinel replacement). For `fast8`, all-zero input hops bypass
inference without updating recurrent or history state unless the final flush
disables the shortcut.

The native F32 GGUFs were compared against this reference on a 4800-sample
quantized two-tone WAV: `quality48` max |Δ| 1.12e-6, RMSE 1.76e-7; `hybrid48`
max |Δ| 9.46e-7, RMSE 1.02e-7, in both offline and streaming modes. Earlier
off-by-one first-frame bugs and the SDK's double-precision Hann/trig window
coefficients were corrected before that run. For `fast8` the reference uses
the exported ONNX graph's DynamicQuantizeLSTM and QLinearConv kernels; native
uses dequantized F32 weights with the same Q/DQ and dynamic-quant parameters and
full integer-equivalent accumulation. `docs/models/gigaedge_enhance.md` records
the kernel-saturation explanation and parity metrics.
