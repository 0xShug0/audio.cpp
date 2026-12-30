# GigaEdge Enhance support plan

Goal: add a native `gigaedge_enhance` model family to audio.cpp for GigaEdge Enhance
denoising models, with offline and streaming `s2s` sessions, GGUF conversion, a model
spec, docs and parity tests. The reference implementation is the GigaEdge Enhance SDK
(`giga-edge-enhance`, ONNX/TFLite) and the exported ONNX graphs of `quality48`,
`hybrid48` and `fast8`.

## Scope and non-goals

In scope:

- `quality48` real-time 48 kHz discriminative denoiser (ONNX FP32 graph, compressed cIRM).
- `hybrid48` 48 kHz hybrid model: discriminative stage plus complex-spectrum generator,
  output bypasses mask application; per-stream recurrent state and SNR state.
- `fast8` 8 kHz narrowband INT8 ONNX denoiser; its compressed mask is applied as a
  magnitude-only multiplier capped at one.
- Offline and streaming sessions, arbitrary input sample rate resampling, CLI, HTTP server,
  C API through existing engine surfaces, model spec, converter, docs, tests.
- `s2s` only for now; loudness control, dynamics and AEC from GigaEdge Enhance SDK are
  separate DSP features and are not part of this first model port.

Out of scope for this change:

- GigaEdge SDK assistant runtime, GigaEdge-LLM and MCP/tool calling.
- Unrelated engine models or framework-wide refactors.
- Publishing model weights to a third-party repository.

The models are MIT licensed. The GigaEdge Enhance SDK code is MIT licensed; use it only
as an algorithm/reference source and keep model-specific logic local to this family.

## Technical findings

- audio.cpp does not execute ONNX or TFLite at runtime. The native path is GGUF tensors
  plus ggml graphs, so the converter must extract ONNX/TFLite weights and metadata; the
  runtime implements the graph in ggml/framework modules.
- The exported streaming ONNX graphs are one-step graphs with explicit state inputs and
  outputs. All recurrent state must live in each session/stream, never in model-wide
  mutable state.
- Feature parameters: 48 kHz models use 32 ms frames / 16 ms hop, periodic Hann window,
  1536-point FFT and 769 bins; `fast8` uses 8 kHz, 32 ms frames / 16 ms hop, 256-point FFT
  and 129 bins. The 48 kHz discriminative models output a compressed complex cIRM which
  must be decompressed and applied as complex multiplication; `fast8` decompresses its
  two-component mask and applies only magnitude capped at one; hybrid models output the
  enhanced spectrum directly.
- `fast8` ONNX export uses INT8 weights with QLinearConv, MatMulIntegerToFloat and
  DynamicQuantizeLSTM. The converter dequantizes weights to F32 while retaining scale,
  zero point and topology metadata; the runtime emulates activation Q/DQ and dynamic uint8
  LSTM quantization. ONNX Runtime's AVX2 U8xS8 QGEMM saturates adjacent products to int16,
  while native uses full integer-equivalent accumulation, so parity is tolerance-based.
- The source requests carry at most `T` frames and return one mask/spectrum frame block
  plus updated states. audio.cpp streaming must buffer to frame boundaries and preserve
  the SDK warm-up behavior, output latency, resampling and final flush.
- The reference model assets are in `GigaEdge-Enhance/{quality48,hybrid48,fast8}` and
  the SDK implementation and training/export code are in `giga-edge-enhance/core` and
  `giga-edge-enhance/train/conversion/streaming`. Small test ONNX models
  (`hybrid_identity.onnx`, `quality_model_48khz.onnx`) live under
  `giga-edge-enhance/core/tests/data/models`.

## Implementation phases

### Phase 1: Family skeleton and quality48 offline/streaming

- Add `model_specs/gigaedge_enhance.json` with model spec v1, `status: experimental`,
  task `s2s`, modes `offline` and `streaming`, capabilities `audio_enhancement`, and
  request/session options matching the SDK configuration.
- Add `tools/gguf/gigaedge_enhance_convert.py` (or a family directory if multiple
  scripts are needed) to convert the ONNX graphs and `config.yaml` into native GGUF.
  Preserve tensor names/shapes/transposes and embed model spec metadata. Validate the
  converter independently with metadata inspection before loading.
- Add `src/community_models/gigaedge_enhance/` with assets, config, graph builder,
  runtime and session. Implement the discriminative 48 kHz graph: mel projection, SNR
  embedding and state updates, FILM, GRU sequence model, depthwise convolution buffers,
  mask decompression, complex multiplication, STFT/iSTFT feature extraction and the
  SDK-equivalent frame buffer/warm-up semantics.
- Implement offline `s2s` for mono/arbitrary-rate input (mixdown and resampling through
  the shared helpers) and streaming `s2s` with buffered input, frame-window emission and
  final flush. Keep all state session-owned.
- Register the family in `CMakeLists.txt` behind `AUDIOCPP_LINKED_MODELS`/existing model
  helpers, add the README support row, `docs/model_licenses.md` row and model docs.

### Phase 2: hybrid48

- Extend the converter and assets layout for the hybrid ONNX graph (stage1 + generator
  tensors, two-stage streaming states).
- Implement the residual TF generator: mel analysis/decode constants, input projection,
  cross-band depthwise frequency conv + per-band MLP blocks, two per-band GRU blocks,
  output LayerNorm/projection and mel-to-linear projection; add delta spectrum to the
  stage1 spectrum. The hybrid output bypasses discriminative mask application as in the
  SDK.
- Keep all eight/two+ recurrent states in per-stream context; verify two concurrent
  streams do not share state.

### Phase 3: fast8 and TFLite parity

- Add fast8 conversion and runtime support: 8 kHz, 129 bins, 256-point FFT, 2-layer
  LSTM quantized graph. Dequantize or preserve quantized weights according to the
  converter/runtime contract; document the quantization drift policy with evidence.
- Check ONNX vs TFLite exported graphs produce the same audio for shared assets using the
  SDK's own test model fixtures; add only the fixture/validation scripts that are needed.

### Phase 4: Tests, docs and validation

- Unit checks for graph math and converter tensor mapping.
- Model tests under `tests/gigaedge_enhance/`: offline and streaming, quality48,
  hybrid48 and fast8; compare against ONNX Runtime reference outputs for fixed short
  fixtures and assert repeatable output, no cross-stream contamination, chunking across
  odd packet sizes, resampling and final flush.
- CLI and server smoke through the standard runtime; verify C API/export surface through
  existing gated tests.
- Docs: `docs/models/gigaedge_enhance.md`, README table row, model licenses, CLI/server
  examples and known limits; document model download/conversion commands and exact
  tested backend/precision.
- Run focused CMake builds and unit/model tests; report any missing model weights or
  backend prerequisites honestly.

## Concrete file map

- `model_specs/gigaedge_enhance.json`
- `tools/gguf/gigaedge_enhance_convert.py` (and supporting files if needed)
- `include/engine/community_models/gigaedge_enhance/session.h` and local headers
- `src/community_models/gigaedge_enhance/{assets,config,network,runtime,session}.cpp`
- `tests/gigaedge_enhance/` (unit and model/parity checks)
- `docs/models/gigaedge_enhance.md`
- `README.md`, `docs/model_licenses.md`, `docs/tts.md`/`docs/audio_tools.md` as
  appropriate, `CMakeLists.txt`, `cmake/tests/*.cmake`

## Validation rules from the reference

- Preserve `quality48` complex mask magnitude capping and exact mask application.
- `hybrid48` must bypass mask application and add stage2 delta to stage1 spectrum.
- `fast8` must join the LSTM/norm2 branch first and the `conv1`/`conv2` aligner branch
  second, use magnitude-only cap-one mask application, carry `skip_zeroed_chunks=true`
  with flush bypassing the shortcut, and keep two LSTM and two convolution-history states
  per session.
- SNR noise PSD / prev gamma, GRU/LSTM hidden and cell states and convolution buffers are
  per stream.
- Drain input resampling before finalizing.
- Match SDK streaming frame buffering and warm-up output; document any intentional
  divergence and why.
- Public messages/docs are English; do not use machine-specific paths or commit weights
  or generated WAVs.

## Status

- [x] Fork/remote wired to `wOvAN/audio.cpp`; branch `feat/gigaedge-enhance`.
- [x] Phase 1 skeleton and quality48 (native F32 graph, offline/streaming, CLI smoke).
- [x] Phase 2 hybrid48 (discriminative mask capped at unit magnitude; hybrid generator bypasses outer mask).
- [x] Phase 3 fast8 support and quantization-drift evidence:
  - Done: fast8 converter (`quality48`/`hybrid48` unchanged), F32-dequantized weights with
    embedded Q/DQ, projection and DynamicQuantizeLSTM metadata; converter validates an
    exporter graph topology digest (all node edges and attributes), RNN attribute defaults,
    Q/DQ parameter consistency, history slices and final output dequantization.
  - Done: native fast8 graph, grouped convolutions, two-layer LSTM with dynamic uint8
    activation quantization, two causal history branches, magnitude-cap-one mask,
    `skip_zeroed_chunks`, flush semantics and per-session state; half-to-even Q/DQ and
    dynamic quantization use CPU custom ops with exact float division.
  - Done: fixed-fixture parity (8000 samples, 8 kHz, two silent hops): offline and streaming
    max |Δ| 0.0100436034, RMSE 0.00165187928, correlation 0.992439633670 with default
    fast8 tolerance 0.02; without the silent gap: max |Δ| 0.00935918093, RMSE 0.0016520631.
    The residual is ORT AVX2 U8xS8 QGEMM int16 pair saturation versus native full accumulation.
  - Done: optional `check_tflite_parity.py` and `gigaedge_enhance_tflite_parity` CTest
    when an `ai-edge-litert` Python environment is configured; shipped 48 kHz ONNX vs
    TFLite on 4800 direct synthetic samples: quality48 max |Δ| 3.05e-7, hybrid48 2.90e-7.
    The Hub ships no fast8 TFLite export and the runtime has no TFLite dependency.
- [x] Phase 4 tests, docs and validation:
  - Done: model docs, README/license rows, Python ONNX reference for all three checkpoints
    and native CLI parity checker with optional silent-hop mode.
  - Done: F32 quality48 and hybrid48 offline/streaming parity on a 4800-sample quantized fixture
    with SDK-aligned zero SNR states: quality48 max |Δ| 4.78e-7, RMSE 1.22e-7; hybrid48
    max |Δ| 4.47e-7, RMSE 6.84e-8.
  - Done: odd lengths (1000 and 4801 samples), native offline/streaming equality, 16 kHz stereo resampling,
    and temporary `model_input_ctx_len=1` parity.
  - Done: optional CMake/CTest parity cases for quality48, hybrid48 and fast8, concurrent-session
    tests for quality48, hybrid48 and fast8, and graph-mutation converter guard tests,
    enabled when local ONNX models, GGUFs and Python are configured.
  - Done: Linux ASAN build and `gigaedge_enhance` model tests, CLI/server/C API smoke,
    and offline no-SOXR linear resampling fallback for quality48, hybrid48 and fast8;
    streaming SOXR initialization errors fail explicitly instead of falling back.
  - Done: local CUDA build (RTX 4070 Ti, sm_89); quality48/hybrid48 offline+streaming parity
    max |Δ| 4.80e-7 / 4.68e-7, fast8 cleanly rejected on unsupported CPU custom op.
  - Done: local ROCm/HIP build for RX 6800 (gfx1030) and RX 5700 XT (gfx1010), using
    rocBLAS instead of unavailable hipBLASLt gfx1030 Tensile libs; earlier SNR-sentinel build
    validated representative offline+streaming parity max |Δ| 1.11e-6 / 8.87e-7 on RX 6800,
    with an elementwise single-step GRU fallback for missing GGML_OP_GRU_SCAN on HIP;
    fast8 cleanly rejected on MAP_CUSTOM1.
  - Done: Vulkan build (Mesa RADV) for RX 6800 (RADV NAVI21) and RX 5700 XT (RADV NAVI10);
    earlier SNR-sentinel build validated offline+streaming parity and the elementwise GRU
    fallback for missing GGML_OP_GRU_SCAN; fast8 cleanly rejected on MAP_CUSTOM1.
  - Done: published `wOvANAI/GigaEdge-Enhance-GGUF` with README/license and three F32
    GGUF files; `package_defaults`/`packages` added to the model spec and all three
    packages installed via `tools/model_manager_v2.py` with embedded-spec CLI loads.
- [x] Optional Rockchip RK3588 RKNN offload for `quality48`:
  - Done: `tools/rknn/prepare_gigaedge_enhance_rknn.py` validates the quality48 topology
    and ONNX weight mapping, exports only the fixed `T=1` `fb_model` + `blender` suffix
    (7 inputs / 4 outputs), rejects unsupported ops/domains, checks full/trimmed PyTorch
    and ONNX parity within `1e-4` (plus `1e-6` relative allowance for large SNR gamma
    states), and compiles a non-quantized FP16 RK3588 engine.
  - Done: model-local sidecar `RknnQuality48Network` plus host FP32 mel/SNR/Fourier/film
    prefix graph; `gigaedge_enhance.exec_plan` component `network` accepts `ggml`/`rknn`,
    requires `artifacts.main`, rejects fast8/hybrid48, and never falls back when RKNN is
    disabled.
  - Done: Chosen seam keeps precision-sensitive Fourier phase on CPU; RKNN receives four
    160-element features and owns hidden/conv histories. On Orange Pi 5 Plus
    (RK3588, librknnrt 2.3.2, driver 0.9.8, 1000 MHz), offline == streaming; after aligning
    SNR states to SDK zero initialization, 4800-sample parity max |Δ| 2.79e-4, RMSE
    1.22e-4, corr 0.999918919; 5 s fixture max |Δ| 9.95e-4, RMSE 8.55e-5, corr 0.994409598;
    stress fixtures up to max |Δ| 9.94e-3 (loud tones 5 s; silence 0), all finite, so parity
    keeps a 1e-2 gate. Median of 3 CLI runs, 4 threads: offline wall 0.834 s
    / CPU 1.409 s user+sys for RKNN vs 1.008 s / 3.207 s for CPU; streaming 0.907 s /
    1.424 s vs 1.035 s / 3.324 s, demonstrating CPU offload with ~2.3x lower CPU time.
  - Done: published RK3588 engine at
    `wOvANAI/GigaEdge-Enhance-GGUF/rk3588/gigaedge-enhance-quality48-rk3588-f16.rknn`;
    package `gigaedge_enhance_quality48_rk3588` validated by `tools/model_manager_v2.py`;
    optional `gigaedge_enhance_quality48_rknn_parity` CTest and `--session-option` parity
    forwarding documented.
  - Done: review hardening: RKNN requires `fb_hidden_size=256`; validates exact engine
    rank/dims/type/format; streaming inference errors mark the stream failed and reset
    processor/RKNN states; resource accounting prices the single artifact path without comma
    splitting; converter rejects overwriting `--onnx`, atomic-writes `--skip-rknn` output and
    requires Python >= 3.10; RKNN parity gate kept at `1e-2` after quiet/loud/noise and
    30 s stress fixtures (rechecked max |Δ| up to 9.94e-3 with SDK-aligned zero SNR states).
  - Done: source-review cleanup: model-local typed weights use `BackendWeightStore` and
    `modules::binding`; RKNN loads only its host prefix; native graphs use session-owned
    `PreparedGraph` persistent tensors initialized on construction and reset,
    `PointwiseConv1dModule`, `LSTMCellModule`, a shared grouped-convolution helper and
    consolidated SNR projections; offline and streaming use one `FrameStream` for framing,
    warm-up, partial-frame padding, flush and output-length checks; streaming errors surface
    instead of silently padding or falling back to linear resampling; the redundant
    `weight_type` option and old-contract `exec_plan` validation bypass are removed, and all
    three GGUF packages are regenerated with the current spec. A compatibility overload
    preserves the previous `Network` constructor signature; storage is ignored because the
    family supports F32 only.
  - Done: second source review: aligned SNR initial state with the official SDK zero
    initialization and removed `initialize_first_frame()` and the unused host mel-scale
    precompute path; updated the Python ONNX/TFLite references, RKNN self-check and docs to
    zero-initialize all states; normalized GRU/LSTM tensor names during conversion and
    reused framework `gru_cell_from_source`/`lstm_cell_from_source` binding helpers; added
    Metal to the single-step GRU fallback for missing `GGML_OP_GRU_SCAN`; regenerated and
    replaced all three GGUF packages. Re-ran CTest 8/8, CPU parity, CUDA parity, RKNN board
    parity and RKNN `--skip-rknn` self-checks.
