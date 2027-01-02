# CPU `optimized_v1` implementation

Select with `--backend cpu --backend-impl optimized_v1`, or with
`ggml_backend_dev_init_with_impl(cpu_device, "optimized_v1", params)`.
The default implementation is unchanged. Models need no changes. The framework's
backend-name registry includes CPU so the CLI can select the implementation.

This implementation uses blocked matrix multiplication, packing, operation fusion,
and SIMD math for GGML layouts.
Eligible Linux x86-64 builds load glibc's system `libmvec.so.1` only when
`optimized_v1` is selected. CMake checks its four required entry points at build
time; the CPU backend has no direct `libmvec` link dependency. Missing libraries
or symbols at runtime fail explicit initialization with an error.
The kernels require an x86 GCC/Clang build with
AVX2 and FMA at runtime. AVX-512F is selected when available. Other builds/devices
continue to expose `default`; requesting an unavailable implementation fails explicitly.
The optional backend parameters `isa=avx2`, `isa=avx512` and `isa=amx` force a supported ISA.

## Isolation

All new arithmetic lives in this directory. `ggml-cpu.cpp` only registers/selects
this implementation and forwards its graph-plan operations. Existing CPU kernels,
vector routines, quantization and architecture dispatch are untouched.

The implementation copies only optimized tensor descriptors for an allocated CPU graph,
using GGML's custom-operation interface and existing worker pool. Caller graphs and
operation definitions remain unchanged. Operations outside the kernel eligibility
rules execute through the existing CPU implementation. Execution errors propagate;
there is no retry after an optimized kernel starts executing. Native nodes retain
the original graph metadata, preserving existing CPU RMSNorm/multiply fusion.
Hadamard-hinted products retain their native implementation.

## Kernels

- F32 matrix products use SIMD output-channel panels and six independent register
  accumulators, reusing each weight load across columns. The column partition is
  reduced when the row/batch dimensions already supply sufficient parallel work.
  Register transposes pack four rows and four coefficients at a time, preserving
  input bits while avoiding scalar strided stores.
- Single-column F32 products use a packing-free vector dot-product path.
- On AVX-512 BF16 CPUs, BF16 matrix products with at least 32 columns use
  pair-packed output-channel panels and native BF16 dot products. F32 activations
  use GGML's existing BF16 row converter, matching the native CPU arithmetic
  contract. One activation buffer is shared by serialized operations in each plan;
  weights are refreshed during every execution. Forced AVX2 retains native BF16
  execution.
- Small-N products with more than 1 MiB of weights and 2–95 columns use the existing
  unpacked CPU kernel: the packing cost was not amortized in this regime.
- F32 dense convolution uses spatial SIMD for short reductions. Reductions of at
  least 64 coefficients use a packed six-position patch tile and SIMD channel
  blocks. It does not materialize the full im2col matrix.
- F32 depthwise convolution assigns whole channel/row ranges to workers, avoiding
  neighboring threads writing the same cache lines.
- F16/F32 transposed 1D convolution packs channel panels and processes positions
  by stride phase, avoiding multiplication by inserted zeros. The F16 path keeps
  native input rounding and overlap accumulation order.
- F32/F16 im2col assigns complete patch rows to workers, avoiding cache-line
  contention between channels. F32 copies preserve bits; F16 uses masked stores.
- Contiguous copies of strided 2/4-byte elements use blocked reordering. CONCAT
  copies complete contiguous rows. Both retain the source bits exactly.
- Single-column BF16 and Q8_0 matrix products use packing-free vector dot products
  on supporting AVX-512 CPUs, with native quantization and reduction order.
- Q8_0 matrix products with at least 32 columns use AVX-512 VNNI integer tiles.
  Sixteen output channels share each activation load; four columns share packed
  weights. The kernel sums each 32-value quantization block in integers before
  applying its existing scales. This changes floating reduction order, without
  changing quantization or introducing a precision conversion. Products with
  2–31 columns retain native execution because packing was not amortized.
- On CPUs with AMX-INT8 (Linux x86-64 with the kernel's permission for the tile
  data state), the same Q8_0 products with at least 32 columns use AMX tiles
  instead. Each execution packs the weights into 16-row tiles of one quantization
  block; TDPBSSD sums every 32-value block in integers, and the existing scale
  arithmetic and accumulation order follow. Results are identical to the VNNI
  kernel bit for bit. The tier is selected at initialization when the CPU and
  kernel allow it: `isa=amx` requires it, `isa=avx512` and `isa=avx2` turn it off,
  and so does the environment variable `GGML_OPTIMIZED_AMX=0` (for comparisons in
  applications that pass no backend parameters). It uses the tile
  configuration of GGML's AMX matrix products, so both can run in one thread.
- Models can opt whole Q8_0 weight matrices into packing once at upload
  (`BackendWeightStore::upload` with a matrix list). The packed layout has the size of
  the original weights and holds 32 output channels per panel. With AVX-512
  VNNI the kernel uses tiles of six columns. CPUs without it, and `isa=avx2`, use tiles of
  four columns (AVX2, FMA and F16C) with VPMADDUBSW on weight magnitudes and sign-adjusted
  activations, which cannot saturate. Both sum every 32-value quantization block in
  integers. Each layout has its own buffer type, which selects the kernel.
- F16 products with reduction widths not divisible by 16 use depth-blocked half-precision panels
  and FP32 accumulation on AVX-512. Native SGEMM retains SIMD-aligned products.
  Activations keep native FP16 rounding, and their converted storage is shared
  across operations in a plan. Packing is refreshed on every execution.
- Layer/RMS/group normalization uses vectorized two-pass statistics with double
  accumulation and F32 centering, squaring and output. Large groups share reduction
  work across all workers; short rows avoid extra reduction barriers.
- Eligible LayerNorm/multiply/add sequences share one execution, preserving the
  existing separate multiply and add arithmetic. Requested intermediate outputs
  prevent fusion; aliased scale/bias values are preserved before writing output.
- Eligible bias-add followed by SiLU runs on cache-sized spans using
  the existing GGML vector routines, preserving the separate arithmetic. Reshape
  chains are supported; requested intermediates and additional consumers prevent
  fusion. Aliased bias values use one plan-owned snapshot buffer.
- F32 tanh and sigmoid use glibc's SIMD `tanhf` and `expf` entry points on
  Linux x86-64 with glibc >= 2.35 and detected `libmvec` support. AVX2 and
  AVX-512 implementations retain F32 values; scalar GGML routines handle vector
  tails. Row-strided views and contiguous in-place output are supported.
  Small tensors, unsupported layouts and other builds retain native execution.
  These system vector functions can differ by a few ULPs from scalar libm;
  this is not a bit-identical activation path. The CPU feature list reports
  `OPTIMIZED_LIBMVEC` when the build includes it.
- Eligible primitive Snake sequences share one cache-blocked execution using
  existing GGML vector functions. Division and inverse multiplication remain
  distinct. On AVX-512, spans of eight or more values use vectorized sine
  for |x| < 0.75. Larger arguments and tails use scalar `sinf`. Broadcast
  parameters, in-place output and
  parameter/output aliases are supported. GGML subgraph checks protect requested
  intermediates and other consumers.

No weight precision changes are introduced. Apart from the documented system
SIMD math selection, existing activation routines remain unchanged. Other
F16 matmul, unsupported quantization/layouts and other operations retain the original
CPU kernels. Tensors with backend-specific extra storage retain native handling.

## Ownership and reuse

Explicit graph plans retain their descriptors, kernels and scratch until released.
Unplanned execution retains only the latest graph plan, rebuilding when topology,
layout, allocation bindings or parameters change. It does not retain a table of
encountered shapes. Reuse checks a flat, parent-first descriptor snapshot without
allocating a hash table or recursively walking sources on each call. Fixed-layout
explicit plans refresh tensor allocation addresses
on execution. Input and weight values may change between executions.

Weight and patch panels are refreshed during execution. Except for the matrices
a model packs at upload, no packed weight values are retained between calls. GEMM
scratch is bounded by `threads * K * SIMD_width` floats per prepared operation. Packed convolution uses one padded weight panel and
`threads * K * 6` patch floats. Normalization uses `2 * threads + 2` doubles.
BF16 weight scratch uses `threads * padded_K * 16` two-byte elements per operation;
the shared BF16 activation buffer holds the largest `padded_K * input_rows` required
by any operation in the plan.
These F16 products use `threads * min(K, 256) * 16` half elements for panels,
per-thread rounding scratch, and one shared FP32 activation buffer sized for the
largest eligible operation. They do not retain expanded copies of all weights.
Q8 activation, packed-weight and scale scratch is shared across serialized
operations in each plan, sized for the largest operation rather than their sum.
Packed weights are refreshed on every execution. With K reduction values, the
weight/scale panels require `threads * K * 18` bytes; activation storage is the
largest Q8_0 input matrix. The AMX tier packs a whole weight matrix per execution
instead: `rows rounded up to 32 * K` bytes plus F32 scales, sized for the largest
Q8_0 product of the plan, and its activation storage has 32 rows of padding.
No expanded full-model weight copies are retained.
Snake parameter snapshot storage is plan-owned and refreshed only when parameters
overlap output storage; ordinary execution reads the current parameter values
directly. The execution-local arithmetic spans use 2 KiB per worker.
One backend-owned worker pool is shared by its plans unless the caller supplies a
pool. Allocation, kernel and pool lifetimes are owned with RAII.

## Validation

Build the existing `test-backend-ops` target in a Debug build with
`ENGINE_BUILD_EXTENDED_TESTS=ON`. It is also available in CPU-only builds and stays
excluded from the default build unless WebGPU requires it.

```bash
cmake --build build/debug --target test-backend-ops -j 12
conda run --no-capture-output -n qwen3-tts build/debug/bin/test-backend-ops test -b CPU --backend-impl optimized_v1 \
  --suite optimized_v1 --threads 8 --log
conda run --no-capture-output -n qwen3-tts build/debug/bin/test-backend-ops test -b CPU --backend-impl optimized_v1 \
  --backend-params isa=avx2 --suite optimized_v1 --threads 8 --log
conda run --no-capture-output -n qwen3-tts build/debug/bin/test-backend-ops perf -b CPU --backend-impl default \
  --suite optimized_v1 --threads 8 --log
conda run --no-capture-output -n qwen3-tts build/debug/bin/test-backend-ops perf -b CPU --backend-impl optimized_v1 \
  --suite optimized_v1 --threads 8 --log
```

Run performance comparisons sequentially. Both implementations receive identical
persistent worker pools. The existing harness includes packing/execution costs;
no cached transformed weights or external BLAS calls are used by the new kernels.
The correctness reference is the independent default CPU implementation. Probes
require NMSE at most `1e-8` (strict range probes: `1e-10`), check sentinels and
assert execution counters for optimized and default-path cases separately.

The probe dimensions come from PL-BERT projections/FFN (768/2048), recurrent
projections (128/512), separation projections and filters (128/132/256), and
Whisper large FFN (1280/5120). Sequence lengths exercise single-column, batched,
longer, tail and padded-layout cases. Tests also cover near-constant normalization,
large F32 ranges, in-place output, mutable weights, rebound allocations, repeated
execution and shape replacement. These are operation probes, not end-to-end model
validation. Application/model workloads are a separate holdout validation set.

## Existing project patterns

Existing project patterns reviewed include Earshot's independent register
accumulation chains, packed integer products and immutable per-session ISA
selection; and CrisperWhisper's packed projections and explicit math selection.
Earshot's fixed-point arithmetic and CrisperWhisper's caller-selected GELU
approximation are not substituted for GGML operations with different contracts.
