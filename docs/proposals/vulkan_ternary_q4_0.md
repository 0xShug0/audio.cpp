# Lossless two-bit Vulkan storage for eligible ternary Q4_0 weights

Add an opt-in Vulkan buffer layout for immutable Q4_0 matrices. Pack eligible
weights once at upload and reconstruct the original codes in shader registers.
This reduces weight reads during single-token decoding while preserving the
GGUF format, GGML tensor type and existing arithmetic.

On Kitten TTS 2, the proposed layout reduces the attention and MLP weight
payload from **792.7 MB to 378.1 MB (−52.3%)** with byte-exact readback.
On a Radeon 890M, the prototype increased single-token `down_proj` throughput
by **94.8%** and end-to-end synthesis throughput by **17.4%**. All 20 prompts
produced byte-identical audio.

## Storage layout

Kitten TTS 2 uses only three Q4_0 codes across its 196 language-model attention
and MLP matrices. Each code has two trailing zero bits. Packing stores `q >> 2`;
the shader recovers `q` with a left shift before evaluating `d * (q - 8)`.

| Q4_0 code | Two-bit code | Weight |
| ---: | :---: | ---: |
| 4 | 01 | −4d |
| 8 | 10 | 0 |
| 12 | 11 | +4d |

Group four consecutive Q4_0 blocks within a row. When their FP16 scales are
bit-identical, one scale serves all 128 weights.

| Layout | Scale bytes | Code bytes | Bytes per 128 weights |
| --- | ---: | ---: | ---: |
| Q4_0 | 8 | 64 | 72 |
| Packed | 2 | 32 | 34 |

Store the scale first, followed by four 8-byte code streams in block order.
Pack each pair of source bytes `a` and `b` into four two-bit fields, ordered
from least to most significant: `a.low`, `a.high`, `b.low`, `b.high`. This
preserves Q4_0's split-half ordering. Reserve `00`.

**Scale granularity determines coverage.** Only one of 11,010,048 aligned
128-weight groups in the checkpoint contains different scale bits. At the
256-weight granularity used by TQ2_0, 5,344,160 of 5,505,024 groups would
require more than one scale.

## Eligibility and readback

Select the layout per matrix. A candidate must be a contiguous, immutable 2D
Q4_0 tensor with a row width divisible by 128, uploaded in full and used
exclusively as a weight operand by supported Vulkan matrix products.

The packer checks every group before committing the layout:

- All codes belong to `{4, 8, 12}`.
- All four scales are finite and bit-identical, including the sign of zero.
- A zero-scale block contains only code `8`.

If any check fails, retain the original Q4_0 matrix. This keeps shader indexing
uniform and makes readback a direct inverse of packing.

A CPU round-trip test on the original GGUF recovered **195 of 196 matrices
byte for byte**. The remaining matrix, layer 27's `down_proj`, contains one
all-8 block whose zero scale differs from the adjacent scales. Keeping that
matrix in Q4_0 preserves the original scale without per-block exceptions.

## Backend integration

Use a Vulkan-private buffer layout, following the precedent of
[CPU repacking](../../external/ggml/src/ggml-cpu/repack.cpp).
Record the layout in backend metadata and use it to select pipelines.

- **Upload:** Provide a portable CPU packer with an optional BMI2 fast path.
  Keep the original data available until validation succeeds.
- **Dispatch:** Support both single-token and batched products for each packed
  tensor. Decode in registers and retain the existing activation format,
  accumulation precision and reduction order.
- **Interoperability:** Keep ordinary Q4_0 for unknown consumers, views, partial
  updates, row gathering, unsupported matrix kernels and CPU fallback. If a
  new consumer requires ordinary Q4_0 after upload, unpack before dispatch.
  Readback and copies to ordinary buffers restore the original bytes.

### Allocation trade-off

[GGML's allocation contract](../../external/ggml/src/ggml-backend.cpp)
requires `ggml_backend_buft_get_alloc_size` to return at least
`ggml_nbytes(tensor)`. Keep the [Vulkan backend's existing allocation](../../external/ggml/src/ggml-vulkan/ggml-vulkan.cpp)
and have the shaders read only the packed payload.

A distinct GGML type could also reduce the allocation by exposing the 34-byte
block size to the allocator. It would require type dispatch, copy and fallback
support outside Vulkan. The backend-private layout keeps the initial change
confined to Vulkan and targets decode throughput directly.

## Prototype benchmarks

The prototype packed all 196 matrices, sharing the adjacent scale for the
all-8 block in layer 27. This preserved its zero weights. The proposed
byte-exact policy keeps that matrix unpacked; the timings below cover the
196-matrix prototype.

### End-to-end synthesis

| Input | Audio per run | Q4_0 time (s) | Packed time (s) | Throughput gain |
| --- | ---: | ---: | ---: | ---: |
| Original GGUF, FP32 `down_proj` inputs | 54.96 s | 42.203 | 35.903, 35.985 | **+17.41%** |
| Rescaled copy, A–B–B–A | 55.80 s | 40.570, 39.821 | 35.397, 34.824 | **+14.48%** |

In both comparisons, all 20 prompts ran faster on average and produced
byte-identical float32 PCM. Packing during upload took
90.0 and 90.6 ms on the original GGUF. The largest gain was in single-token decoding.
Startup and prefill showed no clear improvement.

### Single-token projection

| Operation | Q4_0 | Packed | Throughput gain | Matching outputs |
| --- | ---: | ---: | ---: | ---: |
| `down_proj`, 6,144 inputs × 2,048 outputs | 88.35 µs | 45.36 µs | **+94.8%** | 114,688 / 114,688 |

### Test configuration

- **Platform:** AMD Radeon 890M, Linux, RADV STRIX1, six CPU threads, AC power,
  unlocked clocks. BMI2 packing at upload.
- **Base revision:** [audio.cpp `ae2820b0`](https://github.com/pingdotgg/audio.cpp/commit/ae2820b0f5cd2e3b78c617d950c0286bb2a79522).
- **Checkpoint:** `kitten-tts2-20261021-q4_0.gguf`
  (SHA-256: `bbbef13230061a886adb0c38eecc84a4297ed8d965d3f014ac08f22f1c0f8658`).
- **Corpus:** 20 short Russian prompts per offline session, alternating
  `Russian` and `RussianLiteratureTeacher` (10 each). Seed 42 for the first two
  prompts, then 42 plus the zero-based prompt index.
- **Synthesis timing:** Sum of `audiocpp_session_run` calls including the first
  request, excluding session setup and PCM export. Throughput gains use the
  ratio of mean run times within each row.
- **A–B–B–A:** Unpacked, packed, packed, unpacked. All four runs used the same
  checkpoint copy with `up_proj` scales divided by four and `down_proj` scales
  multiplied by four.
- **Projection timing:** Each graph replayed 56 captured FP32-input projections
  across 28 layers and two decoding steps. Reported times are the median of
  four run medians, each covering 30 synchronous graph executions after warmup,
  divided by 56.
- **Packer coverage:** 16,384 single-byte substitutions, all 16 zero-block
  patterns, invalid sizes, non-finite scales and mismatched nonzero scales.
- **Long-form control:** The same unchunked paragraph triggered a sampler
  error with packing enabled and disabled.

## Integration tests

1. Verify byte-exact round trips and whole-matrix fallback, including the
   layer 27 case, signed zero and every invalid code.
2. Exercise readback, cross-backend copies and pipeline selection across the
   single-token and batched paths.
3. Benchmark the 195-matrix layout on the original GGUF with interleaved
   runs. Record startup, prefill, decode and peak allocation separately.
   Include a second Vulkan device and a checkpoint that stays in Q4_0.
