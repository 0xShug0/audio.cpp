# Earshot 2 VAD

Native C++ port of [Earshot](https://github.com/pykeio/earshot) 2.0.0, a small
streaming voice activity detector by pyke.io (MIT OR Apache-2.0). It scores
16 ms frames of 16 kHz audio with a 19 KB fixed-point network: a log-mel front
end over a 48 ms window, three small convolution layers, two gated recurrent
layers of 64 units and a two-layer output head.

Earshot 2 is a different network from Earshot 1.x, so it is a family of its own
with its own weights. The port of Earshot 1.2.2 stays available as
[`earshot_vad`](earshot_vad.md); both take the same options.

The weights ship in the repository, so there is nothing to download. The port is
plain C++ and does not use a ggml graph or a GPU. It runs on the CPU whatever
backend the session asks for, with the widest kernel set the CPU supports:
AVX-512 (F, BW and VNNI), AVX2, or the SSE2 / NEON baseline. Every kernel set,
thread count and the streaming path give the same scores, bit for bit, and they
are the scores of upstream's scalar code. [Validation](#validation) lists the
compilers and platforms this was checked on.

## Quick Start

```bash
audiocpp_cli --task vad --model assets/framework/models/earshot2_vad \
  --audio speech.wav --segments-out segments.json
```

Streaming emits speech-start and speech-end events as frames arrive. It accepts
16 kHz chunks of any size:

```bash
audiocpp_cli --task vad --mode streaming --model assets/framework/models/earshot2_vad \
  --audio speech_16k.wav --segments-out segments.json
```

| Field | Value |
|---|---|
| Family | `earshot2_vad` (alias `earshot2`) |
| Model directory | `assets/framework/models/earshot2_vad` |
| Task | `vad` |
| Modes | `offline`, `streaming` |
| Input | Offline: any sample rate and channel count, converted to 16 kHz mono and mapped back to input samples. Streaming: 16 kHz mono, any chunk size. |
| Output | Speech segments (`--segments-out`), with the mean frame score as `confidence` |
| Threads | `--threads` parallelises the offline front end, the convolutions, the recurrent layers' matrix products and the output head; only the two recurrences run in order |
| Build | Part of the default `full` model set; with `AUDIOCPP_MODEL_SET=custom`, add `earshot2_vad` to `AUDIOCPP_MODELS` |

On the server, configure a `"task": "vad"` model entry and call `POST /v1/tasks/run`. The response lists `segments`.

## Options

Pass options with `--request-option name=value`, or as session options with an
`earshot2_vad.` prefix. Durations are rounded up to whole 16 ms frames. The
defaults reproduce upstream `SegmenterOptions::default()`.

| Option | Default | Meaning |
|---|---:|---|
| `threshold` | 0.6 | Smoothed score needed to start a segment (upstream `attack_threshold`). |
| `neg_threshold` | 0.5 | Smoothed score below which a segment starts to end (`decay_threshold`). A value above `threshold` counts as `threshold`. |
| `smoothing_factor` | 0.4 | Exponential smoothing of raw frame scores, `[0, 1)`. |
| `start_delay_ms` | 32 | Consecutive voiced time needed to open a segment. As upstream, a segment needs at least two voiced frames, so values below 32 act like 32. |
| `min_silence_duration_ms` | 64 | Consecutive silence needed to close a segment (`end_delay`). |
| `speech_pad_ms` | 80 | Upstream `preroll_frames`. A segment starts this long before its first voiced frame, but not before the end of the previous segment. |
| `min_speech_duration_ms` | 96 | Shorter segments are dropped (`min_duration`). |
| `keep_trailing_segment` | true | Keep a segment that is still open at the end of the audio, as upstream does. |

Other Silero option names, such as `max_speech_duration_s`, are accepted and ignored.

### Kernel set

The detector has CPU kernels for SSE2 or NEON (`baseline`), AVX2 and
AVX-512 (F, BW and VNNI). Each session picks one through
`earshot2_vad.exec_plan`; the default, `auto`, uses the widest one the build
and CPU support. All kernel sets give the same scores, bit for bit.

```bash
--session-option 'earshot2_vad.exec_plan={"detector":{"impl":"native","backend":"cpu","params":{"isa":"avx2"}}}'
```

`isa` takes `auto`, `baseline`, `avx2` or `avx512`. Asking for a kernel set the
build or CPU cannot run is an error. With `--log` or `--log-file`, each run
writes a timing line `earshot2_vad.kernel <name>` naming the kernel set it used.

## VAD chunking for ASR

`gigaam_asr` loads its chunking VAD through the model registry, so it can use
Earshot directly:

```bash
audiocpp_cli --task asr --family gigaam_asr --model <gigaam.gguf> \
  --audio long.wav --request-option audio_chunk_mode=vad \
  --session-option gigaam_asr.vad_model_path=assets/framework/models/earshot2_vad
```

Other ASR families have their own `<family>.vad_model_path` option and use
Silero VAD by default. They have not been run with Earshot 2.

## Differences from upstream

Per-frame scores equal the Rust crate's scalar predictor with its float
preprocessor
(`Detector::with_preprocessor(ScalarPredictor::new(), FloatPreprocessor::new())`)
exactly. The network is integer arithmetic, and the float front end repeats that
path's operations in the same order, without fused multiply-add.

Upstream's default detector picks SIMD code for the CPU at run time, and its
AVX2 and AVX-512 front ends use fused multiply-add. Its scores on such a CPU can
therefore differ from its own scalar path in the last bits (by up to 14 of 32768
on the files tried). audio.cpp gives the scalar-path scores
on every CPU.

Segments match upstream `segments()` with two deliberate differences:

- **Segments do not overlap.** Upstream moves the start of a segment back by the
  preroll even when that reaches into the segment before it, so two segments
  that are close together overlap. audio.cpp starts the later one where the
  earlier one ended.

- **The decay threshold is capped.** Upstream takes the two thresholds as given.
  With `neg_threshold` above `threshold`, a segment would need a higher score to
  stay open than to start, and would be cut into pieces. audio.cpp uses
  `threshold` for both in that case, so lowering only `threshold` works.

`keep_trailing_segment=false` drops a segment that is still open when the audio
ends. Upstream keeps it since 2.0. In streaming, the SpeechStart event of such a
segment has already been sent by then.

## Validation

`tests/earshot2_vad/reference_rs` is a small Cargo program pinned to upstream. It
dumps per-frame scores and segments. `tests/earshot2_vad/check_parity.py` compares
it with `earshot2_vad_probe` and the CLI, offline and streaming. Scores must be
equal; there is no tolerance:

```bash
cargo build --release --manifest-path tests/earshot2_vad/reference_rs/Cargo.toml
python tests/earshot2_vad/check_parity.py \
  --probe build/<preset>/bin/earshot2_vad_probe \
  --reference tests/earshot2_vad/reference_rs/target/release/earshot2_reference \
  --cli build/<preset>/bin/audiocpp_cli --bench 5 <16 kHz mono wavs...>
```

`earshot2_vad_test` (ctest) checks that the scores equal the committed upstream
scores (`tests/earshot2_vad/upstream_reference.json`, printed by `earshot2_reference`)
exactly, and the segments upstream's apart from the overlap rule. It also
checks:
- inputs longer than one 4096-frame block, scored with 1, 3, 4 and 8 threads, equal the detector bit for bit, on every kernel set the CPU supports;
- every kernel set the CPU supports reproduces the upstream scores;
- `earshot2_vad.exec_plan` parsing, errors for unsupported kernel sets, and that offline and streaming sessions run the kernel set they asked for;
- streaming equals offline for any chunk size;
- a segment still open at the end of the audio is kept, and `keep_trailing_segment=false` drops it;
- silence and noise produce no segments;
- 48 kHz stereo input maps back to input samples;
- every streamed segment is announced by a SpeechStart event;
- the options, loader detection, and VAD chunk planning through the registry.

These checks were run on x86-64 Linux with gcc and clang, on all three kernel
sets. The NEON kernels and an MSVC build have not been run.

`earshot2_vad_probe --isa auto|baseline|avx2|avx512` benchmarks one kernel set.

### Speed

The table shows wall time to score 60 minutes of 16 kHz audio (225,000 frames)
with `earshot2_vad_probe --bench`, best of several runs, on a Ryzen 9 9950X3D
with Linux and gcc 16 (Release build, default flags). The last column is the
upstream Rust crate with the matching kernels (`earshot2_reference --bench`,
frame loop, one thread); upstream has no batched or threaded path.

| Kernels | Offline, 1 thread | 4 threads | 8 threads | 16 threads | Streaming | Upstream 2.0.0 |
|---|---:|---:|---:|---:|---:|---:|
| AVX-512 | 73 ms | 21 ms | 13 ms | 13 ms | 100 ms | 95 ms |
| AVX2 | 114 ms | 32 ms | 18 ms | 15 ms | 129 ms | 116 ms |
| Baseline (SSE2) | 217 ms | 60 ms | 34 ms | 23 ms | 221 ms | 212 ms |

One thread scores audio about 49,000 times faster than real time with AVX-512.
More than 8 threads add little, because the two recurrences run in order, and
more threads than physical cores are slower (26 ms at 32 threads with AVX-512).
Streaming runs the same kernels one frame at a time; it is about 5% slower than
upstream's frame loop at AVX-512 and SSE2, and about 11% slower at AVX2.
On the same file and machine, `earshot_vad` (1.2.2) takes 99, 170 and 357 ms
offline with one thread, and 149, 199 and 386 ms streaming.
One-thread, streaming and upstream figures were taken pinned to one core, the
8- and 16-thread figures with `OMP_PROC_BIND=close` and `OMP_PLACES=cores`.
Other processes were running on the machine, and the figures vary by a few
percent between runs.

The second table is `session.wall_ms` from `audiocpp_cli --task vad` on the same
file and machine, best of five runs (two for the last two models).

| Model | 1 thread | 4 threads | 8 threads | 16 threads |
|---|---:|---:|---:|---:|
| `earshot2_vad` | 73 ms | 22 ms | 14 ms | 15 ms |
| `earshot_vad` | 98 ms | 29 ms | 17 ms | 23 ms |
| `marblenet_vad` | | 2,004 ms | | 1,778 ms |
| `silero_vad` | | 3,456 ms | | 7,745 ms |

### Accuracy

This is frame accuracy on the [TEN VAD test set](https://github.com/TEN-framework/ten-vad/tree/main/testset)
(30 labelled clips, 262 s), at 10 ms resolution, with every model at its default
settings through `audiocpp_cli`.

| Model | Precision | Recall | F1 |
|---|---:|---:|---:|
| `silero_vad` | 0.907 | 0.975 | 0.939 |
| `earshot_vad` | 0.893 | 0.962 | 0.926 |
| `marblenet_vad` | 0.892 | 0.948 | 0.919 |
| `earshot2_vad` | 0.875 | 0.955 | 0.913 |

Earshot 2's raw frame scores reach a PR-AUC of 0.970 on the same set, against
0.977 for Earshot 1.2.2. Streaming gives the same figures as offline, and
upstream's own `segments()` scores 0.875, 0.955 and 0.913. Of 270 combinations
of `threshold`, `neg_threshold`, `speech_pad_ms`, `min_silence_duration_ms` and
`smoothing_factor`, none beat the defaults by more than 0.001 F1 on this set.

The same measurement on two larger sets with speaker-turn labels, where speech
is the union of all speakers' turns: 6 meetings of the AMI test set (headset
mix, 3.1 h) and 43 files of the VoxConverse dev set (3.6 h), both taken from the
`diarizers-community` copies on Hugging Face.

| Model | AMI, precision | recall | F1 | VoxConverse, precision | recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| `silero_vad` | 0.983 | 0.842 | 0.907 | 0.985 | 0.967 | 0.976 |
| `earshot2_vad` | 0.968 | 0.851 | 0.906 | 0.982 | 0.965 | 0.973 |
| `marblenet_vad` | 0.983 | 0.826 | 0.898 | 0.981 | 0.978 | 0.980 |
| `earshot_vad` | 0.984 | 0.756 | 0.855 | 0.982 | 0.955 | 0.968 |

Raw-score PR-AUC there is 0.981 and 0.995 for Earshot 2, against 0.977 and 0.994
for Earshot 1.2.2.

The last table gives F1 on each set and on all three together, and the time
each model took to score all 79 files: the sum of `session.wall_ms` from
`audiocpp_cli --task vad` with 4 threads, best of three runs per file (two for
the first two models), on the machine of the speed table.

| Model | TEN VAD (4 min) | AMI (3.1 h) | VoxConverse (3.6 h) | All (6.8 h) | Time for all | x real time |
|---|---:|---:|---:|---:|---:|---:|
| `silero_vad` | 0.939 | 0.907 | 0.976 | 0.948 | 23.3 s | 1,040 |
| `marblenet_vad` | 0.919 | 0.898 | 0.980 | 0.947 | 7.9 s | 3,090 |
| `earshot2_vad` | 0.913 | 0.906 | 0.973 | 0.946 | 0.16 s | 153,000 |
| `earshot_vad` | 0.926 | 0.855 | 0.968 | 0.923 | 0.21 s | 118,000 |

## Weights

`assets/framework/models/earshot2_vad/earshot2_vad.safetensors` contains upstream
`src/predictor/weights.bin` and the `src/filters.rs` Hann window, mel and sigmoid
tables, unchanged, plus the FFT twiddle factors, computed the way upstream's
`const` code computes them.
Regenerate it with:

```bash
python tools/gguf/earshot2_vad_weights_prepare.py \
  --output assets/framework/models/earshot2_vad/earshot2_vad.safetensors
```