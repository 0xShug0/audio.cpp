# Fish Audio S2 code-identity checks

`fish_codes_parity_probe` checks that two builds generate the same Fish Audio
S2 codes for the same request and seed, for example a performance branch
against `main`. It drives `FishAudioDualARRuntime`, the Fish DAC codec and
`FishAudioGenerator` directly, with the session's default arenas and text
chunking; production code has no dump hook. It does not compare against the
Python reference.

The probe is built only with `ENGINE_BUILD_MODEL_TESTS=ON` and `fish_audio`
among the linked models. It needs a local Fish Audio S2 checkpoint, such as
the `fish_audio_s2_pro_q8_0` package from [docs/models/fish_audio.md](../../docs/models/fish_audio.md).
Codes, WAVs and Nsight exports are not stored in this repository: write them
to an external directory. The two scripts use the Python standard library only.

## Compare two builds

Build the probe from each checkout into its own build directory, then run both
from the repository root with the same arguments and separate output
directories:

```sh
cmake -S . -B build/release -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DENGINE_ENABLE_CUDA=ON -DENGINE_BUILD_MODEL_TESTS=ON
cmake --build build/release --parallel 12 --target fish_codes_parity_probe

OUT=/path/to/external/fish-codes
run_probe() {  # BUILD_DIR NAME
  "$1/bin/fish_codes_parity_probe" \
    --model models/Fish-Audio-S2-Pro-GGUF/fish-audio-s2-pro-q8_0.gguf \
    --voice-ref assets/resources/b.wav \
    --reference-text "Some call me nature. Others call me Mother Nature." \
    --text "The final render is ready for review. It took most of the night, but every chapter is in." \
    --seed 7 --backend cuda --threads 8 --out "$OUT/$2"
}
run_probe /path/to/main-checkout/build/release main
run_probe /path/to/branch-checkout/build/release branch
python tests/fish_audio/fish_codes_compare.py "$OUT/main" "$OUT/branch"
```

`--text-file FILE` reads the text from a file. Text longer than
`--text-chunk-size` (default 200 code points, the session default) is split
by the framework chunker into several generate calls, each continuing from the
previous call's codes, as the session does. `--max-new-tokens` defaults to
1024. The probe always uses native weight storage.

Each output directory holds:

- `codes.i32`: the generated codes as little-endian int32, one block per
  generate call in call order, each `[codebooks, frames]` (codebook-major, as
  `FishDacCodes` stores them);
- `metadata.json`: the run's settings and, per call, its text chunk, frames
  and codebooks;
- `output.wav`: the decoded audio of every call, 32-bit float.

`fish_codes_compare.py` lists any settings that differ between the two runs,
then reports `codes: identical` or the first differing call, frame and
codebook with both codes, and the sha256 of both WAVs. It exits 0 only when
the codes and the WAV are identical, 1 when either differs and 2 when an input
is missing or malformed. Identical codes with different WAVs point at the
codec decode rather than the AR model. Compare runs on the same backend: CPU
and CUDA results are not expected to match.

## Native batching test

`fish_audio_batch_test` (built with `ENGINE_BUILD_MODEL_TESTS=ON`) drives an
offline voice-cloning session with four public-domain requests of different
lengths and seeds. It checks that `run_batch` of one request equals `run`; for
batches of 2, 3 (run as 4 with an idle lane) and 4, that every result is finite
audio at a plausible speaking rate and level, that the same batch again gives
the same audio, that `run_batch` is faster than `run` of each request in turn,
and that device memory in use stays within 512 MiB per lane over the single
runs; and, in the batch of 4, that the shortest request is reported first and
the longest last. It prints the wall time, RTF, speed-up and memory per batch
size. Set `AUDIOCPP_FISH_AUDIO_TEST_MODEL` to the GGUF to register it with
CTest, or run it directly:

```sh
build/release/bin/fish_audio_batch_test \
  --model models/Fish-Audio-S2-Pro-GGUF/fish-audio-s2-pro-q8_0.gguf \
  --voice-ref assets/resources/b.wav \
  --reference-text "Some call me nature. Others call me Mother Nature. I have been here for over four and a half billion years." \
  --backend cuda
```

Batched audio is not token-identical to `run()`, so the test checks it rather
than comparing it; check the words of batched outputs with an ASR model as well
(the PR that added batching used Whisper large-v3-turbo).

## Batch graph allocation failure test

`fish_audio_batch_alloc_failure_test` (Linux CUDA builds; registered with CTest
next to `fish_audio_batch` when `AUDIOCPP_FISH_AUDIO_TEST_MODEL` is set) checks
that a batch graph whose construction fails part-way frees what it had already
allocated. It is linked with `--wrap=cudaMalloc --wrap=cudaFree`: while armed,
the k-th `cudaMalloc` fails and every allocation that succeeds is tracked until
it is freed. For k = 1, 2, ... it calls `run_batch` until the batch graphs
build; after each failed construction every byte allocated since arming must
have been freed. A batch of 2 that needs a larger slow-step graph exercises
`BatchStepGraph` (KV state, mask, graph buffer); a batch of 4 exercises
`BatchFastGraph` (KV state, graph buffer, sampler result, embedding table).
Afterwards `run_batch` must still return audio. Same arguments as
`fish_audio_batch_test`, without `--backend`.

## Nsight Systems step breakdown

```sh
nsys profile -t cuda --cuda-graph-trace=node -f true --export sqlite \
  -o "$OUT/branch-nsys" \
  /path/to/branch/build/release/bin/fish_codes_parity_probe \
    --model models/Fish-Audio-S2-Pro-GGUF/fish-audio-s2-pro-q8_0.gguf \
    --voice-ref assets/resources/b.wav \
    --reference-text "Some call me nature. Others call me Mother Nature." \
    --text "The final render is ready for review. It took most of the night, but every chapter is in." \
    --seed 7 --backend cuda --threads 8 --out "$OUT/branch-nsys-run"
python tests/fish_audio/nsys_step_breakdown.py "$OUT/branch-nsys.sqlite"
```

`nsys_step_breakdown.py` splits the trace into decode steps at each launch of
the device fast-AR sampler's `exact_topk_kernel`, and reports, for the mean
fast-AR step and the mean slow (text-model) step, the span, kernel time,
memcpy time and idle gap, the kernel mix and the memcpys. Work between
generate calls (prefill, codec) is counted as "other". The semantic token is
sampled on the host, so a slow step also holds its frame's first fast-AR
step. A build that samples on the host throughout, such as the CUDA path on
`main`, has no `exact_topk_kernel`: pass `--split dtoh` to split at its
per-step logits readback (the most frequent device-to-host copy size)
instead, or `--split KERNEL` for another kernel. It exits 2 on an unreadable
export or fewer than three split events.
