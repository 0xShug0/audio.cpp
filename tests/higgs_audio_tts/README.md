# Higgs Audio v3 TTS tests

The focused framework unit test validates that packed QKV/gate-up projections
match the separate projections, suffix causal masks are correct, F16 KV writes
preserve their values, and the decode graph exposes the intended CUDA paths:
grouped FlashAttention, packed SwiGLU, direct KV updates, and the
`ROPE -> VIEW -> SET_ROWS` fusion pattern.

Configure the build with `-DENGINE_BUILD_MODEL_TESTS=ON` to include this test.

```powershell
cmake --build build/windows-cuda-release --config Release --target decoder_packed_projection_test -j 8
ctest --test-dir build/windows-cuda-release -C Release -R decoder_packed_projection_test --output-on-failure
```

## Reference prefill and retry

With the `higgs_audio_tts_4b_q8_0` model package installed, run this standalone
HTTP regression with a CUDA build of `audiocpp_server` and the Python 3 standard
library. The seed-dependent case uses the Q8_0 GGUF with SHA-256
`cfa5cc01adcd199dfcf1baf0f610aa474cda83418fd1802aa6defa82d956a0e4`
and the reference below. It was validated on an RTX 3090 with CUDA 12.9.

```bash
python3 tests/higgs_audio_tts/reference_prefill_test.py \
  --server build/bin/audiocpp_server \
  --model models/Higgs-Audio-v3-TTS-4B-GGUF/higgs-audio-v3-tts-4b-q8_0.gguf \
  --reference assets/resources/b.wav \
  --reference-text "Some call me nature. Others call me Mother Nature. I've been here for over 4.5 billion years. 22,500 times longer than you." \
  --out build/higgs-reference-prefill-test
```

The probe checks fixed-seed PCM after repeated requests and token-limit errors,
encoded reference reuse across requests, and a stream that returns partial PCM
before its terminal error. In an offline `auto` session, it verifies that a warm
cached-suffix attempt retries with full prefill and returns the same PCM as a
direct full-prefill run with the retry seed. The output directory contains the
server configs and logs.

## Native batching

`batch_test.py` takes the same arguments and works with any GPU backend. It
checks that results match their requests, that a seeded batch is reproducible,
that a failed batch leaves the session usable, token-limit retry, chunked
requests and growth of the batch cache:

```bash
python3 tests/higgs_audio_tts/batch_test.py \
  --server build/bin/audiocpp_server \
  --model models/Higgs-Audio-v3-TTS-4B-GGUF/higgs-audio-v3-tts-4b-q8_0.gguf \
  --reference assets/resources/b.wav \
  --reference-text "Some call me nature. Others call me Mother Nature. I've been here for over 4.5 billion years. 22,500 times longer than you." \
  --out build/higgs-batch-test
```

`--measure 1 4 8 16` prints throughput for these lane counts instead; `1`
measures single requests.
