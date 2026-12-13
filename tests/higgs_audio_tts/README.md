# Higgs Audio v3 TTS tests

The focused framework unit test validates that packed QKV/gate-up projections
match the separate projections, suffix causal masks are correct, F16 KV writes
preserve their values, and the decode graph exposes the intended CUDA paths:
grouped FlashAttention, packed SwiGLU, direct KV updates, and the
`ROPE -> VIEW -> SET_ROWS` fusion pattern.

```powershell
cmake --build build/windows-cuda-release --config Release --target decoder_packed_projection_test -j 8
ctest --test-dir build/windows-cuda-release -C Release -R decoder_packed_projection_test --output-on-failure
```

The removed five-request benchmark driver, comparison options and output
conventions are preserved in the [pre-cleanup guide](https://github.com/0xShug0/audio.cpp/blob/checkpoint/before-tests-cleanup/tests/higgs_audio_tts/README.md).
The framework unit test above remains independent of that timing workflow.

## Reference prefill and retry

With the `higgs_audio_tts_4b_q8_0` model package installed, run the HTTP
regression with Python 3 and a CUDA build of `audiocpp_server`.

```bash
python3 tests/higgs_audio_tts/reference_prefill_test.py \
  --server build/bin/audiocpp_server \
  --model models/Higgs-Audio-v3-TTS-4B-GGUF/higgs-audio-v3-tts-4b-q8_0.gguf \
  --reference assets/resources/b.wav \
  --reference-text "Some call me nature. Others call me Mother Nature. I've been here for over 4.5 billion years. 22,500 times longer than you." \
  --out build/higgs-reference-prefill-test
```

The probe checks fixed-seed PCM under repeated requests and after token-limit
errors in both modes. It checks the trace for full prefill, encoded reference
cache hits, and a single offline retry at the limit. The output directory
contains the two server configs and logs.
