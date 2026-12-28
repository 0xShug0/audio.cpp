# Checkpoint-dependent runtime lifecycle tests

The shared executable is built only with `ENGINE_BUILD_MODEL_TESTS=ON`. It calls
framework runtimes directly, without model sessions or reference/output caches.
Every component requires a local checkpoint.

Each suite compares A, repeated A, same-shape B, return to A, changed-shape C,
return to A, larger D, repeat D, return to A and destruction/recreation against separately constructed runtimes.
Registrations with retained graphs and a public release operation check a single release followed by A and two
consecutive releases followed by B against their respective fresh references. These are
lifecycle comparisons, not independent references for the model mathematics.

## Register a runtime

Add one entry to `runtimes[]` in [runtime_lifecycle.cpp](runtime_lifecycle.cpp).
The runner supplies the checkpoint, execution context, original recording A,
reversed recording B, shorter C and longer D. Adapt these inputs to the runtime
inside the entry. Use C to trigger a real shape change if the runtime pads audio.

```cpp
{"example", audio_case([&](const auto & source, auto & audio, auto & b, auto & c, auto & larger) {
    const auto make = [&] { return std::make_unique<ExampleRuntime>(source, execution); };
    const auto run = [](auto & runtime, const auto & input) { return runtime.encode(input.samples); };
    suite.run(make, run, audio, b, c, larger, [](auto & runtime) { runtime.release_runtime_graphs(); },
              "example graph execution failed");
})},
```

Pass a release callback for retained graphs or `nullptr` when there is no
applicable release operation. MusicGen style releases its graphs during inference. Output comparisons check
recovery, but cannot prove graph or plan reuse. ECAPA, VITS, Vocos, VibeVoice, S3 and Qwen3 also check cache size after inference and each release.

Every registration supplies the exact CPU abort error. An optional second error
covers an earlier stage. If the runtime owns a different execution context,
supply its backend accessor as in the Wav2Vec2 registration. Use the optional
registration input preparation callback for sample-rate or duration constraints.

Keep test sequences and assertions in [lifecycle.h](lifecycle.h). Adding a
runtime to this table requires no edits to the suite, CLI dispatch or CMake.
Use a plain lambda instead of `audio_case` for generated inputs or specialized
checkpoint adapters. The callback must invoke `suite.run` before its additional
assertions. New dependencies on model-specific loaders also need a corresponding
build guard in `cmake/tests/models.cmake`.

## Run the suite

Build in Debug:

```bash
cmake --build build/debug --target framework_encoder_lifecycle_test -j8
```

Run `framework_encoder_lifecycle_test` with `--model`, `--component`, the inputs below and `--backend cuda --threads 8 --log --log-file <path>`:

| Component | Compatible checkpoint | Prefix | Additional arguments |
|---|---|---|---|
| `campplus` | IndexTTS2 or CosyVoice3 GGUF | `campplus` | 16 kHz mono WAV, add `--fused --include-padding` for CosyVoice3 |
| `ecapa` | Qwen3-TTS Base GGUF | `model_weights` | Checks fixed-size embeddings across reference length changes |
| `qwen3` | M5-TTS GGUF | `codec` | `--attention eager` or `--attention flash` |
| `s3` | Chatterbox GGUF or KittenTTS2 GGUF (add `--f32` for KittenTTS2) | `s3gen` | Mono speech |
| `s3` | CosyVoice3 GGUF | `speech_tokenizer` | Mono speech |
| `wav2vec2` | ControlFoley GGUF | `mert` | Uses the published MERT configuration with graph retention enabled |
| `musicgen_style` | ControlFoley GGUF | `mert` | `--aux-prefix musicgen_style` |
| `vocos` | VoxMel-TTS, ZipVoice or SoulX-Singer GGUF | `vocos` | Use `--checkpoint` for the ZipVoice path constructor or `--soulx` for 128-bin mel and untrimmed output |
| `clap` | ControlFoley GGUF | `clap` | Uses batches two and three for C and D because waveform length is padded to a fixed graph size |
| `zipformer_asr` | Kroko Community or XL Offline GGUF | — | `--audio` with multiple chunks for streaming or varying frame counts for offline |
| `zipformer_kws` | Sherpa KWS Zipformer GGUF | — | `--audio resources/wakeword/sherpa/en_0.wav` exercises cross-chunk history |

Use `--prefix` where listed. For audio inputs, pass `--audio` with a mono speech recording such as `assets/resources/b.wav`. MERT expects
24 kHz audio; the tests use up to four seconds for A and six seconds for D.

Run each registration on CPU and each target GPU, sequentially. Every run
executes the common sequence and automatically adds the backend-specific checks.
A single backend run does not cover the full suite.

- CPU interrupts input B halfway through the callback count measured on A.
  CLAP also interrupts the first frontend node. The test requires the expected
  graph error and checks that retrying A on the same runtime matches fresh execution.
- GPU runs four create/run/destroy cycles using the same caller
  execution context. Each cycle checks two outputs. Alternate cycles release
  the graphs explicitly before destruction where supported. A final fresh runtime verifies
  the context still produces the expected output. Every cycle must reclaim memory
  and return to or below both the warmed baseline and its own starting usage.
  Device counters include other processes and backend caches. A drop alone
  cannot establish that every allocation was freed.

## Model-backed registrations

The same executable includes these entries when their model is linked.
They load weights and configuration through the model adapter and invoke the
framework runtime directly. No prefix is needed.

| Component | Linked model | Inputs and additional checks |
|---|---|---|
| `piper_tts` | `piper_tts` | Lessac medium GGUF, stochastic duration, cache release and retry |
| `inflect_v2` | `inflect_v2` | Inflect Micro v2 GGUF, deterministic duration, cache release and retry |
| `vibevoice` | `vibevoice` | VibeVoice 1.5B GGUF and mono 24 kHz speech (`assets/resources/a.wav`). Checks encoder-only loading, independent offline encoder release, decoder recreation and interleaved acoustic and semantic streams across graph release. |
| `fsq` | `neutts` | Generated valid codes, raw decoder head |
| `modernbert` | `irodori_tts` | ModernBERT checkpoint, generated tokens, mask refill, invalid inputs and weight ownership |
| `semantic_dac_vae` | `irodori_tts` | At least four seconds of mono audio at the codec rate, chunk transitions, callbacks and separate graph and weight release |
| `dac_voxcpm1`, `dac_voxcpm2`, `dac_mira_tts` | `voxcpm1`, `voxcpm2`, `mira_tts` respectively | Model package, generated latents, tiled vs full waveform, causal stream reset and reprepare |
| `wav_vae` | `longcat_audiodit2` | Mono audio at the checkpoint rate, retained and inactive-buffer policies, decoder-first execution |
| `mimi` | `pocket_tts_small` | Prompt encoding, generated latents, streaming reset, history saturation, interleaved offline decode and tail partitions |

Run cases sequentially. Keep checkpoints, dumps and outputs outside the test directory.
