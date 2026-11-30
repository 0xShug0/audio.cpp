# Streaming audio

## Purpose and boundary

`StreamingAudioController<Scalar>` turns generated frames into decoder windows and emitted audio. `StreamingTtsSessionBase` manages a synchronous text-driven streaming session. Text/audio chunkers split inputs; output assembly joins buffers. These operations do not make an offline-only model causal or enable incremental input automatically.

## Public API

| Interface | Input/output boundary |
|---|---|
| `StreamingAudioController<Scalar>::begin/push/finish/reset` | Generated frames → decoder windows → emitted and accumulated audio |
| `StreamingTtsSessionBase::generate_stream` | Synchronous text request → event callbacks and final task result |
| `StreamingAsrSessionBase` hooks | Incoming audio → committed/revisable transcript updates |
| `split_text_chunks(text,budget,mode)` | Text → UTF-8 codepoint-budgeted segments |
| `plan_audio_chunks(input_samples,spec)` | Sample count → explicit copy/padding spans |
| `plan_vad_audio_chunks`, `plan_quiet_energy_audio_chunks`, `plan_silence_audio_chunks` | Activity/energy → source spans |
| `overlap_add_planar_chunk`, `normalize_overlap_added_planar` | Windowed processed chunks → normalized full output |
| `append_chunk_word_timestamps`, `append_chunk_speech_metadata` | Chunk-local metadata → retained source-time regions |

See [shared helpers](shared_helpers.md#text-and-audio-chunking) for exact parameter units and usage. A text chunk boundary, an audio analysis window and a publication event are three different concepts.

- [Controller and window contract](../../include/engine/framework/runtime/streaming_audio.h)
- [TTS session base](../../include/engine/framework/runtime/streaming_tts_session.h)
- [ASR session base](../../include/engine/framework/runtime/streaming_asr_session.h)
- [Text chunking](../../include/engine/framework/text/chunking.h)
- [Audio chunking](../../include/engine/framework/audio/chunking.h)

Keep input segmentation, decoder context and emitted event sizing separate.

## Integration example

A model supplies its cached decoder callback. It must return only new audio, excluding the window's context and graph padding.

```cpp
#include "engine/framework/runtime/streaming_audio.h"

engine::runtime::AudioBuffer emit_frames(
    engine::runtime::StreamingAudioController<int32_t> & controller,
    engine::runtime::StreamingAudioConfig config,
    engine::runtime::StreamingAudioController<int32_t>::Decode decode,
    engine::runtime::StreamEventCallback sink,
    const std::vector<int32_t> & frames) {
    controller.begin(config, std::move(decode), std::move(sink));
    controller.push(frames);
    return controller.finish();
}
```

In a real AR loop, call `push()` as frames become available rather than waiting for the complete sequence.

## Ownership and lifecycle

Store the controller and decoder in the session. `begin()` initializes request state and optionally resets the decoder without dropping its graphs. `finish()` flushes remaining frames, optionally drains a decoder tail, returns concatenated emitted audio and releases callbacks. `reset()` abandons request state. Decode/publish exceptions propagate and reset controller state; generation failures outside the controller require model cleanup.

The TTS base owns the sink and final result. Implement `generate_stream()` and `reset_stream_state()`; reset clears request state, not weights or graph caches. Sink registration survives reset and can be cleared explicitly. Calls are synchronous; this base rejects incoming audio chunks.

## Data and mathematical contracts

Input is complete frame-major data with `frame_width` scalars per frame. A borrowed decoder window is valid only during the callback and contains left context, new frames and right context. `first_frame` excludes reference frames. Return only newly generated samples. A full chunk may be emitted before end-of-input is known, so mandatory tail work belongs in `drain_decoder`, not only a `final` branch.

## Configuration and backends

`Grow` emits 1,2,4,… generated frames capped by `frames_per_chunk`; `Fixed` starts at that chunk size. Left/right context is separate and can delay first audio. The last chunk may be shorter. Controller input buffering is bounded, but the accumulated final waveform grows with output duration. Chunk size changes event counts and TTFA; preserve model defaults during refactoring.

## Errors and limitations

The controller owns neither worker threads nor cancellation, weights, loading or graph caches. Text chunking can change prosody and speaker continuity. Output append does not automatically trim silence or crossfade unrelated windows. Streaming input and streaming output are different capabilities.

`StreamingAsrSessionBase` is available for incremental recognition. Its hooks are `begin_stream`, `consume_audio`, `complete_stream` and `reset_stream_state`. Publication separates committed text (`publish_transcript`/`append_transcript`) from revisable hypotheses (`publish_hypothesis`). It owns accumulation and event collection, not encoder commitment policy or decoder context. Verify adoption in current model code rather than assuming every ASR family uses this base.

## Callers and validation

[M5-TTS](../../src/models/m5_tts/session.cpp) demonstrates the controller/base boundary. [Controller tests](../../tests/unittests/test_streaming_audio.cpp) and [ASR base tests](../../tests/unittests/test_streaming_asr_session.cpp) cover distinct contracts. End-to-end tests must actually produce multiple chunks and compare event counts, text-bearing events, first-audio timing, final concatenation, tails and repeated-request behavior against the intended baseline.
