# Magenta RealTime 3

Magenta RealTime 3 generates musical accompaniment from an input recording or a
live audio stream, steered by an optional text or audio style and target role.
The `gen` route supports offline and streaming modes. Input audio is the track
to accompany; it is not the MusicCoCa style reference used by Magenta RealTime 2.
Output is 48 kHz stereo audio in 40 ms frames.

The self-contained Base F16 and Q8_0 packages are expected under
[Magenta-RealTime-3-GGUF](https://huggingface.co/audio-cpp/Magenta-RealTime-3-GGUF).
Each package embeds the generator, SpectroStream encoder and decoder, MusicCoCa
weights, tokenizer, configuration and spec. Production inference uses native
GGML graphs and does not require ONNX, TensorFlow Lite, Python, JAX or MLX.

## Quick Start

Accompany a recording with a bass part:

```bash
build/debug/bin/audiocpp_cli --model Magenta-RealTime-3-GGUF/magenta-rt3-base-f16.gguf \
  --family magenta_realtime_3 --task gen --backend cuda --threads 8 \
  --audio song.wav --text "disco funk" --request-option target_role=bass \
  --out accompaniment.wav --log
```

Add `--mode streaming` to emit accompaniment as input chunks are consumed.
For masked-input generation, omit `--audio` and set
`--request-option duration_sec=10`. Duration is determined by the input track
when audio is supplied; an explicit `duration_sec` with audio is rejected.
Use `magenta-rt3-base-q8_0.gguf` for the Q8_0 package.

An absent style prompt masks MusicCoCa style conditioning. Use
`--voice-ref style.wav` for an audio style reference, or supply
`TaskRequest.voice.speaker.audio` through the session API. Audio style takes
precedence over text, and `use_mapper` applies only to text style. The reference
remains separate from `--audio` / `TaskRequest.audio_input`, the track being
accompanied.

## Model

| Field | Value |
|---|---|
| Family | `magenta_realtime_3` |
| Tasks | `music` (`gen` route) |
| Modes | `offline`, `streaming` |
| Languages | `auto` |
| Default package | `magenta_realtime_3_base_f16` |
| Input | Mono or stereo audio; optional text or audio style |
| Output | 48 kHz stereo accompaniment |
| Input RVQ levels | 8 |
| Output RVQ levels | 12 |

## Request Options (use with `--request-option`)

| Option | Type / values | Default | Description |
|---|---|---|---|
| `duration_sec` | float, at least 0.04 | 10 | Masked-input generation duration only, rounded up to whole 40 ms frames. |
| `temperature` | float, at least 0 | 1 | Sampling temperature; zero selects greedy decoding. |
| `top_k` | int, 0 to 1024 | 30 | Sampling candidate limit; zero keeps all codes. |
| `seed` | int, 0 to 4294967295 | 0 | Sampling and text mapper seed. |
| `guidance_scale` | float, -1 to 4 | 1.4 | Style guidance, discretized in steps of 0.2. |
| `audio_guidance_scale` | float, 0 to 2 | 0.6 | Input audio guidance, discretized in steps of 0.1. |
| `role_guidance_scale` | float, -1 to 4 | 3.6 | Role guidance, discretized in steps of 0.2. |
| `target_role` | enum | `masked` | `masked`, `bass`, `drums`, `other`, `bass+drums`, `bass+other`, `drums+other`, `bass+drums+other`. |
| `style_rvq_levels` | int, 0 to 12 | 6 | Style RVQ levels to retain; later levels are masked. Set 12 to retain all. |
| `use_mapper` | bool | true | Map text style embeddings into the audio embedding space. |

## Session Options (use with `--session-option`)

| Option | Values | Default | Description |
|---|---|---|---|
| `magenta_realtime_3.weight_type` | `native`, `f32`, `f16`, `bf16`, `q8_0`, `q4_k` | `native` | Transformer weight storage, parsed by the framework TensorStorageType parser. |

There are no model-specific load options.

## Streaming lifecycle and state

Prepare a session with `build_preparation_request(request)`. For live input,
include audio format metadata in the preparation and request, with no retained
recording. The policy advertises `AudioChunks` and `PullEvents` for audio input,
with a preferred chunk duration of 40 ms. Call `start_stream(request)`, submit
chunks through `process_audio_chunk`, consume each returned audio event, then
call `finish_stream`. The framework application dispatcher performs this sequence
for streamed recordings and live `AudioChunkStream` sources.

For masked-input streaming, prepare without an audio input contract. The policy
then advertises input `None`; `next_stream_event` produces one frame per call
until the requested duration is exhausted, followed by `finish_stream`.
Drain these events before finishing; finalizing with masked frames still pending
is an error.

The 48 kHz stereo path goes directly to the codec. Mono is duplicated to stereo;
other positive sample rates use a pair of stateful framework
`StreamingSoxrResampler` instances. Input rate and channel count must remain
constant until reset or finish. Invalid rates, unsupported channel counts,
non-finite samples and incomplete interleaved sample groups are errors.

Chunks may contain any number of complete interleaved sample groups. The codec
carries incomplete 1920-sample frames into later calls. Finalization flushes
resampler output but does not synthesize extra codec frames: any final partial
codec frame is discarded, matching the upstream waveform API. The first encoded
frame is priming and is discarded, so N complete input frames normally produce
max(N-1, 0) output frames at 48 kHz. The session does not pad the end to recover
this encoder delay.

Returned live events own their output audio. The session retains the generated
waveform and returns it from `finish_stream`, following the streaming session
convention used by CLI `--out`. Retained output uses host RAM proportional to the
generated duration. Input PCM and codec state remain bounded. `finish_stream`
also signals the final event through the installed sink, including any resampler
tail audio. The tail is included exactly once in the complete final waveform.
Install a sink with `set_stream_event_sink` to receive the final event. Consume
ordinary returned events once; the session does not also send them to the sink.

Reset discards pending PCM, resamplers and stream state. A new request resets the
sampler and codec. MusicCoCa, accompaniment and codec graph runtimes remain owned
by the session and are reused across requests. A second start while a stream is
active is an error. Finish can be called once; reset permits explicit cancellation.
Runtime logging includes `session.ttfa_ms`, `audio.duration_sec` and
`session.wall_ms`.

## Browser WebGPU

Use the [WASM64 browser build](../build/webgpu.md#wasm64-for-larger-models)
with `magenta_realtime_3` selected in `AUDIOCPP_MODELS`. Both F16 and Q8_0
packages exceed 2 GiB and use the browser example's read-only WORKERFS mount.
Select the GGUF in the example and use `--model /model.gguf --backend webgpu`.
For accompaniment, select an input WAV and pass `--audio /input.wav`; add
`--mode streaming` for chunk-based processing. For text-guided generation,
omit `--audio` and pass `--text` and `--request-option duration_sec=20`.

## Timing and upstream references

The official waveform path in
`reference/magenta-realtime/magenta_rt/mlx/system.py` (`_encode_stream`) discards
encoder priming and documents a one-frame encoder delay. The official live
example in `examples/hello_a2a/HelloA2aProcessor.h` documents the trained
anticipation of eight frames, a six-frame content lead after encoder and decoder
lookahead, and a five-frame live budget after frame collection. These describe
content alignment and physical playback budgeting; this session does not insert
an eight-frame delay or perform device calibration. It emits each generated
frame as soon as its input codes are available.

See the upstream [model card](https://github.com/magenta/magenta-realtime/blob/main/MODEL-MRT3.md)
and [audio-to-audio guide](https://github.com/magenta/magenta-realtime/blob/main/docs/audio_to_audio.md).
The local reference source is authoritative for this integration. Runtime
completion and lifecycle checks do not establish upstream numerical parity or
real-time performance; those require separate validation.

## License

The official MRT3 model card declares the weights under **CC-BY-4.0** and the
code under **Apache-2.0**. Retain attribution and the upstream usage terms when
redistributing converted weights. See the
[official model card](https://github.com/magenta/magenta-realtime/blob/main/MODEL-MRT3.md)
and the [model license summary](../model_licenses.md).
