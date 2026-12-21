# TalkingHead

> [!WARNING]
> Offline resampling falls back to a built-in resampler if SOXR is unavailable. Live resampling requires SOXR; native mono/stereo 16 kHz input does not.

[Ampixa TalkingHead](https://github.com/Ampixa/talkinghead) is a distilled Ditto
pipeline that animates a portrait from speech. The audio encoder and motion
student feed a LivePortrait-style renderer. The original driving audio is
used when encoding the resulting frames; this model does not generate speech.

The port is experimental. Complete generation has been checked on CUDA, Vulkan
and CPU. Controlled audio, motion, portrait and renderer comparisons use upstream
Python boundary tensors; request reuse and portrait replacement are also checked.

## Quick Start

```bash
audiocpp_cli --family talkinghead --task gen --backend cuda \
  --model models/TalkingHead-GGUF/talkinghead-realtime-f32.gguf \
  --audio speech.wav --request-option reference_image_file=portrait.jpg \
  --out-dir output --log
```

## Streaming

For long driving audio, add `--mode streaming`. The framework feeds the input
as audio chunks and receives RGB frames while input is still arriving. The model
retains only contextual audio, overlapping motion and an end-of-clip tail rather
than the entire recording or generated video. Native 16 kHz samples pass through;
other rates use the framework's stateful SOXR resampler, flushed once at EOF.
The sample rate and channel count must stay fixed within one stream.

The first motion window needs about 3.9 seconds of audio, including encoder
lookahead. A short recording is flushed when input ends. The retained tail keeps
blinks and expression fades consistent with complete-audio generation; a long
`fade_out_duration_sec` increases buffering. `gestures=auto` needs whole-recording
statistics and is supported in offline mode only. Scripted gestures are supported
with live input. Source-video frames remain cached, and clients that retain every
output frame will still consume memory proportional to output duration.

The CLI demonstrates chunked processing of a file. For a live producer, use the
existing C++ streaming interface; the request at stream start contains the portrait
and controls, not the future audio:

```cpp
stream->set_stream_event_sink([](const runtime::StreamEvent & event) {
    // Consume or encode event.output_artifacts here, without retaining the full video.
});
stream->start_stream(request);
while (auto chunk = source.read()) {
    stream->process_audio_chunk(*chunk); // Interleaved float audio; e.g. 100 ms chunks.
}
stream->finish_stream(); // Flush resampler, final motion window and retained frames.
```

## Video Output

The result contains 25-fps RGB video artifacts. The CLI writes raw RGB24 frames
as `talkinghead_video_000000.rgb`, etc., and logs the output dimensions. The C++
session and HTTP response include width, height and frame-rate metadata.
Applications can pass these frames to their video encoder. Use a frontal portrait with a
closed mouth. A source video can be supplied through `reference_video_file`;
that route retains source head motion by default and remains experimental in
upstream. Video input requires FFmpeg 6+ shared libraries through the framework
decoder; still-image input does not need FFmpeg.

For example, if the logged dimensions are `962x1280`, encode the raw frames
with the original driving audio using:

```bash
ffmpeg -f image2 -c:v rawvideo -pixel_format rgb24 -video_size 962x1280 \
  -framerate 25 -i output/talkinghead_video_%06d.rgb -i speech.wav \
  -c:v libx264 -pix_fmt yuv420p -c:a aac -shortest video.mp4
```

Replace the dimensions with the logged size. Without paste-back, frames are
always `512x512`. Encoding is performed by the application or this external
command, not by launching a process from the model runtime.

## Request Options (use with `--request-option`)

| Request option | Default | Meaning |
|---|---|---|
| `reference_image_file` | unset | Source portrait; provide this or a reference video. |
| `reference_video_file` | unset | Source video instead of a still portrait. |
| `seed` | 1 | Motion noise seed. The native framework RNG is deterministic within a backend, but differs from upstream NumPy's RNG. |
| `emotion` | checkpoint | `angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, `surprise` or `contempt`. |
| `head_motion` | 1 for images, 0 for videos | Pose strength relative to the source. |
| `gestures` | unset | `auto` for offline prosody gestures, or a JSON list with `t`, `type`, optional `dur` and `amp` fields. |
| `conditioning` | `checkpoint` | Released conditioning template, or `source` for the portrait's shape and eye attributes. |
| `relative_motion` | true | Apply driving motion relative to its first frame. |
| `drive_eyes` | true for images, false for videos | Animate blinks and gaze. |
| `crop_mode` | `auto` | `auto` detects/crops the face; `aligned` accepts an already aligned portrait. |
| `paste_back` | true | Composite generated face pixels onto the original source. |
| `fade_in_duration_sec` | 0 | Expression fade-in duration. |
| `fade_out_duration_sec` | 0 | Expression fade-out duration; pose continues moving. |

The complete option schema is [talkinghead.json](../../model_specs/talkinghead.json).

Scripted gestures use seconds and degrees, with the upstream types `nod`,
`double_nod`, `shake`, `tilt`, `look_left`, `look_right` and `look_up`. For example:

```bash
--request-option 'gestures=[{"t":0.5,"type":"nod","dur":0.8,"amp":8}]'
```

## Session Options (use with `--session-option`)

| Option | Default | Meaning |
|---|---|---|
| `talkinghead.renderer_implicit_gemm` | `true` | Use implicit GEMM for eligible 2D and 3D convolutions in the CUDA GGML renderer. Requires F16 convolution weights. |
| `talkinghead.exec_plan` | `{}` | Set `renderer.impl` to `ggml`, `cudnn` (CUDA) or `ane` (Apple Silicon). |

The real-time package uses a reduced-resolution warp and pruned decoder. The
full package uses the larger decoder and a full-resolution distilled warp.
Renderer variants are selected by the package configuration, not by changing
backend behavior globally. Learned graphs and weights are session-owned.

The CUDA GGML renderer uses implicit GEMM by default for eligible Conv2D and
stride-one, same-padded 3×3×3 and 7×7×7 Conv3D layers with F16 weights.
Set `--session-option talkinghead.renderer_implicit_gemm=false` to disable both.
This option does not change renderer selection.

CUDA automatically uses the cuDNN renderer when the build enables both
`GGML_CUDA_CUDNN_CONV2D` and `GGML_CUDA_CUDNN_CONV3D`. This selects F16
renderer weights and activations. To explicitly require it, use:

```bash
--session-option 'talkinghead.exec_plan={"renderer":{"impl":"cudnn"}}'
```

This explicitly requires cuDNN; it does not silently fall back. CPU and Vulkan
use the GGML renderer. Explicit `renderer.impl=ggml` overrides automatic cuDNN
selection. On an RTX 5090, one 8.52-second request through
the CUDA F16/cuDNN server took 2.30 seconds cold and 1.80 seconds warm, with
1,348 MiB sampled peak process VRAM. The same F16 clip took 5.33 seconds on
Vulkan. A shorter 2-second CPU check took 73.73 seconds on a Ryzen 7900X with
eight threads. These are individual validation runs, not a statistical benchmark.
Session times exclude output delivery. HTTP output delivery can be substantially
slower because the response encodes every RGB frame in JSON; CLI output is binary.

On Apple Silicon macOS, a Metal session defaults to the ANE renderer when
`ENGINE_ENABLE_ANE` is enabled (the default). Fixed-shape F16 hourglass and decoder
graphs are compiled through the framework ANE engine at session creation.
Model-local Metal shaders handle occlusion prediction, sampling and warping;
stitching uses CPU BLAS. Shader source lives in `ane/warp.metal` and is embedded
at build time. Audio, motion students and source appearance extraction keep
their existing GGML implementation. Frames are
processed individually, including during streaming.

To use the original GGML renderer, including on hardware where the private ANE
compiler or runtime fails, select:

```bash
--session-option 'talkinghead.exec_plan={"renderer":{"impl":"ggml"}}'
```

To select ANE, use `{"renderer":{"impl":"ane"}}` instead.
If ANE initialization or rendering fails, the renderer logs a warning, restores
the current source in GGML and retries the operation before delivering a frame.
That session then stays on GGML. ANE is attempted only when both
`ENGINE_ENABLE_ANE` and `ENGINE_ENABLE_METAL` are enabled; disabling either retains
the original GGML default. An explicit ANE selection in a build without this
renderer also uses GGML with a warning.
The ANE path uses F16 neural computation, so pixel-level differences from GGML are
expected. Other backends retain their existing defaults.

## Conversion

To convert an upstream checkout and downloaded checkpoint directory:

```bash
python tools/gguf/talkinghead_convert.py \
  --upstream reference/TalkingHead --source /path/to/checkpoints \
  --variant realtime --precision f32 \
  --staging /path/to/native/talkinghead-realtime-f32 \
  --output /path/to/TalkingHead-GGUF/talkinghead-realtime-f32.gguf \
  --log conversion.log
```

Use `--variant full` for the full renderer and `--precision f16` for reduced
weight storage. The converter pins the upstream source revision and preserves
normalization parameters in F32. The `common`, `realtime` and `full` checkpoint
subdirectories retain their upstream structure.

## Implementation Notes

Portrait detection and eye landmarks run on CPU, matching upstream MediaPipe.
The source-motion extractor preserves upstream CPU FP16 arithmetic, including
its historical LayerNorm overflow, on the selected backend. This is separate from renderer precision;
component tests retain both the native upstream outputs and an isolated F32
reference. Motion sampling uses a different RNG. Matching a seed alone therefore
does not establish frame-by-frame parity. Automatic gesture timing follows the
upstream prosody rules; randomized gesture types and amplitudes also use the
native deterministic RNG.

## License

Code and checkpoints are distributed upstream under Apache-2.0, with the
third-party notices in the upstream [NOTICE](https://github.com/Ampixa/talkinghead/blob/main/NOTICE).
Retain the LivePortrait, MediaPipe and other notices when redistributing packages.
