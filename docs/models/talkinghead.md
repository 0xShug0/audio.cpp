# TalkingHead

> [!WARNING]
> If SOXR is unavailable, a built-in resampler is used. Output may differ from the SOXR path.

[Ampixa TalkingHead](https://github.com/Ampixa/talkinghead) is a distilled Ditto
pipeline that animates a portrait from speech. The audio encoder and motion
student feed a LivePortrait-style renderer. The original driving audio is
used when encoding the resulting frames; this model does not generate speech.

The port is experimental. Complete generation has been checked on CUDA, Vulkan
and CPU. Controlled audio, motion, portrait and renderer comparisons use upstream
Python boundary tensors; request reuse and portrait replacement are also checked.

```bash
audiocpp_cli --family talkinghead --task gen --backend cuda \
  --model models/TalkingHead-GGUF/talkinghead-realtime-f32.gguf \
  --audio speech.wav --request-option reference_image_file=portrait.jpg \
  --out-dir output --log
```

For long driving audio, add `--mode streaming`. The complete audio is supplied
upfront, but video frames are delivered one at a time through the framework's
streaming event API. Audio features use fixed-size contextual windows; motion
keeps its overlapping state and releases consumed rows. Generated RGB frames
are not accumulated in the session. This removes the duration-dependent neural
workspace and output-frame storage of offline mode without restarting motion at
chunk boundaries. The input audio, source-video frames and optional automatic
gesture analysis still use host memory proportional to their input lengths.
This is streaming **output**, not live audio input, and has no fixed output-duration
cap. Consumers must encode or discard each frame rather than retain every event.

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

| Request option | Default | Meaning |
|---|---|---|
| `reference_image_file` | unset | Source portrait; provide this or a reference video. |
| `reference_video_file` | unset | Source video instead of a still portrait. |
| `seed` | 1 | Motion noise seed. The native framework RNG is deterministic within a backend, but differs from upstream NumPy's RNG. |
| `emotion` | checkpoint | `angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, `surprise` or `contempt`. |
| `head_motion` | 1 for images, 0 for videos | Pose strength relative to the source. |
| `gestures` | unset | `auto` for prosody gestures, or a JSON list with `t`, `type`, optional `dur` and `amp` fields. |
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

The real-time package uses a reduced-resolution warp and pruned decoder. The
full package uses the larger decoder and a full-resolution distilled warp.
Renderer variants are selected by the package configuration, not by changing
backend behavior globally. Learned graphs and weights are session-owned.

For the existing cuDNN renderer on CUDA, use the F16 package and add:

```bash
--session-option 'talkinghead.exec_plan={"renderer":{"impl":"cudnn"}}'
```

This explicitly requires cuDNN; it does not silently fall back. CPU and Vulkan
use the default GGML renderer. On an RTX 5090, one 8.52-second request through
the CUDA F16/cuDNN server took 2.30 seconds cold and 1.80 seconds warm, with
1,348 MiB sampled peak process VRAM. The same F16 clip took 5.33 seconds on
Vulkan. A shorter 2-second CPU check took 73.73 seconds on a Ryzen 7900X with
eight threads. These are individual validation runs, not a statistical benchmark.
Session times exclude output delivery. HTTP output delivery can be substantially
slower because the response encodes every RGB frame in JSON; CLI output is binary.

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

Portrait detection and eye landmarks run on CPU, matching upstream MediaPipe.
The source-motion extractor preserves upstream CPU FP16 arithmetic, including
its historical LayerNorm overflow, on the selected backend. This is separate from renderer precision;
component tests retain both the native upstream outputs and an isolated F32
reference. Motion sampling uses a different RNG. Matching a seed alone therefore
does not establish frame-by-frame parity. Automatic gesture timing follows the
upstream prosody rules; randomized gesture types and amplitudes also use the
native deterministic RNG.

Code and checkpoints are distributed upstream under Apache-2.0, with the
third-party notices in the upstream [NOTICE](https://github.com/Ampixa/talkinghead/blob/main/NOTICE).
Retain the LivePortrait, MediaPipe and other notices when redistributing packages.
