# DITTO

[DITTO](https://github.com/antgroup/ditto-talkinghead) animates a source portrait from speech. The standalone pipeline uses HuBERT audio features, the released LMDM motion diffusion model, eye conditioning, motion composition and LivePortrait rendering. It does not require TalkLikeYou weights or its lip-motion model.

GGUF packages are available in [audio-cpp/DITTO-GGUF](https://huggingface.co/audio-cpp/DITTO-GGUF). The official Python implementation is the reference for conversion and validation.

## Inputs and output

Provide speech audio and either `reference_image_file` or `reference_video_file`. Video sources use FFmpeg shared libraries (`libavformat`, `libavcodec`, `libavutil` and `libswscale`) in-process; no FFmpeg executable is launched. Source videos cycle forward and backward when the driving audio is longer. Output artifacts contain RGB24 frames at 25 FPS; the input audio can be muxed into the resulting video.

Audio is mixed to mono and resampled to 16 kHz with the shared libsoxr HQ frontend, matching Python's librosa frontend.

> [!WARNING]
> If libsoxr is unavailable, the shared sinc fallback emits a warning and may introduce numerical drift from Python.

## Quick Start

```bash
build/debug/bin/audiocpp_cli --family ditto \
  --model models/DITTO-GGUF/ditto-f16.gguf \
  --task gen --backend cuda --threads 8 \
  --audio speech.wav \
  --request-option reference_image_file=portrait.png \
  --out-dir outputs/ditto --log
```

Encode the RGB artifacts as an MP4 with the shared output tool:

```bash
python tools/models/video_artifacts_render.py \
  --input outputs/ditto --pattern 'ditto_video_*.json' \
  --audio speech.wav --output outputs/ditto/video.mp4
```

## Request Options (use with `--request-option`)

| Option | Default | Meaning |
|---|---|---|
| `reference_image_file` | unset | Source portrait for head motion and facial expressions. Provide this or `reference_video_file`. |
| `reference_video_file` | unset | Preserve the source video’s head motion and animate facial expressions. |
| `seed` | `0` | Motion noise seed. |
| `num_inference_steps` | `50` | DDIM denoising steps. |
| `guidance_scale` | `2.0` | Classifier-free motion guidance. |
| `emotion_id` | unset | Optional emotion override; otherwise retain checkpoint conditioning. |
| `conditioning` | `checkpoint` | Use `checkpoint` conditioning or derive it from the portrait with `source`. |
| `relative_motion` | `true` | Apply driving motion relative to the first generated frame. |
| `drive_eyes` | images on, videos off | Animate eye motion. |
| `paste_back` | `true` | Composite into the source. Set to `false` to output the aligned 512×512 crop. |
| `crop_mode` | `auto` | Use `auto` for face detection or `aligned` for a 512×512 portrait. |
| `fade_in_duration_sec` | `0` | Expression fade-in duration. |
| `fade_out_duration_sec` | `0` | Expression fade-out duration. |

## Session Options (use with `--session-option`)

| Option | Default | Meaning |
|---|---|---|
| `ditto.renderer_implicit_gemm` | `true` | Use implicit GEMM for eligible 2D and 3D convolutions in the CUDA GGML renderer. Requires F16 convolution weights. |
| `ditto.exec_plan` | `{}` | Set `renderer.impl` to `ggml`, `cudnn` (CUDA) or `ane` (Apple Silicon). |

The renderer uses GGML except for ANE-enabled Metal sessions described below. CUDA builds with cuDNN convolution support can select `--session-option 'ditto.exec_plan={"renderer":{"impl":"cudnn"}}'`. This selects F16 renderer weights/activations, corresponding to the official Python renderer's CUDA autocast; audio and motion weight precision follows the package and its component loaders. Controlled F32 checkpoint comparisons use the explicit GGML route.

The CUDA GGML renderer uses implicit GEMM by default for eligible Conv2D and
stride-one, same-padded 3×3×3 and 7×7×7 Conv3D layers with F16 weights.
Set `--session-option ditto.renderer_implicit_gemm=false` to disable both.
This option does not change renderer selection.

On Apple Silicon, an experimental DITTO-local ANE renderer is selected automatically
for Metal sessions when both `ENGINE_ENABLE_ANE` and `ENGINE_ENABLE_METAL` are enabled.
It can also be selected explicitly with
`--session-option 'ditto.exec_plan={"renderer":{"impl":"ane"}}'`. Its hourglass and decoder
use explicit ANE graphs; Metal handles sampling, deformation, occlusion and the
mask convolution. Source preparation, HuBERT and motion sampling keep their
existing implementations. Initialization or execution failures log a warning,
restore the current source and retry the operation through GGML; the session then
stays on GGML. To force the original renderer without initializing ANE, use
`--session-option 'ditto.exec_plan={"renderer":{"impl":"ggml"}}'`.
Other builds and backends default to GGML.

Incremental audio uses the same 80-frame motion window and 10-frame overlap as offline generation. It needs roughly 3.2 seconds of input context before producing frames. Graphs and source features are cached per session. One bounded host-compositing worker overlaps the next GPU frame; callbacks remain ordered on the calling thread.

## Validation

RTX 5090, eight threads, Debug build, the official 15.7546875-second speech example and original 1432×1432 portrait, 50 DDIM steps, guidance 2 and seed 2026. All packages use the explicit CUDA cuDNN/F16 renderer. One warmup precedes two measured requests in the same session; runs are sequential. Timing uses `session.wall_ms` and excludes model loading, artifact export and MP4 encoding. Peak VRAM is sampled for the whole process at 200 ms intervals.

| Package | Size | Warm RTF | Peak VRAM | Python SSIM, full / face |
|---|---:|---:|---:|---:|
| F32 control | 2.148 GiB | 0.6445 | 3,114 MiB | 0.992249 / 0.987999 |
| F16 | 1.204 GiB | 0.6505 | 3,024 MiB | 0.992095 / 0.987799 |
| Mixed Q8_0 | 0.878 GiB | 0.6516 | 3,024 MiB | 0.987622 / 0.982806 |

F32 is a validation control, not a distributed package. F16 is the default; mixed Q8 is smaller with greater numerical drift. The roughly 1% timing differences do not demonstrate a speed benefit. Both reduce measured peak VRAM by 90 MiB.

Quality compares all 394 frames with the saved official Python output, without frame alignment or selection. The fixed face crop is x=464, y=280, width=544, height=688; SSIM is measured on identically encoded videos. These are image-agreement metrics, not an independent perceptual or lip-sync assessment. Each package produced byte-identical frame artifacts across its three requests. This package comparison covers CUDA offline generation only.

Controlled FP32 component checks exceed 0.99999 cosine for HuBERT, motion prediction/DDIM, appearance, motion extraction, stitching, warping and decoding. CUDA F16 renderer checks exceed 0.9999993. Eye conditioning and the host compositor have separate Python references. Source-image registration has small subpixel differences from Python's OpenCV path.

Repeated requests, long→short→long reuse, reset/reprepare and fragmented streaming passed. Offline and streamed frame payloads match exactly with duration-dependent blink scheduling disabled. A five-frame Vulkan full-pipeline request also passed.

## Conversion

Download the official [PyTorch checkpoints](https://huggingface.co/digital-avatar/ditto-talkinghead) and the official Python repository. Keep the checkpoint's `ditto_cfg` and `ditto_pytorch` directories together.

```bash
python tools/gguf/ditto_convert.py \
  --source /path/to/checkpoints \
  --upstream /path/to/ditto-talkinghead \
  --staging /path/to/normalized-ditto \
  --precision f16 \
  --output /path/to/DITTO-GGUF/ditto-f16.gguf \
  --log /path/to/convert-ditto.log
```

Use `--precision q8_0` and an output filename of `ditto-q8_0.gguf` for the mixed Q8 package. F16 stores projection and renderer convolution weights in half precision; Q8 quantizes eligible projection weights while retaining F16 renderer convolutions. Normalization and conditioning constants retain F32. These are storage formats, not a promise that every operation executes at that precision.

The converter uses the official model definitions, folds inference batch normalization and packages HuBERT's immutable attention prefixes with the motion and renderer weights. Raw checkpoints and generated validation fixtures do not belong in the source repository.

## Attribution

DITTO is by Tianqi Li, Ruobing Zheng, Minghui Yang, Jingdong Chen and Ming Yang at Ant Group. Its code is licensed under Apache 2.0. The pipeline also includes LivePortrait and third-party face-analysis components; their upstream licenses and checkpoint terms apply separately.

The combined GGUF includes InsightFace face-detection and landmark weights, which are restricted to non-commercial research. DITTO’s Apache-2.0 code license does not override those terms. See [Model Licenses](../model_licenses.md).
