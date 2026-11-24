# DITTO

[DITTO](https://github.com/antgroup/ditto-talkinghead) animates a source portrait from speech. The standalone pipeline uses HuBERT audio features, the released LMDM motion diffusion model, eye conditioning, motion composition and LivePortrait rendering. It does not require TalkLikeYou weights or its lip-motion model.

The integration is experimental. The official Python implementation is the reference for conversion and validation.

## Inputs and output

Provide speech audio and either `reference_image_file` or `reference_video_file`. Video sources use FFmpeg shared libraries (`libavformat`, `libavcodec`, `libavutil` and `libswscale`) in-process; no FFmpeg executable is launched. Source videos cycle forward and backward when the driving audio is longer. Output artifacts contain RGB24 frames at 25 FPS; the input audio can be muxed into the resulting video.

Audio is mixed to mono and resampled to 16 kHz with the shared libsoxr HQ frontend, matching Python's librosa frontend.

> [!WARNING]
> If libsoxr is unavailable, the shared sinc fallback emits a warning and may introduce numerical drift from Python.

```bash
build/debug/bin/audiocpp_cli --family ditto \
  --model models/DITTO-GGUF/ditto-f32.gguf \
  --task gen --backend cuda --threads 8 \
  --audio speech.wav \
  --request-option reference_image_file=portrait.png \
  --out-dir outputs/ditto --log
```

The default motion sampler uses 50 DDIM steps and guidance scale 2. `conditioning=checkpoint` retains the released reference conditioning; `conditioning=source` derives it from the supplied portrait. Images drive head and facial motion; videos preserve source head motion and drive facial expression. `paste_back=false` emits the aligned 512-pixel portrait instead of compositing it into the source image.

The default renderer uses GGML. CUDA builds with cuDNN convolution support can select `--session-option 'ditto.exec_plan={"renderer":{"impl":"cudnn"}}'`. This keeps HuBERT and LMDM in F32 and selects F16 renderer weights/activations, corresponding to the official Python renderer's CUDA autocast. Controlled F32 checkpoint comparisons use the default GGML route.

Incremental audio uses the same 80-frame motion window and 10-frame overlap as offline generation. It needs roughly 3.2 seconds of input context before producing frames. Graphs and source features are cached per session. One bounded host-compositing worker overlaps the next GPU frame; callbacks remain ordered on the calling thread.

## Validation

RTX 5090, eight threads, the official 15.75-second speech example and original 1432×1432 portrait, 50 DDIM steps and guidance 2. Both paths use F32 HuBERT/LMDM and the CUDA F16 renderer. One warmup request precedes two measured requests in the same session. Timing covers speech-to-RGB generation, excluding model loading, file export and MP4 encoding. VRAM is the whole process peak, including runtime/backend allocations.

| Implementation | Warmed time | RTF | Peak VRAM |
|---|---:|---:|---:|
| Official Python | 10.35 s | 0.6569 | 5,028 MiB |
| audio.cpp, cuDNN/F16 | 9.85 s | 0.6254 | 3,114 MiB |

Controlled FP32 component checks exceed 0.99999 cosine for HuBERT, motion prediction/DDIM, appearance, motion extraction, stitching, warping and decoding. CUDA F16 renderer checks exceed 0.9999993. Eye conditioning and the host compositor have separate Python references. Source-image registration has small subpixel differences from Python's OpenCV path.

Repeated requests, long→short→long reuse, reset/reprepare and fragmented streaming passed. Offline and streamed frame payloads match exactly with duration-dependent blink scheduling disabled. A five-frame Vulkan full-pipeline request also passed.

## Conversion

Download the official [PyTorch checkpoints](https://huggingface.co/digital-avatar/ditto-talkinghead) and the official Python repository. Keep the checkpoint's `ditto_cfg` and `ditto_pytorch` directories together.

```bash
python tools/gguf/ditto_convert.py \
  --source /path/to/checkpoints \
  --upstream /path/to/ditto-talkinghead \
  --staging /path/to/normalized-ditto \
  --output /path/to/DITTO-GGUF/ditto-f32.gguf \
  --log /path/to/convert-ditto.log
```

The converter uses the official model definitions, folds inference batch normalization and packages HuBERT's immutable attention prefixes with the motion and renderer weights. Raw checkpoints and generated validation fixtures do not belong in the source repository.

## Attribution

DITTO is by Tianqi Li, Ruobing Zheng, Minghui Yang, Jingdong Chen and Ming Yang at Ant Group. Its code is licensed under Apache 2.0. The pipeline also includes LivePortrait and third-party face-analysis components; their upstream licenses and checkpoint terms apply separately.
