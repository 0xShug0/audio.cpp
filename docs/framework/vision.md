# Vision helpers and runtimes

## Purpose and boundary

Shared vision code covers media operations, graph-building modules and architecture runtimes. Model conditioning, temporal generation and task routing remain local. The directory structure does not change the existing `io`, `video` or module namespaces.

## Public API

Headers and sources mirror `framework/vision/{media,modules,runtimes}`.

- [Image operations](../../include/engine/framework/vision/media/image.h): owned RGB images, views and resize plans.
- [Video input](../../include/engine/framework/vision/media/video.h): native RGB frames and timestamps.
- [LivePortraitRuntime](../../include/engine/framework/vision/runtimes/liveportrait_runtime.h): appearance extraction, motion, warping and frame rendering.
- [Vision headers](../../include/engine/framework/vision): packing, tiling, face modules and architecture runtimes.

Wan VAE modules are graph builders; Wan execution remains model-local.

## Integration example

This selects the half-pixel, double-arithmetic bilinear contract explicitly. Choose dimensions and normalization from the model, not from this example.

```cpp
#include "engine/framework/vision/media/image.h"

std::vector<float> resize_image(const engine::video::RgbImage & image,
    int64_t width, int64_t height) {
    engine::video::BilinearRgbResizePlan plan(image.width, image.height,
        {0, 0, image.width, image.height}, width, height);
    return plan.planar_rgb(image.view(), [](double value) { return value / 255.0; });
}
```

## Ownership and lifecycle

`RgbImage` owns bytes; its view borrows them. `RgbVideoFrame` carries shared ownership of padded RGB storage. Copy that owner to retain a callback frame. `read_video_rgb()` invokes callbacks in presentation order on the calling thread; bounded prefetch controls queued frames. Retain architecture runtimes in the session, including their graphs and weights. For LivePortrait, the `ExecutionContext` outlives the runtime. Use `set_source()` to retain appearance/keypoints on the backend, then `render_frame()` for driving keypoints; serialize calls. The component methods support independent reference validation; model-local audio-to-motion generation remains outside this runtime.

## Data and mathematical contracts

Respect per-row stride: only width × 3 bytes are RGB pixels. Native video preserves presentation timestamps. LivePortrait RGB inputs are planar [0,1]; appearance features are C,D,H,W and warped/decoded features are C,H,W. Spectral normalization must already be folded during weight conversion. Bilinear double arithmetic and Pillow-compatible fixed-point bilinear use different rounding and crop order. Packing conversion callables preserve model normalization/clipping order. Tile blending endpoints are numerical contracts, not cosmetic choices.

## Configuration and backends

Native video input uses in-process FFmpeg 6+ shared libraries; it does not launch a binary. Browser builds reject native video input. LatentSync retains its separate model-local executable decoder. LivePortrait configuration controls weight storage and execution choices, including cuDNN where supported; compile availability and model-selected execution are separate requirements.

## Errors and limitations

Loading an entire video's frames retains memory proportional to duration. Prefer the callback reader when the consumer can process incrementally. This does not itself make a temporal model streamable. Do not replace model-specific frame selection/resizing with a superficially similar helper without checking stream selection, timestamps and arithmetic.

## Callers and validation

[FlashHead](../../src/models/soulx_flashhead), [LiveAvatar](../../src/community_models/liveavatar), [ControlFoley](../../src/models/controlfoley) and [LatentSync](../../src/community_models/latentsync) demonstrate different integrations. [Video-processing tests](../../tests/unittests/test_video_processing.cpp) check image/tile/packing math. Validate independent resize references and actual video decode separately; successful packing does not establish model output quality.
