ampixa-talkinghead
Copyright 2026 Ampixa

This product is a modified derivative of Ditto (antgroup/ditto-talkinghead,
https://github.com/antgroup/ditto-talkinghead), licensed under the Apache
License, Version 2.0 (see LICENSE).

Changes made: the audio-feature, motion and rendering models were distilled
and compressed (smaller student networks, fp16 / int8 weight storage, a
channel-pruned real-time renderer trained with a lip-sync loss); the face crop
uses MediaPipe only; new runtime (Python API, Core ML and TensorRT backends,
child-process compositing). Weights are distributed separately.

Third-party components
----------------------

LivePortrait (https://github.com/KwaiVGI/LivePortrait), MIT License.
Used for the appearance / motion extractors, warping network, SPADE decoder,
stitching network and crop utilities (ampixa_talkinghead/nets/*,
ampixa_talkinghead/ops/crop.py) and for the weights they load.

    Copyright (c) 2024 Kuaishou Visual Generation and Interaction Center

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

S2G-MDDiffusion (https://github.com/thuhcsi/S2G-MDDiffusion), MIT License.
Used for the motion-diffusion network code (ampixa_talkinghead/nets/lmdm/*).

    Copyright (c) 2024 Xu He

The MIT permission notice above applies.

rotary-embedding-torch (https://github.com/lucidrains/rotary-embedding-torch), MIT License.
Used in the motion-diffusion network (ampixa_talkinghead/nets/lmdm/rotary_embedding_torch.py).

    Copyright (c) 2021 Phil Wang

The MIT permission notice above applies.

ConvNeXt-V2 (https://github.com/facebookresearch/ConvNeXt-V2), MIT License for code.
The motion-extractor architecture (ampixa_talkinghead/nets/convnextv2.py) is adapted from it via LivePortrait.
No ConvNeXt-V2 ImageNet weights (CC-BY-NC 4.0) are distributed; the motion-extractor weights are LivePortrait's.

    Copyright (c) Meta Platforms, Inc. and affiliates.

The MIT permission notice above applies.

MediaPipe (https://github.com/google-ai-edge/mediapipe), Apache License 2.0.
The face landmarker model (face_landmarker.task, shipped with the weights) and
the mediapipe Python package are used for the face crop and eye state.
