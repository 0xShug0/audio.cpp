# DeFormer attribution

The `deformer` family is a C++/GGML reimplementation of DeFormer by Meta FAIR,
following the official code at revision
`5adac7a7b51dab825457565a207fcfaae3d838cd`:
https://github.com/facebookresearch/DeFormer

Copyright (c) Meta Platforms, Inc. and affiliates.

The upstream code and the released weights (https://huggingface.co/facebook/DeFormer)
are licensed under the Creative Commons Attribution-NonCommercial 4.0 International
license (CC BY-NC 4.0): https://creativecommons.org/licenses/by-nc/4.0/

Changes from upstream: the model is re-expressed as a GGML graph (convolutions as
matmuls, rotary embeddings through GGML's multi-section RoPE with permuted Q/K
channels), the STFT and overlap-add use audio.cpp's DSP helpers, and the converter
repackages the checkpoint as GGUF without changing any tensor values. Separation
quality claims belong to the upstream release; this port is checked only for
numerical agreement with it.

Use of the weights, and of this port to the extent it is an adaptation of the
upstream code, is limited to non-commercial purposes.

Paper: Latent-Based Music Source Separation Beyond Four Stems, arXiv:2612.27220.
