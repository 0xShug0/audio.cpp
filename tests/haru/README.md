# Haru audio component parity

The manual probe compares the native audio head and both audio projections with
the official Haru implementation. The probe reads real checkpoint tensors and
uses fixed hidden states and noise or codec latents. The audio head and
projections are tested separately.

Use [Haru at `69442f20`](https://github.com/higurashi-ai/Haru/tree/69442f20726c72d72c43e8ed09328dfe2aec1772)
and a local checkpoint directory containing `config.json` and the original
Safetensors weights. Reference checkpoints are
[Haru-4B at `8d6e83bc`](https://huggingface.co/higurashi-ai/Haru-4B/tree/8d6e83bcd3701a76fc27a764965665da1df7da78)
and [Haru-122B Preview NVFP4 at `f3a93aa3`](https://huggingface.co/higurashi-ai/Haru-122B-A10B-Preview-NVFP4/tree/f3a93aa31f8619e6978a17a4826302dae448c252).
Use the Haru project's uv environment with PyTorch, NumPy and Safetensors.
The `--haru-source` argument points to the directory containing the `haru`
Python package.

```text
cmake -S . -B build/haru-cpu -DAUDIOCPP_MODEL_SET=custom -DAUDIOCPP_MODELS=haru -DENGINE_BUILD_MODEL_TESTS=ON -DENGINE_ENABLE_CUDA=OFF
cmake --build build/haru-cpu --config Release --target haru_meanflow_parity
uv run --no-project --python HARU_PYTHON python tests/haru/generate_reference.py --haru-source HARU_SOURCE --checkpoint CHECKPOINT --output HEAD_CASES
haru_meanflow_parity HEAD_CASES/head.safetensors HEAD_CASES/reference.txt
uv run --no-project --python HARU_PYTHON python tests/haru/generate_reference.py --haru-source HARU_SOURCE --checkpoint CHECKPOINT --output PROJECTION_CASES --projections
haru_meanflow_parity PROJECTION_CASES/projections.safetensors PROJECTION_CASES/projections.txt --projections
```

Tested speech.cpp packages were
[`Haru-4B-Q4_K.gguf` at `fc026182`](https://huggingface.co/sakasegawa/Haru-4B-GGUF/blob/fc026182f7bbfaa0400b2d44358a5e9e327b957f/Haru-4B-Q4_K.gguf)
and
[`Haru-122B-A10B-Preview-IQ2_S-IQ4_XS.gguf` at `4df278f5`](https://huggingface.co/sakasegawa/Haru-122B-A10B-Preview-GGUF/blob/4df278f5797684705e4ec0b392c5c4a50df7cd/Haru-122B-A10B-Preview-IQ2_S-IQ4_XS.gguf).
Generate the oracle from the same GGUF and pass the matching checkpoint's
configuration directory as `--checkpoint`. Use `--f32` to run the native
graph with float32 weights and arithmetic.

```text
uv run --no-project --python HARU_PYTHON --with gguf==0.19.0 python tests/haru/generate_reference.py --haru-source HARU_SOURCE --checkpoint CHECKPOINT --gguf HARU_GGUF --output GGUF_CASES
haru_meanflow_parity HARU_GGUF GGUF_CASES/reference.txt
haru_meanflow_parity HARU_GGUF GGUF_CASES/reference.txt --f32
uv run --no-project --python HARU_PYTHON --with gguf==0.19.0 python tests/haru/generate_reference.py --haru-source HARU_SOURCE --checkpoint CHECKPOINT --gguf HARU_GGUF --output GGUF_PROJECTION_CASES --projections
haru_meanflow_parity HARU_GGUF GGUF_PROJECTION_CASES/projections.txt --projections
```

The probe prints maximum absolute and relative L2 errors for each comparison.
The PyTorch oracle uses float32 arithmetic. The native probe applies a
separate tolerance to reduced-precision matrix multiplication. Use ignored
directories for the generated references and extracted weights.

The same probe opens a development GGUF made by the audio.cpp Haru converter.
For Q8_0 and Q4_K packages, generate the oracle from the original Safetensors
checkpoint. Both profiles preserve the head and projector tensors.

```text
haru_meanflow_parity NATIVE_HARU_GGUF HEAD_CASES/reference.txt --f32
haru_meanflow_parity NATIVE_HARU_GGUF PROJECTION_CASES/projections.txt --projections --f32
```

For a 122B package, generate both oracles from the exact checkpoint variant
used by the converter. The IQ and ModelOpt variants each ship their own audio
tensors. These probes cover the audio head and projections. Dialogue needs
the text backbone, the streaming codec and the conversation runtime.

## Haru-4B backbone parity

Build `haru_backbone_parity` with the same options as the audio probes. Generate
an oracle from the exact native GGUF under test using the pinned Haru source
and its CPU PyTorch environment. The oracle dequantizes the package's own
weights to FP32 and uses the staged original tokenizer. Give each output
fixture a fresh path.

```text
cmake --build build/haru-cpu --config Release --target haru_backbone_parity
uv run --no-project --python HARU_PYTHON --with gguf==0.19.0 python tests/haru/generate_backbone_reference.py --haru-source HARU_SOURCE --checkpoint CHECKPOINT --gguf NATIVE_HARU_GGUF --output BACKBONE_ORACLE.json
haru_backbone_parity NATIVE_HARU_GGUF BACKBONE_ORACLE.json --f32
haru_backbone_parity NATIVE_HARU_GGUF BACKBONE_ORACLE.json
```

The test composes token and both projected audio embeddings, prefills two
prompts, resets one session and alternates the incremental steps. It compares
hidden states, FP32 PAD/EOP scores and the final text logits. `--f32` checks
implementation parity with the same weights. A run with native storage also
includes the backend's reduced-precision matrix math. The additional
`--f32-projectors`, `--f32-backbone` and `--f16-backbone` modes can help locate
differences. The probe feeds fixed inputs through both implementations and
measures numerical parity. Free-running dialogue quality requires a separate
listening test.

## Codec and routed expert checks

```text
uv run --no-project --python HARU_PYTHON python tests/haru/generate_reference.py --haru-source HARU_SOURCE --checkpoint HARU_4B --output CODEC_CASES --codec
haru_codec_parity NATIVE_HARU_4B_GGUF CODEC_CASES/codec.json
uv run --no-project --python HARU_PYTHON --with gguf==0.19.0 python tests/haru/generate_iq_ffn_reference.py OFFICIAL_IQ_SHARD_1 OFFICIAL_IQ_SHARD_2 IQ_FFN_CASES.json
haru_iq_ffn_parity NATIVE_HARU_122B_IQ_GGUF IQ_FFN_CASES.json
```

The codec test alternates two streaming states, checks a boundary impulse
and tests padding on the last partial input. It decodes sampled latents
from the matching reference encoder. The routed expert test compares
layer zero with separately decoded official weights. The oracle selects the
experts using the biased router logits and applies softmax to the selected
unbiased logits before adding the shared expert. Add `--cuda` to exercise
the CUDA execution of either probe.

```text
haru_conversation_probe NATIVE_HARU_GGUF INPUT.wav REFERENCE.wav OUTPUT.wav FRAMES --cuda
```

The conversation probe interleaves two seeded sessions and opens a fresh
one on the same loaded model. It writes audio and reports cold load time,
prompt time, warm frame timings and device memory.

```text
uv run --no-project python tests/haru/legacy_live_probe.py AUDIOCPP_SERVER NATIVE_HARU_GGUF SERVER_LOG --backend cuda --response-timeout 900
```

The live probe opens a frame-zero-only request to time cold startup,
then checks frame zero before upload, a fragmented input frame, normal
upload EOF, a frame limit before EOF, and reuse after a client
disconnect on the resident model. Use a fresh log path and add
`--parallel-jobs` to repeat against the experimental parallel server.
