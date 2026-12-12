# Haru audio component parity

The manual probe compares the native audio head and both audio projections with
the official Haru implementation. The probe reads real checkpoint tensors and
uses fixed hidden states and noise or codec latents. The audio head and
projections are tested separately.

Use [Haru at `69442f20`](https://github.com/higurashi-ai/Haru/tree/69442f20726c72d72c43e8ed09328dfe2aec1772)
and a local checkpoint directory containing `config.json` and the original
Safetensors weights. Reference checkpoints are
[Haru-4B at `8d6e83bc`](https://huggingface.co/higurashi-ai/Haru-4B/tree/8d6e83bcd3701a76fc27a764965665da1df7da78)
and [Haru-122B Preview IQ at `97aac210`](https://huggingface.co/higurashi-ai/Haru-122B-A10B-Preview-GGUF/tree/97aac210069b78574ab89e7be5c2f31525f4274b).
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

The probe prints maximum absolute and relative L2 errors for each comparison.
The PyTorch oracle uses float32 arithmetic. The native probe applies a
separate tolerance to reduced-precision matrix multiplication. Use ignored
directories for the generated references and extracted weights.

The same probe opens a GGUF made with the [Haru converter](../../docs/community_models/haru.md).
For Q8_0 and Q4_K packages, generate the oracle from the original Safetensors
checkpoint. Both profiles preserve the head and projector tensors.

```text
haru_meanflow_parity NATIVE_HARU_GGUF HEAD_CASES/reference.txt --f32
haru_meanflow_parity NATIVE_HARU_GGUF PROJECTION_CASES/projections.txt --projections --f32
```

For 122B IQ, point `--checkpoint` at the official snapshot root. Add
`--tensor-file IQ_AUDIO_SAFETENSORS --tensor-file CODEC_SAFETENSORS` to
the head and projector reference commands. Use the IQ variant's audio file
and the shared `codec.safetensors`. These probes cover the head and
projections. The codec and backbone checks are separate.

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
includes the backend's reduced-precision matrix math. The probe feeds fixed
inputs through both implementations and measures numerical parity.
Free-running dialogue quality requires a separate listening test.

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
haru_conversation_probe NATIVE_HARU_GGUF INPUT_A.wav INPUT_B.wav REFERENCE.wav 6
```

The probe compares each of two seeded conversations with its own solo run,
using different input recordings on the same loaded model. The two inputs
must differ within the tested frames and produce distinguishable solo runs.
Add `--cuda` when using a CUDA-enabled build.

```text
uv run --no-project python tests/haru/legacy_live_probe.py AUDIOCPP_SERVER NATIVE_HARU_GGUF SERVER_LOG --backend cuda --response-timeout 900
```

The live probe checks cold startup, frame zero before upload, a fragmented
input frame, surplus input after the frame cap, the resampler flush at
upload EOF, and reuse after a disconnect. Use a fresh log path.
