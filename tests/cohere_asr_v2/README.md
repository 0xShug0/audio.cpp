# Cohere Transcribe 2 checks

Use the official BF16 checkpoint and its `tests/audio` examples from
[Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
or [Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano).
No checkpoint, generated reference tensor or audio copy is stored in this directory.

## Python reference and teacher-forced comparison

The upstream Transformers implementation must be installed. Run from the repository
root, setting `MODEL` to the official checkpoint directory and `GGUF` to the matching
audio.cpp BF16 or Q8 package. The same Python reference can validate both precisions.

```bash
python tests/cohere_asr_v2/reference.py --model "$MODEL" \
  --audio "$MODEL/tests/audio/en_us-1671__row_000110.wav" \
  --output /tmp/cohere-reference.json --reference /tmp/cohere-reference.safetensors --log

cmake -S . -B build/debug -DCMAKE_BUILD_TYPE=Debug \
  -DAUDIOCPP_MODEL_SET=custom -DAUDIOCPP_MODELS=cohere_asr_v2 \
  -DENGINE_BUILD_MODEL_TESTS=ON
cmake --build build/debug --target cohere_asr_v2_reference_test --parallel 8

build/debug/bin/cohere_asr_v2_reference_test --model "$GGUF" \
  --audio "$MODEL/tests/audio/en_us-1671__row_000110.wav" \
  --other-audio "$MODEL/tests/audio/en_us-1852__row_000300.wav" \
  --reference /tmp/cohere-reference.safetensors --backend cuda --log
```

The reference runs upstream's normal processor and greedy generation. It then scores
the generated decoder sequence in one teacher-forced forward pass. C++ scores that
same complete sequence without sampling or instrumenting an AR loop, reports logit
cosine and next-token agreement, rejects nonfinite results and gross disagreement,
and checks A → A → B → A reuse with another real recording at the same input length.
B is cropped to A's length solely for the reuse check; its transcript is not scored
against A's text. BF16 arithmetic and Q8 quantization need not produce identical logits.

Normal CLI/server transcription should also be checked against the official examples,
including a recording longer than 35 seconds to exercise chunk joining. Model tests
are gated by `ENGINE_BUILD_MODEL_TESTS`; they are not checkpoint-free unit tests.
