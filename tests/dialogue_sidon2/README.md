# DialogueSidon2 validation

Install the upstream dependencies in a Python environment with CUDA PyTorch,
Transformers, Lightning, descript-audio-codec, safetensors and SoundFile.
Use the upstream `sarulab-speech/Sidon` repository and the version 1 release from
`sarulab-speech/DialogueSidon2`. The official demo input is
`LDC2026S02_mono.wav` in `sarulab-speech/DialogueSidon2-demo`.
Keep downloaded weights and recordings outside the tracked test directory.

## Official inference comparison

```bash
python tests/dialogue_sidon2/reference.py \
  --upstream reference/DialogueSidon2 --model /path/to/DialogueSidon2 \
  --audio /path/to/conversation.wav --output build/logs/dialogue-sidon2/python \
  --save-boundaries --log
```

The runner calls upstream `separate` unchanged, saves both speaker WAVs and
records request wall time, RTF and CUDA allocator memory. Boundary capture is
outside the timed requests. Omit `--save-boundaries` for performance runs alone;
use `--capture-only` to collect boundaries without repeating timed requests.

## Frontend, component and lifecycle comparison

Build with `ENGINE_BUILD_MODEL_TESTS=ON` and `dialogue_sidon2` selected:

```bash
cmake --build build/debug --target dialogue_sidon2_lifecycle -j8
build/debug/bin/dialogue_sidon2_lifecycle \
  --model /path/to/DialogueSidon2-GGUF/dialogue-sidon2-f16.gguf \
  --reference build/logs/dialogue-sidon2/python/frontend.safetensors \
  --backend cuda --log \
  --log-file build/logs/dialogue-sidon2/lifecycle.log
```

The recording must contain at least four seconds. The test compares valid frame
counts and filter-bank features against Python, reports encoder agreement using
the exact reference frontend input, and reports readout/decoder agreement using
the exact reference hidden states. It compares a retained session against fresh
sessions for A, repeated A, same-shape B, restored A, longer C and restored A.
Both speaker waveforms must match their fresh-session controls exactly. On CUDA,
the indexed and shifted relative-bias layouts must also produce identical complete
encoder outputs at 1, 65 and the full reference frame count.

Long-form integration
must additionally compare `separate` on audio longer than the configured window,
including the speaker permutation and overlap crossfade.
