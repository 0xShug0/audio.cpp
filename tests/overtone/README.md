# Overtone validation

Use the checkpoints from [mrfakename/overtone](https://huggingface.co/mrfakename/overtone):

```bash
hf download mrfakename/overtone overtone-base.safetensors overtone-base.json \
  overtone-small.safetensors overtone-small.json --local-dir models/overtone
```

Model-specific tests are built with `ENGINE_BUILD_MODEL_TESTS=ON` when `overtone`
is among the linked models. `overtone_domain_test` needs no checkpoint and runs
under ctest: config parsing, the spectral round trip and the prior envelope.

## Parity with the Python reference

Reference tensors are not stored in this repository. `make_fixtures.py` writes
them from the overtone release package on a fixed synthetic signal that the C++
tests rebuild bit for bit, so no audio file is involved. The fixtures also carry
the exact prior noise each chunk drew; the C++ test injects it, so parity does
not depend on RNG stream compatibility across frameworks. Keep the output
directory outside the repository:

```bash
pip install safetensors numpy torch
git clone https://github.com/fakerybakery/overtone.git /tmp/overtone
git -C /tmp/overtone checkout 61fa5b7  # the pinned reference revision
python tests/overtone/make_fixtures.py \
  --model-dir models/overtone --variant base --overtone-repo /tmp/overtone \
  --output-dir /path/to/fixtures

build/debug/bin/test_overtone_reference \
  --model models/overtone --variant base --fixtures /path/to/fixtures --backend cpu
```

The test compares single-window Euler, multi-window overlap-add and midpoint
runs. Limits are 2e-3 on the largest sample difference and 2e-4 on the mean.
Pass `--variant small` with fixtures generated from the small checkpoint, and
`--gguf <file.gguf>` to load a converted GGUF instead of the safetensors
(its FP16 storage runs at the wider 8e-3/8e-4 limits).

## GGUF

```bash
python tools/gguf/overtone_convert.py \
  --source models/overtone/overtone-base.safetensors \
  --config models/overtone/overtone-base.json \
  --output models/overtone-gguf/overtone-base-f32.gguf
```

The converter embeds the model spec and the release config JSON as metadata.

`cli_cases.json` supplies batch and request-reuse cases for the existing CLI
path runner.