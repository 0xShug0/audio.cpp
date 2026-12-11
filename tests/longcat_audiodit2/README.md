# LongCat-AudioDiT2 reference comparison

Use the merged `dmdr/` checkpoint from
`meituan-longcat/LongCat-AudioDiT2-NAR-3.5B` and the upstream repository at
`reference/LongCat-AudioDiT2`. Run from the audio.cpp repository root with the
upstream Python dependencies installed. The validated reference uses PyTorch
2.11.0+cu128 and Transformers 4.55.0; upstream requires Transformers below 5.

Capture the official synthesis inputs and outputs in F32:

```bash
python tests/longcat_audiodit2/reference.py \
  --upstream reference/LongCat-AudioDiT2 --source /path/to/dmdr \
  --cases tests/longcat_audiodit2/cases.json \
  --output build/logs/longcat-audiodit2/python-boundaries \
  --precision f32 --vae-precision f32 --save-boundaries --log
```

Build with `ENGINE_BUILD_MODEL_TESTS=ON` and `longcat_audiodit2` enabled, then
compare the text encoder, both denoiser passes using the captured Python inputs,
and VAE decoding using the captured Python latent:

```bash
build/debug/bin/longcat_audiodit2_reference \
  --model /path/to/LongCat-AudioDiT2-NAR-3.5B-native \
  --reference build/logs/longcat-audiodit2/python-boundaries/english.safetensors \
  --text "The morning light filled the room as we prepared for a walk through the park. We stopped beside the river and watched the birds settle quietly along the bank." \
  --backend cuda --mode all --log \
  --log-file build/logs/longcat-audiodit2/reference.log
```

For timing, omit `--save-boundaries`; capture hooks copy tensors to the CPU and
are excluded from performance comparisons. The Python runner defaults to the
upstream CLI's F32 encoder/DiT and FP16 VAE. Pass `--vae-precision f32` for an
all-F32 comparison. Each case records wall time, output duration, RTF, peak VRAM
and retained VRAM. Repeated cases in the supplied JSON run in the same session.
