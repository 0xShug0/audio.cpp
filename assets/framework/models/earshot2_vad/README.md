# Earshot 2 VAD weights

`earshot2_vad.safetensors` holds the network weights and front-end tables of
[Earshot](https://github.com/pykeio/earshot) 2.0.0 (`src/predictor/weights.bin`
and the `src/filters.rs` Hann window, mel and sigmoid tables), unchanged, plus
the FFT twiddle factors.

Earshot is dual-licensed under MIT OR Apache-2.0; the MIT notice is in
`LICENSE-MIT`. Regenerate the file with:

```bash
python tools/gguf/earshot2_vad_weights_prepare.py \
  --output assets/framework/models/earshot2_vad/earshot2_vad.safetensors
```

See [docs/models/earshot2_vad.md](../../../../docs/models/earshot2_vad.md).