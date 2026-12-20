# DeFormer

`deformer` ports Meta FAIR's [DeFormer](https://github.com/facebookresearch/DeFormer) ("Latent-Based Music Source Separation Beyond Four Stems", [arXiv:2612.27220](https://arxiv.org/abs/2612.27220)). It separates a stereo music mixture into twelve instrument-family stems, in this order:

`drums`, `bass`, `vocals`, `piano`, `ac_guitar`, `e_guitar`, `wind`, `pitched_perc`, `keys`, `sitar`, `sfx`, `strings`

The network encodes a 4-second window with a band-split convolutional encoder, splits the latent into one stream per stem with axial joint attention ("De-Mix"), and decodes every stem with one shared decoder. Upstream reference: [facebookresearch/DeFormer at 5adac7a](https://github.com/facebookresearch/DeFormer/tree/5adac7a).

| Package | Checkpoint | Parameters | De-Mix layers × width |
|---|---|---|---|
| `deformer_m_f32` (default) | `deformer_m.pt` | 152.5M | 12 × 768 |
| `deformer_s_f32` | `deformer_s.pt` | 46.0M | 6 × 512 |

Both packages are self-contained F32 GGUFs with the model spec embedded. Upstream also publishes the two paper checkpoints (`deformer_paper.pt`, `deformer_paper_adv.pt`) with three down-sampling levels; this port implements the two-level M and S release configuration and rejects other layouts at conversion and load time.

## License

The code and the weights are CC-BY-NC-4.0: research and other non-commercial use only. The weights are gated on [Hugging Face](https://huggingface.co/facebook/DeFormer); accept the terms there before downloading. See [model licenses](../model_licenses.md).

## Run

Input may be mono or stereo at any sample rate. Mono is duplicated to stereo (the model was trained on stereo), other rates are resampled to 44.1 kHz with the torchaudio-compatible sinc resampler, and each stem is resampled back, so the outputs match the input's rate and length. Outputs are stereo.

```bash
build/debug/bin/audiocpp_cli --task sep --family deformer \
  --model models/DeFormer-GGUF/deformer-m-f32.gguf \
  --backend metal --audio song.wav --out-dir stems --log
```

The output directory gets one WAV per stem, named as above. Add `--out-format float32` to keep the full precision (the default is 16-bit PCM).

### Options

| Option | Default | Effect |
|---|---|---|
| `--option audio_chunk_overlap_sec=<sec>` | `2.0` | Overlap between consecutive 4-second windows. The default is upstream's `overlap=0.5`. `0` runs adjacent windows and halves the work; window seams are then merged without a crossfade. |
| `--session-option deformer.weight_type=f16` | `f32` | Stores projection and convolution matrices as F16. Norms, embeddings and biases stay F32. |

Whole songs follow upstream's `Separator`: windows start every `4 - overlap` seconds, the last window is flush with the end, inputs shorter than 4 seconds are zero-padded, and the window outputs are weighted by a Hann window floored at 0.01 and divided by the realized weight sum.

## Conversion

```bash
hf download facebook/DeFormer deformer_m.pt deformer_s.pt --local-dir models/DeFormer
python tools/gguf/deformer_convert.py --checkpoint models/DeFormer/deformer_m.pt \
  --output models/DeFormer-GGUF/deformer-m-f32.gguf --audiocpp-gguf build/debug/bin/audiocpp_gguf
python tools/gguf/deformer_convert.py --checkpoint models/DeFormer/deformer_s.pt \
  --output models/DeFormer-GGUF/deformer-s-f32.gguf --audiocpp-gguf build/debug/bin/audiocpp_gguf
```

The converter checks the configuration, stores every tensor unchanged and verifies the GGUF byte for byte. Weight repacking for the matmul layouts happens at load time.

## Implementation notes

- The STFT (4096-point, hop 1024, rectangular window, normalized) and iSTFT run on the host with the framework DSP; everything between them runs as one prepared graph per window, built once per session.
- Activations are channel-last. The graph is built from framework modules: every projection, including the tap-stacked band and time convolutions, is a `LinearModule`; norms use `LayerNormModule` and `RMSNormModule`; GELU, SiLU and sigmoid use the activation modules; the 3x3 merge convolution is a `Conv2dModule` (channels-last); attention is `ScaledDotProductAttentionModule`. Weights are bound once at load into `LinearWeights`, `NormWeights` and `Conv2dWeights` with the `modules::binding` helpers.
- Kept model-local: upstream's single-group GroupNorm over (channels, time) of each frequency row is a `LayerNormModule` over that flattened row plus the per-channel affine (`GroupNormModule` expects channel-first activations); the k=3 depthwise time convolution is three broadcast multiply-adds; the transposed band convolutions are matmuls followed by an interleave and the upstream centred trim (the framework has no 2D transposed convolution); the band and gated-layer convolutions stay tap-stacked projections, because `Conv2dModule`'s channels-last path transposes to channel-first and back on CUDA and Vulkan.
- Upstream's two-axis FIS-RoPE (flat position, in-stream position) maps onto GGML's vision RoPE by permuting the Q/K channels inside each head at load time. Attention scores and the QK RMS norm are invariant to that permutation.
- Attention uses flash attention. On GPU backends K/V are cast to F16 first, which is what the GPU kernels compute with anyway.
- On Metal and Vulkan, the encoder and decoder projections keep F32 inputs (`metal_f32_activation_lowering`, `vulkan_f32_activation_lowering`) and the merge convolution uses Metal's F32 per-tap path; only the De-Mix bottleneck uses the default F16-input path. The full-resolution fusion attention is sensitive to F16 inputs (25 dB worst-stem SNR against PyTorch instead of 47 dB on Metal). CUDA matmuls use TF32, which bounds CUDA parity at about 25 dB worst-stem SNR on near-silent stems (see the validation results).
- The De-Mix MLP hidden activation is the largest tensor of the graph (3.2 GB for S, 4.8 GB for M). It is kept as a plain matrix so GELU runs in place. On Metal, a 2D matmul with an operand of 2 GiB or more returned NaN, and Vulkan rejects buffers above its 4 GiB storage range, so on those two backends projections over the De-Mix activations are split by rows into operands below 2 GiB and the MLP runs per row block.

## Validation

See [tests/deformer/README.md](../../tests/deformer/README.md) for the parity commands and results.

## Limitations

- Only the fixed 4-second window exists; the model bakes the latent grid into its rotary ids, so there is no streaming mode.
- A window needs 5.5–6.2 GB (S) or 8.2–10.5 GB (M) of graph workspace depending on the backend, in addition to the weights (0.17 GB for S, 0.57 GB for M). Upstream PyTorch peaks at about 30 GB of VRAM for DeFormer-M on the same song.
- Attention over the twelve stem streams dominates a window. DeFormer-M runs a whole song at the default overlap in about 1.4× real time on an H100 (CUDA) and an estimated 11× real time on an M5 Max (Metal, 22 s per window); DeFormer-S is 3–4× faster, and `audio_chunk_overlap_sec=0` halves the number of windows. Measurements are in [tests/deformer/README.md](../../tests/deformer/README.md).
