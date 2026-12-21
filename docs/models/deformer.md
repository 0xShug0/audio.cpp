# DeFormer

`deformer` ports Meta FAIR's [DeFormer](https://github.com/facebookresearch/DeFormer) ("Latent-Based Music Source Separation Beyond Four Stems", [arXiv:2612.27220](https://arxiv.org/abs/2612.27220)). It separates a stereo music mixture into twelve instrument-family stems, in this order:

`drums`, `bass`, `vocals`, `piano`, `ac_guitar`, `e_guitar`, `wind`, `pitched_perc`, `keys`, `sitar`, `sfx`, `strings`

The network encodes a 4-second window with a band-split convolutional encoder, splits the latent into one stream per stem with axial joint attention ("De-Mix"), and decodes every stem with one shared decoder. Upstream reference: [facebookresearch/DeFormer at 5adac7a](https://github.com/facebookresearch/DeFormer/tree/5adac7a).

| Package | Checkpoint | Parameters | De-Mix layers × width |
|---|---|---|---|
| `deformer_m_f32` (default), `deformer_m_f16`, `deformer_m_bf16` | `deformer_m.pt` | 152.5M | 12 × 768 |
| `deformer_s_f32`, `deformer_s_f16`, `deformer_s_bf16` | `deformer_s.pt` | 46.0M | 6 × 512 |

### Choosing a package

- **F32** is the default and the reference for comparing output with upstream CPU inference.
- **F16** is recommended on HIP, Vulkan and Metal. On the Radeon 8060S, F16 execution was faster and closer to upstream CPU FP32 than BF16. Vulkan and Metal already convert BF16 projections to F16 at load time. Starting from the F16 package avoids rounding the weights to BF16 first.
- **BF16** is recommended on CUDA when speed and VRAM are the priority. On the RTX 5090 it was faster and used less memory than F16. Choose F16 for closer agreement with upstream CPU FP32 at the same package size.

Upstream also publishes the two paper checkpoints (`deformer_paper.pt`, `deformer_paper_adv.pt`) with three down-sampling levels; this port implements the two-level M and S release configuration and rejects other layouts at conversion and load time.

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
| `--request-option audio_chunk_overlap_sec=<sec>` | `2.0` | Overlap between consecutive 4-second windows. The default is upstream's `overlap=0.5`. `0` runs adjacent windows and halves the work; window seams are then merged without a crossfade. |
| `--session-option deformer.weight_type` | `native` | Uses each projection and merge tensor’s stored precision, with BF16 mapped to F16 on Vulkan and Metal. Override with `f32`, `f16` or `bf16`. |

The F16 and BF16 packages store linear projections and convolutions implemented as projections across the encoder, De-Mix and decoder. Merge and depthwise convolutions, normalization, embeddings and biases stay F32. Expanding a BF16 package to F32 cannot restore the original checkpoint precision.


Whole songs follow upstream's `Separator`: windows start every `4 - overlap` seconds, the last window is flush with the end, inputs shorter than 4 seconds are zero-padded, and the window outputs are weighted by a Hann window floored at 0.01 and divided by the realized weight sum.

## Conversion

```bash
hf download facebook/DeFormer deformer_m.pt deformer_s.pt --local-dir models/DeFormer
python tools/gguf/deformer_convert.py --checkpoint models/DeFormer/deformer_m.pt \
  --output models/DeFormer-GGUF/deformer-m-f32.gguf --audiocpp-gguf build/debug/bin/audiocpp_gguf
python tools/gguf/deformer_convert.py --checkpoint models/DeFormer/deformer_s.pt \
  --output models/DeFormer-GGUF/deformer-s-f32.gguf --audiocpp-gguf build/debug/bin/audiocpp_gguf
```

For F16 or BF16, add `--type f16` or `--type bf16` and match the filename suffix to the precision (for example, `deformer-m-f16.gguf`). The converter defaults to F32 and verifies each stored tensor byte for byte against its target precision. Weight repacking for the matmul layouts happens at load time.

## Implementation notes

- The STFT (4096-point, hop 1024, rectangular window, normalized) and iSTFT run on the host with the framework DSP; everything between them runs as one prepared graph per window, built once per session.
- Activations are channel-last. The graph is built from framework modules: every projection, including the tap-stacked band and time convolutions, is a `LinearModule`; norms use `LayerNormModule` and `RMSNormModule`; GELU, SiLU and sigmoid use the activation modules; the 3x3 merge convolution is a `Conv2dModule` (channels-last); attention is `ScaledDotProductAttentionModule`. Weights are bound once at load into `LinearWeights`, `NormWeights` and `Conv2dWeights` with the `modules::binding` helpers.
- Kept model-local: upstream's single-group GroupNorm over (channels, time) of each frequency row is a `LayerNormModule` over that flattened row plus the per-channel affine (`GroupNormModule` expects channel-first activations); the k=3 depthwise time convolution is three broadcast multiply-adds; the transposed band convolutions are matmuls followed by an interleave and the upstream centred trim (the framework has no 2D transposed convolution); the band and gated-layer convolutions stay tap-stacked projections, because `Conv2dModule`'s channels-last path transposes to channel-first and back on CUDA and Vulkan.
- Upstream's two-axis FIS-RoPE (flat position, in-stream position) maps onto GGML's vision RoPE by permuting the Q/K channels inside each head at load time. Attention scores and the QK RMS norm are invariant to that permutation.
- Attention uses flash attention. On GPU backends K/V are cast to F16 first, which is what the GPU kernels compute with anyway.
- With F32 weights on Metal and Vulkan, the encoder and decoder projections keep F32 inputs (`metal_f32_activation_lowering`, `vulkan_f32_activation_lowering`) and the merge convolution uses Metal's F32 per-tap path; only the De-Mix bottleneck uses the default F16-input path. The full-resolution fusion attention is sensitive to F16 inputs (25 dB worst-stem SNR against PyTorch instead of 47 dB on Metal). F32 CUDA matmuls use TF32, which bounds CUDA parity at about 25 dB worst-stem SNR on near-silent stems (see the validation results).
- On Apple GPUs with the Metal tensor API (M5 and later), flash attention runs a tensor-API kernel that computes Q·Kᵀ and P·V with `matmul2d`; DeFormer's KV lengths (2088 and 2232) are not multiples of its 64-value chunk, so the last chunk is read from the padded copy that the existing kernel already uses. The tensor matmul also applies a following bias add, and a GELU or residual add after it, before storing its result tile, and K and V are cast to F16 before the head permute.
- CUDA and HIP enable bias + GELU_ERF fusion and block 16-bit De-Mix MLP projections. RMSNorm + scale + vision RoPE fusion runs on CUDA and wave32 HIP devices. De-Mix attention requests 128×128 tiles on supported CUDA devices.
- For F32, F16 and BF16 projections, CUDA, HIP and Vulkan fold the preceding LayerNorm scale and shift into the QKV and first MLP projection weights and biases at load time. For native BF16 packages on Vulkan, folding happens before conversion to F16. This adds one-time initialization work and changes floating-point rounding.
- The De-Mix MLP hidden activation reaches 3.2 GB for S and 4.8 GB for M. Metal preserves the batch dimensions to avoid oversized 2D matrix multiplications. Vulkan splits these projections into row blocks below 2 GiB to stay within its storage-buffer range.

## Validation

See [tests/deformer/README.md](../../tests/deformer/README.md) for the parity commands and results.

## Limitations

- Only the fixed 4-second window exists; the model bakes the latent grid into its rotary ids, so there is no streaming mode.
- A window needs 5.5–6.2 GB (S) or 8.2–10.5 GB (M) of graph workspace depending on the backend, in addition to the weights (0.17 GB for S, 0.57 GB for M). Upstream PyTorch peaks at about 30 GB of VRAM for DeFormer-M on the same song.
- Attention over the twelve stem streams dominates a window. Setting `audio_chunk_overlap_sec=0` roughly halves the number of windows for long songs and disables crossfading.
