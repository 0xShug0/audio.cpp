# GroovaMusic Producer

[GroovaMusic](https://huggingface.co/inclusionAI/GroovaMusic) generates 48 kHz stereo audio from a style description and structured lyrics. The released [Producer](https://github.com/inclusionAI/GroovaMusic) supports optional ABC score planning. Supply the prompt and lyrics directly. The multimodal Composer is outside this checkpoint.

The [GroovaMusic academic research license](https://huggingface.co/inclusionAI/GroovaMusic/blob/main/LICENSE.txt) restricts the weights to non-commercial academic research.

## Download

Choose one [GroovaMusic GGUF](https://huggingface.co/audio-cpp/GroovaMusic-GGUF). Q8_0 is the default. Use F16 for higher precision or Q4_K for lower memory use.

```bash
hf download audio-cpp/GroovaMusic-GGUF groovamusic-q8_0.gguf LICENSE.txt --local-dir models
```

## Convert from upstream (optional)

Build the CLI and GGUF converter with GroovaMusic enabled. Conversion requires Python, PyTorch and safetensors. Keep the original snapshot directory layout.

```bash
hf download inclusionAI/GroovaMusic --local-dir models/GroovaMusic
python tools/gguf/groovamusic_convert.py --source models/GroovaMusic \
  --type q8_0 --output models/groovamusic-q8_0.gguf --log
```

Use `--type f16` or `--type q4_k` with a matching output filename for the other variants. Each GGUF contains the Producer, tokenizer, configuration and MsVAE decoder. All packages keep waveform synthesis weights in F32. The original snapshot is unnecessary for inference.

## Generate

```bash
build/debug/bin/audiocpp_cli --task gen --family groovamusic \
  --model models/groovamusic-q8_0.gguf --backend cuda --threads 8 \
  --lyrics '[instrumental]' --request-option 'style=instrumental, brushed drums with glass percussion' \
  --request-option max_patches=80 --seed 42 --out track.wav --log
```

Pass original lyrics with section labels such as `[verse]` and `[chorus]` for vocals. Add `--mode streaming` for incremental stereo output.

| Request option | Default | Meaning |
| --- | --- | --- |
| `style`, `lyrics` | Required style, optional lyrics | Lyrics default to the text input. |
| `seed` | 42 | Sampling seed. |
| `min_patches`, `max_patches` | 10, 2500 | The stop predictor can end a track after the minimum patch index. Each patch represents 160 ms. |
| `cot` | off | Set to `full` to generate an ABC plan. |
| `abc_max_tokens`, `abc_temperature`, `abc_top_p` | 3000, 0.8, 0.95 | Plan budget and sampling controls. Zero temperature selects greedy decoding. |
| `num_inference_steps`, `guidance_scale` | 40, 1.5 | Per-patch Euler steps and guidance strength. |
| `use_cfg_zero_star` | true | Skip initial updates and rescale the unconditional prediction. |
| `apg_switch_ratio` | 0.5 | Fraction of steps using CFG before projected guidance. |
| `apg_eta`, `apg_momentum`, `apg_norm_threshold` | 0, −0.5, 0 | Parallel guidance component, momentum and clipping threshold. Zero threshold disables clipping. |

Allow room for the final chorus and outro. For example, `--request-option max_patches=1250` allows up to 200 seconds. Generation stops at the cap even if lyrics remain. Prompt tokens, special markers, the requested ABC budget and the patch budget must fit in 9,000 positions.

## Streaming and memory

Streaming publishes stereo PCM while the Producer continues generating. The final result contains the concatenated audio. The CLI collects it into a WAV. To receive smaller initial packets, use the following request options with `--mode streaming`.

| Request option | Default | Meaning |
| --- | --- | --- |
| `stream_frames_per_event` | 250 | Maximum new latent frames per packet, capped by the decoder tile size. Each frame is 40 ms. |
| `stream_chunk_policy` | fixed | `fixed` uses the requested size. `grow` starts at one frame and doubles to the limit. |

With default right context, the first fixed packet requires 300 frames of generation. Grow needs 51 frames, rounded up to a complete four-frame patch. Smaller packets increase the work spent decoding overlapping context. The last packet can be shorter. Both modes run synchronously.

| Session option | Default | Meaning |
| --- | --- | --- |
| `groovamusic.llm_weight_type` | native | Base and residual LM projections, token embeddings and optional ABC head. Accepts `native`, `f32`, `f16`, `bf16`, `q8_0`, `q4_0`, `q4_k`. The backend must support embedding lookup in the selected format. Lower precision can affect lyric accuracy. |
| `groovamusic.dit_weight_type` | native | Flow estimator projections. Accepts `native`, `f32`, `f16`, `q8_0`. |
| `groovamusic.vae_weight_type` | native | MsVAE convolution weights. Accepts `native`, `f32`, `f16`. |
| `groovamusic.kv_cache_alignment` | Automatic | Round the base, residual and planning cache capacities up to this token multiple within the model context. CUDA, HIP and Vulkan use 256, Metal uses 64 and other backends use 1. Set 1 for exact capacity. |
| `groovamusic.attention` | auto | Use backend attention selection. Explicit choices are `flash` and `eager`. |
| `groovamusic.vae_tile_frames` | 250 | Maximum new frames per decoder window. Smaller tiles reduce the GPU workspace. |
| `groovamusic.vae_tile_overlap_frames` | 50 | Context on each side of a window. Reducing overlap can introduce audible seams. |
| `groovamusic.exec_plan` | `{}` | The VAE shares the Producer backend by default. Use `--session-option 'groovamusic.exec_plan={"vae":{"backend":"cpu"}}'` to move its weights and workspace to CPU. |

Each weight option independently preserves the package storage when omitted. For example, use `--session-option groovamusic.llm_weight_type=q4_k` with an F16 package to reduce LM memory while keeping the flow estimator in F16 and the VAE in F32. Converting quantized weights to a wider type cannot recover lost precision.

The ABC projection loads on first use and stays resident until session destruction. The two F16 KV caches use 36 KiB per reserved position combined. VAE input is bounded by tile size plus left and right context. The collected 48 kHz stereo F32 waveform uses about 22 MiB of host memory per minute. A fixed seed does not guarantee identical music across precisions or backends.
