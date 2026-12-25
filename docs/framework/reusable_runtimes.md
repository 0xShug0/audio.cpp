# Reusable encoder, conditioner and codec runtimes

## Purpose and boundary

Use a complete runtime when the architecture matches: it hides weight/graph
execution machinery, not just individual tensor operations. Models retain
prompting, task routing, generation and architecture-specific orchestration.
This guide complements the causal-decoder, DiT, MoE and vision guides.

## Public API

| Runtime | Key entry points | Matching boundary |
|---|---|---|
| [ModernBertEncoderRuntime](../../include/engine/framework/modules/text_encoders/modernbert_runtime.h) | `encode`, `release_graphs` | ModernBERT token IDs and padding mask → token-major hidden states; alternating full/local bidirectional attention |
| [T5EncoderRuntime](../../include/engine/framework/modules/text_encoders/t5_encoder_runtime.h) | `encode`, `encode_batch`, `release_graphs`, `release_weights` | T5 Base or T5Gemma text encoder, optional output projection |
| [Qwen3AudioEncoderRuntime](../../include/engine/framework/modules/speech_encoders/qwen3_audio_encoder_runtime.h) | `encode(Qwen3AudioFeatures)` | Qwen3 audio tower/projector, not arbitrary mel encoders |
| [RopeTransformerEncoderRuntime](../../include/engine/framework/modules/speech_encoders/rope_transformer_encoder_runtime.h) | `prepare`, `input`, `attention_mask`, `output`, `run`, `release_workspace` | RoPE encoder math with optional model-owned graph head |
| [S3TokenizerRuntime](../../include/engine/framework/modules/speech_encoders/s3_tokenizer_runtime.h) | `tokenize`, `release_graphs` | S3 V2/V3 speech tokens for Chatterbox, KittenTTS2 and CosyVoice3 |
| [ZipformerEncoderRuntime](../../include/engine/framework/modules/speech_encoders/zipformer_encoder_runtime.h) | `encode`, `reset`, `release_graphs` | Offline and streaming Zipformer2 speech encoders with per-stack configuration |
| [ClapAudioConditionerRuntime](../../include/engine/framework/conditioners/clap_audio_conditioner_runtime.h) | `encode_audio`, `release_runtime_graphs` | Configured CLAP audio embedding path |
| [VitsRuntime](../../include/engine/framework/modules/speech_decoders/vits_runtime.h) | `synthesize`, `cached_graph_count`, `release_runtime_graphs` | Token IDs → relative attention encoder → deterministic or stochastic duration → inverse flow → HiFi-GAN waveform |
| [VocosVocoder](../../include/engine/framework/modules/vocoders/vocos_vocoder.h) | `decode`, `cached_graph_count`, `release_runtime_graphs` | Compatible mel → spectral head → ISTFT waveform |
| [DacAutoencoderRuntime](../../include/engine/framework/codecs/dac_autoencoder_runtime.h) | `encode`, `decode`, `reset_stream`, `decode_step`, `release_encoder_graph`, `release_runtime_graphs` | DAC residual stages, optional waveform encoder, causal or centered waveform decoding, optional sample-rate conditioning and latent tiling |
| [MimiEncoderRuntime](../../include/engine/framework/codecs/mimi_codec_runtime.h) | `encode_prompt`, `encode`, `encode_streaming`, `reset_streaming`, `clear_runtime_cache` | Mono prompt → speaker conditioning, or audio → residual vector quantizer (RVQ) codes |
| [MimiDecoderRuntime](../../include/engine/framework/codecs/mimi_codec_runtime.h) | `decode_codes`, `decode`, `decode_streaming`, `reset_streaming`, `clear_runtime_cache` | Continuous denormalized frame-major latents or RVQ codes → mono audio |
| [OobleckAudioVaeRuntime](../../include/engine/framework/codecs/oobleck_audio_vae_runtime.h) | `encode_planar`, `decode_planar`, `decode`, `release_runtime_graphs` | Waveform VAE with SnakeBeta residual blocks. LongCat enables the WavVAE resampling shortcuts. |
| [VibeVoiceCodecRuntime](../../include/engine/framework/codecs/vibevoice_codec_runtime.h) | Acoustic and semantic encoding, acoustic decoding, streaming and batched streaming, graph release | VibeVoice TTS, VibeVoice ASR and Haru. ASR omits decoder weights. The session supplies the execution context and owns each stream’s convolution state. |
| [SemanticDacVaeRuntime](../../include/engine/framework/codecs/semantic_dac_vae_runtime.h) | `encode`, `decode`, `set_encode_chunking`, `set_decode_chunking`, `release_runtime_graphs` | Semantic DACVAE waveform ↔ continuous frame-major posterior-mean latents |

A common purpose does not imply compatible codebooks, padding or stream state.

## Integration example

T5's weight loader returns owning storage together with typed bindings. Keep the
runtime in the session and submit unpadded token IDs:

```cpp
#include "engine/framework/modules/text_encoders/t5_encoder_runtime.h"

std::vector<std::vector<float>> encode_prompts(
    engine::modules::T5EncoderRuntime & encoder,
    const std::vector<std::vector<int32_t>> & token_ids) {
    return encoder.encode_batch(token_ids);
}
```

For a model needing an explicit memory boundary, call `release_graphs()` after
all dependent encodings finish. Call `release_weights()` to release both graphs
and weights; the retained loader enables reload. Those are different costs.

## Ownership and lifecycle

`T5EncoderRuntimeWeights::storage` owns the tensors referenced by its encoder and
optional projection bindings. The runtime retains the loader and one compatible
shape. `RopeTransformerEncoderRuntime` instead borrows weights/context; returned
tensor bindings become invalid on shape change, release or destruction. Prepare,
write all inputs (including model-added head inputs), run, then consume outputs
before another mutation.

ModernBERT retains shared ownership of its supplied weight storage and one exact-shape
`PreparedGraph`. Sequence-length changes replace the graph; same-length calls reuse
it and rewrite token IDs, padding masks, attention masks and positions. Masked output
rows are zero. `release_graphs()` releases workspace while retaining weights.
The execution context must outlive the runtime. Tokenization, normalization and
checkpoint configuration parsing stay with the caller. To preserve a fused pipeline,
use `ModernBertEncoderModule` directly inside the caller's session-owned graph with
the same weight bindings.

S3 accepts mono audio and computes the 16 kHz log-mel features before applying
an optional token limit. The runtime binds consecutive encoder blocks from the
checkpoint and keeps one graph for the current mel length. Set the tensor prefix,
storage and architecture through `S3TokenizerConfig`. Call `release_graphs()`
to reclaim the graph and retain the weights. Reference trimming, speaker
conditioning and prompt alignment belong to the caller.

Zipformer keeps separate subsampling and encoder graphs. Pass the output of
`zipformer_fbank` to `encode`. For streaming checkpoints, advance the offset by
`chunk_shift` feature frames. Call `reset` before a new utterance to clear history
while keeping the graphs. Offline checkpoints reuse matching frame counts.
`release_graphs` drops both graphs and their state while retaining the weights.

CLAP caches its log-mel frontend and encoder in one `PreparedGraph` per active
batch size. The host converts log-mel features to images between the two
serial graphs, so they can reuse the same scratch allocation. A batch change
or `release_runtime_graphs()` drops both graphs while retaining the weights.

VITS borrows the session execution context and caches encoders by token count
and decoders by latent frame count. Set `VitsConfig::stochastic_duration` for
a spline duration predictor. Its inverse flow list controls both weight selection
and execution order. Omit it for deterministic prediction. `VitsWeightBinding`
sets the four checkpoint prefixes. Adapters read export-specific affine values.

Vocos borrows the caller's `ExecutionContext` and owns its weights, one
`PreparedGraph` and a host ISTFT workspace. A frame-count change or
`release_runtime_graphs()` releases the graph and ISTFT workspace together
while retaining weights and the window. The execution context must outlive Vocos.

Mimi's
latent decoder owns its runtime state and keeps a shared weight store alive.
Serialize calls. Its offline calls do not modify streaming state; reset streaming
before changing stream block size. Releasing a graph is not the same as resetting
all model generation state.

Oobleck owns its weights and caches one graph per phase. The execution context
must outlive the runtime. `release_inactive_buffers` frees the opposite phase's
buffers while retaining its graph. `release_runtime_graphs()` discards both
graphs and keeps the weights. Loading is lazy unless `preload_weights` is enabled.

LongCat's WavVAE sets `resampling_shortcuts` for averaging on encode and
duplication on decode, including the latent projections. The encoder takes
complete latent hops and returns channel-major mean and log-variance channels.
The decoder applies `decoder_input_scale` before the input projection.

Semantic DACVAE owns weights and one `PreparedGraph` per encode/decode phase.
Each graph is reused at its current input length and replaced on shape changes;
`release_runtime_graphs()` discards both graphs and retains weights. Calls must
be serialized, and the execution context must outlive the runtime. Encoding
accepts mono audio at the configured sample rate and reflect-pads an incomplete
1920-sample hop. Latents contain `codebook_dim` continuous values per frame;
decoding accepts these means, not integer codebook IDs. Optional chunking uses
context windows; callback chunks honor the requested sample limit before
publication. Channel mixdown, resampling and reference loudness policy remain
with the caller.

## Data and mathematical contracts

T5 inputs are token IDs, not tokenizer strings; output includes only valid input
rows. `encode_batch` accepts optional valid lengths for pre-padded inputs; zero
length produces an empty result row without changing the number of batch entries.
Architecture selection is `T5BaseEncoderConfig` or `T5GemmaEncoderConfig`, not a
label-only switch.

Qwen audio features carry mel bins/frames, attention mask and encoder-token count;
use `qwen3_audio_encoder_token_count()` for its subsampling relation. CLAP receives
waveform with explicit batch/sample dimensions at its configured rate. Mimi
latent frames are continuous values, not integer codec IDs. Vocos mel and FFT/hop
contracts must match the actual trained vocoder.

## Configuration and backends

| Config | Important fields and decisions |
|---|---|
| `T5EncoderRuntimeConfig` | `sequence_padding_multiple`, `pad_token_id`, `retain_weights`, `retain_graphs`, `optimize_graph`, `prepare_host_graph_plan`, optional `projection` |
| `Qwen3AudioEncoderRuntimeOptions` | `graph_arena_bytes`, `weight_storage_type`, `trace_name`; binding config supplies tower/projector names |
| `RopeTransformerEncoderGraphConfig` | `input_projection`, `masked_attention`, `arena_bytes`, `head` graph-building callback |
| `ClapAudioConfig` | Sample rate/maximum samples, FFT/hop/mel dimensions, patch/embed/output dimensions, normalization epsilon and tensor prefix |
| `ClapAudioRuntimeOptions` | Weight storage, weight metadata, graph arena, projection/attention precision |
| `VocosVocoderConfig` | `mel_bins`, `n_fft`, `hop_length`, `center_padding` |
| `MimiLatentDecoderExecutionConfig` | Graph metadata capacities, `offline_block_frames`, `tail_chunk_frames`, `final_stage_chunk_frames`, log prefix |

T5 retention flags are independent neutral choices: select them at model
construction rather than adding named model-specific policies. Graph optimization
is a separate opt-in from host-plan preparation. Metadata capacities are not
activation memory limits.

## Errors and limitations

Architecture compatibility must be checked before reuse. Supplying arbitrary
features with the same width does not establish compatibility. Keep runtime
release/invalidation APIs distinct from output/stream-state reset. A runtime's
existence does not guarantee every backend supports every dtype/operator used by
its configured architecture.

## Callers and validation

[T5 runtime tests](../../tests/unittests/test_t5_encoder_runtime.cpp) exercise its
execution/lifetime contract. [Stable Audio](../../src/models/stable_audio) uses
T5; [SoulX-Singer](../../src/models/soulx_singer) uses Vocos. Compare component
outputs on controlled inputs, A→B→A reuse and release/reprepare; measure warmed
end-to-end cost when migrating an optimized caller. Preserve existing event
counts, first-audio timing and chunk state in streaming codec migrations.

## DAC autoencoder

VoxCPM1 and VoxCPM2 use the causal encoder and decoder. MiraTTS binds only
the centered decoder and applies FlashSR after decoding. The session supplies
the tensor source, execution context, checkpoint prefixes, channel counts,
strides, padding convention and optional conditioning table.
The execution context must outlive the runtime. Serialize access to each instance.

- `encode` accepts mono samples at the configured input rate and returns
  frame-major latents. OuteTTS uses the standard DAC final Snake and projection
  with symmetric padding. VoxCPM pads prompts on the left and references
  on the right. Resampling and silence trimming happen before encoding.
- `decode` accepts frame-major or channel-major latents. The session option
  `<family>.vae_tile_frames` maps to `DacAutoencoderOptions::tile_frames`.
  Zero decodes the full input. Positive sizes bound the new frames per tile
  plus automatically derived convolution context and any graph reservation.
  The decoder reuses one graph across tiles and copies each output interval once.
  Smaller tiles trade extra computation for less activation memory.
- VoxCPM1 and VoxCPM2 also support `vae_encode_tile_frames`. Zero keeps
  the full encoder. Positive sizes count retained latent frames. The reference
  length limit still applies. Alignment padding is applied once per utterance.
  Tiling can reduce encoder workspace at the cost of recomputing context.
  Small rounding differences in prompt latents can change subsequent sampling
  and utterance length even with a fixed seed. Keep encoder tiling disabled
  to reproduce untiled results.
- `vae_tile_overlap_frames` and `vae_encode_tile_overlap_frames` override
  the context of the corresponding active tile. Omit them for the computed
  minimum. Smaller values are rejected. Causal paths use left context only.
  Centered decoding uses the specified context on both sides.
- Use `build_decoder` for device-resident inputs. The calling graph owns
  workspace and must be destroyed before the runtime. Zonos2 and OuteTTS
  feed their quantizer outputs directly into the decoder. MiniMax Music3
  projects stereo lanes before decoding them as a batch. For nonstandard
  checkpoint names, supply stage and residual prefixes via `decoder_binding`.
- For incremental causal decoding, call `reset_stream` before each utterance
  and pass one frame-aligned patch per `decode_step`. The streaming graph owns
  convolution history independently of the full decoder and encoder.
  Releasing all graphs clears that history and keeps the bound weights.
