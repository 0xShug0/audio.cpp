# Neural modules

## Purpose and boundary

Modules build GGML operations from explicit configuration and borrowed weight bindings. They do not replace session-owned graph execution. Compose existing attention, feed-forward, convolution and transformer blocks before implementing equivalent math locally.

## Public API

### Choose the largest matching building block

| Need | Reusable interface | What the caller supplies |
|---|---|---|
| Dense projection | `LinearModule::build(ctx,input,weights)` | Feature dimensions, optional bias, accumulation precision |
| Ordinary MLP | `FeedForwardModule::build` | Two projections and activation configuration |
| Gated MLP | `GatedFeedForwardModule::build` | Gate/up/down projections or packed input projection |
| Attention over prepared heads | `ScaledDotProductAttentionModule::build` | Q/K/V head tensors and optional mask/score scale |
| Full attention projections | [Attention modules](../../include/engine/framework/modules/attention_modules.h) | Projection weights and matching attention configuration |
| Convolution | `Conv1dModule`, `Conv2dModule`, `DepthwiseConv1dModule`, transpose variants | Kernel, stride, padding, dilation and weight bindings |
| Conformer encoder block/subsampling | `ConformerBlockModule`, `ConvSubsamplingModule`, `DepthwiseConvSubsamplingModule` | Block configuration, per-layer weights, lengths/cache where required |
| Complete encoder/codec execution | [Reusable runtimes](reusable_runtimes.md) | Architecture config, bound weights and execution context |

Prefer a matching whole block/runtime over manually repeating its attention, FFN and residual wiring. Modules return tensors; their graph owner still handles allocation and execution.

- [ModuleBuildContext and TensorValue](../../include/engine/framework/core/module.h)
- [LinearModule](../../include/engine/framework/modules/linear_module.h)
- [Feed-forward modules](../../include/engine/framework/modules/feed_forward_modules.h)
- [Scaled dot-product attention](../../include/engine/framework/modules/attention/scaled_dot_product_attention.h)
- [Convolution modules](../../include/engine/framework/modules/conv_modules.h)
- [Conformer blocks](../../include/engine/framework/modules/conformer_modules.h)

## Integration example

This projects a logical activation using previously bound weights. The caller expands the returned tensor into its allocation graph.

```cpp
#include "engine/framework/modules/linear_module.h"

engine::core::TensorValue project(
    engine::core::ModuleBuildContext & context,
    const engine::core::TensorValue & input,
    const engine::modules::LinearWeights & weights,
    int64_t input_width, int64_t output_width) {
    engine::modules::LinearConfig config;
    config.in_features = input_width;
    config.out_features = output_width;
    config.use_bias = false;
    return engine::modules::LinearModule(config).build(context, input, weights);
}
```

## Ownership and lifecycle

The build context borrows a GGML metadata context. Weight bindings borrow their store. The graph owner allocates intermediates, initializes inputs, computes and drains execution. Module construction is not a substitute for caching a prepared graph.

## Data and mathematical contracts

Match activation layout, masks, projection precision, activation function and rounding boundaries to the source architecture. `FeedForwardActivation::ReluSquared` is distinct from ReLU; GELU approximations are distinct functions. Gated projection packing order is configurable. Removing reshapes, fusing bias or changing reduction order can change numerical results even for algebraically equivalent expressions.

## Configuration and backends

### Important configuration

| Configuration | Fields to resolve from the checkpoint | Implementation choices to validate separately |
|---|---|---|
| `FeedForwardConfig` | `hidden_size`, `intermediate_size`, `use_bias`, `activation`, `gelu_approximation` | `projection_precision`, `precision_policy` |
| `GatedFeedForwardConfig` | Dimensions, `activation`, `packed_gate_first`, bias | `fused_swiglu`, projection precision, `round_projections/activation/product/output` |
| `ScaledDotProductAttentionConfig` | `head_dim`, `causality`, optional `scale` | `lowering`, `precision` |
| `Conv1dConfig` | Channels, `kernel_size`, `stride`, `padding`, `dilation`, bias | `bf16_compute`, `impl` |
| `Conv2dConfig` | Channels, per-axis kernel/stride/padding/dilation | `impl`, cuDNN/Metal lowering flags |

SDPA's default `scale` is `1/sqrt(head_dim)`. For zero-padded head widths, set `head_dim` to the physical tensor width and supply the original mathematical scale explicitly. The optional tensor `score_scale` argument is supported by explicit lowering and preserves tensor arithmetic. `Flash` and `FlashPreserveViews` are separate lowerings; their name does not imply equal cost on all devices.

`Conv1dModule` and `ConvTranspose1dModule` accept `Conv1dLayout::ChannelsLast` as the fourth argument to `build()` for [batch, frames, channels] input and output. The default is [batch, channels, frames]. Weight layouts stay the same. For pre-padded, stride-one convolutions, setting `Conv1dConfig::impl` to `Conv1dImpl::PerTap` lets consecutive layers keep channels contiguous. Eligible transposed convolutions consume channels-last input directly in the COL2IM path.

`PointwiseConv1dConfig` defaults to convolution and channels-first activations. Select `PointwiseConv1dImpl::Linear` for a per-frame projection with [out, in] or [out, in, 1] weights. This replaces the former `quant` flag. The caller selects execution independently of weight precision. Set `layout` to `Conv1dLayout::ChannelsLast` when the preceding layer already produces [batch, frames, channels] to avoid transposing around the projection.

`Conv2dLayout::ChannelsLast` means BHWC activation layout; it does not change the weight layout. `Conv2dImpl::ChannelFast` chooses an alternative implementation for that layout where supported. An activation layout and a kernel-lowering choice are separate decisions.

CPU-only direct convolution: [`conv1d_direct`](../../include/engine/framework/modules/conv1d_direct.h) is a
ggml custom op for F32 Conv1d / ConvTranspose1d with narrow channels (HiFi-GAN style vocoders) that skips im2col: register
tiles of 8 output channels × 48 samples, a streaming left state, zero padding and a leaky ReLU read while gathering a
tile, bias, a post-activation and a residual add fused into the store, ConvTranspose1d in polyphase form, weights packed
at load. On such shapes `ggml_conv_1d` is dominated by the im2col and pad copies and by ggml-cpu's per-element
`ggml_vec_dot_f32` fallback, taken when `IC × kernel` is not a multiple of 16 (8 with AVX2) or the output length not a
multiple of 4. It is a ggml-cpu custom op, so a model chooses it per session: it declares a session option in its model
spec (`gigaedge_tts.conv1d_direct`: `auto|off|scalar|avx2|avx512`), parses it with `conv1d_direct::parse_policy` and
resolves it against the session's backend with `conv1d_direct::select(policy, backend_type)`. `auto` gives AVX-512F or
AVX2+FMA (checked at run time) on a CPU session and `Isa::Off` on every other backend or CPU, where the model keeps its
`ggml_conv_1d` graph; a forced kernel on a non-CPU session, or one the CPU lacks, throws. The resolved kernel goes into
the module’s `direct_config.isa` and any `gate_tanh_sigmoid` calls. `conv1d_direct_test` compares each supported kernel with the ggml
graph and checks the selection.

For stride-one F32 convolution, set `Conv1dConfig::impl` to `Conv1dImpl::Direct` and `direct_config.isa` to the
resolved CPU kernel when enabled. Bind with `binding::conv1d_from_f32` and supply the bias separately.
The graph owns the kernel parameters. Direct convolution supports additional left and right zero padding
and can batch unpadded pointwise projections.

For a single channels-first sequence, `Conv1dModule::build_with_history(ctx, input, weights, history, residual)`
accepts optional history and residual tensors. The model retains activated input frames and selects
the history for each chunk. The module reads history without modifying it. A configured input
LeakyReLU applies only to fresh frames. Output activation precedes residual addition.

For CPU upsampling, select `ConvTranspose1dImpl::Direct`, bind with
`binding::conv_transpose1d_from_f32` and supply the bias separately. Use the same resolved ISA
and stride for binding and graph construction. When the stride does not divide the kernel’s lane
width, the framework interleaves output phases. This requires a kernel size divisible by the stride.

Pass input history through `build_with_history(ctx, input, weights, history)`. Right padding counts input
frames. Left and right crops count output samples beyond symmetric padding. For a causal kernel of
size twice the stride, crop one stride on the right. When supplying one previous input frame,
also crop one stride on the left. The module retains no state between calls.

The HiFT vocoder ([`hift_vocoder`](../../include/engine/framework/modules/vocoders/hift_vocoder.h)) takes the policy in
`HiftVocoderConfig::conv1d_direct` (default `Off`) and resolves it against its backend the same way: its stride-1
convolutions with F32 weights then run through the op, the F0 predictor stays on `ggml_conv_1d` (its output is
integrated into the phase of the sine source, so a different summation order drifts the waveform over a long
utterance). A family that sets it declares a session option for it; CosyVoice3 does (`cosyvoice3.conv1d_direct`,
default `auto`). `hift_vocoder_direct_test` compares a CosyVoice3-shaped vocoder with generated weights on both paths.
The Qwen3 speech tokenizer decoder takes the policy in its runtime constructor (default `Off`); Qwen3-TTS exposes it as
`qwen3_tts.conv1d_direct` (default `off`).

Backend-specific lowerings must be explicit supported choices. `ModuleBuildContext::elide_identity_reshapes` is opt-in because changing views can enable fusion and alter rounding. Weight dtype, accumulation precision and activation dtype are separate controls. A module's availability does not prove every dtype/layout works on every backend.

## Errors and limitations

A matching class name is not enough to reuse a block: inspect pre/post normalization, residual order, attention scaling and positional encoding. If a required architecture differs, identify the smallest missing mathematical capability before extending a widely used module. Do not hide a model-specific pipeline behind a generic configuration flag.

## Callers and validation

[Conformer implementation](../../src/framework/modules/conformer_modules.cpp) demonstrates composing shared blocks. [Encoder-module tests](../../tests/unittests/test_encoder_modules.cpp) cover block behavior. Use independent equations/reference outputs for correctness; comparing two wrappers over the same implementation cannot establish math correctness.
