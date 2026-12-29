# Model port checklist

Use the first two tables when planning a port. Before requesting review, work through the applicable checks and summarize any gaps in the PR. See [New Model PRs](CONTRIBUTING.md#new-model-prs) and [issue #54](https://github.com/0xShug0/audio.cpp/issues/54) for contribution requirements.

> [!WARNING]
> Reusing an existing runtime or module may require extending the framework. Keep extensions additive and preserve existing models’ behavior by default. Prefer a separate prerequisite PR so reviewers can assess the shared changes independently. Identify all affected models and include regression tests for output parity, performance and memory use on their existing paths.

**The following examples are not exhaustive.** Check the [framework headers](include/engine/framework/) for additional implementations.

## 1. Match each component to a runtime

- [ ] Break down the upstream inference pipeline into components. Check [reusable runtimes](docs/framework/reusable_runtimes.md) for each component independently.
- [ ] Verify attention masks, conditioning, tensor layout, precision, cache updates and state ownership against upstream. A model with a custom decoder can still reuse a standard encoder or codec.
- [ ] Where a runtime only partially fits, compose compatible modules. Explain any significant local implementation and the requirement that prevents reuse.

| Component | Runtime or engine to check |
| --- | --- |
| [Autoregressive Transformer (AR)](docs/framework/causal_decoder.md) | `CausalDecoderRuntime`, `GreedyCausalDecoderRuntime` |
| Hybrid recurrent or LFM decoder | `Qwen35DecoderRuntime`, `LfmDecoderRuntime` |
| [Mixture of experts (MoE)](docs/framework/moe_engine.md) | `MoeEngine` for expert placement, caching and execution |
| [Diffusion Transformer (DiT)](docs/framework/dit_and_sampling.md) | `DitRuntime` |
| Flow sampling and denoising | `FlowSamplerRuntime`, `DeviceFlowSamplerRuntime`, `DeviceDenoiserRuntime` |
| Text and rotary Transformer encoders | `T5EncoderRuntime`, `ModernBertEncoderRuntime`, `RopeTransformerEncoderRuntime` |
| Conformer and FastConformer | `ConformerEncoderRuntime` |
| Zipformer | `ZipformerEncoderRuntime` |
| Speech and audio-language encoders | `Wav2Vec2EncoderRuntime`, `Qwen3AudioEncoderRuntime`, `Lfm3AudioEncoderRuntime` |
| Speaker embeddings | `EcapaRuntime`, `CampplusEncoderRuntime`, `TitaNetRuntime` |
| Audio and multimodal conditioning | `ClapAudioConditionerRuntime`, `OpenClipConditionerRuntime` |
| VITS and StyleTTS2 synthesis | `VitsRuntime`, `StyleTts2GeneratorRuntime` |
| Vocos vocoder | `VocosVocoder` |
| Mimi codec | `MimiEncoderRuntime`, `MimiDecoderRuntime` |
| DAC-style codecs and autoencoders | `DacAutoencoderRuntime`, `SemanticDacVaeRuntime`, `FishDacCodecRuntime` |
| Oobleck audio VAE | `OobleckAudioVaeRuntime` |
| S3 speech tokenizer and generator | `S3TokenizerRuntime`, `S3GenRuntime` |
| Qwen3 speech tokenizer | `Qwen3SpeechTokenizerEncoderRuntime`, `Qwen3SpeechTokenizerDecoderRuntime` |
| Other audio codecs | `VibeVoiceCodecRuntime`, `SnacDecoderRuntime`, `NemoNanoCodecRuntime`, `SpectroStreamCodecRuntime` |
| LoRA adapters | `LoraRuntime` |
| Video VAE and portrait animation | `LtxVideoVaeRuntime`, `LivePortraitRuntime` |

## 2. Reuse neural modules

- [ ] Check complete blocks in the [neural module guide](docs/framework/neural_modules.md) before rebuilding them from individual operations.
- [ ] Compare the actual math and weight conventions. For Conv1D, check channel order, groups, stride, dilation, asymmetric padding and streaming history. For attention, check head grouping, scaling, position indexing and masking.
- [ ] Check existing implementation options before introducing a custom kernel. Keep model policy at the call site and preserve existing callers' defaults when extending shared code.

| Computation | Modules to check |
| --- | --- |
| Embeddings and codebooks | `EmbeddingModule`, `CodebookLookupModule` |
| Linear projections | `LinearModule` |
| Conv1D, 1×1 and depthwise | `Conv1dModule`, `PointwiseConv1dModule`, `DepthwiseConv1dModule` |
| Transposed Conv1D | `ConvTranspose1dModule`, `DepthwiseConvTranspose1dModule` |
| Streaming and causal convolution | `StreamingConv1dModule`, `CausalConv2dModule` |
| Conv2D and Conv3D | `Conv2dModule`, `DepthwiseConv2dModule`, `Conv3dModule` |
| Subsampling | `ConvSubsamplingModule`, `DepthwiseConvSubsamplingModule` |
| Self-attention and cross-attention | `SelfAttentionModule`, `CrossAttentionModule`, `ScaledDotProductAttentionModule` |
| Grouped-query and relative attention | `GroupedQueryAttentionModule`, `RelativeSelfAttentionModule` |
| Streaming attention | `StreamingSelfAttentionModule`, `StreamingRelativeSelfAttentionModule`, `StreamingFrameAttentionCacheModule` |
| Positional encoding | `RoPEModule`, `SplitRoPEModule`, `RopeInterleavedPairsModule`, `PositionalEncodingModule` |
| Transformer blocks | `TransformerEncoderBlockModule`, `TransformerDecoderBlockModule`, `TransformerStackModule` |
| Decoder layers and stacks | `DecoderLayerModule`, `DecoderStackModule`, `CausalDecoderModule` |
| Streaming Transformers | `StreamingTransformerEncoderBlockModule`, `StreamingTransformerStackModule` |
| Feed-forward networks | `FeedForwardModule`, `GatedFeedForwardModule`, `ConvFeedForwardModule`, `GatedConvFeedForwardModule` |
| Conformer | `ConformerBlockModule`, `RelativeConformerBlockModule`, `ConformerConvModule`, `StreamingConformerBlockModule` |
| Zipformer | `ZipformerSelfAttentionModule`, `ZipformerConvolutionModule`, `ZipformerFeedForwardModule` |
| LSTM | `LSTMCellModule`, `LSTMSequenceModule`, `BidirectionalLSTMModule` |
| State-space and recurrent attention | `Mamba1Module`, `GatedDeltaNetModule` |
| Normalization | `LayerNormModule`, `RMSNormModule`, `GroupNormModule`, `BatchNorm1dEvalModule`, `BatchNorm2dEvalModule` |
| Adaptive normalization and conditioning | `AdaptiveLayerNormModule`, `AdaptiveInstanceNorm1dModule`, `FiLMModule`, `SpeakerConditioningModule` |
| Diffusion and flow conditioning | `TimestepEmbeddingModule`, `AdaLNResidualMLPModule`, `TimedConditionedFlowMLPModule` |
| Audio activations | `Snake1dModule`, `SnakeBeta1dModule`, `AliasFreeActivationModule` |
| Duration, pitch and energy | `DurationPredictorModule`, `VariancePredictorModule`, `PitchEmbedModule`, `EnergyEmbedModule` |
| Speaker statistics and channel attention | `WeightedStatisticsModule`, `SqueezeExcite1dModule` |
| Upsampling and padding | `Interpolate1dModule`, `NearestUpsample2dModule`, `ReflectPad1dModule`, `PaddingModule` |

## 3. Load and bind weights

- [ ] Use the [loading APIs](docs/framework/model_loading.md) for packaged assets and checkpoint access. Validate required resources, tensor shapes and types at load time.
- [ ] Use `BackendWeightStore` and [`modules::binding`](include/engine/framework/modules/weight_binding.h) for typed weights. Resolve names and perform required transformations once, outside inference loops.
- [ ] Check native storage and explicit weight overrides separately. Avoid unnecessary F32 copies. Reject unsupported combinations clearly before backend execution.

## 4. Manage graphs and state

- [ ] Use the resolved backend from `ExecutionContext`. Route component placement through [execution plans](docs/framework/execution_plans.md). Use [routing tables](docs/framework/internal_routing.md) for model variants and tasks.
- [ ] Keep large or frequently used graphs in session-owned [`PreparedGraph`](docs/framework/graph_lifecycle.md) instances. Reuse compatible graphs across steps and requests. Refresh inputs on every run and bound caches for variable shapes.
- [ ] Define when to reset KV caches, recurrent state and conditioning. Release stage-specific resources when the model's memory policy calls for it.
- [ ] For direct submission, use the [backend helpers](include/engine/framework/core/backend.h) for cancellation-aware execution and teardown. Check `core::compute_backend_graph`, `core::compute_backend_graph_async`, `core::compute_backend_sched_graph` and `core::free_backend`.
- [ ] Remove temporary parity dumps, debug readbacks and unnecessary synchronization from production inference.

## 5. Check frontend and pipeline reuse

### Text frontend

When upstream combines several stages in one function, decouple them before mapping each stage to the framework. Preserve the order and context that affect the model's output. Use only the stages the model needs and keep checkpoint-specific conventions local.

- [ ] **Language selection** — Resolve language codes and aliases with [language mapping](include/engine/framework/text/language.h).
- [ ] **Text preparation** — Use [Unicode helpers](include/engine/framework/text/codepoints.h) and [`prepare_text`](include/engine/framework/text/preparation.h) for UTF-8 handling, Unicode normalization, whitespace and casing.
- [ ] **Text normalization (TN)** — Check [language rules](docs/framework/text_normalization.md) for verbalizing numbers, dates, times, currencies and units.
- [ ] **Word segmentation** — Check [word segmentation](include/engine/framework/text/word_segmentation.h) for language-specific boundaries needed by downstream stages.
- [ ] **Transliteration** — Check [transliteration](include/engine/framework/text/transliteration/) for script conversion and ASCII approximations.
- [ ] **Pronunciation and phonemization** — Check [pronunciation components](include/engine/framework/text/pronunciation/) and [`EspeakPhonemizer`](include/engine/framework/text/espeak_phonemizer.h) for dictionary lookup, contextual readings and fallback.
- [ ] **Chunking** — Use the [text chunker](include/engine/framework/text/chunking.h) where compatible. Verify sentence boundaries and character or token budgets.
- [ ] **Tokenization** — Check [tokenizers](include/engine/framework/tokenizers/) for vocabulary encoding. Verify special tokens, padding and final token IDs against upstream.

Compare intermediate text, phonemes and final IDs on representative inputs, including mixed scripts where supported.

### Audio frontend and execution

- [ ] Check [audio frontends](docs/framework/audio_frontends.md) and [DSP helpers](docs/framework/shared_helpers.md) for resampling, STFT, mel features and waveform reconstruction. Verify sample rates, windowing and padding against upstream.
- [ ] Reuse compatible chunking, batching, [streaming controllers](docs/framework/streaming_audio.md), logits processing and sampling. Check chunk boundaries, lookahead and final flush.

## 6. Integrate and document the model

- [ ] Start standalone ports under `community_models/` unless agreed otherwise. Keep checkpoint mapping, inference and session orchestration separate.
- [ ] Declare tasks, capabilities, dependencies and defaults in [model spec v1](docs/maintainers/model_specs.md). Check [existing specs](model_specs/) for established option names, types, units and meanings. Examples include `duration_sec`, `guidance_scale`, `num_inference_steps` and `max_tokens`.
- [ ] Declare local option names in the spec. Expose request options unprefixed and model-specific session and load options as `<family>.<name>`. Verify each exposed control changes the intended behavior.
- [ ] Provide reproducible GGUF conversion instructions, upstream links, licensing and working usage examples. Verify [loader and catalog integration](docs/maintainers/loader_and_catalog.md).
- [ ] Keep user-facing limitations in the model guide. Put validation details in the PR or `tests/<family>/`.

## 7. Validate correctness and lifecycle

- [ ] Compare with upstream using matched inputs, weights and generation settings. Check intermediate features, phonemes or token IDs. For AR models, compare prefill and multiple decode steps with identical token history.
- [ ] Exercise real end-to-end inputs across supported tasks, languages, variants and precisions. Check output content, including transcripts, timestamps or generated speech as applicable.
- [ ] Run A → B → A in one session and compare with fresh sessions under deterministic settings. Vary input length, reference and conditioning. Include shorter and longer requests than the first one.
- [ ] Exercise streaming boundaries, finalization, cancellation, retry and session recreation where supported.
- [ ] For shared changes, identify existing callers and test unchanged defaults alongside new paths. Report both output agreement and performance.

## 8. Report performance and coverage

- [ ] Record revisions, hardware, backend, thread count, package, precision, build and run commands. Keep comparison settings consistent.
- [ ] Warm up with a short, distinct request. Measure varied realistic requests sequentially. Report warmed RTF or throughput separately from startup and include time to first audio or token for streaming.
- [ ] Report peak RAM and VRAM where applicable. Check retained memory after repeated requests, shape changes and explicit release.
- [ ] Identify untested backends, variants and known limitations. Distinguish component measurements from end-to-end results.
