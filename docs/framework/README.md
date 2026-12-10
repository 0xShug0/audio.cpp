# Framework guides

Start with the job you need to implement. Public headers define the exact API;
these guides explain integration, ownership and numerical contracts.

| Job | Guide | Main components |
|---|---|---|
| Register a model and load weights | [Model loading](model_loading.md) | Spec-backed model, TensorSource, BackendWeightStore |
| Prepare, cache and release graphs | [Graph lifecycle](graph_lifecycle.md) | ExecutionContext, PreparedGraph, GraphWorkspace, ConstantTensorCache |
| Compose neural blocks | [Neural modules](neural_modules.md) | Attention, FFN, convolution, transformer blocks |
| Execute a causal transformer | [Causal decoder](causal_decoder.md) | CausalDecoderRuntime |
| Execute a DiT or iterative sampler | [DiT and sampling](dit_and_sampling.md) | DitRuntime, DeviceDenoiserRuntime, FlowSamplerRuntime |
| Execute routed experts | [MoE engine](moe_engine.md) | MoeEngine, MoePreparedGraph, placement/eviction policies |
| Assemble streaming audio | [Streaming audio](streaming_audio.md) | StreamingAudioController, session bases, chunkers |
| Normalize written text with opt-in rule packs | [Text normalization extension](text_normalization.md) | Frontend, language grammars, protected spans |
| Resolve Mandarin character and phrase pronunciations | [Mandarin pinyin](mandarin_pinyin.md) | MandarinPinyinReader, MandarinPinyinSyllable |
| Decompose and transliterate Korean Hangul | [Korean Hangul](korean_hangul.md) | hangul_to_jamo, hangul_to_latin |
| Prepare waveform features | [Audio frontends](audio_frontends.md) | Mel frontends, resampling, reference preprocessing |
| Process images/video or reuse portrait architecture | [Vision](vision.md) | Media helpers, graph modules, vision runtimes |
| Select component execution implementations | [Execution plans](execution_plans.md) | ComponentExecSpec, parse_exec_plan |
| Select a model variant/task implementation | [Internal routing](internal_routing.md) | ModelRouteTable |
| Reuse an encoder, conditioner or codec runtime | [Reusable runtimes](reusable_runtimes.md) | T5, Qwen audio, RoPE encoder, CLAP, Vocos, Mimi |
| Resample, chunk, merge or retain cached objects | [Shared helpers](shared_helpers.md) | SOXR/sinc, text/audio chunkers, overlap-add, CacheSlots |
| Persist reusable bytes | [Disk cache](disk_cache.md) | DiskCache |

## Guide format

Every component guide follows the same sections:

1. Purpose and boundary
2. Public API
3. Integration example
4. Ownership and lifecycle
5. Data and mathematical contracts
6. Configuration and backends
7. Errors and limitations
8. Callers and validation

Examples are small integration functions with explicit external inputs, not
standalone model implementations. They demonstrate API use; source links and
linked tests provide the implementation and validation context. A guide does not
claim a model/backend combination passed merely because a shared API exists.

## Adding documentation

Document important reused components here rather than listing every module.
Keep API details beside public declarations; use this template to explain how
components work together. Link to real callers and independent tests. Preserve
model-specific preprocessing, state and precision boundaries in the model guide.
