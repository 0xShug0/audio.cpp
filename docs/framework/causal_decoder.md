# Causal decoder runtime

## Purpose and boundary

`CausalDecoderRuntime` executes a configured causal transformer with token or embedding input, prefill and incremental decoding. Tokenization, prompt construction, sampling, stop conditions, audio-code generation and vocoding remain model responsibilities.

## Public API

### Select the cache path explicitly

| API | Result/state behavior | Use when |
|---|---|---|
| `prefill_tokens` / `prefill_embeddings` | Returns logits/hidden and host KV state | A caller needs an exportable prefill snapshot |
| `prefill_*_into_decode_cache` | Populates runtime decode cache directly | Prefill followed by continuation on the same runtime |
| `prefill_embeddings_into_cache` | Bounded-block prefill with optional retained prefix | Long embedding prompts; caller can prove retained prefix identity |
| `start_decode_tokens` / `start_decode_embeddings` | Imports a supplied host KV state | Restoring or branching a saved state |
| `decode_token` / `decode_embedding` | Advances one continuation step | Caller-owned AR sampling loop |
| `prefill_*_into_batched_decode_cache` | Unequal prefixes populate persistent lanes | Batched continuation with per-lane prefixes |
| `decode_tokens_batched` / `decode_embeddings_batched` | Continues initialized lanes | Caller provides one step for each lane |
| `export_batched_decode_state` | Host snapshot of batched KV state | Replication/reimport, including a changed batch size |

Tokenization and token selection are outside these APIs. Embedding-input decoding is useful when audio/text prompt rows are composed by the model before entering the transformer.

[Public runtime API](../../include/engine/framework/modules/transformers/causal_decoder_runtime.h) exposes prefill results, direct-to-cache prefill, token/embedding decode, batched cache state and explicit graph release. [Decoder configuration](../../include/engine/framework/modules/transformers/causal_decoder.h) describes block mathematics.

## Integration example

Direct prefill avoids a host KV export/import. The cache capacity must cover the intended continuation; the caller chooses and samples the next token from the returned result.

```cpp
#include "engine/framework/modules/transformers/causal_decoder_runtime.h"

engine::modules::CausalDecoderStepResult continue_tokens(
    engine::modules::CausalDecoderRuntime & decoder,
    const std::vector<int32_t> & prompt, int64_t capacity,
    int32_t selected_token) {
    decoder.prefill_tokens_into_decode_cache(prompt, capacity);
    return decoder.decode_token(selected_token);
}
```

This illustrates cache sequencing, not a complete generation loop.

## Ownership and lifecycle

Keep one runtime per session's mutable decoder state. Prefill establishes state; subsequent decode calls advance it. Use the explicit start-decode methods when importing host KV state. `release_prefill_graph()` drops prefill resources. `release_runtime_graphs()` also releases decode graphs and resets their KV caches; it is not a way to suspend and later resume a continuation without restoring state. Do not share mutable decode state across overlapping requests.

## Data and mathematical contracts

Embedding prefixes are steps × hidden width; batched inputs use the layouts documented in the header. `keep_prefix_steps` is a caller guarantee that retained embedding rows equal those used previously, not a content-aware cache. Check `retainable_prefix_steps()` before skipping row preparation. Preserve RoPE, mask, sliding-window and readback-rounding settings.

## Configuration and backends

| `CausalDecoderRuntimeConfig` field | Meaning |
|---|---|
| `decoder` | Architecture/block math, separate from runtime allocation |
| `prefill_graph_arena_bytes`, `decode_graph_arena_bytes` | Metadata capacities for the two graph phases |
| `output_mode`, `return_hidden` | Select logits or hidden outputs, with optional additional hidden readback |
| `logits_readback_token_ids` | Restrict readback to selected vocabulary IDs |
| `readback_round_type` | Explicit output-rounding boundary |
| `sliding_window` | Sliding decode window setting; match architecture semantics |
| `batched_attention_alignment` | Zero keeps full-capacity attention; positive values cache bounded decode graphs |
| `reuse_batched_decode_scratch` | Reuse batched decode scratch where configured |
| `evict_cuda_graph_cache_on_release` | Controls backend capture eviction on graph release |

Graph arena bytes are not KV capacity. Capacity is passed to prefill/start-decode methods; query `decode_cache_steps()`, `decode_current_end()` and `decode_valid_steps()` when integrating state management.

Output may be logits or hidden state. Selected-logit readback, batched attention alignment and decode scratch reuse are explicit configuration choices. GPU graph capture and weight dtype do not replace precision validation. Capacity must include the requested prefill and continuation, not just the current prompt.

## Errors and limitations

The runtime is not a universal AR pipeline and does not automatically make a bidirectional architecture causal. Incorrect prefix reuse silently changes computation. A seed does not guarantee cross-backend bit equality. Native sampling comparisons and teacher-forced decoder comparisons answer different questions.

## Callers and validation

[Chunked-prefill tests](../../tests/unittests/test_causal_decoder_chunked_prefill.cpp) check full versus blocked prefill. Model integration examples include [M5-TTS](../../src/models/m5_tts). For AR parity, align inputs and teacher-force outputs before waveform comparison; separately validate natural generation, repeated requests and long-form chunk continuity.
