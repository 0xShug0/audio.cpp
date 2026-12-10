# DiT and sampling runtimes

## Purpose and boundary

`DitRuntime` owns execution for the supported diffusion-transformer architecture. Sampling runtimes own iterative state updates and device execution orchestration. A flow sampler can use a denoiser other than `DitRuntime`; a DiT is not itself the entire text/audio generation pipeline.

## Public API

- [DitRuntime](../../include/engine/framework/modules/transformers/dit_runtime.h): weight binding, conditioning, prediction, sampling and sequence/prefix APIs.
- [DeviceDenoiserRuntime](../../include/engine/framework/sampling/device_denoiser_runtime.h): device denoiser execution.
- [FlowSamplerRuntime](../../include/engine/framework/sampling/flow_sampler_runtime.h): sampling integration.

`FlowSamplerRuntime` coordinates denoiser callbacks, graph keys/cache revisions, guidance and solver updates. `DeviceDenoiserRuntime` instead owns prepared device phases and a persistent latent sampling loop. `DeviceFlowSamplerRuntime` borrows an already prepared graph and latent, constructing no graphs in `run()`. Choose according to execution/storage ownership rather than treating these names as interchangeable.

Inspect each header's tensor contracts before selecting a runtime; do not layer two independent sampling loops around one request.

Latent inputs use `prepare_conditioning` with `predict`/`predict_cfg` or sampling.
Sequence inputs with prepared cross-attention use `prepare_sequence_conditioning`
with `predict_conditioned_sequence`. The existing `predict_sequence` entry point
retains its independent sequence contract; it does not automatically consume
prepared cross-attention. All paths share runtime-owned weights and graph builders.

## Integration example

Prediction uses conditioning prepared on the same runtime. Here `latent` already has the batch/channel/frame layout required by that conditioning.

```cpp
#include "engine/framework/modules/transformers/dit_runtime.h"

std::vector<float> denoise_once(engine::modules::DitRuntime & runtime,
    engine::modules::DitConditioning conditioning,
    const std::vector<float> & latent, float timestep) {
    runtime.prepare_conditioning(std::move(conditioning));
    return runtime.predict(latent, timestep);
}
```

## Ownership and lifecycle

Retain the runtime in the session. Prepare new request conditioning before prediction; keep compatible prepared graphs rather than recreating a denoiser at every step. Prefix caches have explicit reserve/reset/release APIs. Model-local lifetime policy determines when to release graphs or prefix buffers; the runtime owns the resources it creates. Device denoiser builders borrow weights/conditioning that must outlive the runtime. Constants/state shared across phases require separately allocated storage; graph INPUT marking alone does not prevent allocator reuse. Step-binding source spans remain immutable and alive until sampling returns or throws after draining.

## Data and mathematical contracts

`DitConditioning` uses context/frame features B,T,C, vectors B,C and latents B,C,T. Conditions are branch-major: positive batches followed by negative batches. A fixed prefix contributes to conditioning frames but not sampled target latents. Match time-feature ordering, frequency denominator, modulation dtype, guidance equation and schedule endpoints to the checkpoint.

## Configuration and backends

| Setting/API | Responsibility |
|---|---|
| `DitRuntimeConfig::model` | DiT block architecture and conditioning structure |
| `time_features`, `time_period`, `time_frequency_denominator`, `time_scale` | Time embedding equation and scale |
| `modulation_storage_type` | Cached modulation precision boundary |
| `conditioning_cache` | Unprojected conditions or projected KV reuse |
| `prepare_conditioning`, `predict`, `predict_cfg` | Latent conditioning and single-step prediction |
| `prepare_sequence_conditioning`, `predict_conditioned_sequence` | Explicit sequence conditioning with projected cross-attention K/V |
| `timestep_embedding_order` | Cosine-first or sine-first graph timestep embeddings; sampling keeps its own time-feature selection |
| `DitSamplingRequest::noise`, `schedule`, `steps` | Sampling initial state and flow intervals, including terminal schedule point |
| `sampler`, `guidance`, `apg_scale`, `rng_policy` | Solver/guidance/noise semantics |
| `FlowSamplerRuntimeConfig::update_rule`, `step_size`, `state_precision` | Euler/custom/midpoint/RK4 integration and state rounding |
| `FlowSamplerRuntime::run_sequence`, `latent` | Execute a configured sequence and access final latent |
| `release_runtime_graphs`, `reset_graph_reuse_state`, `reset_runtime_caches` | Separate graph release, reuse bookkeeping and cache reset |

For device sampling, `FlowSamplerGraphSequence` carries per-step native byte bindings and optional graph indices. `DeviceDenoiserRuntime::sample(initial_latent, sequence)` owns the prepared phases; `DeviceFlowSamplerRuntime::run()` borrows the graph. Step target ranges must not overlap each other or the latent. This avoids host readback per solver step without changing model conditioning ownership.

`DitRuntimeConfig` selects time features, guidance, conditioning cache and denoiser optimizations. Sampling requests carry schedule/noise/seed and RNG policy. Host and device RNG algorithms are not interchangeable merely because seeds match. Backend optimization changes must preserve the chosen numerical contract or be documented separately.

## Errors and limitations

Sequence conditioning accepts context/global data and sequence dimensions, rather
than latent frame/vector composition or masks. Per-step timesteps, globals and
attention masks belong to `DitSequenceRequest`. Conditioned sequence execution
requires projected K/V caching when cross-attention is configured. Calling a
prediction method with the wrong prepared input contract fails explicitly.

Unsupported conditioning structures should remain local or receive a narrowly defined extension; do not reshape an unrelated model into a supported DiT configuration. Prefix caching requires mathematically invariant cached states. A cache is invalid if changing target tokens can affect the prefix states through its attention mask.

## Callers and validation

[DiT runtime tests](../../tests/unittests/test_dit_runtime.cpp) cover the shared implementation. Current integrations include [Stable Audio](../../src/models/stable_audio) and [SoulX-Singer](../../src/models/soulx_singer). Validate fixed-input denoiser outputs separately from stochastic full generation, then measure warmed end-to-end runtime and peak memory.
