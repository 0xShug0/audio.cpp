# MoE engine

## Purpose and boundary

`MoeEngine` owns routed-expert storage and execution mechanisms. Models register bindings and mathematics, and keep attention, shared-expert branches, residuals, generation and architecture state local. `MoePreparedGraph` integrates engine operations into graph execution without making generic session or execution contexts interpret policies.

## Public API

- [MoeEngine](../../include/engine/framework/moe_engine/moe_engine.h): register layers, finalize weights, route/build or create phased calls.
- [MoePreparedGraph](../../include/engine/framework/moe_engine/moe_prepared_graph.h): graph requirements, allocation and execution sequences.
- [Policies](../../include/engine/framework/moe_engine/moe_policy.h): independent placement and eviction selections, requirements and observations.

## Integration example

After registering layers and finalizing weights, model graph construction supplies hidden activations. The graph owner handles allocation and execution.

```cpp
#include "engine/framework/moe_engine/moe_engine.h"
#include "engine/framework/moe_engine/moe_prepared_graph.h"

ggml_tensor * routed_experts(engine::moe::MoeEngine & engine,
    engine::moe::MoePreparedGraph & graph,
    engine::moe::LayerId layer, ggml_tensor * hidden) {
    return engine.build(graph, layer, hidden);
}
```

For phased execution use `add_call()`, `build_inputs()`, `build_result()` and the graph owner's sequence API; follow an existing model's complete sequence rather than calling internal executor methods.

## Ownership and lifecycle

The engine owns expert resources and policy histories. Layer/call handles belong to that engine and cannot outlive it. Keep registered weight sources/stores and the execution context alive as required by their borrowed bindings. Graph owners bind calls and guard execution; release bindings before destroying the engine. Begin a generation through `begin_generation()` using the model's existing cache-invalidation policy.

## Data and mathematical contracts

Routing IDs are I32 [selected,tokens] logical experts; weights have the same assignment order. Placement partitions unique logical experts exactly once; cache hits stay on GPU under the policy contract. Execution batching enforces cache capacity and restores assignment positions before combination. Preserve model projection precision and rounding boundaries, not just the final weighted sum.

## Configuration and backends

| `EngineConfig` field | Contract |
|---|---|
| `residency` | `Resident` or bounded `Staged` storage |
| `cache_slots` | Capacity for staged expert storage; execution batches fit capacity |
| `cpu_layers` | Registered layer ordinals assigned to CPU; map model indices explicitly |
| `pin_host_weights` | Host-weight pinning choice |
| `read_threads` | Expert storage read parallelism |
| `pread_experts` | Opt in to [positional reads on Apple platforms](../usage.md#shared-moe-session-controls) with unpinned staged storage and no host cache |
| `policies.placement`, `policies.eviction` | Independent `PolicySelection{name, parameters}` |

`register_layer(LayerBindings, LayerMath)` returns an engine-owned `LayerId`. Bindings specify each projection's tensor name, disk name, shape and role; mathematics supplies router/expert behavior. Call `finalize_weights()` after registration. `route()` allows model-local composition around routed experts; `build()` provides integrated expert graph construction. The phased alternative uses `add_call(layer,shape,workspace)` and a graph sequence containing ordinary graph and expert call steps.

### Adding a policy

Implement `PlacementPolicy::select(input,decision)` or `EvictionPolicy::select(input)`, then add its parameter-validating factory to the placement or eviction registry in [moe_policy.cpp](../../src/framework/moe_engine/moe_policy.cpp). The public header defines the extension contract; the thin implementation registry selects factories. Placement receives unique experts, assignment counts, resident IDs, epoch and program identity. Its CPU/GPU lists partition those unique experts, not individual assignments. Eviction chooses among unpinned candidates; the executor enforces capacity and synchronization.

`PolicyRequirements` separately requests `cpu_execution`, `phase_times`, `cache_accesses` and `completed_work`. Use `observe()` for requested successful work observations and `event()` for generation/cache/program/failure/release lifecycle notifications. An eviction instance receives cache context including group, epoch and resident IDs; algorithm-specific history belongs to the policy, not the storage mechanism.

Residency and execution are separate: full resident CPU/GPU layers, bounded staged CPU and staged GPU/hybrid execution need different resources. Whole-layer CPU placement takes precedence over fractional placement. `PolicyConfig` selects placement and eviction independently; policy requirements declare CPU execution, timing, access and completed-work needs. These C++ selections are not automatically public CLI options.

## Errors and limitations

Policies choose destinations or eviction candidates, not transfers, synchronization or scratch lifetime. Observation delivery is requirement-dependent, not an unconditional completion callback. Shared scratch is valid for serial nonoverlapping lifetimes only. Generic `PreparedGraph` scheduler/workspace restrictions still matter; `MoePreparedGraph::allocate_shared()` coordinates supported shared allocation.

## Callers and validation

Current callers include [Drama3](../../src/community_models/fish_drama3), [Ming3](../../src/models/ming3_audio), [Nemotron Transcribe](../../src/community_models/nemotron_transcribe), [Zonos2](../../src/community_models/zonos2), [Zonos3](../../src/community_models/zonos3) and [ZONOS3-Small](../../src/community_models/zonos3_small). [Engine math](../../tests/unittests/test_moe_engine_math.cpp), [composition](../../tests/unittests/test_moe_engine_composition.cpp) and [graph integration](../../tests/unittests/test_moe_prepared_graph.cpp) exercise distinct contracts. Staging tests must overflow cache capacity and revisit evicted experts; lifecycle tests must compare outputs after reuse.
