# Graph lifecycle

## Purpose and boundary

`ExecutionContext` owns a backend. `PreparedGraph` owns graph metadata, execution preparation and optional persistent tensors. `GraphWorkspace` shares activation allocation between serial graphs. Models retain their generation state and decide when a compatible graph can be reused.

## Public API

| Operation | What to do |
|---|---|
| Build ordinary operations | Use `build_context()`, expand outputs into `graph(id)` |
| Create additional graphs | `add_graph(name)` before allocation; execute serially |
| Reuse an allocation graph's storage | `add_entry_point(name,allocation_graph)` with an ordered subset of its nodes |
| Preserve values between independent graphs | Declare through `persistent_build_context()`, then allocate and initialize persistent storage |
| Prepare normal execution | `allocate()`, then write inputs and `compute(id)` |
| Prepare releasable execution | `allocate_releasable()`, later `release_buffers()`; recreate/initialize data before reuse |
| Share serial scratch | Add all owners to `GraphWorkspace`, then `prepare()` once for that graph set |
| Place nodes on multiple backends | `create_scheduler(backends)` and configure before `allocate()`; cannot share workspace/entry points |
| Rebuild compatible session state | `reset()` transient graphs while retaining persistent tensors |
| Destroy graph resources | `release()`; external weights/storage remain caller-owned |

`PreparedGraphConfig` controls `label`, transient `metadata_bytes`, `graph_nodes` and `persistent_metadata_bytes`. Metadata capacities count tensor/graph descriptors; `workspace_bytes()` and `persistent_bytes()` report different device storage categories. See [cache helpers](shared_helpers.md#cache-slots-and-runtime-caches) for bounded retention of multiple prepared shapes.

- [ExecutionContext](../../include/engine/framework/core/execution_context.h)
- [PreparedGraph](../../include/engine/framework/core/prepared_graph.h)
- [GraphWorkspace](../../include/engine/framework/core/graph_workspace.h)
- [ConstantTensorCache](../../include/engine/framework/core/constant_tensor_cache.h)

Graph zero exists after construction/reset. `add_entry_point()` creates an ordered subset of an allocation graph, not an independently allocated graph.

## Integration example

The caller builds and expands its operations into the graph before this preparation step. Keep the owner in the session and call `compute()` again for compatible requests after rewriting input values.

```cpp
#include "engine/framework/core/prepared_graph.h"

void prepare_graph(engine::core::PreparedGraph & graph) {
    graph.allocate_persistent();
    // Initialize declared persistent inputs/state with tensor-write APIs here.
    graph.allocate();
}
```

Persistent allocation does not initialize values. A model must supply its own state initializer before computation.

## Ownership and lifecycle

Finish construction before allocation; graph structure and addresses remain fixed until reset. `reset()` drains work, discards transient metadata/plans/captures and retains persistent state and owned scratch capacity. `release()` frees all resources; reset before rebuilding. `release_buffers()` is only for releasable allocation: tensor headers survive but data becomes invalid, requiring persistent reallocation and initialization.

An external workspace must be reset before resetting its graph owners. Register every graph before `GraphWorkspace::prepare()`. Keep weights, backends and callback data alive until graph teardown.

## Data and mathematical contracts

Scratch tensors can be overwritten once their last consumer completes. Values needed across independent graphs belong in persistent or separately owned storage. Serial shared allocation does not prove nested parent/expert execution safe: live parent values must remain disjoint. A constant cache owns its own tensors; do not treat caller-overwritten data as an immutable constant. For each graph build, bracket constant creation with `begin_graph()` and `finish_graph()`, then call `ensure_uploaded()` before execution. After upload, replay must use the same tensor sequence, dtypes, dimensions and sizes. The cache does not compare or upload changed payload bytes on replay; equal-shaped new values require a new cache or explicitly mutable storage.

## Configuration and backends

A scheduler uses backend handles ordered primary first and CPU last. It owns split allocations and cannot share a `GraphWorkspace` or entry points. Configure placement/evaluation before allocation. Use [MoE integration](moe_engine.md) for engine-managed contributions rather than making generic graph owners interpret MoE policies.

## Errors and limitations

Overlapping execution over shared scratch is unsupported. Shape equality alone is insufficient for cache identity when constants, masks, precision or backend change. Rebuild/invalidate according to those dependencies. Do not rebuild large or frequent graphs on every request to avoid defining a reuse contract.

## Callers and validation

[PreparedGraph tests](../../tests/unittests/test_prepared_graph.cpp) exercise preparation and lifecycle. Validate A→B→A output, including equal-size different-content inputs, followed by release/reprepare. Compare outputs as well as successful teardown. Performance checks should distinguish graph preparation from warmed execution and measure retained memory.
