# Internal model routing tables

## Purpose and boundary

`ModelRouteTable` maps a model-local variant/task key to a registered implementation descriptor. It keeps selection thin while architecture-specific behavior stays in dedicated implementations. This is internal model dispatch, separate from HTTP routing and user component execution plans.

## Public API

[runtime/model_routing.h](../../include/engine/framework/runtime/model_routing.h) provides `ModelRouteEntry<Key, Impl>` and `ModelRouteTable<Key, Impl>::require(key)`. `Impl` is model-defined; the framework neither owns its state nor requires a base class.

## Integration example

The descriptors and registration array have static lifetime. Resolve once at the model boundary and retain the returned descriptor.

```cpp
#include "engine/framework/runtime/model_routing.h"

enum class ExampleVariant { Small, Large };
struct ExampleImplementation { int width; };

const ExampleImplementation & select_variant(ExampleVariant variant) {
    static const ExampleImplementation small{128}, large{256};
    static const engine::runtime::ModelRouteEntry<ExampleVariant, ExampleImplementation> entries[] = {
        {ExampleVariant::Small, &small}, {ExampleVariant::Large, &large}
    };
    static const engine::runtime::ModelRouteTable<ExampleVariant, ExampleImplementation>
        routes("example variant", entries);
    return routes.require(variant);
}
```

## Ownership and lifecycle

The table borrows the entries and implementation pointers. Both must outlive it, and a retained descriptor reference must remain valid for its consumer. Store mutable weights, graphs and generation state in session/runtime objects created through the descriptor; do not put them in shared immutable registrations.

## Data and mathematical contracts

Keys compare with `operator==`; there is no automatic alias normalization or fuzzy matching. A string-view key must refer to live storage. Descriptors should express actual architecture/task differences, including factories and bindings, while common math remains in framework modules.

## Configuration and backends

Resolve package metadata, task or variant to a canonical key at load/session/request construction. Defaults for legacy packages belong at that boundary, not as silent catch-and-fallback behavior in `require()`. Backend capability checks remain the selected implementation's responsibility.

## Errors and limitations

Construction rejects null implementation pointers and duplicate keys. `require()` rejects an unregistered key. Lookups are linear and intended for small immutable tables outside hot graph execution. Adding a variant requires its descriptor and registration; avoid repeating variant switches through assets, graph construction and generation.

## Callers and validation

[MossFormer2 routing](../../src/models/mossformer2/routing.cpp) selects SS/SE/SR implementations; [SoulX-Singer routing](../../src/models/soulx_singer/routing.cpp) selects task implementations. [Routing tests](../../tests/unittests/test_model_routing.cpp) cover key types, missing entries and invalid registrations. Test each distinct implementation path; several aliases resolving to one descriptor do not require duplicate end-to-end runs.
