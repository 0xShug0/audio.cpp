# Model loading

## Purpose and boundary

Use spec-backed registration for a family's public contract, `TensorSource` for checkpoint access, and `BackendWeightStore` for backend-resident weights. Model assets still interpret architecture configuration and map checkpoint names to module bindings. Loading a package does not implement its architecture.

## Public API

### Registration and weight APIs

| API/configuration | Caller responsibility |
|---|---|
| `SpecBackedVoiceModelConfig<Assets>::family`, `aliases` | Canonical spec family and accepted loader hints |
| `load_assets(path)` | Parse architecture/resources and return shared immutable assets |
| `create_session(task,options,assets,contract)` | Validate supported task/mode and construct session-owned runtime state |
| `package_load`, `model_resources` | Package target selection and resource planning where needed |
| `make_spec_backed_voice_loader(config)` | Produce the shared loader implementation |
| `TensorSource::require_metadata`, `require_f32` | Check tensor shape/type and obtain the intended representation |
| `BackendWeightStore::load_tensor` | Queue a source tensor binding with expected shape/storage |
| `load_tensor_as_shape` | Bind a source tensor with an explicit runtime reshape |
| `make_f32`, `make_from_f32`, `make_tensor` | Store derived or supplied values with explicit logical shape |
| `upload()` | Allocate and upload the registered weight set before execution |

Use [weight adapters](../maintainers/weight_adapters.md) and binding helpers for checkpoint layout transformations. Keep source names and tensor packing at the asset/binding boundary; graph blocks should consume typed weight structures rather than reconstruct checkpoint names in the hot path.

- [Spec-backed model](../../include/engine/framework/runtime/spec_backed_model.h): `SpecBackedVoiceModelConfig<Assets>` supplies asset loading and session factories.
- [Tensor sources](../../include/engine/framework/assets/tensor_source.h): named tensors, metadata and typed reads.
- [Weight bindings](../../include/engine/framework/modules/weight_binding.h): reusable transformations and module weight construction.
- [BackendWeightStore](../../include/engine/framework/core/backend_weight_store.h): declare tensors, then `upload()`.

See [model specs](../maintainers/model_specs.md) and [loader/catalog](../maintainers/loader_and_catalog.md) for registration and package resolution.

## Integration example

This function adds a native-storage matrix to an existing store. The shape is the checkpoint's expected source shape; the caller supplies the actual name and dimensions.

```cpp
#include "engine/framework/core/backend_weight_store.h"

engine::core::TensorValue load_matrix(
    engine::core::BackendWeightStore & weights,
    const engine::assets::TensorSource & source,
    const std::string & name, int64_t rows, int64_t columns) {
    return weights.load_tensor(source, name,
        engine::assets::TensorStorageType::Native, {rows, columns});
}
```

Register all required tensors, call `weights.upload()`, then build graphs using the returned bindings. Do not upload once per layer.

## Ownership and lifecycle

The store owns weight metadata and allocated weight buffers. Returned `TensorValue` objects borrow tensors from it; all graphs using them must finish before store destruction. Keep backend handles alive longer than the store. Loading queues a borrowed source pointer: the `TensorSource` must remain alive until `upload()` completes. Assets can be shared across sessions only where their own ownership contract permits; mutable graph/KV state belongs to the session.

## Data and mathematical contracts

Source dimensions, GGML physical dimensions and logical `TensorShape` are different contracts. Use the binding helpers rather than guessing transposes. `Native` resolves source storage subject to store compatibility rules: native BF16 becomes F16 on Vulkan/Metal, and quantized tensors with incompatible row shapes become F32; selecting F16/BF16/quantized storage is a numerical decision, not merely a file-size choice. Preserve packed projection order, convolution layout and normalization epsilon.

## Configuration and backends

Public options belong in the model spec and are interpreted at the model boundary. The backend weight store receives the resolved backend and storage type; it does not parse CLI options. Metadata arena bytes reserve tensor descriptors, not activation workspace. Size them for the actual tensor inventory.

## Errors and limitations

Missing tensors, incompatible shapes and unsupported conversions must remain visible errors. A spec-backed model does not automatically validate every unprefixed session key: the helper checks family-prefixed session keys against the contract. Request-option validation has a separate contract; do not assume both paths have identical filtering.

## Callers and validation

Read [M5-TTS registration](../../src/models/m5_tts/session.cpp) and the [binding helpers](../../include/engine/framework/modules/weight_binding.h) for concrete wiring. Validate converter tensor names/types/shapes independently before running inference. For a port, check raw-source and packaged loading separately when both are supported; successful metadata parsing alone is not output validation.
