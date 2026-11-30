# Component execution plans

## Purpose and boundary

An execution plan selects an implementation for named model components at session construction. It is a model-declared option, not a universal scheduler or automatic backend optimizer. The parser validates selection structure; the model constructs the selected runtime.

## Public API

[runtime/options.h](../../include/engine/framework/runtime/options.h) defines `ComponentExecSpec`, `ComponentExecImplementation`, `ComponentExecPlan` and `parse_exec_plan()`. Each component declares its default implementation, supported explicit backends, artifact roles and parameter names.

## Integration example

This is an illustrative component declaration, not a new public model family. The parser returns defaults even when the option is omitted.

```cpp
#include "engine/framework/core/module.h"
#include "engine/framework/runtime/options.h"

std::unordered_map<std::string, engine::runtime::ComponentExecPlan> choose_decoder(
    const std::unordered_map<std::string, std::string> & options) {
    using engine::core::BackendType;
    return engine::runtime::parse_exec_plan(options, "example.exec_plan",
        {{"decoder", "ggml",
            {{"ggml", {BackendType::Cpu}, {}, {}, {}}}}});
}
```

For that declaration, the option value `{"decoder":{"impl":"ggml","backend":"cpu"}}` selects its CPU implementation. Real models declare their own component names and alternatives. Expose the family session option in its spec and validate model-specific parameter values when consuming the parsed plan.

## Ownership and lifecycle

Parse once at the load/session boundary. Keep the resolved implementation/runtime with the session; do not parse JSON during graph execution. The returned plan owns strings/maps, but `ComponentExecSpec` uses string views and initializer lists: supply declarations whose data remains valid during the parser call. Artifact loading and graph teardown belong to the selected implementation.

## Data and mathematical contracts

Implementation choice must preserve the component's input/output contract. Parameters retain JSON types for semantic validation; the parser checks names, not every algorithm-specific value or cross-field constraint. Alternate precision, padding or runtime state can change outputs and must be validated separately.

## Configuration and backends

A family exposes `<family>.exec_plan` through session options. A component object accepts `impl`, `backend`, `artifacts` and `params`. Missing components/fields retain defaults; `impl:"default"` selects the declared default. An omitted backend remains unset for model resolution. Explicit backends must occur in the selected implementation's allowlist. Artifact paths are named strings; resolution/loading is caller responsibility.

## Errors and limitations

Malformed JSON, unknown components/fields/implementations, unsupported explicit backends, missing required artifact roles and unknown parameter names are rejected. Parser acceptance does not establish that a compiled runtime or artifact is installed. This mechanism does not imply every model supports the same implementation names, automatic fallback or per-component placement.

## Callers and validation

[Kitten TTS 2 session](../../src/community_models/kitten_tts2/session.cpp) selects a vocoder implementation and checks compile availability. [Execution-plan parser tests](../../tests/unittests/test_cli_request_options.cpp) cover defaults and rejected inputs; [server-config tests](../../tests/unittests/test_server_config.cpp) cover integration with artifact accounting. Test a new implementation's lifecycle and output independently of parser tests.
