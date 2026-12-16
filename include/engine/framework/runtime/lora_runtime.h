#pragma once

#include "engine/framework/assets/weight_adapter.h"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <string>

namespace engine::core { class BackendWeightStore; }

namespace engine::runtime {

// Non-owning graph binding. An unbound projection returns the original output unchanged.
class LoraProjection {
public:
    ggml_tensor * apply(ggml_context * ctx, ggml_tensor * input, ggml_tensor * base) const;

private:
    friend class LoraRuntime;
    ggml_tensor * a_ = nullptr;
    ggml_tensor * b_ = nullptr;
};

struct LoraRuntimeOptions {
    std::filesystem::path fixed;
    std::filesystem::path root;
    int64_t max_rank = 0;
    float strength = 1.0F;
    bool require_all_targets = false;
};

// Bind before uploading the session weight store, then call finish_binding().
// The store must outlive the runtime and graphs. Serialize selection with inference.
// Only DeltaF32 linear updates are supported. Runtime residuals and merging
// into quantized weights need not produce identical rounding.
class LoraRuntime {
public:
    // The loader interprets the location and validates the model's adapter ID.
    // An empty ID during loading denotes a fixed adapter.
    using Loader = std::function<assets::WeightAdapter(const std::filesystem::path &, const std::string &, float)>;
    LoraRuntime(ggml_backend_t backend, LoraRuntimeOptions options, Loader loader);
    LoraRuntime(const LoraRuntime &) = delete;
    LoraRuntime & operator=(const LoraRuntime &) = delete;

    // Fixed targets use their actual rank. A dynamic target can override the default capacity.
    LoraProjection bind(core::BackendWeightStore & store, const std::string & name, ggml_tensor * weight,
                        int64_t capacity = 0);
    void finish_binding();
    // Empty selects the session default. Repeated IDs skip loading and uploads.
    void select(const std::string & id);

private:
    void activate(assets::WeightAdapter adapter);
    ggml_backend_t backend_;
    LoraRuntimeOptions options_;
    Loader loader_;
    std::optional<assets::WeightAdapter> fixed_;
    std::string active_id_;
    bool ready_ = false;
    struct Binding {
        LoraProjection projection;
        bool active = false;
    };
    std::map<std::string, Binding> bindings_;
};

}  // namespace engine::runtime
