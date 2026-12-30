#pragma once

#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/execution_context.h"

namespace engine::core {

// Owns one ordinary store and lazily creates one store per compatible CPU buffer.
// Only load whole left operands of MUL_MAT with contiguous F32 inputs through
// load_matmul. Views, embeddings and biases belong in plain(). Validate packed
// graphs with validate_backend_graph_with_cpu_extra_buffers before allocation.
class MatmulWeightStore {
public:
    enum class Repack {
        Disabled,
        Supported,  // All eligible types, including floating-point weights.
        Quantized,
        QuantizedPreferOptimized,  // Prefer optimized_v1 Q8 packing over AMX.
    };

    MatmulWeightStore(const ExecutionContext & execution, std::string name, size_t context_bytes, Repack repack);

    BackendWeightStore & plain() noexcept { return plain_; }
    TensorValue load_matmul(const assets::TensorSource & source, const std::string & name,
                            const std::vector<int64_t> & shape,
                            assets::TensorStorageType storage = assets::TensorStorageType::Native);
    // Tied heads only need a separate copy if the lookup layout cannot be shared.
    bool can_repack(ggml_type type, int64_t rows, int64_t cols) const;
    void upload();
    std::vector<std::pair<std::string, size_t>> extra_buffers() const;

    // Expert banks require a separate MUL_MAT_ID capability check.
    ggml_backend_t backend() const noexcept { return backend_; }
    const auto & buffer_types() const noexcept { return types_; }
    BackendWeightStore & store_for(ggml_backend_buffer_type_t type) {
        return type ? *extra_store(type).store : plain_;
    }

private:
    ggml_backend_buffer_type_t matmul_buffer_type(ggml_type type, int64_t rows, int64_t cols) const;
    struct Extra {
        ggml_backend_buffer_type_t type;
        std::unique_ptr<BackendWeightStore> store;
        size_t weights = 0;
    };
    Extra & extra_store(ggml_backend_buffer_type_t type);

    ggml_backend_t backend_;
    BackendType backend_type_;
    std::string name_;
    size_t context_bytes_;
    Repack repack_;
    BackendWeightStore plain_;
    std::vector<ggml_backend_buffer_type_t> types_;
    std::vector<Extra> extra_;
    BackendWeightStore::MatmulWeights matrices_;
};

}  // namespace engine::core
