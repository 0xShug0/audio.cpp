#include "engine/framework/core/matmul_weight_store.h"

namespace engine::core {

MatmulWeightStore::MatmulWeightStore(const ExecutionContext & execution, std::string name,
                                     size_t context_bytes, Repack repack)
    : backend_(execution.backend()), backend_type_(execution.backend_type()), name_(std::move(name)),
      context_bytes_(context_bytes), repack_(repack), plain_(backend_, backend_type_, name_, context_bytes) {
    if (repack != Repack::Disabled) types_ = cpu_extra_buffer_types(backend_);
}

ggml_backend_buffer_type_t MatmulWeightStore::matmul_buffer_type(ggml_type type, int64_t rows, int64_t cols) const {
    if (repack_ != Repack::Supported && !ggml_is_quantized(type)) return nullptr;
    for (auto * buffer : types_) {
        // The optimized CPU implementation has its own Q8 layout at upload.
        if (repack_ == Repack::QuantizedPreferOptimized && type == GGML_TYPE_Q8_0 &&
            std::string_view(ggml_backend_buft_name(buffer)) == "AMX" &&
            std::string_view(ggml_backend_get_impl(backend_)) == "optimized_v1") continue;
        if (buffer_type_supports_matmul_weight(backend_, buffer, type, cols, rows)) return buffer;
    }
    return nullptr;
}

bool MatmulWeightStore::can_repack(ggml_type type, int64_t rows, int64_t cols) const {
    return matmul_buffer_type(type, rows, cols) != nullptr;
}

MatmulWeightStore::Extra & MatmulWeightStore::extra_store(ggml_backend_buffer_type_t type) {
    for (auto & entry : extra_) {
        if (entry.type == type) return entry;
    }
    extra_.push_back({type, std::make_unique<BackendWeightStore>(
        backend_, backend_type_, name_ + "." + ggml_backend_buft_name(type), context_bytes_, type)});
    return extra_.back();
}

TensorValue MatmulWeightStore::load_matmul(const assets::TensorSource & source, const std::string & name,
                                           const std::vector<int64_t> & shape, assets::TensorStorageType storage) {
    if (shape.size() != 2 || repack_ == Repack::Disabled) return plain_.load_tensor(source, name, storage, shape);
    if (!types_.empty()) {
        const auto type = assets::ggml_type_for_tensor_storage(plain_.backend_safe_loaded_storage_type(source, name, storage));
        if (auto * buffer = matmul_buffer_type(type, shape[0], shape[1])) {
            auto & entry = extra_store(buffer);
            auto value = entry.store->load_tensor(source, name, storage, shape);
            if (value.tensor->type != type) {
                throw std::logic_error(name_ + " " + name + " changed type while loading into " + ggml_backend_buft_name(buffer));
            }
            ggml_set_name(value.tensor, name.c_str());
            ++entry.weights;
            return value;
        }
    }
    auto value = plain_.load_tensor(source, name, storage, shape);
    if (repack_ == Repack::QuantizedPreferOptimized) matrices_.push_back(value.tensor);
    return value;
}

void MatmulWeightStore::upload() {
    plain_.upload(matrices_);
    matrices_ = {};
    for (auto & entry : extra_) entry.store->upload();
}

std::vector<std::pair<std::string, size_t>> MatmulWeightStore::extra_buffers() const {
    std::vector<std::pair<std::string, size_t>> out;
    for (const auto & entry : extra_) out.emplace_back(ggml_backend_buft_name(entry.type), entry.weights);
    return out;
}

}  // namespace engine::core
