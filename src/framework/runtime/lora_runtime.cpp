#include "engine/framework/runtime/lora_runtime.h"

#include "engine/framework/core/backend_weight_store.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace engine::runtime {

ggml_tensor * LoraProjection::apply(ggml_context * ctx, ggml_tensor * input, ggml_tensor * base) const {
    if (!a_) return base;
    if (input->ne[0] != a_->ne[0] || base->ne[0] != b_->ne[1])
        throw std::runtime_error("LoRA projection dimensions do not match");
    auto * delta = ggml_mul_mat(ctx, b_, ggml_mul_mat(ctx, a_, input));
    if (!ggml_are_same_shape(base, delta)) throw std::runtime_error("LoRA output shape mismatch");
    return ggml_add(ctx, base, delta);
}

LoraRuntime::LoraRuntime(ggml_backend_t backend, LoraRuntimeOptions options, Loader loader)
    : backend_(backend), options_(std::move(options)), loader_(std::move(loader)) {
    if (!backend_) throw std::runtime_error("Invalid LoRA backend");
    if (options_.fixed.empty() && options_.root.empty()) return;
    if (!options_.fixed.empty() && !options_.root.empty())
        throw std::runtime_error("Choose either fixed or switchable LoRA");
    if (!loader_ || options_.max_rank < 1 || !std::isfinite(options_.strength))
        throw std::runtime_error("Invalid LoRA configuration");
    if (!options_.fixed.empty()) fixed_ = loader_(options_.fixed, {}, options_.strength);
}

LoraProjection LoraRuntime::bind(core::BackendWeightStore & store, const std::string & name,
                                 ggml_tensor * weight, int64_t capacity) {
    if (ready_) throw std::runtime_error("LoRA projections are already bound");
    if (fixed_) {
        const auto it = fixed_->updates.find(name);
        if (it == fixed_->updates.end()) {
            if (options_.require_all_targets) throw std::runtime_error("Missing LoRA target: " + name);
            return {};
        }
        const auto * f = std::get_if<assets::LowRankWeightUpdate>(&it->second.factors);
        if (!f) throw std::runtime_error("Expected linear LoRA factors: " + name);
        capacity = f->r;
    } else if (options_.root.empty()) {
        return {};
    } else if (!capacity) {
        capacity = options_.max_rank;
    }
    if (capacity < 1 || capacity > options_.max_rank)
        throw std::runtime_error("LoRA rank exceeds configured capacity: " + name);
    if (!weight || !ggml_is_matrix(weight) || name.empty() || bindings_.count(name))
        throw std::runtime_error("Invalid or duplicate LoRA target: " + name);
    const auto zeros = [&](int64_t rows, int64_t cols) {
        if (rows <= 0 || cols <= 0 || rows > (std::numeric_limits<int64_t>::max)() / cols / static_cast<int64_t>(sizeof(float)))
            throw std::runtime_error("Invalid LoRA dimensions: " + name);
        return store.make_f32(core::TensorShape::from_dims({rows, cols}), std::vector<float>(rows * cols)).tensor;
    };
    LoraProjection projection;
    projection.a_ = zeros(capacity, weight->ne[0]);
    projection.b_ = zeros(weight->ne[1], capacity);
    bindings_.emplace(name, Binding{projection});
    return projection;
}

void LoraRuntime::finish_binding() {
    if (ready_) throw std::runtime_error("LoRA projections are already bound");
    for (const auto & [name, binding] : bindings_) {
        if (!binding.projection.a_->buffer || !binding.projection.b_->buffer)
            throw std::runtime_error("LoRA weights have not been uploaded: " + name);
    }
    if (fixed_) {
        activate(std::move(*fixed_));
        fixed_.reset();
    }
    ready_ = true;
}

void LoraRuntime::select(const std::string & id) {
    if (!ready_) throw std::runtime_error("LoRA binding is incomplete");
    if (active_id_ == id) return;
    if (options_.root.empty()) throw std::runtime_error("LoRA switching is disabled");
    std::string next = id;
    if (id.empty()) {
        activate({});
    } else {
        auto adapter = loader_(options_.root, id, options_.strength);
        if (adapter.updates.empty()) throw std::runtime_error("Empty LoRA adapter");
        activate(std::move(adapter));
    }
    active_id_.swap(next);
}

void LoraRuntime::activate(assets::WeightAdapter adapter) {
    if (options_.require_all_targets && !adapter.updates.empty() && adapter.updates.size() != bindings_.size())
        throw std::runtime_error("LoRA adapter must cover all bound projections");
    if (!adapter.replacements.empty())
        throw std::runtime_error("Runtime LoRA does not support full weight replacements");

    // Prepare all factors before touching any live graph. Canonical row-major
    // A [rank,in] and B [out,rank] already have GGML's required memory order.
    for (auto & [name, update] : adapter.updates) {
        const auto target = bindings_.find(name);
        if (target == bindings_.end()) throw std::runtime_error("Unknown LoRA target: " + name);
        if (update.merge_mode != assets::WeightMergeMode::DeltaF32)
            throw std::runtime_error("Runtime LoRA does not support the requested merge arithmetic: " + name);
        const auto & dst = target->second.projection;
        const int64_t capacity = dst.a_->ne[1];
        auto * f = std::get_if<assets::LowRankWeightUpdate>(&update.factors);
        if (f && f->r > capacity)
            throw std::runtime_error("LoRA rank " + std::to_string(f->r) + " exceeds capacity " +
                                     std::to_string(capacity) + " for " + name);
        if (!f || f->r <= 0 || f->in != dst.a_->ne[0] || f->out != dst.b_->ne[1] ||
            f->a.size() != size_t(f->r * f->in) || f->b.size() != size_t(f->out * f->r))
            throw std::runtime_error("Invalid LoRA factors or rank for " + name);
        for (float value : f->a)
            if (!std::isfinite(value)) throw std::runtime_error("Non-finite LoRA factor: " + name);
        for (float & value : f->b) {
            value *= update.scale;
            if (!std::isfinite(value)) throw std::runtime_error("Non-finite LoRA update: " + name);
        }
        if (f->r < capacity) {
            f->a.resize(capacity * f->in);
            f->b.resize(f->out * capacity);
            // Expand from the last row so unread values are never overwritten.
            for (int64_t i = f->out; i-- > 0;) {
                auto * row = f->b.data() + i * capacity;
                if (i) std::copy_backward(f->b.data() + i * f->r, f->b.data() + (i + 1) * f->r, row + f->r);
                std::fill(row + f->r, row + capacity, 0.0F);
            }
        }
    }
    // Only previously active targets need clearing. Allocate scratch before
    // the first upload so preparation failures cannot leave a partial switch.
    size_t bytes = 0;
    for (const auto & [name, binding] : bindings_) {
        if (!binding.active || adapter.updates.count(name)) continue;
        const auto & dst = binding.projection;
        bytes = std::max({bytes, ggml_nbytes(dst.a_), ggml_nbytes(dst.b_)});
    }
    if (!bytes && adapter.updates.empty()) return;
    const std::vector<float> zeros(bytes / sizeof(float));
    ggml_backend_synchronize(backend_);
    for (auto & [name, binding] : bindings_) {
        const auto & dst = binding.projection;
        const auto it = adapter.updates.find(name);
        if (it == adapter.updates.end()) {
            if (!binding.active) continue;
            for (auto * tensor : {dst.a_, dst.b_})
                ggml_backend_tensor_set(tensor, zeros.data(), 0, ggml_nbytes(tensor));
            binding.active = false;
        } else {
            const auto & f = std::get<assets::LowRankWeightUpdate>(it->second.factors);
            ggml_backend_tensor_set(dst.a_, f.a.data(), 0, ggml_nbytes(dst.a_));
            ggml_backend_tensor_set(dst.b_, f.b.data(), 0, ggml_nbytes(dst.b_));
            binding.active = true;
        }
    }
}

}  // namespace engine::runtime
