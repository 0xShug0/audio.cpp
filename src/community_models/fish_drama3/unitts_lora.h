#pragma once

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/io/json.h"
#include "engine/framework/io/sha256.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace engine::models::fish_drama3 {

// These buffers live in the session alongside the immutable GGUF weights. Keeping
// their dimensions stable lets prepared prefill and decode graphs survive switches.
struct LoraProjection {
    static constexpr int64_t capacity = 64;  // Upper bound of drama3-tower-qkv-o-v1.
    ggml_tensor * a = nullptr;
    ggml_tensor * b = nullptr;

    void allocate(core::BackendWeightStore & store, ggml_tensor * weight) {
        const auto zeros = [&](int64_t rows, int64_t cols) {
            return store.make_f32(core::TensorShape::from_dims({rows, cols}),
                                  std::vector<float>(rows * cols, 0.0F)).tensor;
        };
        a = zeros(capacity, weight->ne[0]);
        b = zeros(weight->ne[1], capacity);
    }

    ggml_tensor * apply(ggml_context * ctx, ggml_tensor * weight, ggml_tensor * x) const {
        auto * base = ggml_mul_mat(ctx, weight, x);
        if (!a) return base;
        return ggml_add(ctx, base, ggml_mul_mat(ctx, b, ggml_mul_mat(ctx, a, x)));
    }
};

class LoraUpdate {
public:
    LoraUpdate(const std::filesystem::path & root, const std::string & id) {
        if (id.empty()) return;  // An unadapted request must also clear the previous voice.
        if (root.empty() || id.size() != 64 || id.find_first_not_of("0123456789abcdef") != std::string::npos)
            throw std::runtime_error("Invalid LoRA id or disabled LoRA session");
        const auto folder = root / id;
        if (std::filesystem::is_symlink(folder)) throw std::runtime_error("Invalid LoRA directory");
        std::string descriptor;
        verify(folder / "adapter.json", 65536, id, &descriptor);
        const auto info = io::json::parse(descriptor);
        const double rank = info.require("rank").as_number();
        const float alpha = io::json::require_f32(info, "alpha");
        if (io::json::require_string(info, "format") != "drama3-tower-qkv-o-v1" ||
            !(rank >= 1 && rank <= LoraProjection::capacity) || rank != std::floor(rank) ||
            !(alpha > 0 && alpha <= 256))
            throw std::runtime_error("Unsupported LoRA descriptor");
        rank_ = static_cast<int64_t>(rank);
        scale_ = alpha / static_cast<float>(rank_);
        const auto file = folder / "adapter.safetensors";
        verify(file, 128 * 1024 * 1024, io::json::require_string(info, "sha256"));
        source_ = assets::open_tensor_source(file);
    }

    void prepare(const LoraProjection & target, const std::string & name) {
        // In MLX the row-major linear layer computes x @ A @ B. GGML expects
        // transposed matrices. Scale B once and pad unused rank columns with zeros.
        prepare_matrix(target.a, name + ".lora_a", target.a->ne[0], rank_, 1.0F);
        prepare_matrix(target.b, name + ".lora_b", rank_, target.b->ne[1], scale_);
    }

    void commit() const {
        if (source_ && source_->tensors().size() != updates_.size())
            throw std::runtime_error("Unexpected Drama 3 LoRA tensors");
        // All names, dimensions, checksums and values passed before the first upload.
        for (const auto & update : updates_)
            ggml_backend_tensor_set(update.dst, update.values.data(), 0, update.values.size() * sizeof(float));
    }

private:
    struct Upload {
        ggml_tensor * dst;
        std::vector<float> values;
    };

    static void verify(const std::filesystem::path & file, size_t limit, const std::string & expected,
                       std::string * contents = nullptr) {
        if (std::filesystem::is_symlink(file) || !std::filesystem::is_regular_file(file))
            throw std::runtime_error("Missing or invalid Drama 3 LoRA file");
        const auto bytes = std::filesystem::file_size(file);
        if (!bytes || bytes > limit) throw std::runtime_error("Invalid Drama 3 LoRA file size");
        std::ifstream input(file, std::ios::binary);
        // Only keep the descriptor in memory. TensorSource opens the verified weights.
        io::Sha256 hash;
        std::vector<char> block(65536);
        for (size_t left = static_cast<size_t>(bytes); left > 0;) {
            const size_t size = std::min(block.size(), left);
            if (!input.read(block.data(), static_cast<std::streamsize>(size)))
                throw std::runtime_error("Incomplete Drama 3 LoRA file");
            hash.update({block.data(), size});
            if (contents) contents->append(block.data(), size);
            left -= size;
        }
        if (input.peek() != std::ifstream::traits_type::eof() || hash.hex() != expected)
            throw std::runtime_error("Drama 3 LoRA checksum mismatch");
    }

    void prepare_matrix(ggml_tensor * dst, const std::string & name, int64_t rows, int64_t cols, float scale) {
        std::vector<float> buffer(ggml_nelements(dst), 0.0F);
        if (source_) {
            if (source_->require_metadata(name).dtype != "F32")
                throw std::runtime_error("Expected F32 Drama 3 LoRA weights");
            const auto values = source_->require_f32(name, {rows, cols});
            for (int64_t i = 0; i < rows; ++i) {
                for (int64_t j = 0; j < cols; ++j) {
                    const auto value = scale * values[i * cols + j];
                    if (!std::isfinite(value)) throw std::runtime_error("Non-finite Drama 3 LoRA");
                    buffer[j * dst->ne[0] + i] = value;
                }
            }
        }
        updates_.push_back({dst, std::move(buffer)});
    }

    int64_t rank_ = 0;
    float scale_ = 0;
    std::shared_ptr<const assets::TensorSource> source_;
    std::vector<Upload> updates_;
};

}  // namespace engine::models::fish_drama3
