#pragma once

#include "engine/framework/assets/tensor_source.h"

#include <ggml.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace engine::community_models::tinyasr {

// Tensors held in memory; zeros unless values are given.
class MemoryWeights final : public assets::TensorSource {
public:
    void add(const std::string & name, const std::vector<int64_t> & shape, std::vector<float> values = {}) {
        size_t count = 1;
        for (const auto dim : shape) count *= static_cast<size_t>(dim);
        values.resize(count, 0.0F);
        tensors_[name] = {shape, std::move(values)};
    }
    void add_linear(const std::string & name, int64_t out, int64_t in, std::vector<float> bias = {}) {
        add(name + ".weight", {out, in});
        add(name + ".bias", {out}, std::move(bias));
    }
    // Serves the matrices whose rows fill whole blocks in this type.
    void quantize(ggml_type type) { type_ = type; }
    const std::filesystem::path & source_path() const noexcept override { return path_; }
    bool has_tensor(std::string_view name) const noexcept override { return tensors_.count(std::string(name)) != 0; }
    assets::TensorMetadata require_metadata(std::string_view name) const override {
        const auto & shape = tensors_.at(std::string(name)).first;
        if (!ggml_is_quantized(type_) || shape.size() != 2 || shape[1] % ggml_blck_size(type_) != 0) {
            return {std::string(name), "F32", shape};
        }
        return {std::string(name), type_ == GGML_TYPE_Q4_0 ? "Q4_0" : "Q8_0", shape};
    }
    std::vector<assets::TensorMetadata> tensors() const override {
        std::vector<assets::TensorMetadata> result;
        for (const auto & entry : tensors_) result.push_back(require_metadata(entry.first));
        return result;
    }
    assets::RawTensorData require_tensor_data(std::string_view name) const override {
        const auto & values = tensors_.at(std::string(name)).second;
        assets::RawTensorData data{require_metadata(name), std::vector<std::byte>(values.size() * sizeof(float))};
        if (data.metadata.dtype == "F32") {
            std::memcpy(data.bytes.data(), values.data(), data.bytes.size());
        } else {
            const auto & shape = data.metadata.shape;
            data.bytes.resize(static_cast<size_t>(shape[0]) * ggml_row_size(type_, shape[1]));
            ggml_quantize_chunk(type_, values.data(), data.bytes.data(), 0, shape[0], shape[1], nullptr);
        }
        return data;
    }
    std::vector<float> require_f32(std::string_view name, const std::optional<std::vector<int64_t>> & shape) const override {
        const auto & [actual, values] = tensors_.at(std::string(name));
        if (shape && *shape != actual) throw std::runtime_error("shape of " + std::string(name));
        return values;
    }
    std::optional<std::vector<float>> optional_f32(std::string_view name,
                                                   const std::optional<std::vector<int64_t>> & shape) const override {
        return has_tensor(name) ? std::optional(require_f32(name, shape)) : std::nullopt;
    }
    int64_t require_i64_scalar(std::string_view) const override { throw std::logic_error("no integer tensors"); }

private:
    std::filesystem::path path_;
    ggml_type type_ = GGML_TYPE_F32;
    std::map<std::string, std::pair<std::vector<int64_t>, std::vector<float>>> tensors_;
};

}  // namespace engine::community_models::tinyasr
