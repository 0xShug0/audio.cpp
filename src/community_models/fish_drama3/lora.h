#pragma once

#include "engine/community_models/fish_drama3/tower.h"
#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/assets/weight_adapter.h"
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

inline assets::WeightAdapter read_tower_lora(const std::filesystem::path & root, const std::string & id,
                                             float strength) {
    auto folder = root;
    if (!id.empty()) {
        if (id.size() != 64 || id.find_first_not_of("0123456789abcdef") != std::string::npos)
            throw std::runtime_error("Invalid LoRA id");
        folder /= id;
        if (std::filesystem::is_symlink(folder)) throw std::runtime_error("Invalid LoRA directory");
    }
    const auto verify = [](const std::filesystem::path & file, size_t limit, const std::string * expected,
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
        if (input.peek() != std::ifstream::traits_type::eof() || (expected && hash.hex() != *expected))
            throw std::runtime_error("Drama 3 LoRA checksum mismatch");
    };

    std::string descriptor;
    verify(folder / "adapter.json", 65536, id.empty() ? nullptr : &id, &descriptor);
    const auto info = io::json::parse(descriptor);
    const double rank = info.require("rank").as_number();
    const float alpha = io::json::require_f32(info, "alpha");
    if (io::json::require_string(info, "format") != "drama3-tower-qkv-o-v1" ||
        !(rank >= 1 && rank <= kMaxLoraRank) || rank != std::floor(rank) ||
        !(alpha > 0 && alpha <= 256))
        throw std::runtime_error("Unsupported LoRA descriptor");
    const auto r = static_cast<int64_t>(rank);
    const float scale = strength * (alpha / static_cast<float>(r));
    if (!std::isfinite(scale) || strength < 0) throw std::runtime_error("Invalid Drama 3 LoRA scale");
    const auto file = folder / "adapter.safetensors";
    const auto checksum = io::json::require_string(info, "sha256");
    verify(file, 128 * 1024 * 1024, &checksum);
    const auto source = assets::open_tensor_source(file);

    // MLX stores [in, rank] and [rank, out]. Convert at the file boundary.
    const auto transpose = [&](const assets::TensorMetadata & tensor) {
        if (tensor.dtype != "F32") throw std::runtime_error("Expected F32 Drama 3 LoRA weights");
        const auto values = source->require_f32(tensor.name, tensor.shape);
        const auto rows = tensor.shape[0], cols = tensor.shape[1];
        std::vector<float> result(values.size());
        for (int64_t i = 0; i < rows; ++i)
            for (int64_t j = 0; j < cols; ++j)
                result[j * rows + i] = values[i * cols + j];
        return result;
    };

    assets::WeightAdapter adapter;
    const auto tensors = source->tensors();
    const std::string suffix = ".lora_a";
    for (const auto & tensor : tensors) {
        const auto & key = tensor.name;
        if (key.size() <= suffix.size() || key.compare(key.size() - suffix.size(), suffix.size(), suffix)) continue;
        const auto name = key.substr(0, key.size() - suffix.size());
        const auto & b = source->require_metadata(name + ".lora_b");
        if (tensor.shape.size() != 2 || b.shape.size() != 2 || tensor.shape[1] != r || b.shape[0] != r)
            throw std::runtime_error("Invalid Drama 3 LoRA shape: " + name);
        auto & update = adapter.updates[name];
        update.scale = scale;
        update.factors = assets::LowRankWeightUpdate{
            transpose(tensor), transpose(b), r, tensor.shape[0], b.shape[1]};
    }
    if (adapter.updates.size() * 2 != tensors.size())
        throw std::runtime_error("Unexpected Drama 3 LoRA tensors");
    return adapter;
}

}  // namespace engine::models::fish_drama3
