// Shared file/manifest helpers for checkpoint-dependent Chotu native probes.
#pragma once
#include "engine/framework/io/json.h"
#include "engine/framework/io/sha256.h"
#include <cmath>
#include <fstream>
#include <set>
namespace fs = std::filesystem;
namespace json = engine::io::json;
using json::Value;
using namespace engine::community_models::chotu_tts;

namespace {
Value number(double v) { return Value::make_number(v); }
Value string(const std::string & v) { return Value::make_string(v); }
void require(bool ok, const char * message) { if (!ok) throw std::runtime_error(message); }
void write(const fs::path & path, const void * bytes, size_t count) {
    std::ofstream out(path, std::ios::binary);
    out.write(static_cast<const char *>(bytes), static_cast<std::streamsize>(count));
    require(bool(out), "cannot write native artifact");
}
void write_json(const fs::path & path, const Value & value) {
    const auto text = json::stringify(value);
    write(path, text.data(), text.size());
}
std::vector<float> read(const fs::path & path, size_t count) {
    require(fs::file_size(path) == count * sizeof(float), "invalid native input byte count");
    std::vector<float> result(count);
    std::ifstream in(path, std::ios::binary);
    in.read(reinterpret_cast<char *>(result.data()), static_cast<std::streamsize>(count * sizeof(float)));
    require(bool(in), "cannot read native input");
    return result;
}
int64_t integer(const Value & value) {
    const double n = value.as_number();
    require(std::isfinite(n) && n == std::floor(n) && n >= -10000000 && n <= 10000000, "invalid integer");
    return static_cast<int64_t>(n);
}
void inventory(const engine::assets::TensorSource & source, const fs::path & output) {
    Value::Array tensors;
    for (const auto & meta : source.tensors()) {
        const auto tensor = source.require_tensor_data(meta.name);
        engine::io::Sha256 hash;
        hash.update(std::string_view(reinterpret_cast<const char *>(tensor.bytes.data()), tensor.bytes.size()));
        Value::Array shape;
        for (auto dim : meta.shape) shape.push_back(number(static_cast<double>(dim)));
        tensors.push_back(Value::make_object({{"name", string(meta.name)}, {"dtype", string(meta.dtype)},
            {"shape", Value::make_array(std::move(shape))}, {"sha256", string(hash.hex())}}));
    }
    write_json(output / "inventory.json", Value::make_array(std::move(tensors)));
}
} // namespace
