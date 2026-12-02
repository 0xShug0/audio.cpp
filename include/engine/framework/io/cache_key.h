#pragma once

#include "engine/framework/io/sha256.h"

#include <filesystem>
#include <string>
#include <string_view>

namespace engine::io {

template <typename T>
std::string_view cache_bytes(const T * data, size_t count) {
    return {reinterpret_cast<const char *>(data), count * sizeof(T)};
}

// Length delimit each field (including binary inputs) before hashing the key.
inline void cache_key_field(Sha256 & hash, std::string_view field) {
    const auto size = static_cast<uint64_t>(field.size());
    hash.update(cache_bytes(&size, 1));
    hash.update(field);
}

// SHA-256 of the module containing this implementation (the executable or
// embedding library), computed once per process. Empty if it cannot be identified
// or read; callers must report that failure before disabling an optional cache.
std::string module_build_id();
// Append canonical path, size, modification time, platform file identity and
// change time. This is metadata identity, not a content hash. Filesystem errors
// propagate to the caller.
void cache_file_identity(Sha256 & hash, const std::filesystem::path & path);

}  // namespace engine::io
