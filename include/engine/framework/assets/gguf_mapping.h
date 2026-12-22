#pragma once

#include "engine/framework/io/binary.h"

#include <string_view>

namespace engine::assets {

// Applies to GGUF sources opened by a synchronous loader on this thread.
// Each source keeps its own policy when storage is released and reopened.
class ScopedGgufMapping {
public:
    explicit ScopedGgufMapping(std::string_view mode);
    ~ScopedGgufMapping();
    ScopedGgufMapping(const ScopedGgufMapping &) = delete;
    ScopedGgufMapping & operator=(const ScopedGgufMapping &) = delete;

    [[nodiscard]] static io::BinaryRangeFile::Mapping current() noexcept;

private:
    io::BinaryRangeFile::Mapping previous_;
};

}  // namespace engine::assets
