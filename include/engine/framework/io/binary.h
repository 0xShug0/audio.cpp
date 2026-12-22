#pragma once

#include <cstdint>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <utility>
#include <vector>

namespace engine::io {

class BinaryBlob {
public:
    BinaryBlob() = default;
    ~BinaryBlob();

    BinaryBlob(const BinaryBlob &) = delete;
    BinaryBlob & operator=(const BinaryBlob &) = delete;
    BinaryBlob(BinaryBlob && other) noexcept;
    BinaryBlob & operator=(BinaryBlob && other) noexcept;

    [[nodiscard]] const std::byte * data() const noexcept;
    [[nodiscard]] size_t size() const noexcept;
    [[nodiscard]] bool empty() const noexcept;
    void discard_range(size_t offset, size_t size) const noexcept;

private:
    friend BinaryBlob read_binary_blob(const std::filesystem::path & path, bool require_mapping);

    explicit BinaryBlob(std::vector<std::byte> owned) noexcept;
    BinaryBlob(const std::byte * mapped, size_t size) noexcept;
    void reset() noexcept;

    std::vector<std::byte> owned_;
    const std::byte * mapped_ = nullptr;
    size_t size_ = 0;
};

// require_mapping forbids an owned full-file copy when mapping is unavailable.
BinaryBlob read_binary_blob(const std::filesystem::path & path, bool require_mapping = false);

// For synchronous consumers that only need one region at a time. A View must
// not outlive its file. Auto prefers per-view mapping on Windows and
// otherwise uses the existing whole-file reader.
class BinaryRangeFile {
public:
    enum class Mapping { Auto, Full, PerView };
    explicit BinaryRangeFile(const std::filesystem::path & path, Mapping mode);
    BinaryRangeFile(const BinaryRangeFile &) = delete;
    BinaryRangeFile & operator=(const BinaryRangeFile &) = delete;
    [[nodiscard]] size_t size() const noexcept { return size_; }

    class View {
    public:
        View(const BinaryRangeFile & file, size_t offset, size_t length);
        ~View();
        View(const View &) = delete;
        View & operator=(const View &) = delete;

        [[nodiscard]] const std::byte * data() const noexcept { return data_; }
        [[nodiscard]] size_t size() const noexcept { return size_; }

    private:
        const BinaryRangeFile & file_;
        size_t offset_;
        size_t size_;
        const std::byte * data_ = nullptr;
#if defined(_WIN32)
        const void * base_ = nullptr;
#endif
    };

private:
    BinaryBlob blob_;
    size_t size_ = 0;
#if defined(_WIN32)
    std::shared_ptr<void> mapping_;
#endif
};

std::vector<std::byte> read_binary_file(const std::filesystem::path & path);
std::vector<float> read_f32_file(const std::filesystem::path & path);
std::vector<int32_t> read_i32_file(const std::filesystem::path & path);

}  // namespace engine::io
