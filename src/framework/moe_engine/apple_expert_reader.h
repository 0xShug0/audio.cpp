#pragma once

#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstddef>
#include <filesystem>
#include <stdexcept>
#include <system_error>
#include <vector>

namespace engine::moe::detail {

// The caller supplies disjoint destinations and keeps them alive until read() returns.
// A single batch spans all projections, including when only one expert is missing.
class AppleExpertReader {
public:
    struct Range {
        std::byte * destination;
        size_t offset;
        size_t bytes;
    };

    explicit AppleExpertReader(const std::filesystem::path & path)
        : fd_(open(path.c_str(), O_RDONLY | O_CLOEXEC)) {
        if (fd_ < 0) throw std::system_error(errno, std::generic_category(), "opening expert GGUF");
    }
    ~AppleExpertReader() { close(fd_); }
    AppleExpertReader(const AppleExpertReader &) = delete;
    AppleExpertReader & operator=(const AppleExpertReader &) = delete;

    void read(const std::vector<Range> & ranges, size_t threads) const {
        constexpr size_t limit = 64;
        if (!threads || threads > limit) throw std::invalid_argument("invalid expert reader count");
        const auto workers = std::min(threads, ranges.size());
        int errors[limit]{};
        auto worker = [&](size_t index) {
            for (size_t i = index; i < ranges.size(); i += workers) {
                const Range & r = ranges[i];
                size_t done = 0;
                while (done < r.bytes) {
                    const size_t bytes = std::min<size_t>(r.bytes - done, INT_MAX);
                    const auto count = pread(fd_, r.destination + done, bytes, static_cast<off_t>(r.offset + done));
                    if (count < 0 && errno == EINTR) continue;
                    if (count <= 0) {
                        errors[index] = count == 0 ? EIO : errno;
                        return;
                    }
                    done += static_cast<size_t>(count);
                }
            }
        };
        if (workers == 1) worker(0);
        else if (workers > 1) {
            dispatch_apply_f(workers, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                &worker, [](void * context, size_t i) { (*static_cast<decltype(worker) *>(context))(i); });
        }
        // Never throw across a dispatch callback or publish a partial batch.
        for (size_t i = 0; i < workers; ++i)
            if (errors[i]) throw std::system_error(errors[i], std::generic_category(), "reading expert GGUF");
    }

private:
    int fd_;
};

} // namespace engine::moe::detail
