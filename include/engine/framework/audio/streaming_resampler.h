#pragma once

#include <cstdint>
#include <memory>
#include <vector>

namespace engine::audio {

// Stateful mono F32 resampling. Flush once at end; never resample chunks independently.
class StreamingSoxrResampler {
public:
    StreamingSoxrResampler(int source_rate, int target_rate);
    ~StreamingSoxrResampler();
    std::vector<float> process(const std::vector<float> & samples, bool final = false);
private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

// Stateful twin of resample_mono_linear: the same samples fed in any pieces, then process({}, true), give exactly
// its output. Each output sample is emitted as soon as both of its source neighbours have arrived.
class StreamingLinearResampler {
public:
    StreamingLinearResampler(int source_rate, int target_rate);
    std::vector<float> process(const std::vector<float> & samples, bool final = false);
private:
    double scale_ = 1.0;
    bool passthrough_ = true;
    std::vector<float> pending_;  // source samples from pending_offset_ on
    int64_t pending_offset_ = 0;
    int64_t received_ = 0;
    int64_t produced_ = 0;
};

} // namespace engine::audio
