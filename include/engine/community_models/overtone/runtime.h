#pragma once

#include "engine/community_models/overtone/config.h"
#include "engine/community_models/overtone/network.h"
#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/execution_context.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace engine::models::overtone {

// Session-level options: how weights live on the backend.
struct Options {
    assets::TensorStorageType weight_storage = assets::TensorStorageType::Native;
};

// Per-request sampling options.
struct SampleRequest {
    int steps = 2;
    // "euler" or "midpoint".
    std::string solver = "euler";
    uint64_t seed = 42;
    double chunk_seconds = 2.72;
    // Crossfade overlap in seconds; empty defaults to a quarter of the
    // window, which is the reference's 0.25 overlap ratio at the default
    // window length.
    std::optional<double> overlap_seconds;
};

// The full enhance pipeline: RMS normalize, cubic-compressed M/S STFT encode,
// seeded prior noise, flow sampling, decode. Long inputs are rendered as
// raised-cosine-crossfaded overlap-add windows, like the Python reference.
class Model {
public:
    static Model load(
        const std::string & config_json,
        const assets::TensorSource & source,
        core::ExecutionContext & execution,
        const Options & options);

    // Stereo interleaved float at 48 kHz; output has the same shape.
    std::vector<float> enhance(const std::vector<float> & wav_stereo, const SampleRequest & request = {}) const;

    // Parity-test hook: prior noise for the chunks, in channel-first
    // [4][1024][frames] order and chunk order, replaces the seeded RNG draws,
    // so a reference run can inject the exact noise a Python fixture drew.
    void set_injected_noise(const std::vector<float> * noise);

    const Config & config() const noexcept;

private:
    struct State;
    static std::vector<float> sample_prior(
        State & state, const std::vector<float> & y, int64_t frames, uint64_t seed);
    Model(std::shared_ptr<State> state);
    std::shared_ptr<State> state_;
};

}  // namespace engine::models::overtone