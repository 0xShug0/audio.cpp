#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace engine::community_models::talkinghead {

struct Gesture {
    double time_sec;
    std::string type;
    double duration_sec = .8;
    double amplitude = 8;
};

// Pitch, yaw, roll in degrees. Presence overrides the upstream default control,
// including the zero-valued endpoints of a gesture's Hann envelope.
using GestureOffset = std::array<std::optional<float>, 3>;

std::vector<GestureOffset> gesture_offsets(const std::vector<Gesture> & gestures, size_t frames, size_t first_frame = 0);

// Mono 16 kHz waveform; upstream strength=1. Native mt19937 randomness is
// deterministic for a seed, but does not reproduce Python random.Random.
std::vector<Gesture> auto_gestures(const std::vector<float> & wav16k, uint64_t seed);

}  // namespace engine::community_models::talkinghead
