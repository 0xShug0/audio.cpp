#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace engine::community_models::pokka_tts {

// Upstream Pokka's frame noise (rust/pokka-core/src/sampling.rs): MLX's keyed
// normal over Threefry2x32-20, split once per frame, with the Giles (2010)
// single-precision inverse erf. Reproducing it lets a seed give the same
// audio as the upstream runtimes.
class FrameNoise {
public:
    explicit FrameNoise(uint64_t seed) : key_{static_cast<uint32_t>(seed >> 32), static_cast<uint32_t>(seed)} {}

    // Fills dst[0..count) with N(0, std^2) and advances the key by one frame.
    void fill(float * dst, size_t count, float std) {
        const auto [a, c] = threefry(key_, 0, 2);
        const auto [b, d] = threefry(key_, 1, 3);
        key_ = {a, b};
        const size_t half = (count + 1) / 2;
        const size_t right = count - half;
        for (size_t i = 0; i < half; ++i) {
            const auto [x, y] = threefry({c, d}, static_cast<uint32_t>(i),
                i < right ? static_cast<uint32_t>(i + half) : 0U);
            dst[i] = normal(x) * std;
            if (i < right) dst[half + i] = normal(y) * std;
        }
    }

private:
    using Pair = std::array<uint32_t, 2>;

    static uint32_t rotl(uint32_t v, uint32_t r) { return (v << r) | (v >> (32U - r)); }

    static Pair threefry(Pair key, uint32_t left, uint32_t right) {
        static constexpr uint32_t kRot[8] = {13, 15, 26, 6, 17, 29, 16, 24};
        const uint32_t keys[3] = {key[0], key[1], key[0] ^ key[1] ^ 0x1bd11bdaU};
        uint32_t x = left + key[0];
        uint32_t y = right + key[1];
        for (uint32_t i = 0; i < 20; ++i) {
            x += y;
            y = rotl(y, kRot[i % 8]) ^ x;
            if (i % 4 == 3) {
                const uint32_t step = i / 4 + 1;
                x += keys[step % 3];
                y += keys[(step + 1) % 3] + step;
            }
        }
        return {x, y};
    }

    static float normal(uint32_t bits) {
        float edge = 1.0F;
        uint32_t edge_bits = 0;
        std::memcpy(&edge_bits, &edge, sizeof(edge_bits));
        edge_bits -= 1;
        std::memcpy(&edge, &edge_bits, sizeof(edge));
        float x = static_cast<float>(bits) * (2.0F / 4294967296.0F) - edge;
        x = x < edge ? x : edge;
        const float w = -std::log((1.0F - x) * (1.0F + x));
        static constexpr float kCentral[9] = {2.8102264e-8F, 3.4327394e-7F, -3.5233877e-6F, -4.3915065e-6F,
            0.00021858087F, -0.001253725F, -0.0041776816F, 0.24664073F, 1.5014094F};
        static constexpr float kTail[9] = {-0.00020021426F, 0.00010095056F, 0.0013493432F, -0.0036734284F,
            0.0057395087F, -0.0076224613F, 0.009438871F, 1.001674F, 2.8329768F};
        const bool central = w < 5.0F;
        const float t = central ? w - 2.5F : std::sqrt(w) - 3.0F;
        const float * coeffs = central ? kCentral : kTail;
        float p = 0.0F;
        for (int i = 0; i < 9; ++i) p = std::fma(p, t, coeffs[i]);
        return 1.41421356237309504880F * (p * x);
    }

    Pair key_;
};

}  // namespace engine::community_models::pokka_tts
