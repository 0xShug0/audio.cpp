#pragma once

#include "engine/community_models/zonos3_small/prompt.h"

#include <array>
#include <cstdint>
#include <random>
#include <vector>

// Host sampling of ZONOS3-Small logits with the semantics of zonos3/kernels/sample.py.
namespace engine::models::zonos3::small {

struct Sampling {
    float temperature = 0.75f;  // <= 0: arg-max (lowest id on ties)
    int top_k = 80;             // 0 = no limit; candidates are capped at 128
    float top_p = 0.69f;        // 1 = off; mass-before rule
    float repetition_penalty = 2.4f;  // audio codebooks 0..5 over the last 96 sampled rows
};

inline constexpr Sampling kAudioDefault{0.75f, 80, 0.69f, 2.4f};
inline constexpr Sampling kTextDefault{0.0f, 0, 1.0f, 1.0f};
inline constexpr int kMaxCandidates = 128;
inline constexpr int kPenaltyWindow = 96;
inline constexpr int kPenaltyCodebooks = 6;

// Per-request uniform stream: 11 draws per step (10 audio codebooks, then the text draw) whatever is sampled, so
// results depend only on the seed. u = (mt19937() >> 8) * 2^-24.
class Uniforms {
public:
    explicit Uniforms(uint32_t seed);
    std::array<float, kCodebooks + 1> next();

private:
    std::mt19937 rng_;
};

class AudioSampler {
public:
    explicit AudioSampler(const Sampling & sampling);
    // logits: soft-capped [10][4098]; u: 10 uniforms; out: 10 codes. Pad ids (>= 4097) are never sampled, EOA only
    // where controls.allow_eoa; repetition penalty on codebooks 0..5 (x > 0 -> x / p, else x * p, once per distinct
    // code of the window); force >= 0 overrides.
    void sample(const float * logits, const float * u, const AudioControls & controls, int32_t * out);
    // recent_push: appends codebooks 0..5 of a sampled row (codes >= 4096 kept as -1), dropping the oldest row.
    void push(const int32_t * row);

private:
    Sampling sampling_;
    std::vector<int32_t> window_;  // [96][6], -1 = empty
    std::vector<float> scratch_;
    std::vector<int> candidates_;
    std::vector<uint32_t> seen_;
    uint32_t seen_generation_ = 0;
};

// One text id from soft-capped logits [41088] under `mask`; force >= 0 overrides.
int32_t sample_text(const float * logits, const Sampling & sampling, float u, TextMask mask, int32_t force);

// The shared candidate pipeline on one column of already masked / penalized logits x[0..n): temperature, top-k
// (ties to the lowest id), softmax, top-p by the mass-before rule, inverse-CDF draw with u. Exposed for tests.
int32_t sample_column(const float * x, int n, const Sampling & sampling, float u);

}  // namespace engine::models::zonos3::small
