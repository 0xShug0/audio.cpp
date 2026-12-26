#pragma once

// MusicGen delayed-codebook pattern and host sampling.
//
// EnCodec emits n_q codebooks per timestep. MusicGen interleaves them so codebook q at
// sequence step s carries timestep s - 1 - delay[q] (delays are 0..n_q-1), which keeps the
// sequence causal within a step: when the model predicts codebook 2 at step s, its context
// already contains codebook 1 of the same timestep. Step 0 is entirely the special token,
// and the sequence runs max_delay steps past the audio so the deepest codebook has somewhere
// to live. Semantics follow AudioCraft's DelayedPatternProvider (facebookresearch/audiocraft,
// modules/codebooks_patterns.py); the sampling helpers transcribe
// audiocraft.utils.utils.sample_top_k.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

namespace engine::community_models::musicgen {

struct DelayPattern {
    std::vector<int32_t> delays;
    int32_t timesteps = 0;

    DelayPattern() = default;
    DelayPattern(std::vector<int32_t> pattern_delays, int32_t pattern_timesteps)
        : delays(std::move(pattern_delays)), timesteps(pattern_timesteps) {
        if (delays.empty()) throw std::runtime_error("MusicGen delay pattern has no codebooks");
        if (timesteps <= 0) throw std::runtime_error("MusicGen delay pattern needs a positive length");
        if (!std::is_sorted(delays.begin(), delays.end()) || delays.front() < 0)
            throw std::runtime_error("MusicGen delays must be sorted and non-negative");
    }

    int32_t codebooks() const { return static_cast<int32_t>(delays.size()); }
    int32_t max_delay() const { return delays.back(); }
    int32_t steps() const { return 1 + timesteps + max_delay(); }

    // Timestep codebook q carries at sequence step s, or -1 for a special-token slot.
    int32_t timestep_at(int32_t q, int32_t s) const {
        if (s <= 0) return -1;
        const int32_t t = s - 1 - delays[static_cast<size_t>(q)];
        return (t >= 0 && t < timesteps) ? t : -1;
    }

    int32_t first_step_with_timestep(int32_t t) const {
        if (t < 0 || t >= timesteps) throw std::runtime_error("MusicGen timestep is outside the pattern");
        return t + 1 + delays.front();
    }
};

// [n_q][timesteps] codes -> [n_q][steps] sequence; unwritten slots hold `special`.
inline std::vector<int32_t> build_pattern_sequence(const DelayPattern & pattern,
                                                   const std::vector<int32_t> & codes,
                                                   int32_t special) {
    const int32_t k = pattern.codebooks(), s = pattern.steps(), t = pattern.timesteps;
    if (static_cast<int32_t>(codes.size()) != k * t)
        throw std::runtime_error("MusicGen codes do not hold n_q * timesteps values");
    std::vector<int32_t> sequence(static_cast<size_t>(k) * s, special);
    for (int32_t q = 0; q < k; ++q)
        for (int32_t step = 0; step < s; ++step) {
            const int32_t time = pattern.timestep_at(q, step);
            if (time >= 0) sequence[static_cast<size_t>(q) * s + step] = codes[static_cast<size_t>(q) * t + time];
        }
    return sequence;
}

// [n_q][steps] sequence -> [n_q][timesteps] codes.
inline std::vector<int32_t> revert_pattern_sequence(const DelayPattern & pattern,
                                                    const std::vector<int32_t> & sequence,
                                                    int32_t special) {
    const int32_t k = pattern.codebooks(), s = pattern.steps(), t = pattern.timesteps;
    if (static_cast<int32_t>(sequence.size()) != k * s)
        throw std::runtime_error("MusicGen sequence does not hold n_q * steps values");
    std::vector<int32_t> codes(static_cast<size_t>(k) * t, special);
    for (int32_t q = 0; q < k; ++q)
        for (int32_t step = 0; step < s; ++step) {
            const int32_t time = pattern.timestep_at(q, step);
            if (time >= 0) codes[static_cast<size_t>(q) * t + time] = sequence[static_cast<size_t>(q) * s + step];
        }
    return codes;
}

// 1 where a sequence position carries a real timestep, 0 where it must read back special.
inline std::vector<uint8_t> pattern_mask(const DelayPattern & pattern) {
    const int32_t k = pattern.codebooks(), s = pattern.steps();
    std::vector<uint8_t> mask(static_cast<size_t>(k) * s, 0);
    for (int32_t q = 0; q < k; ++q)
        for (int32_t step = 0; step < s; ++step)
            mask[static_cast<size_t>(q) * s + step] = pattern.timestep_at(q, step) >= 0 ? 1 : 0;
    return mask;
}

// Sinusoidal position row for one sequence step: cat(cos, sin) over half_dim phases.
// The exponent denominator is half_dim - 1 (AudioCraft create_sin_embedding), not half_dim.
inline std::vector<float> sinusoidal_position(int64_t position, int64_t dim) {
    const int64_t half = dim / 2;
    std::vector<float> row(static_cast<size_t>(dim), 0.0f);
    const double denominator = static_cast<double>(half - 1);
    for (int64_t i = 0; i < half; ++i) {
        const double phase = static_cast<double>(position) /
            std::pow(10000.0, static_cast<double>(i) / denominator);
        row[static_cast<size_t>(i)] = static_cast<float>(std::cos(phase));
        row[static_cast<size_t>(half + i)] = static_cast<float>(std::sin(phase));
    }
    return row;
}

// ---- sampling ---------------------------------------------------------------------------

inline int32_t argmax_token(const float * logits, int32_t n) {
    int32_t best = 0;
    for (int32_t i = 1; i < n; ++i)
        if (logits[i] > logits[best]) best = i;
    return best;
}

inline void softmax_into(const float * logits, int32_t n, float temperature,
                         std::vector<float> & probs) {
    probs.resize(static_cast<size_t>(n));
    float peak = logits[0];
    for (int32_t i = 1; i < n; ++i) peak = std::max(peak, logits[i]);
    double total = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        const double value = std::exp((static_cast<double>(logits[i]) - peak) / temperature);
        probs[static_cast<size_t>(i)] = static_cast<float>(value);
        total += value;
    }
    const float scale = static_cast<float>(1.0 / total);
    for (float & value : probs) value *= scale;
}

// Zero everything below the k-th largest probability (ties at the cutoff survive, matching
// audiocraft's `probs >= min_value_top_k`) and renormalize in place.
inline void top_k_filter(std::vector<float> & probs, int32_t k) {
    const int32_t n = static_cast<int32_t>(probs.size());
    if (k <= 0 || k >= n) return;
    std::vector<float> top(probs.begin(), probs.begin() + k);
    std::make_heap(top.begin(), top.end(), std::greater<float>());
    for (int32_t i = k; i < n; ++i) {
        if (probs[static_cast<size_t>(i)] <= top.front()) continue;
        std::pop_heap(top.begin(), top.end(), std::greater<float>());
        top.back() = probs[static_cast<size_t>(i)];
        std::push_heap(top.begin(), top.end(), std::greater<float>());
    }
    const float cutoff = top.front();
    double total = 0.0;
    for (float & value : probs) {
        if (value < cutoff) value = 0.0f;
        total += value;
    }
    const float scale = static_cast<float>(1.0 / total);
    for (float & value : probs) value *= scale;
}

using SamplingRng = std::mt19937_64;

inline int32_t categorical(const std::vector<float> & weights, SamplingRng & rng) {
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    const double target = uniform(rng);
    double acc = 0.0;
    for (size_t i = 0; i < weights.size(); ++i) {
        acc += weights[i];
        if (acc > target) return static_cast<int32_t>(i);
    }
    // Rounding can leave the target past the accumulated total; fall back to the last
    // index that carries probability rather than a zero-weight token.
    for (size_t i = weights.size(); i-- > 0;)
        if (weights[i] > 0.0f) return static_cast<int32_t>(i);
    return static_cast<int32_t>(weights.size()) - 1;
}

// Temperature <= 0 is greedy; top_k <= 0 samples from the full distribution.
inline int32_t sample_top_k(const float * logits, int32_t n, int32_t top_k, float temperature,
                            SamplingRng & rng, std::vector<float> & scratch) {
    if (!(temperature > 0.0f)) return argmax_token(logits, n);
    softmax_into(logits, n, temperature, scratch);
    top_k_filter(scratch, top_k);
    return categorical(scratch, rng);
}

// Whether a request runs the conditional CFG stream. An empty description is zeroed by
// AudioCraft's conditioner, so the conditional branch would equal the null branch and
// guidance collapses to the unconditional stream; skip the second forward entirely.
inline bool use_guidance(float guidance_scale, bool description_empty) {
    return guidance_scale != 0.0f && guidance_scale != 1.0f && !description_empty;
}

} // namespace engine::community_models::musicgen
