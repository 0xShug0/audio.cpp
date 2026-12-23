// Host sampling with the semantics of zonos3/kernels/sample.py (see its module docstring); the logits arrive soft-capped.
#include "engine/community_models/zonos3_small/sampler.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace engine::models::zonos3::small {
namespace {

constexpr float kMinTemperature = 1e-8f;
constexpr float kNegInf = -std::numeric_limits<float>::infinity();

// Arg-max of value(i) over [0, n), lowest id on ties.
template <class Value>
int32_t arg_max(Value value, int n) {
    int32_t best = 0;
    float best_value = value(0);
    for (int i = 1; i < n; ++i) {
        const float v = value(i);
        if (v > best_value) {
            best = i;
            best_value = v;
        }
    }
    return best;
}

// Top-k (ties to the lowest id), softmax, top-p (mass before <= top_p) and the inverse-CDF draw over the
// temperature-scaled values y(i), i in [0, n); `heap` holds up to kMaxCandidates ids.
template <class Value>
int32_t draw(Value y, int n, const Sampling & sampling, float u, int * heap) {
    const int k = std::min(sampling.top_k > 0 ? std::min(sampling.top_k, kMaxCandidates) : kMaxCandidates, n);
    // `a` ranks before `b`: larger value, then lower id
    auto before = [&](int a, int b) {
        const float ya = y(a);
        const float yb = y(b);
        return ya > yb || (ya == yb && a < b);
    };
    // heap of the k best so far, worst on top
    int size = 0;
    for (int i = 0; i < n; ++i) {
        if (size < k) {
            heap[size++] = i;
            std::push_heap(heap, heap + size, before);
        } else if (before(i, heap[0])) {
            std::pop_heap(heap, heap + size, before);
            heap[size - 1] = i;
            std::push_heap(heap, heap + size, before);
        }
    }
    std::sort_heap(heap, heap + size, before);
    float probs[kMaxCandidates];
    const float top = y(heap[0]);
    float denom = 0.0f;
    for (int q = 0; q < size; ++q) {
        probs[q] = std::exp(y(heap[q]) - top);
        denom += probs[q];
    }
    float cum = 0.0f;
    float kept = 0.0f;
    for (int q = 0; q < size; ++q) {
        const float p = probs[q] / denom;
        cum += p;
        const bool keep = q == 0 || cum - p <= sampling.top_p;  // mass before, computed as vLLM-Omni does
        probs[q] = keep ? p : 0.0f;
        kept += probs[q];
    }
    const float target = u * kept;
    float run = 0.0f;
    int last = 0;
    for (int q = 0; q < size; ++q) {
        run += probs[q];
        if (probs[q] > 0.0f) {
            last = q;
            if (run > target) return heap[q];
        }
    }
    return heap[last];
}

}  // namespace

Uniforms::Uniforms(uint32_t seed) : rng_(seed) {}

std::array<float, kCodebooks + 1> Uniforms::next() {
    std::array<float, kCodebooks + 1> u{};
    for (auto & x : u) x = static_cast<float>(rng_() >> 8) * (1.0f / 16777216.0f);
    return u;
}

AudioSampler::AudioSampler(const Sampling & sampling)
    : sampling_(sampling), window_(static_cast<size_t>(kPenaltyWindow) * kPenaltyCodebooks, -1),
      scratch_(kAudioVocab), candidates_(kMaxCandidates), seen_(kCodebookSize, 0) {}

void AudioSampler::sample(const float * logits, const float * u, const AudioControls & controls, int32_t * out) {
    const bool greedy = sampling_.temperature <= 0.0f;
    const float temperature = std::max(sampling_.temperature, kMinTemperature);
    for (int c = 0; c < kCodebooks; ++c) {
        if (controls.force[static_cast<size_t>(c)] >= 0) {
            out[c] = controls.force[static_cast<size_t>(c)];
            continue;
        }
        const float * x = logits + static_cast<size_t>(c) * kAudioVocab;
        std::copy(x, x + kAudioVocab, scratch_.begin());
        scratch_[kAudioPad] = kNegInf;
        if (!controls.allow_eoa[static_cast<size_t>(c)]) scratch_[kEoa] = kNegInf;
        if (c < kPenaltyCodebooks) {
            ++seen_generation_;
            for (int r = 0; r < kPenaltyWindow; ++r) {
                const int32_t code = window_[static_cast<size_t>(r) * kPenaltyCodebooks + c];
                if (code < 0 || seen_[static_cast<size_t>(code)] == seen_generation_) continue;
                seen_[static_cast<size_t>(code)] = seen_generation_;
                const float v = x[code];
                scratch_[static_cast<size_t>(code)] =
                    v > 0.0f ? v / sampling_.repetition_penalty : v * sampling_.repetition_penalty;
            }
        }
        if (greedy) {
            out[c] = arg_max([&](int i) { return scratch_[static_cast<size_t>(i)]; }, kAudioVocab);
            continue;
        }
        out[c] = draw([&](int i) { return scratch_[static_cast<size_t>(i)] / temperature; }, kAudioVocab, sampling_,
                      u[c], candidates_.data());
    }
}

void AudioSampler::push(const int32_t * row) {
    std::copy(window_.begin() + kPenaltyCodebooks, window_.end(), window_.begin());
    int32_t * last = window_.data() + static_cast<size_t>(kPenaltyWindow - 1) * kPenaltyCodebooks;
    for (int c = 0; c < kPenaltyCodebooks; ++c) last[c] = row[c] >= kEoa ? -1 : row[c];
}

int32_t sample_text(const float * logits, const Sampling & sampling, float u, TextMask mask, int32_t force) {
    if (force >= 0) return force;
    auto value = [&](int i) { return text_allowed(mask, i) ? logits[i] : kNegInf; };
    if (sampling.temperature <= 0.0f) return arg_max(value, kTextVocab);
    const float temperature = std::max(sampling.temperature, kMinTemperature);
    std::array<int, kMaxCandidates> heap{};
    return draw([&](int i) { return value(i) / temperature; }, kTextVocab, sampling, u, heap.data());
}

int32_t sample_column(const float * x, int n, const Sampling & sampling, float u) {
    if (sampling.temperature <= 0.0f) return arg_max([&](int i) { return x[i]; }, n);
    const float temperature = std::max(sampling.temperature, kMinTemperature);
    std::array<int, kMaxCandidates> heap{};
    return draw([&](int i) { return x[i] / temperature; }, n, sampling, u, heap.data());
}

}  // namespace engine::models::zonos3::small
