#include "engine/community_models/overtone/runtime.h"
#include "engine/framework/runtime/errors.h"

#include "engine/community_models/overtone/config.h"
#include "engine/community_models/overtone/spectral.h"
#include "engine/framework/sampling/torch_random.h"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <stdexcept>

namespace engine::models::overtone {

struct Model::State {
    Config config;
    std::unique_ptr<Network> network;
    std::vector<float> sigma; // [1024] prior noise envelope
    // Parity-test injection: consumed chunk by chunk.
    mutable std::mutex noise_mutex;
    mutable const std::vector<float> * injected_noise = nullptr;
    mutable size_t noise_offset = 0;
};

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

// Right padding repeats 0..length-1..1. A single frame repeats indefinitely.
int64_t reflect_index(int64_t index, int64_t length) {
    if (length == 1) {
        return 0;
    }
    const int64_t period = 2 * (length - 1);
    const int64_t offset = index % period;
    return offset < length ? offset : period - offset;
}

}  // namespace

// The prior of one chunk: y + sigma * eps, eps from the injected buffer when
// the parity test set one, else the framework RNG under the request seed.
std::vector<float> Model::sample_prior(
    Model::State & state, const std::vector<float> & y, int64_t frames, uint64_t seed) {
    const size_t count = static_cast<size_t>(4) * static_cast<size_t>(spectral::kFreqBins) * static_cast<size_t>(frames);
    std::vector<float> eps;
    {
        std::lock_guard<std::mutex> lock(state.noise_mutex);
        if (state.injected_noise != nullptr &&
            state.injected_noise->size() - state.noise_offset >= count) {
            eps.assign(state.injected_noise->begin() + static_cast<std::ptrdiff_t>(state.noise_offset),
                state.injected_noise->begin() + static_cast<std::ptrdiff_t>(state.noise_offset + count));
            state.noise_offset += count;
        }
    }
    if (eps.empty()) {
        // Reproduces torch's CUDA Philox stream so a fixed seed is comparable
        // against the reference implementation on CUDA.
        eps = sampling::generate_torch_cuda_randn(count, seed);
    }
    std::vector<float> x(count);
    for (size_t channel_bin = 0; channel_bin < 4; ++channel_bin) {
        for (int64_t bin = 0; bin < spectral::kFreqBins; ++bin) {
            const float envelope = state.sigma[static_cast<size_t>(bin)];
            float * row = x.data() + (channel_bin * static_cast<size_t>(spectral::kFreqBins) + bin) *
                static_cast<size_t>(frames);
            const float * source = y.data() + (channel_bin * static_cast<size_t>(spectral::kFreqBins) + bin) *
                static_cast<size_t>(frames);
            const float * noise = eps.data() + (channel_bin * static_cast<size_t>(spectral::kFreqBins) + bin) *
                static_cast<size_t>(frames);
            for (int64_t t = 0; t < frames; ++t) {
                row[t] = source[t] + envelope * noise[t];
            }
        }
    }
    return x;
}

Model Model::load(
    const std::string & config_json,
    const assets::TensorSource & source,
    core::ExecutionContext & execution,
    const Options & options) {
    auto state = std::make_shared<State>();
    state->config = parse_config(config_json);
    state->sigma = spectral::sigma_envelope();
    state->network = std::make_unique<Network>(state->config, source, execution, options.weight_storage);
    return Model(std::move(state));
}

Model::Model(std::shared_ptr<State> state) : state_(std::move(state)) {}

void Model::set_injected_noise(const std::vector<float> * noise) {
    std::lock_guard<std::mutex> lock(state_->noise_mutex);
    state_->injected_noise = noise;
    state_->noise_offset = 0;
}

const Config & Model::config() const noexcept {
    return state_->config;
}

std::vector<float> Model::enhance(const std::vector<float> & wav_stereo, const SampleRequest & request) const {
    State & state = *state_;
    if (request.solver != "euler" && request.solver != "midpoint") {
        throw engine::runtime::InvalidRequestError("Overtone solver must be \"euler\" or \"midpoint\", got " + request.solver);
    }
    if (request.steps < 1) {
        throw std::runtime_error("Overtone needs at least one sampling step");
    }
    if (wav_stereo.size() % 2 != 0 || wav_stereo.empty()) {
        throw std::runtime_error("Overtone needs interleaved stereo samples");
    }
    // The reference normalizes each window independently inside enhance_wav;
    // the waveform stays raw here and each window is normalized below.
    const auto & wav = wav_stereo;
    const int64_t samples = static_cast<int64_t>(wav.size()) / 2;
    if (samples < spectral::kNfft) {
        throw std::runtime_error("Overtone needs at least one FFT window of input");
    }

    // The Python reference's render plan: at least 64 STFT frames per window,
    // raised-cosine crossfade over the overlap.
    const int64_t chunk_frames =
        std::max<int64_t>(64, std::llround(request.chunk_seconds * spectral::kSampleRate / spectral::kHopLength));
    const int64_t chunk_len = (chunk_frames - 1) * spectral::kHopLength;
    // The overlap option is in seconds like the rest of the framework; an
    // unset overlap is a quarter of the window, the reference's default 0.25
    // ratio at the default window length.
    const int64_t overlap_samples = request.overlap_seconds
        ? static_cast<int64_t>(std::llround(*request.overlap_seconds * spectral::kSampleRate))
        : chunk_len / 4;
    if (overlap_samples >= chunk_len) {
        throw std::runtime_error("Overtone audio_chunk_overlap_sec must be smaller than the window length");
    }
    const int64_t hop = std::max<int64_t>(spectral::kHopLength * 8, chunk_len - overlap_samples);
    const int64_t fade = chunk_len - hop;

    // One window: encode, sample, decode back to `length` samples.
    const auto render_window = [&](const std::vector<float> & segment, int64_t length, uint64_t seed) {
        int64_t frames = 0;
        const auto y = spectral::encode(segment, frames);
        auto x = sample_prior(state, y, frames, seed);
        std::vector<float> step_output(x.size());
        const double step_size = 1.0 / request.steps;
        for (int i = 0; i < request.steps; ++i) {
            const double t0 = i * step_size;
            state.network->run(frames, x.data(), y.data(), static_cast<float>(t0), step_output.data());
            const double denominator = std::max(1.0 - t0, 1.0e-4);
            if (request.solver == "euler" && i == request.steps - 1) {
                std::swap(x, step_output);
                continue;
            }
            std::vector<float> velocity(x.size());
            for (size_t k = 0; k < x.size(); ++k) {
                velocity[k] = (step_output[k] - x[k]) / denominator;
            }
            if (request.solver == "euler") {
                for (size_t k = 0; k < x.size(); ++k) {
                    x[k] += step_size * velocity[k];
                }
                continue;
            }
            // Midpoint: evaluate again at the window middle and integrate once.
            std::vector<float> middle(x.size());
            for (size_t k = 0; k < x.size(); ++k) {
                middle[k] = x[k] + 0.5 * step_size * velocity[k];
            }
            const double t_mid = t0 + 0.5 * step_size;
            std::vector<float> mid_output(x.size());
            state.network->run(frames, middle.data(), y.data(), static_cast<float>(t_mid), mid_output.data());
            if (i == request.steps - 1) {
                x = std::move(mid_output);
                continue;
            }
            const double mid_denominator = std::max(1.0 - t_mid, 1.0e-4);
            for (size_t k = 0; k < x.size(); ++k) {
                x[k] += step_size * (mid_output[k] - middle[k]) / mid_denominator;
            }
        }
        return spectral::decode(x, frames, length);
    };

    std::vector<float> out(static_cast<size_t>(2 * samples));
    if (samples <= chunk_len) {
        auto normalized = wav;
        const float gain = spectral::rms_normalize(normalized);
        const auto rendered = render_window(normalized, samples, request.seed);
        for (size_t i = 0; i < out.size(); ++i) {
            out[i] = rendered[i] / gain;
        }
        return out;
    }

    // Overlap-add: unit weights inside the first and last window, raised
    // cosine over the fades, exactly like the Python reference.
    std::vector<double> accumulated(static_cast<size_t>(2 * samples), 0.0);
    std::vector<double> weight_sum(static_cast<size_t>(samples), 0.0);
    std::vector<double> window(static_cast<size_t>(chunk_len), 1.0);
    if (fade > 0) {
        for (int64_t i = 0; i < fade; ++i) {
            // np.linspace(0, pi, fade): a single-sample fade is a zero sample.
            const double ramp = fade > 1
                ? 0.5 * (1.0 - std::cos(kPi * static_cast<double>(i) / (fade - 1)))
                : 0.0;
            window[static_cast<size_t>(i)] = ramp;
            window[static_cast<size_t>(chunk_len - 1 - i)] = ramp;
        }
    }
    int64_t position = 0;
    int64_t chunk_index = 0;
    while (true) {
        const int64_t end = std::min(position + chunk_len, samples);
        const int64_t valid = end - position;
        std::vector<float> segment(static_cast<size_t>(2 * chunk_len));
        std::copy_n(wav.begin() + static_cast<std::ptrdiff_t>(2 * position),
            static_cast<size_t>(2 * valid), segment.begin());
        if (valid < chunk_len) {
            for (int64_t i = valid; i < chunk_len; ++i) {
                const int64_t source = reflect_index(i, valid);
                segment[static_cast<size_t>(2 * i)] = wav[static_cast<size_t>(2 * (position + source))];
                segment[static_cast<size_t>(2 * i + 1)] = wav[static_cast<size_t>(2 * (position + source) + 1)];
            }
        }
        // Per-window normalization over the reflect-padded segment, exactly
        // like the reference, whose enhance_wav receives the padded segment.
        const float window_gain = spectral::rms_normalize(segment);
        const auto rendered = render_window(segment, chunk_len, request.seed + static_cast<uint64_t>(chunk_index));
        for (int64_t i = 0; i < valid; ++i) {
            double weight = window[static_cast<size_t>(i)];
            if (position == 0 && i < fade) {
                weight = 1.0;
            }
            const int64_t tail = std::min(fade, valid);
            if (end == samples && i >= valid - tail) {
                weight = 1.0;
            }
            for (int64_t channel = 0; channel < 2; ++channel) {
                accumulated[static_cast<size_t>(2 * (position + i) + channel)] +=
                    rendered[static_cast<size_t>(2 * i + channel)] * weight / window_gain;
            }
            weight_sum[static_cast<size_t>(position + i)] += weight;
        }
        if (end == samples) {
            break;
        }
        position += hop;
        ++chunk_index;
    }
    for (size_t i = 0; i < out.size(); ++i) {
        out[i] = static_cast<float>(accumulated[i] / std::max(weight_sum[i / 2], 1.0e-8));
    }
    return out;
}

}  // namespace engine::models::overtone
