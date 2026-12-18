#include "processing.h"
#include "engine/framework/audio/mel_spectrogram_frontend.h"
#include "engine/framework/runtime/errors.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace engine::community_models::beat_this {

std::vector<float> log_mel(const std::vector<float> & samples, int rate, int channels, size_t threads) {
    audio::MelSpectrogramFrontendConfig config;
    config.sample_rate = 22050;
    config.n_fft = config.win_length = 1024;
    config.hop_length = 441;
    config.n_mels = 128;
    config.mel_fmin = 30;
    config.mel_fmax = 11000;
    config.filterbank_normalization = audio::MelFilterbankNormalization::None;
    config.waveform_padding = audio::MelWaveformPadding::None;
    config.stft_center = true;
    config.layout = audio::MelOutputLayout::TimeMajor;
    config.value_transform = audio::MelValueTransform::None;
    config.resample_mode = audio::MelResampleMode::SoxrQualityActualLength;
    if (rate <= 0 || channels <= 0 || samples.size() % channels)
        throw runtime::InvalidRequestError("Invalid Beat This! audio format");
    const auto length = std::round(static_cast<double>(samples.size() / channels) * config.sample_rate / rate);
    if (length <= config.n_fft / 2)
        throw runtime::InvalidRequestError("Beat This! requires at least 513 samples at 22050 Hz");
    auto frontend = audio::get_cached_mel_spectrogram_frontend(config);
    auto mel = frontend->extract_audio(samples, rate, channels, threads);
    for (auto & value : mel.values) {
        if (!std::isfinite(value)) throw runtime::InvalidRequestError("Nonfinite Beat This! input");
        value = std::log1p((1000.f / std::sqrt(float(config.n_fft))) * value);
    }
    return std::move(mel.values);
}

std::vector<float> track(const std::vector<float> & mel, const Predict & predict) {
    constexpr size_t bins = 128, border = 6, stride = 1500 - 2 * border;
    if (mel.empty() || mel.size() % bins) throw std::invalid_argument("Invalid Beat This! spectrogram");
    const size_t frames = mel.size() / bins;
    std::vector<float> logits;
    logits.reserve(2 * frames);
    for (size_t next = 0; next < frames; next += stride) {
        const size_t count = std::min(frames, stride);
        const size_t start = std::min(next, frames - count);
        const size_t begin = start > border ? start - border : 0;
        const size_t end = std::min(frames, start + count + border);
        std::vector<float> chunk((count + 2 * border) * bins);
        std::copy(mel.begin() + begin * bins, mel.begin() + end * bins,
                  chunk.begin() + (begin + border - start) * bins);
        const auto result = predict(chunk);
        if (result.size() != 2 * (count + 2 * border)) throw std::runtime_error("Invalid Beat This! output");
        logits.insert(logits.end(), result.begin() + 2 * (border + next - start), result.end() - 2 * border);
    }
    return logits;
}

Events minimal(const std::vector<float> & logits) {
    if (logits.size() % 2) throw std::invalid_argument("Invalid Beat This! logits");
    for (float value : logits) {
        if (!std::isfinite(value)) throw std::runtime_error("Beat This! produced non-finite logits");
    }
    auto peaks = [&](size_t channel) {
        std::vector<double> times;
        const auto frames = logits.size() / 2;
        int count = 0;
        for (size_t i = 0; i < frames; ++i) {
            const auto value = logits[2 * i + channel];
            if (value <= 0) continue;
            bool peak = true;
            for (size_t j = i > 3 ? i - 3 : 0; j < std::min(frames, i + 4); ++j)
                if (logits[2 * j + channel] > value) peak = false;
            if (!peak) continue;
            if (!times.empty() && i - times.back() <= 1) {
                times.back() += (i - times.back()) / ++count;
            } else {
                times.push_back(i);
                count = 1;
            }
        }
        for (auto & t : times) t /= 50;
        return times;
    };
    Events events{peaks(0), peaks(1)};
    if (!events.beats.empty()) {
        for (auto & t : events.downbeats) {
            auto it = std::lower_bound(events.beats.begin(), events.beats.end(), t);
            if (it == events.beats.end() || (it != events.beats.begin() && t - it[-1] <= *it - t)) --it;
            t = *it;
        }
        auto & times = events.downbeats;
        times.erase(std::unique(times.begin(), times.end()), times.end());
    }
    return events;
}

}
