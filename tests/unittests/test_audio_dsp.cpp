#include "engine/framework/audio/dsp.h"
#include "engine/framework/audio/probability_segmenter.h"
#include "engine/framework/audio/resampling.h"
#include "engine/framework/audio/waveform_ops.h"
#include "engine/framework/debug/profiler.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace {

void test_finite_samples() {
    using engine::audio::validate_finite_samples;
    validate_finite_samples({}, "decoder");
    validate_finite_samples({-2.0F, 0.0F, 2.0F}, "decoder");
    const float inf = std::numeric_limits<float>::infinity();
    for (float invalid : {inf, -inf, std::numeric_limits<float>::quiet_NaN()}) {
        try {
            validate_finite_samples({0.0F, 0.5F, invalid}, "decoder");
        } catch (const std::runtime_error & error) {
            if (std::string(error.what()) != "decoder produced a non-finite audio sample at index 2") throw;
            continue;
        }
        throw std::runtime_error("non-finite final sample accepted");
    }
}

constexpr double kPi = 3.14159265358979323846264338327950288;

enum class WaveformMode {
    Fixed,
    PerRun,
};

struct WaveformProfile {
    double envelope_bias = 0.0;
    double envelope_rate_scale = 1.0;
    double envelope_phase = 0.0;
    double voiced_rate_scale = 1.0;
    double fricative_rate_scale = 1.0;
    double pause_period = 2.4;
    double pause_start = 1.95;
    double pause_end = 2.20;
};

const WaveformProfile & get_per_run_waveform_profile() {
    static const WaveformProfile profile = []() {
        const auto ticks = static_cast<uint64_t>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        std::seed_seq seed{
            static_cast<uint32_t>(ticks),
            static_cast<uint32_t>(ticks >> 32),
            0x6d2b79f5u,
            0x9e3779b9u,
        };
        std::mt19937 rng(seed);
        std::uniform_real_distribution<double> envelope_bias(-0.08, 0.08);
        std::uniform_real_distribution<double> envelope_rate_scale(0.85, 1.18);
        std::uniform_real_distribution<double> envelope_phase(0.0, 2.0 * kPi);
        std::uniform_real_distribution<double> voiced_rate_scale(0.92, 1.10);
        std::uniform_real_distribution<double> fricative_rate_scale(0.88, 1.15);
        std::uniform_real_distribution<double> pause_period(2.0, 2.8);
        std::uniform_real_distribution<double> pause_start(1.6, 2.1);
        std::uniform_real_distribution<double> pause_width(0.14, 0.32);
        WaveformProfile value;
        value.envelope_bias = envelope_bias(rng);
        value.envelope_rate_scale = envelope_rate_scale(rng);
        value.envelope_phase = envelope_phase(rng);
        value.voiced_rate_scale = voiced_rate_scale(rng);
        value.fricative_rate_scale = fricative_rate_scale(rng);
        value.pause_period = pause_period(rng);
        value.pause_start = pause_start(rng);
        value.pause_end = std::min(value.pause_period - 0.05, value.pause_start + pause_width(rng));
        return value;
    }();
    return profile;
}

void require(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void require_shape_equal(
    const std::vector<int64_t> & actual,
    const std::vector<int64_t> & expected,
    const std::string & label) {
    if (actual != expected) {
        std::ostringstream oss;
        oss << label << " shape mismatch";
        throw std::runtime_error(oss.str());
    }
}

void require_close(
    const std::vector<float> & actual,
    const std::vector<float> & expected,
    float max_allowed,
    double mean_allowed,
    const std::string & label) {
    require(actual.size() == expected.size(), label + " size mismatch");
    float max_diff = 0.0f;
    size_t max_index = 0;
    double mean_diff = 0.0;
    for (size_t i = 0; i < actual.size(); ++i) {
        const float diff = std::fabs(actual[i] - expected[i]);
        mean_diff += diff;
        if (diff > max_diff) {
            max_diff = diff;
            max_index = i;
        }
    }
    mean_diff /= static_cast<double>(actual.size());
    if (max_diff > max_allowed || mean_diff > mean_allowed) {
        std::ostringstream oss;
        oss << label << " drift too large: max_diff=" << max_diff
            << " mean_diff=" << mean_diff
            << " at index " << max_index
            << " expected=" << expected[max_index]
            << " actual=" << actual[max_index];
        throw std::runtime_error(oss.str());
    }
}

std::vector<float> make_speech_like_waveform(
    int64_t sample_rate,
    double seconds,
    WaveformMode mode = WaveformMode::Fixed,
    int variant = 0) {
    const int64_t samples = static_cast<int64_t>(sample_rate * seconds);
    std::vector<float> waveform(static_cast<size_t>(samples), 0.0f);
    const WaveformProfile & profile =
        mode == WaveformMode::PerRun
            ? get_per_run_waveform_profile()
            : WaveformProfile{};
    const double variant_scale = 1.0 + 0.035 * static_cast<double>(variant);
    const double envelope_phase = profile.envelope_phase + 0.47 * static_cast<double>(variant);
    const double voiced_scale = profile.voiced_rate_scale * variant_scale;
    const double fricative_scale = profile.fricative_rate_scale * (1.0 + 0.02 * static_cast<double>(variant));
    const double pause_period = std::max(1.5, profile.pause_period + 0.06 * static_cast<double>(variant));
    const double pause_start = std::min(pause_period - 0.12, profile.pause_start + 0.03 * static_cast<double>(variant));
    const double pause_end = std::min(pause_period - 0.04, profile.pause_end + 0.03 * static_cast<double>(variant));
    for (int64_t i = 0; i < samples; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(sample_rate);
        const double envelope =
            0.55 + profile.envelope_bias +
            0.30 * std::sin(2.0 * kPi * 0.7 * profile.envelope_rate_scale * t + envelope_phase) +
            0.10 * std::sin(2.0 * kPi * 0.11 * profile.envelope_rate_scale * t + 0.3 + envelope_phase * 0.5);
        const double voiced =
            0.55 * std::sin(2.0 * kPi * 180.0 * voiced_scale * t) +
            0.25 * std::sin(2.0 * kPi * 360.0 * voiced_scale * t + 0.2 + envelope_phase * 0.25) +
            0.12 * std::sin(2.0 * kPi * 520.0 * voiced_scale * t + 0.5 + envelope_phase * 0.4);
        const double fricative =
            0.03 * std::sin(2.0 * kPi * 1900.0 * fricative_scale * t) +
            0.02 * std::sin(2.0 * kPi * 2600.0 * fricative_scale * t + 0.1 + envelope_phase * 0.15);
        const double pause_phase = std::fmod(t, pause_period);
        const double pause_gate = (pause_phase > pause_start && pause_phase < pause_end) ? 0.15 : 1.0;
        waveform[static_cast<size_t>(i)] = static_cast<float>(pause_gate * envelope * (voiced + fricative));
    }
    return waveform;
}

engine::audio::AudioTensor naive_istft_reference(
    const std::vector<float> & complex_spec,
    const std::vector<float> & window,
    int64_t batch,
    int64_t freq_bins,
    int64_t frames,
    int64_t samples,
    const engine::audio::STFTConfig & config) {
    const int64_t pad = config.center ? config.n_fft / 2 : 0;
    const int64_t padded_samples = samples + 2 * pad;
    const int64_t window_offset = (config.n_fft - config.win_length) / 2;
    const int64_t accum_samples = std::max(
        padded_samples,
        (frames - 1) * config.hop_length + window_offset + config.win_length);
    std::vector<float> accum(static_cast<size_t>(batch * accum_samples), 0.0f);
    std::vector<float> window_sums(static_cast<size_t>(batch * accum_samples), 0.0f);
    const int64_t mirror_end = (config.n_fft % 2 == 0) ? (freq_bins - 1) : freq_bins;

    for (int64_t b = 0; b < batch; ++b) {
        for (int64_t frame_index = 0; frame_index < frames; ++frame_index) {
            std::vector<std::complex<float>> spectrum(static_cast<size_t>(config.n_fft), 0.0f);
            for (int64_t k = 0; k < freq_bins; ++k) {
                const size_t base = static_cast<size_t>((((b * freq_bins) + k) * frames + frame_index) * 2);
                spectrum[static_cast<size_t>(k)] = {complex_spec[base], complex_spec[base + 1]};
            }
            for (int64_t k = 1; k < mirror_end; ++k) {
                spectrum[static_cast<size_t>(config.n_fft - k)] = std::conj(spectrum[static_cast<size_t>(k)]);
            }

            const int64_t start = frame_index * config.hop_length;
            for (int64_t n = 0; n < config.win_length; ++n) {
                const int64_t frame_pos = window_offset + n;
                std::complex<double> sum = 0.0;
                for (int64_t k = 0; k < config.n_fft; ++k) {
                    const double angle = 2.0 * kPi * static_cast<double>(k * frame_pos) / static_cast<double>(config.n_fft);
                    sum += std::complex<double>(spectrum[static_cast<size_t>(k)]) *
                           std::complex<double>(std::cos(angle), std::sin(angle));
                }
                const float w = window[static_cast<size_t>(n)];
                const float value = static_cast<float>(sum.real() / static_cast<double>(config.n_fft)) * w;
                const size_t dst = static_cast<size_t>(b * accum_samples + start + frame_pos);
                accum[dst] += value;
                window_sums[dst] += w * w;
            }
        }
    }

    engine::audio::AudioTensor result;
    result.shape = {batch, samples};
    result.values.assign(static_cast<size_t>(batch * samples), 0.0f);
    for (int64_t b = 0; b < batch; ++b) {
        for (int64_t i = 0; i < samples; ++i) {
            const size_t padded_index = static_cast<size_t>(b * accum_samples + i + pad);
            const float denom = window_sums[padded_index] > 1e-8f ? window_sums[padded_index] : 1.0f;
            result.values[static_cast<size_t>(b * samples + i)] = accum[padded_index] / denom;
        }
    }
    return result;
}

void test_log_mel_matches_reference_pipeline() {
    constexpr int64_t kSampleRate = 16000;
    constexpr float kLogZeroGuard = 5.960464477539063e-8f;  // 2^-24
    const auto waveform = make_speech_like_waveform(kSampleRate, 10.0);
    const engine::audio::STFTConfig config{
        512,
        160,
        400,
        true,
        engine::audio::STFTPadMode::Reflect,
    };

    auto reference = engine::audio::MelSpectrogram().compute(
        waveform,
        1,
        static_cast<int64_t>(waveform.size()),
        kSampleRate,
        config,
        80);
    for (float & value : reference.values) {
        value = std::log(value + kLogZeroGuard);
    }
    const auto candidate = engine::audio::LogMelSpectrogram().compute(
        waveform,
        1,
        static_cast<int64_t>(waveform.size()),
        kSampleRate,
        config,
        80);

    require_shape_equal(candidate.shape, reference.shape, "log_mel");
    require_close(candidate.values, reference.values, 2.0e-5f, 2.0e-6, "log_mel");
}

void test_dense_mel_projection() {
    using namespace engine::audio;
    const MelFilterbankConfig config{16000, 512, 80, 0.0f, 8000.0f, true};
    const auto filterbank = MelFilterbank().build(config);
    constexpr int64_t batch = 2, bins = 257, frames = 128;
    std::vector<float> power(static_cast<size_t>(batch * bins * frames));
    for (size_t i = 0; i < power.size(); ++i) {
        power[i] = std::ldexp(static_cast<float>(i % 97 + 1) / 97.0f,
                             static_cast<int>(i % 17) - 8);
    }
    std::vector<float> expected(static_cast<size_t>(batch * config.n_mels * frames));
    for (int64_t b = 0; b < batch; ++b) {
        for (int64_t m = 0; m < config.n_mels; ++m) {
            for (int64_t t = 0; t < frames; ++t) {
                long double sum = 0.0L;
                for (int64_t f = 0; f < bins; ++f) {
                    sum += static_cast<long double>(filterbank.values[static_cast<size_t>(m * bins + f)]) *
                           static_cast<long double>(power[static_cast<size_t>((b * bins + f) * frames + t)]);
                }
                expected[static_cast<size_t>((b * config.n_mels + m) * frames + t)] = static_cast<float>(sum);
            }
        }
    }
    for (const bool custom : {false, true}) {
        const auto start = std::chrono::steady_clock::now();
        const auto actual = custom
            ? MelFilterbank().compute_custom(power, batch, bins, frames, filterbank)
            : MelFilterbank().compute(power, batch, bins, frames, config);
        engine::debug::timing_log_scalar(custom ? "audio.mel_custom_ms" : "audio.mel_ms",
            engine::debug::elapsed_ms(start));
        require_shape_equal(actual.shape, {batch, config.n_mels, frames}, "dense_mel");
        for (size_t i = 0; i < expected.size(); ++i) {
            if (std::abs(actual.values[i] - expected[i]) >
                2.0f * std::numeric_limits<float>::epsilon() * expected[i]) {
                throw std::runtime_error("dense mel projection differs from high-precision reference");
            }
        }
    }
}

void test_stft_istft_round_trip_matches_waveform() {
    constexpr int64_t kSampleRate = 24000;
    const auto waveform = make_speech_like_waveform(kSampleRate, 3.0);
    const engine::audio::STFTConfig config{
        20,
        5,
        20,
        true,
        engine::audio::STFTPadMode::Reflect,
        engine::audio::STFTFamily::Kokoro,
    };

    const auto & window = engine::audio::get_cached_stft_window(config);
    const auto complex = engine::audio::STFT().compute_complex(
        waveform,
        window,
        1,
        static_cast<int64_t>(waveform.size()),
        config);

    require_shape_equal(
        complex.shape,
        {1, (config.n_fft / 2) + 1, 1 + static_cast<int64_t>(waveform.size()) / config.hop_length, 2},
        "stft_complex");

    const auto reconstructed = engine::audio::ISTFT().compute(
        complex.values,
        window,
        1,
        complex.shape[1],
        complex.shape[2],
        static_cast<int64_t>(waveform.size()),
        config);

    require_shape_equal(
        reconstructed.shape,
        {1, static_cast<int64_t>(waveform.size())},
        "istft_waveform");
    require_close(
        reconstructed.values,
        waveform,
        2.0e-4f,
        2.0e-5,
        "stft_istft_round_trip");
}

void test_hann_window_modes_and_cache() {
    using engine::audio::STFTFamily;
    constexpr long double pi = 3.14159265358979323846264338327950288L;
    for (const int64_t length : {1, 20, 640, 1764}) {
        for (const auto family : {STFTFamily::Default, STFTFamily::Kokoro, STFTFamily::PeriodicF32}) {
            const engine::audio::STFTConfig config{length, 1, length, true,
                engine::audio::STFTPadMode::Reflect, family};
            const auto & actual = engine::audio::get_cached_stft_window(config);
            std::vector<float> expected(length, 1.0f);
            for (int64_t i = 0; length > 1 && i < length; ++i) {
                if (family == STFTFamily::PeriodicF32) {
                    const float step = static_cast<float>(2.0 * static_cast<double>(pi) / length);
                    expected[i] = 0.5f - 0.5f * std::cos(step * static_cast<float>(i));
                } else {
                    const float denominator = static_cast<float>(length - (family == STFTFamily::Default));
                    expected[i] = 0.5f - 0.5f * std::cos(2.0f * pi * static_cast<float>(i) / denominator);
                }
            }
            require_close(actual, expected, 0.0f, 0.0, "hann_window_mode");
            if (&actual != &engine::audio::get_cached_stft_window(config)) {
                throw std::runtime_error("Hann window cache did not reuse its entry");
            }
        }
    }
}

void test_resample_kernel_cache_eviction() {
    using engine::audio::resample_kernel_cache_stats;
    using engine::audio::set_resample_kernel_cache_budget_bytes;
    std::vector<float> input(2000);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = std::sin(0.05f * static_cast<float>(i));
    }
    const auto options = engine::audio::torchaudio_sinc_hann_float32_options();
    const auto resample = [&](int source_rate, int target_rate) {
        return engine::audio::resample_mono_torchaudio_sinc_hann(input, source_rate, target_rate, options);
    };
    // 16 KiB holds a few of these 24 kernels (93 KiB in all), so the sweep evicts.
    constexpr size_t kBudget = 16 * 1024;
    std::vector<int> rates;
    for (int rate = 17000; rate <= 40000; rate += 1000) {
        rates.push_back(rate);
    }
    set_resample_kernel_cache_budget_bytes(kBudget);
    std::vector<std::vector<float>> expected;
    for (const int rate : rates) {
        expected.push_back(resample(rate, 16000));
        require(resample_kernel_cache_stats().bytes <= kBudget, "resample kernel cache exceeded its budget");
    }
    require(resample_kernel_cache_stats().entries < rates.size(), "resample kernel sweep did not evict");
    for (size_t i = 0; i < rates.size(); ++i) {
        require_close(resample(rates[i], 16000), expected[i], 0.0f, 0.0, "resample_after_eviction");
    }

    // Pairs that reduce to 3:1 build kernels of equal size under distinct keys.
    set_resample_kernel_cache_budget_bytes(0);
    set_resample_kernel_cache_budget_bytes(kBudget);
    resample(24000, 8000);
    const size_t kernel_bytes = resample_kernel_cache_stats().bytes;
    set_resample_kernel_cache_budget_bytes(3 * kernel_bytes);
    resample(48000, 16000);
    resample(96000, 32000);
    resample(24000, 8000);
    resample(12000, 4000);
    auto stats = resample_kernel_cache_stats();
    require(stats.entries == 3, "resample kernel cache did not hold three equal kernels");
    resample(24000, 8000);
    require(resample_kernel_cache_stats().hits == stats.hits + 1, "recently used resample kernel was evicted");
    resample(48000, 16000);
    require(resample_kernel_cache_stats().misses == stats.misses + 1, "least recently used resample kernel was kept");

    set_resample_kernel_cache_budget_bytes(kernel_bytes);
    stats = resample_kernel_cache_stats();
    require(stats.entries == 1 && stats.bytes == kernel_bytes, "shrinking the budget did not evict at once");
    resample(48000, 16000);
    require(resample_kernel_cache_stats().hits == stats.hits + 1, "shrinking evicted the most recently used kernel");

    set_resample_kernel_cache_budget_bytes(0);
    for (size_t i = 0; i < rates.size(); ++i) {
        require_close(resample(rates[i], 16000), expected[i], 0.0f, 0.0, "resample_uncached");
    }
    stats = resample_kernel_cache_stats();
    require(stats.entries == 0 && stats.bytes == 0, "budget 0 cached a resample kernel");

    // Concurrent misses evict entries other threads may still be using.
    set_resample_kernel_cache_budget_bytes(kBudget);
    std::vector<std::string> errors(4);
    std::vector<std::thread> threads;
    for (size_t t = 0; t < errors.size(); ++t) {
        threads.emplace_back([&, t] {
            try {
                for (int pass = 0; pass < 3; ++pass) {
                    for (size_t i = t; i < rates.size(); i += 2) {
                        require_close(resample(rates[i], 16000), expected[i], 0.0f, 0.0,
                                      "resample_concurrent_eviction");
                    }
                }
            } catch (const std::exception & ex) {
                errors[t] = ex.what();
            }
        });
    }
    for (auto & thread : threads) {
        thread.join();
    }
    for (const auto & error : errors) {
        require(error.empty(), error);
    }
    require(resample_kernel_cache_stats().bytes <= kBudget, "concurrent resampling exceeded the kernel budget");
    // The library default, for any later test.
    set_resample_kernel_cache_budget_bytes(32 * 1024 * 1024);
}

void test_istft_matches_reference_across_configs_and_variants() {
    const std::vector<engine::audio::STFTConfig> configs{
        engine::audio::STFTConfig{
            20,
            5,
            20,
            true,
            engine::audio::STFTPadMode::Reflect,
            engine::audio::STFTFamily::Kokoro,
        },
        engine::audio::STFTConfig{
            512,
            160,
            400,
            true,
            engine::audio::STFTPadMode::Reflect,
            engine::audio::STFTFamily::Default,
        },
    };

    for (const auto & config : configs) {
        for (int variant = 0; variant < 4; ++variant) {
            const auto waveform = make_speech_like_waveform(
                24000,
                2.0,
            WaveformMode::PerRun,
            variant);
            const auto & window = engine::audio::get_cached_stft_window(config);
            const auto complex = engine::audio::STFT().compute_complex(
                waveform,
                window,
                1,
                static_cast<int64_t>(waveform.size()),
                config);

            const auto reference = naive_istft_reference(
                complex.values,
                window,
                1,
                complex.shape[1],
                complex.shape[2],
                static_cast<int64_t>(waveform.size()),
                config);
            const auto reconstructed = engine::audio::ISTFT().compute(
                complex.values,
                window,
                1,
                complex.shape[1],
                complex.shape[2],
                static_cast<int64_t>(waveform.size()),
                config);

            require_shape_equal(reconstructed.shape, reference.shape, "istft_variant_shape");
            require_close(
                reconstructed.values,
                reference.values,
                3.0e-5f,
                5.0e-6,
                "istft_variant_parity");
            require_close(
                reconstructed.values,
                waveform,
                2.0e-4f,
                2.0e-5,
                "istft_variant_round_trip");
        }
    }
}

void test_istft_window_offset_center_and_bounds() {
    using namespace engine::audio;
    const auto expect_throws = [](auto && fn, const std::string & label) {
        bool threw = false;
        try {
            fn();
        } catch (const std::runtime_error &) {
            threw = true;
        }
        require(threw, label + " must throw std::runtime_error");
    };

    // Centered STFT -> ISTFT with win_length < n_fft (zero-padded window).
    {
        const auto waveform = make_speech_like_waveform(16000, 0.25);
        const STFTConfig config{512, 160, 400, true, STFTPadMode::Reflect, STFTFamily::Default};
        const auto & window = get_cached_stft_window(config);
        const auto complex = STFT().compute_complex(waveform, window, 1, static_cast<int64_t>(waveform.size()), config);
        const auto reconstructed = ISTFT().compute(
            complex.values, window, 1, complex.shape[1], complex.shape[2],
            static_cast<int64_t>(waveform.size()), config);
        require_close(reconstructed.values, waveform, 2.0e-4f, 2.0e-5, "istft_win_lt_nfft");
    }

    // Uncentered STFT -> ISTFT (center == false) with full and shorter windows.
    {
        const auto waveform = make_speech_like_waveform(16000, 0.2);
        const STFTConfig full_cfg{512, 128, 512, false, STFTPadMode::Constant, STFTFamily::Default};
        std::vector<float> hamming(512);
        for (int64_t i = 0; i < 512; ++i) {
            hamming[static_cast<size_t>(i)] = static_cast<float>(
                0.54 - 0.46 * std::cos(2.0 * kPi * static_cast<double>(i) / 511.0));
        }
        const auto complex = STFT().compute_complex(
            waveform, hamming, 1, static_cast<int64_t>(waveform.size()), full_cfg);
        const int64_t covered = (complex.shape[2] - 1) * full_cfg.hop_length + full_cfg.n_fft;
        const auto reconstructed = ISTFT().compute(
            complex.values, hamming, 1, complex.shape[1], complex.shape[2], covered, full_cfg);
        const std::vector<float> expected(waveform.begin(), waveform.begin() + covered);
        require_close(reconstructed.values, expected, 2.0e-4f, 2.0e-5, "istft_uncentered_full_win");

        const STFTConfig short_cfg{512, 128, 400, false, STFTPadMode::Constant, STFTFamily::Default};
        std::vector<float> short_hamming(400);
        for (int64_t i = 0; i < 400; ++i) {
            short_hamming[static_cast<size_t>(i)] = static_cast<float>(
                0.54 - 0.46 * std::cos(2.0 * kPi * static_cast<double>(i) / 399.0));
        }
        const auto short_complex = STFT().compute_complex(
            waveform, short_hamming, 1, static_cast<int64_t>(waveform.size()), short_cfg);
        const auto short_reconstructed = ISTFT().compute(
            short_complex.values, short_hamming, 1, short_complex.shape[1], short_complex.shape[2], covered, short_cfg);
        const auto short_reference = naive_istft_reference(
            short_complex.values, short_hamming, 1, short_complex.shape[1], short_complex.shape[2], covered, short_cfg);
        require_close(short_reconstructed.values, short_reference.values, 3.0e-5f, 5.0e-6, "istft_uncentered_short_ref");
        const int64_t offset = (short_cfg.n_fft - short_cfg.win_length) / 2;
        const std::vector<float> active_actual(
            short_reconstructed.values.begin() + offset, short_reconstructed.values.begin() + covered - offset);
        const std::vector<float> active_expected(
            waveform.begin() + offset, waveform.begin() + covered - offset);
        require_close(active_actual, active_expected, 2.0e-4f, 2.0e-5, "istft_uncentered_short_active");
    }

    // Odd n_fft with samples == (frames - 1) * hop (2 * (n_fft / 2) < n_fft) and batch == 2.
    for (const int64_t win_length : {int64_t{25}, int64_t{20}}) {
        const STFTConfig odd_cfg{25, 5, win_length, true, STFTPadMode::Reflect, STFTFamily::Default};
        const auto & window = get_cached_stft_window(odd_cfg);
        const auto w0 = make_speech_like_waveform(8000, 0.05, WaveformMode::Fixed, 0);
        const auto w1 = make_speech_like_waveform(8000, 0.05, WaveformMode::Fixed, 2);
        const int64_t samples = static_cast<int64_t>(w0.size());
        std::vector<float> batch_wav;
        batch_wav.insert(batch_wav.end(), w0.begin(), w0.end());
        batch_wav.insert(batch_wav.end(), w1.begin(), w1.end());
        const auto complex = STFT().compute_complex(batch_wav, window, 2, samples, odd_cfg);
        const int64_t tight_samples = (complex.shape[2] - 1) * odd_cfg.hop_length;
        const auto reconstructed = ISTFT().compute(
            complex.values, window, 2, complex.shape[1], complex.shape[2], tight_samples, odd_cfg);
        require_shape_equal(reconstructed.shape, {2, tight_samples}, "istft_odd_shape");
        for (int64_t b = 0; b < 2; ++b) {
            const std::vector<float> actual_row(
                reconstructed.values.begin() + b * tight_samples,
                reconstructed.values.begin() + (b + 1) * tight_samples);
            const auto & src = b == 0 ? w0 : w1;
            const std::vector<float> expected_row(src.begin(), src.begin() + tight_samples);
            require_close(actual_row, expected_row, 2.0e-4f, 2.0e-5, "istft_odd_batch_" + std::to_string(b));
        }
    }

    // Requested output shorter than (frames - 1) * hop across multiple batch items.
    {
        const STFTConfig cfg{512, 160, 512, true, STFTPadMode::Reflect, STFTFamily::Default};
        const auto & window = get_cached_stft_window(cfg);
        const auto w0 = make_speech_like_waveform(16000, 0.1, WaveformMode::Fixed, 0);
        const auto w1 = make_speech_like_waveform(16000, 0.1, WaveformMode::Fixed, 3);
        const int64_t full_samples = static_cast<int64_t>(w0.size());
        std::vector<float> batch_wav;
        batch_wav.insert(batch_wav.end(), w0.begin(), w0.end());
        batch_wav.insert(batch_wav.end(), w1.begin(), w1.end());
        const auto complex = STFT().compute_complex(batch_wav, window, 2, full_samples, cfg);
        const int64_t trimmed_samples = 800;
        require(trimmed_samples < (complex.shape[2] - 1) * cfg.hop_length, "trimmed test setup");
        const auto full = ISTFT().compute(complex.values, window, 2, complex.shape[1], complex.shape[2], full_samples, cfg);
        const auto trimmed = ISTFT().compute(complex.values, window, 2, complex.shape[1], complex.shape[2], trimmed_samples, cfg);
        for (int64_t b = 0; b < 2; ++b) {
            const std::vector<float> actual_row(
                trimmed.values.begin() + b * trimmed_samples,
                trimmed.values.begin() + (b + 1) * trimmed_samples);
            const std::vector<float> expected_row(
                full.values.begin() + b * full_samples,
                full.values.begin() + b * full_samples + trimmed_samples);
            require_close(actual_row, expected_row, 1.0e-5f, 1.0e-6, "istft_trimmed_batch_" + std::to_string(b));
        }
        const auto zero_out = ISTFT().compute(complex.values, window, 2, complex.shape[1], complex.shape[2], 0, cfg);
        require_shape_equal(zero_out.shape, {2, 0}, "istft_zero_samples");
        require(zero_out.values.empty(), "istft_zero_samples values");
    }

    // Reject invalid STFT/ISTFT dimensions and win_length > n_fft.
    expect_throws([]() {
        const STFTConfig bad{64, 16, 80, true, STFTPadMode::Constant, STFTFamily::Default};
        (void) ISTFT().compute(std::vector<float>(2 * 33 * 2, 0.0f), std::vector<float>(80, 1.0f), 1, 33, 2, 64, bad);
    }, "ISTFT win_length > n_fft");
    expect_throws([]() {
        const STFTConfig bad{64, 16, 64, true, STFTPadMode::Constant, STFTFamily::Default};
        (void) ISTFT().compute(std::vector<float>(2 * 32 * 2, 0.0f), std::vector<float>(64, 1.0f), 1, 32, 2, 64, bad);
    }, "ISTFT wrong freq_bins");
}

void test_stft_reflect_singleton_and_bounds() {
    using namespace engine::audio;
    const auto expect_throws = [](auto && fn, const std::string & label) {
        bool threw = false;
        try {
            fn();
        } catch (const std::runtime_error &) {
            threw = true;
        }
        require(threw, label + " must throw std::runtime_error");
    };

    // Uncentered STFT shorter than n_fft must throw std::runtime_error (not length_error or bogus frame).
    {
        const STFTConfig cfg{512, 160, 400, false, STFTPadMode::Constant, STFTFamily::Default};
        const auto & window = get_cached_stft_window(cfg);
        for (const int64_t short_len : {int64_t{1}, int64_t{100}, int64_t{352}, int64_t{400}, int64_t{511}}) {
            expect_throws([&]() {
                (void) STFT().compute_complex(std::vector<float>(static_cast<size_t>(short_len), 0.5f), window, 1, short_len, cfg);
            }, "STFT center=false short_len=" + std::to_string(short_len));
        }
    }

    // win_length > n_fft must throw std::runtime_error instead of underflowing frame buffer.
    expect_throws([]() {
        const STFTConfig bad{64, 16, 80, true, STFTPadMode::Constant, STFTFamily::Default};
        (void) STFT().compute_complex(std::vector<float>(128, 0.0f), std::vector<float>(80, 1.0f), 1, 128, bad);
    }, "STFT win_length > n_fft");

    // Single-sample input with Reflect padding must terminate and produce constant reflected signal.
    {
        const STFTConfig cfg{512, 160, 400, true, STFTPadMode::Reflect, STFTFamily::Default};
        const auto & window = get_cached_stft_window(cfg);
        double window_sum = 0.0;
        for (const float w : window) {
            window_sum += static_cast<double>(w);
        }
        const auto complex = STFT().compute_complex(std::vector<float>{0.75f}, window, 1, 1, cfg);
        require_shape_equal(complex.shape, {1, 257, 1, 2}, "stft_singleton_reflect_shape");
        const float dc_real = complex.values[0];
        const float dc_imag = complex.values[1];
        require(std::fabs(dc_real - static_cast<float>(0.75 * window_sum)) < 1.0e-3f,
                "stft_singleton_reflect DC real mismatch");
        require(std::fabs(dc_imag) < 1.0e-4f, "stft_singleton_reflect DC imag mismatch");
    }
}

void test_probability_segments() {
    using engine::audio::ProbabilitySegmenter;
    ProbabilitySegmenter frames({0.5f});
    require(!frames.push(0.1f, 0, 1), "leading silence");
    require(!frames.push(0.5f, 1, 2), "inclusive threshold");
    require(!frames.push(1.0f, 2, 3), "contiguous speech");
    const auto first = frames.push(0.0f, 3, 4);
    require(first && first->start == 1 && first->end == 3 && first->confidence == 0.75f,
            "frame segment and confidence");
    require(!frames.finish(), "finished segment must not repeat");
    require(!frames.push(1.0f, 4, 5), "next segment");
    const auto last = frames.finish();
    require(last && last->start == 4 && last->end == 5 && last->confidence == 1.0f,
            "finish resets confidence and boundaries");

    ProbabilitySegmenter windows({0.5f, 3200, 800});
    require(!windows.push(1.0f, 0, 3200), "positive window");
    require(!windows.push(0.0f, 1600, 4800), "overlap is not silence duration");
    require(!windows.push(0.0f, 3200, 6400), "silence shorter than minimum");
    const auto window = windows.push(0.0f, 4000, 7200);
    require(window && window->start == 0 && window->end == 3200,
            "end is last positive window end");

    ProbabilitySegmenter minimum({0.5f, 2, 0});
    require(!minimum.push(1.0f, 0, 1), "short segment begins");
    require(!minimum.push(0.0f, 1, 2), "short segment discarded");
    require(!minimum.push(0.5f, 2, 3), "reuse after discard");
    require(!minimum.push(0.5f, 3, 4), "minimum duration reached");
    const auto kept = minimum.finish();
    require(kept && kept->start == 2 && kept->end == 4 && kept->confidence == 0.5f,
            "minimum duration is inclusive");
}

// The per-frame loop that defines the result of the dense projection.
void require_exact_mel(const engine::audio::AudioTensor & filterbank, const std::vector<float> & power,
                       int64_t batch, int64_t frames, const std::string & label) {
    using Accumulator = std::conditional_t<(std::numeric_limits<long double>::digits > 64), double, long double>;
    const int64_t bands = filterbank.shape[0], bins = filterbank.shape[1];
    const auto actual = engine::audio::MelFilterbank().compute_custom(power, batch, bins, frames, filterbank);
    require_shape_equal(actual.shape, {batch, bands, frames}, label);
    for (int64_t b = 0; b < batch; ++b) {
        for (int64_t m = 0; m < bands; ++m) {
            for (int64_t t = 0; t < frames; ++t) {
                Accumulator sum = 0.0;
                for (int64_t f = 0; f < bins; ++f) {
                    sum += static_cast<Accumulator>(filterbank.values[static_cast<size_t>(m * bins + f)]) *
                           static_cast<Accumulator>(power[static_cast<size_t>((b * bins + f) * frames + t)]);
                }
                const float expected = static_cast<float>(sum);
                const float value = actual.values[static_cast<size_t>((b * bands + m) * frames + t)];
                require((std::isnan(value) && std::isnan(expected)) || std::memcmp(&value, &expected, sizeof(value)) == 0,
                    label + " differs from the per-frame loop at band " + std::to_string(m) +
                    " frame " + std::to_string(t) + " of " + std::to_string(frames));
            }
        }
    }
}

void test_dense_mel_projection_is_exact() {
    using namespace engine::audio;
    constexpr int64_t bins = 33, bands = 7;
    AudioTensor filterbank{std::vector<float>(static_cast<size_t>(bands * bins), 0.0f), {bands, bins}};
    const auto weight = [&](int64_t band, int64_t bin) -> float & {
        return filterbank.values[static_cast<size_t>(band * bins + bin)];
    };
    // Band 0 stays all zero.
    weight(1, 0) = 0.7f;
    weight(2, bins - 1) = 1.3f;
    for (int64_t f = 0; f < bins; ++f) weight(3, f) = 0.01f * static_cast<float>(f + 1);
    for (int64_t f = 5; f < 20; f += 3) weight(4, f) = 1.0f / static_cast<float>(f);
    for (int64_t f = 8; f <= 12; ++f) weight(5, f) = f % 2 == 0 ? -0.37f : 0.91f;
    for (int64_t f = 0; f < bins; f += bins - 1) weight(6, f) = 0.3f;
    std::mt19937 rng(7);
    for (const int64_t batch : {1, 3}) {
        for (const int64_t frames : {1, 2, 255, 256, 257, 700}) {
            std::vector<float> power(static_cast<size_t>(batch * bins * frames));
            for (float & value : power) {
                const auto mantissa = static_cast<float>(rng() >> 8);
                value = std::ldexp(mantissa, static_cast<int>(rng() % 40) - 44);
            }
            require_exact_mel(filterbank, power, batch, frames, "finite mel");
            // A zero weight turns an infinite bin into NaN.
            power[rng() % power.size()] = std::numeric_limits<float>::infinity();
            require_exact_mel(filterbank, power, batch, frames, "mel with an infinite bin");
        }
    }
    // These sums depend on the order of the bins.
    require_exact_mel({{1.0f, -1.0f, 1.0f}, {1, 3}}, {0x1p30f, 0x1p30f, 0x1p-35f}, 1, 1, "cancelling mel");

    // compute() shares the projection with compute_custom().
    const MelFilterbankConfig config{16000, 64, 8, 0.0f, 8000.0f, true};
    std::vector<float> power(static_cast<size_t>(bins * 300));
    for (float & value : power) value = static_cast<float>(rng() >> 8);
    require(MelFilterbank().compute(power, 1, bins, 300, config).values ==
            MelFilterbank().compute_custom(power, 1, bins, 300, MelFilterbank().build(config)).values,
        "compute and compute_custom differ");
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        engine::debug::configure_logging({true, std::nullopt});
        const auto start = std::chrono::steady_clock::now();
        test_dense_mel_projection();
        test_dense_mel_projection_is_exact();
        if (argc > 1 && std::string(argv[1]) == "--mel-projection") {
            engine::debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(start));
            std::cout << "audio_dsp_test: dense mel projection ok\n";
            return 0;
        }
        test_finite_samples();
        test_probability_segments();
        test_log_mel_matches_reference_pipeline();
        test_hann_window_modes_and_cache();
        test_resample_kernel_cache_eviction();
        test_stft_istft_round_trip_matches_waveform();
        test_istft_matches_reference_across_configs_and_variants();
        test_istft_window_offset_center_and_bounds();
        test_stft_reflect_singleton_and_bounds();
        engine::debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(start));
        std::cout << "audio_dsp_test: ok\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "audio_dsp_test: " << ex.what() << "\n";
        return 1;
    }
}
