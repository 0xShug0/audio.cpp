// Voice-clone frontend against values from generate_clone_frontend_reference.py.

#include "engine/framework/audio/resampling.h"
#include "engine/models/qwen3_tts/speaker_encoder.h"
#include "reference_audio.h"
#include "test_assert.h"

#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

namespace {

using engine::test::require;
using engine::test::require_close;
using engine::test::require_eq;

constexpr int kSkip = 77;

constexpr float kQuietFrameMel[] = {
    -1.08542798e+01f, -1.13885804e+01f, -1.01725913e+01f, -1.07823388e+01f, -1.04162927e+01f, -1.12854428e+01f,
    -1.10612735e+01f, -1.07053370e+01f, -1.03319265e+01f, -1.10039282e+01f, -1.08576869e+01f, -1.12642031e+01f,
    -1.13088516e+01f, -1.09122040e+01f, -1.09703607e+01f, -1.10277868e+01f,
};
constexpr float kLoudFrameMel[] = {
    -1.65429641e+00f, -2.12986934e+00f, -2.80354950e+00f, -2.47436603e+00f, -2.05118468e+00f, -3.16272304e+00f,
    -2.56137649e+00f, -2.95311832e+00f, -2.51714354e+00f, -2.22736194e+00f, -2.67984816e+00f, -2.49329200e+00f,
    -2.21826069e+00f, -2.32678650e+00f, -2.52657994e+00f, -2.32167560e+00f,
};
constexpr float kResampledEvery97th[] = {
    -2.53744304e-01f, -2.73584425e-01f, 1.33748055e-01f, -3.20210904e-01f, 3.01132292e-01f, 6.51998401e-01f,
    5.20344198e-01f, -1.92930445e-01f, 2.89348215e-01f, 1.32048711e-01f, -1.63251162e-01f, -2.77198315e-01f,
    -3.43101680e-01f, -5.59155226e-01f, 2.39113986e-01f, -3.69791865e-01f, 7.62878358e-03f, -3.75147641e-01f,
    -1.31262571e-01f, 3.95677507e-01f, -4.12619293e-01f, 3.97786438e-01f, -5.05121589e-01f, -1.43513680e-01f,
    -1.57884985e-01f,
};
constexpr float kResampledTail[] = {
    -2.30495870e-01f, 2.26725712e-02f, 2.08489895e-01f, 1.29860416e-02f,
};

std::vector<float> noise(size_t count, uint32_t state) {
    std::vector<float> out(count);
    for (float & value : out) {
        state = state * 1664525U + 1013904223U;
        value = static_cast<float>(state >> 16) / 32768.0F - 1.0F;
    }
    return out;
}

void speaker_mel_matches_python() {
    auto samples = noise(4096, 1);
    for (size_t i = 0; i < samples.size(); ++i) {
        samples[i] *= i < 2048 ? 4.0e-5F : 0.25F;
    }
    const auto mel = engine::models::qwen3_tts::compute_qwen3_speaker_mel({24000, 1, samples}, 1);
    require_eq(mel.shape.at(1), int64_t{128}, "mel bins");
    require_eq(mel.shape.at(2), int64_t{16}, "mel frames");
    const auto check = [&](const float * expected, size_t frame, const char * label) {
        for (size_t i = 0; i < 16; ++i) {
            const size_t bin = i * 8;
            require_close(mel.values.at(bin * 16 + frame), expected[i], 2.0e-4F,
                std::string(label) + " mel bin " + std::to_string(bin));
        }
    };
    check(kQuietFrameMel, 3, "quiet frame");
    check(kLoudFrameMel, 12, "loud frame");
}

void require_matches_librosa(const engine::runtime::AudioBuffer & audio) {
    require_eq(audio.sample_rate, 24000, "sample rate");
    require_eq(audio.channels, 1, "channels");
    // ceil(1601 * 24000 / 16000)
    require_eq(audio.samples.size(), size_t{2402}, "resampled length");
    constexpr float kTolerance = 1.0e-5F;
    for (size_t i = 0; i < std::size(kResampledEvery97th); ++i) {
        require_close(audio.samples[i * 97], kResampledEvery97th[i], kTolerance,
            "sample " + std::to_string(i * 97));
    }
    for (size_t i = 0; i < std::size(kResampledTail); ++i) {
        const size_t index = audio.samples.size() - std::size(kResampledTail) + i;
        require_close(audio.samples[index], kResampledTail[i], kTolerance, "sample " + std::to_string(index));
    }
}

void reference_audio_matches_librosa() {
    auto mono = noise(1601, 2);
    for (float & value : mono) {
        value *= 0.5F;
    }
    require_matches_librosa(engine::models::qwen3_tts::prepare_qwen3_reference_audio({16000, 1, mono}));

    // Channels are averaged before resampling, as librosa's mono load does.
    std::vector<float> stereo;
    stereo.reserve(mono.size() * 2);
    for (const float value : mono) {
        stereo.push_back(value + 0.25F);
        stereo.push_back(value - 0.25F);
    }
    require_matches_librosa(engine::models::qwen3_tts::prepare_qwen3_reference_audio({16000, 2, stereo}));

    const auto unchanged = engine::models::qwen3_tts::prepare_qwen3_reference_audio({24000, 1, mono});
    require(unchanged.samples == mono, "24 kHz mono audio must pass through unchanged");
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        const std::string which = argc > 1 ? argv[1] : "";
        if (which == "mel") {
            speaker_mel_matches_python();
        } else if (which == "resample") {
            engine::audio::SoxrResampleOptions options;
            options.warning_context = "qwen3_tts clone frontend test";
            if (!engine::audio::try_resample_mono_soxr({0.0F, 0.0F}, 16000, 24000, options)) {
                std::cout << "libsoxr is not available; skipping\n";
                return kSkip;
            }
            reference_audio_matches_librosa();
        } else {
            throw std::runtime_error("usage: qwen3_tts_clone_frontend_test mel|resample");
        }
        std::cout << "passed: " << which << '\n';
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
