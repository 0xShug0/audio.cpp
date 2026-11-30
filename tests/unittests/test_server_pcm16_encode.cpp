#include "server_protocol.h"

#include "engine/framework/audio/wav_reader.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using engine::runtime::AudioBuffer;
using minitts::server::encode_pcm16_samples;
using minitts::server::encode_pcm16_samples_string;
using minitts::server::encode_pcm16_wav;
using minitts::server::encode_pcm16_wav_string;

void require(bool condition, std::string_view message) {
    if (!condition) {
        throw std::runtime_error(std::string(message));
    }
}

uint32_t read_le(std::string_view bytes, size_t offset, size_t width) {
    uint32_t value = 0;
    for (size_t i = 0; i < width; ++i) {
        value |= static_cast<uint32_t>(static_cast<unsigned char>(bytes[offset + i])) << (8 * i);
    }
    return value;
}

bool equal_bytes(std::string_view bytes, const std::vector<uint8_t> & expected) {
    return std::equal(bytes.begin(), bytes.end(), expected.begin(), expected.end(),
                      [](char a, uint8_t b) { return static_cast<unsigned char>(a) == b; });
}

void check_encoding(const AudioBuffer & audio) {
    constexpr size_t header_bytes = 44;
    const auto raw = encode_pcm16_samples_string(audio);
    const auto wav = encode_pcm16_wav_string(audio);

    require(raw.size() == audio.samples.size() * 2, "raw byte count");
    require(wav.size() == header_bytes + raw.size(), "WAV byte count");
    require(equal_bytes(raw, encode_pcm16_samples(audio)), "raw vector/string parity");
    require(equal_bytes(wav, encode_pcm16_wav(audio)), "WAV vector/string parity");

    const std::string_view header(wav.data(), header_bytes);
    const auto channels = static_cast<uint32_t>(audio.channels);
    const auto sample_rate = static_cast<uint32_t>(audio.sample_rate);
    require(header.substr(0, 4) == "RIFF", "RIFF signature");
    require(read_le(header, 4, 4) == 36 + raw.size(), "RIFF chunk size");
    require(header.substr(8, 4) == "WAVE", "WAVE signature");
    require(header.substr(12, 4) == "fmt ", "fmt chunk signature");
    require(read_le(header, 16, 4) == 16, "fmt chunk size");
    require(read_le(header, 20, 2) == 1, "PCM format");
    require(read_le(header, 22, 2) == channels, "channel count");
    require(read_le(header, 24, 4) == sample_rate, "sample rate");
    require(read_le(header, 28, 4) == sample_rate * channels * 2, "byte rate");
    require(read_le(header, 32, 2) == channels * 2, "block alignment");
    require(read_le(header, 34, 2) == 16, "bits per sample");
    require(header.substr(36, 4) == "data", "data chunk signature");
    require(read_le(header, 40, 4) == raw.size(), "data chunk size");
    require(std::string_view(wav).substr(header_bytes) == raw, "WAV/raw payload parity");

    // The WAV reader requires a non-empty data chunk.
    if (audio.samples.empty()) {
        return;
    }
    const auto decoded = engine::audio::read_wav_f32(std::string_view(wav));
    require(decoded.channels == audio.channels, "decoded channels");
    require(decoded.sample_rate == audio.sample_rate, "decoded sample rate");
    require(decoded.samples.size() == audio.samples.size(), "decoded sample count");

    for (size_t i = 0; i < audio.samples.size(); ++i) {
        const float clamped = std::max(-1.0F, std::min(1.0F, audio.samples[i]));
        const auto expected = static_cast<int16_t>(std::lrint(clamped * 32767.0F));
        require(read_le(raw, i * 2, 2) == static_cast<uint16_t>(expected), "lrint byte parity");
        require(decoded.samples[i] == expected / 32768.0F, "decoded sample value");
    }
}

template <typename Encoder>
void expect_error(Encoder encode, const AudioBuffer & audio, std::string_view message) {
    try {
        encode(audio);
    } catch (const std::runtime_error & error) {
        require(std::string_view(error.what()).find(message) != std::string_view::npos,
                error.what());
        return;
    }
    throw std::runtime_error("encoder accepted invalid audio");
}

void check_invalid_audio(const AudioBuffer & audio, std::string_view message) {
    expect_error(encode_pcm16_samples, audio, message);
    expect_error(encode_pcm16_samples_string, audio, message);
    expect_error(encode_pcm16_wav, audio, message);
    expect_error(encode_pcm16_wav_string, audio, message);
}

void check_invalid_wav(const AudioBuffer & audio, std::string_view message) {
    expect_error(encode_pcm16_wav, audio, message);
    expect_error(encode_pcm16_wav_string, audio, message);
}

}  // namespace

int main() {
    try {
        const float inf = std::numeric_limits<float>::infinity();
        const std::vector<float> samples{
            -2.0F, -1.0F, -0.5F, -0.0F, 0.0F, 0.5F, 1.0F, 2.0F,
            -0.5F / 32767.0F, 0.5F / 32767.0F, -1.5F / 32767.0F, 1.5F / 32767.0F,
            -inf, inf, std::numeric_limits<float>::quiet_NaN(),
        };
        check_encoding({24000, 1, samples});
        check_encoding({44100, 2, {}});
        AudioBuffer stereo{48000, 2, std::vector<float>(65538)};
        for (size_t i = 0; i < stereo.samples.size(); ++i) {
            stereo.samples[i] = samples[i % samples.size()];
        }
        check_encoding(stereo);

        check_invalid_audio({0, 1, {}}, "sample rate must be positive");
        check_invalid_audio({-1, 1, {}}, "sample rate must be positive");
        check_invalid_audio({24000, 0, {}}, "channel count must be positive");
        check_invalid_audio({24000, -1, {}}, "channel count must be positive");
        check_invalid_audio({24000, 2, {0.0F}}, "sample count must be divisible");
        check_invalid_wav({24000, 65536, {}}, "WAV channel count");
        check_invalid_wav({24000, 32768, {}}, "WAV block alignment");
        check_invalid_wav({1 << 30, 2, {}}, "WAV byte rate");
        check_encoding({1 << 28, 1, samples});
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
