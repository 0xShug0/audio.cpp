#include "engine/framework/audio/wav_reader.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <streambuf>

namespace engine::audio {
namespace {

class ReadOnlyMemoryStreamBuffer final : public std::streambuf {
public:
    explicit ReadOnlyMemoryStreamBuffer(std::string_view data) {
        // std::streambuf::setg takes char*, but this input stream only reads from the buffer.
        auto * begin = const_cast<char *>(data.data());
        setg(begin, begin, begin + data.size());
    }

protected:
    pos_type seekoff(off_type offset, std::ios_base::seekdir dir, std::ios_base::openmode which) override {
        if ((which & std::ios_base::in) == 0) {
            return pos_type(off_type(-1));
        }
        char * base = eback();
        char * next = gptr();
        char * end = egptr();
        off_type origin;
        if (dir == std::ios_base::beg) {
            origin = 0;
        } else if (dir == std::ios_base::cur) {
            origin = next - base;
        } else if (dir == std::ios_base::end) {
            origin = end - base;
        } else {
            return pos_type(off_type(-1));
        }
        if (offset < -origin || offset > (end - base) - origin) {
            return pos_type(off_type(-1));
        }
        const off_type target = origin + offset;
        setg(base, base + target, end);
        return pos_type(target);
    }

    pos_type seekpos(pos_type position, std::ios_base::openmode which) override {
        return seekoff(off_type(position), std::ios_base::beg, which);
    }
};

template <typename T>
T read_scalar(std::istream & input) {
    T value{};
    input.read(reinterpret_cast<char *>(&value), sizeof(T));
    if (!input) {
        throw std::runtime_error("failed to read WAV scalar");
    }
    return value;
}

bool try_skip_bytes(std::istream & input, std::streamoff count) {
    if (count == 0) {
        return true;
    }
    input.seekg(count, std::ios::cur);
    if (input) {
        return true;
    }
    input.clear();
    input.ignore(count);
    return input.gcount() == count;
}

void skip_bytes(std::istream & input, std::streamoff count) {
    if (!try_skip_bytes(input, count)) {
        throw std::runtime_error("failed to seek inside WAV file");
    }
}

// WAVE format tags. EXTENSIBLE is the one that matters in practice: many
// encoders emit it for ordinary PCM16 whenever there are more than two channels
// or a channel mask is set, and the real codec then lives in a SubFormat GUID
// rather than in the format tag itself.
constexpr uint16_t kFormatPcm = 0x0001;
constexpr uint16_t kFormatFloat = 0x0003;
constexpr uint16_t kFormatALaw = 0x0006;
constexpr uint16_t kFormatMuLaw = 0x0007;
constexpr uint16_t kFormatExtensible = 0xFFFE;

// Bytes 2..15 of every KSDATAFORMAT_SUBTYPE_* GUID:
// XXXXXXXX-0000-0010-8000-00aa00389b71.
constexpr std::array<char, 14> kKsDataFormatSubtypeTail = {
    0x00, 0x00, 0x00, 0x00, 0x10, 0x00, static_cast<char>(0x80),
    0x00, 0x00, static_cast<char>(0xAA), 0x00, 0x38, static_cast<char>(0x9B), 0x71,
};

// Names a container we can recognise but not decode, so the error can say what
// the file actually is instead of "invalid WAV RIFF header".
const char * identify_foreign_container(const std::array<char, 12> & header) {
    const auto * bytes = reinterpret_cast<const uint8_t *>(header.data());
    if (std::memcmp(header.data(), "fLaC", 4) == 0) {
        return "FLAC";
    }
    if (std::memcmp(header.data(), "OggS", 4) == 0) {
        return "Ogg (Vorbis/Opus)";
    }
    if (std::memcmp(header.data(), "ID3", 3) == 0) {
        return "MP3";
    }
    // MPEG audio frame sync: 11 set bits.
    if (bytes[0] == 0xFF && (bytes[1] & 0xE0) == 0xE0) {
        return "MP3";
    }
    if (std::memcmp(header.data() + 4, "ftyp", 4) == 0) {
        return "MP4/M4A (AAC or ALAC)";
    }
    if (std::memcmp(header.data(), "FORM", 4) == 0) {
        return "AIFF";
    }
    if (std::memcmp(header.data(), "RF64", 4) == 0) {
        return "RF64";
    }
    if (std::memcmp(header.data(), "caff", 4) == 0) {
        return "CAF";
    }
    if (bytes[0] == 0x1A && bytes[1] == 0x45 && bytes[2] == 0xDF && bytes[3] == 0xA3) {
        return "Matroska/WebM";
    }
    return nullptr;
}

// G.711 expansion. Both are 8-bit logarithmic codings still common in
// telephony recordings and in WAVs produced by conferencing tools.
float decode_mu_law(uint8_t value) {
    value = static_cast<uint8_t>(~value);
    const int sign = (value & 0x80) != 0 ? -1 : 1;
    const int exponent = (value >> 4) & 0x07;
    const int mantissa = value & 0x0F;
    const int magnitude = ((mantissa << 3) + 0x84) << exponent;
    return static_cast<float>(sign * (magnitude - 0x84)) / 32768.0F;
}

float decode_a_law(uint8_t value) {
    value ^= 0x55;
    // Note the inversion relative to mu-law above: in A-law the sign bit marks a
    // POSITIVE sample. Getting this backwards is silent -- the audio decodes at
    // the right amplitude, just phase-inverted -- so it is pinned by an
    // exhaustive 256-code table in the tests rather than by spot checks.
    const int sign = (value & 0x80) != 0 ? 1 : -1;
    const int exponent = (value >> 4) & 0x07;
    const int mantissa = value & 0x0F;
    int magnitude = 0;
    if (exponent == 0) {
        magnitude = (mantissa << 4) + 8;
    } else {
        magnitude = ((mantissa << 4) + 0x108) << (exponent - 1);
    }
    return static_cast<float>(sign * magnitude) / 32768.0F;
}

std::string describe_encoding(uint16_t format, uint16_t bits) {
    std::string name;
    switch (format) {
        case kFormatPcm: name = "PCM"; break;
        case kFormatFloat: name = "IEEE float"; break;
        case kFormatALaw: name = "A-law"; break;
        case kFormatMuLaw: name = "mu-law"; break;
        case kFormatExtensible: name = "extensible"; break;
        default: name = "format tag " + std::to_string(format); break;
    }
    return name + ", " + std::to_string(bits) + "-bit";
}

constexpr size_t kReadBlock = 43690 * 24;
const std::streampos kInvalidPosition = std::streampos(std::streamoff(-1));

struct SampleEncoding {
    size_t bytes = 0;
    void (*decode)(const char *, float *, size_t) = nullptr;
    const char * alignment_error = nullptr;
};

template <typename T>
T load_sample(const char * source) {
    T sample;
    std::memcpy(&sample, source, sizeof(sample));
    return sample;
}

template <size_t Width, auto Convert>
void decode_samples(const char * source, float * output, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        output[i] = static_cast<float>(Convert(source + i * Width));
    }
}

int32_t load_pcm24(const char * source) {
    const auto * pcm = reinterpret_cast<const uint8_t *>(source);
    int32_t value = static_cast<int32_t>(pcm[0]) |
                    (static_cast<int32_t>(pcm[1]) << 8) |
                    (static_cast<int32_t>(pcm[2]) << 16);
    if ((value & 0x00800000) != 0) {
        value |= ~0x00FFFFFF;
    }
    return value;
}

template <typename T, int64_t Scale>
float decode_pcm(const char * source) {
    return static_cast<float>(load_sample<T>(source)) / static_cast<float>(Scale);
}

float decode_pcm8(const char * source) {
    return (static_cast<float>(load_sample<uint8_t>(source)) - 128.0F) / 128.0F;
}

float decode_pcm24(const char * source) {
    return static_cast<float>(load_pcm24(source)) / 8388608.0F;
}

template <float (*Convert)(uint8_t)>
float decode_g711(const char * source) {
    return Convert(load_sample<uint8_t>(source));
}

SampleEncoding find_encoding(uint16_t format, uint16_t bits) {
    if (format == kFormatPcm) {
        switch (bits) {
            case 8:
                return {1, decode_samples<1, decode_pcm8>};
            case 16:
                return {2, decode_samples<2, decode_pcm<int16_t, 32768>>};
            case 24:
                return {3, decode_samples<3, decode_pcm24>, "malformed PCM24 WAV data chunk"};
            case 32:
                return {4, decode_samples<4, decode_pcm<int32_t, 2147483648LL>>,
                        "malformed PCM32 WAV data chunk"};
        }
    }
    if (format == kFormatFloat && bits == 32) {
        return {4};  // Float32 can be copied directly into the output.
    }
    if (format == kFormatFloat && bits == 64) {
        return {8, decode_samples<8, load_sample<double>>, "malformed float64 WAV data chunk"};
    }
    if (format == kFormatALaw && bits == 8) {
        return {1, decode_samples<1, decode_g711<decode_a_law>>};
    }
    if (format == kFormatMuLaw && bits == 8) {
        return {1, decode_samples<1, decode_g711<decode_mu_law>>};
    }
    return {};
}

uint64_t available_bytes(std::istream & input, std::streampos start) {
    if (start == kInvalidPosition) {
        return 0;
    }
    // Check that we can get back before attempting to move to the end.
    input.seekg(static_cast<std::streamoff>(start), std::ios::beg);
    if (!input) {
        input.clear();
        return 0;
    }
    input.seekg(0, std::ios::end);
    if (!input) {
        input.clear();
        return 0;
    }
    const auto end = input.tellg();
    input.clear();
    input.seekg(static_cast<std::streamoff>(start), std::ios::beg);
    if (!input) {
        input.clear();
        input.seekg(start);
        if (!input) {
            throw std::runtime_error("failed to read WAV data chunk");
        }
        return 0;
    }
    if (end == kInvalidPosition) {
        return 0;
    }
    const std::streamoff remaining = end - start;
    return remaining > 0 ? static_cast<uint64_t>(remaining) : 0;
}

void read_data(std::istream & input, char * destination, size_t bytes) {
    input.read(destination, static_cast<std::streamsize>(bytes));
    if (!input) {
        throw std::runtime_error("failed to read WAV data chunk");
    }
}

void read_raw_data(std::istream & input, uint32_t size, std::vector<char> & data) {
    for (size_t offset = 0; offset < size;) {
        const size_t step = std::min(size - offset, kReadBlock);
        data.resize(offset + step);
        read_data(input, data.data() + offset, step);
        offset += step;
    }
}

void read_decoded_data(std::istream & input, uint32_t size, SampleEncoding encoding,
                       bool backed, std::vector<float> & samples) {
    if (backed) {
        samples.reserve(size / encoding.bytes);
    }

    if (!encoding.decode) {
        size_t remaining = size / sizeof(float) * sizeof(float);
        while (remaining > 0) {
            const size_t step = std::min(remaining, kReadBlock);
            const size_t offset = samples.size();
            samples.resize(offset + step / sizeof(float));
            read_data(input, reinterpret_cast<char *>(samples.data() + offset), step);
            remaining -= step;
        }
        const size_t tail = size % sizeof(float);
        if (tail != 0) {
            char discard[sizeof(float) - 1];
            read_data(input, discard, tail);
        }
        return;
    }

    std::vector<char> block(std::min<size_t>(size, kReadBlock));
    for (size_t remaining = size; remaining > 0;) {
        const size_t step = std::min(remaining, kReadBlock);
        read_data(input, block.data(), step);
        const size_t count = step / encoding.bytes;
        if (count != 0) {
            const size_t offset = samples.size();
            samples.resize(offset + count);
            encoding.decode(block.data(), samples.data() + offset, count);
        }
        remaining -= step;
    }
}

}  // namespace

WavData read_wav_f32(std::istream & input) {
    if (!input) {
        throw std::runtime_error("could not open WAV input");
    }

    // Consume the 12-byte RIFF header once and keep it: it doubles as the magic
    // for naming a non-WAV container below. Deliberately no rewind afterwards --
    // these bytes are spent, and an absolute seek back to 12 would be wrong for
    // an istream that did not begin at offset 0 and impossible for one that
    // cannot seek at all, such as a pipe.
    std::array<char, 12> header{};
    input.read(header.data(), static_cast<std::streamsize>(header.size()));
    const auto header_read = static_cast<size_t>(input.gcount());
    input.clear();

    if (header_read < 12 || std::memcmp(header.data(), "RIFF", 4) != 0 ||
        std::memcmp(header.data() + 8, "WAVE", 4) != 0) {
        if (const char * container = identify_foreign_container(header)) {
            throw std::runtime_error(
                std::string("input is ") + container +
                ", not WAV; convert it first, e.g. "
                "`ffmpeg -i input -ac 1 -ar 44100 -c:a pcm_s16le output.wav`");
        }
        throw std::runtime_error("invalid WAV RIFF header");
    }

    uint16_t audio_format = 0;
    uint16_t channels = 0;
    uint32_t sample_rate = 0;
    uint16_t bits_per_sample = 0;
    std::vector<char> data;
    WavData wav;
    uint32_t data_size = 0;
    std::streampos data_start = kInvalidPosition;
    uint16_t decoded_format = 0;
    uint16_t decoded_bits = 0;

    while (input) {
        char chunk_id[4];
        input.read(chunk_id, 4);
        if (!input) {
            break;
        }
        const uint32_t chunk_size = read_scalar<uint32_t>(input);
        const std::string id(chunk_id, 4);
        if (id == "fmt ") {
            if (chunk_size < 16) {
                throw std::runtime_error(
                    "malformed WAV fmt chunk (needs 16 bytes, got " +
                    std::to_string(chunk_size) + ")");
            }
            audio_format = read_scalar<uint16_t>(input);
            channels = read_scalar<uint16_t>(input);
            sample_rate = read_scalar<uint32_t>(input);
            skip_bytes(input, 6);
            bits_per_sample = read_scalar<uint16_t>(input);
            std::streamoff consumed = 16;
            if (audio_format == kFormatExtensible) {
                if (chunk_size < 40) {
                    throw std::runtime_error(
                        "malformed WAVEFORMATEXTENSIBLE fmt chunk (needs 40 bytes, got " +
                        std::to_string(chunk_size) + ")");
                }
                const uint16_t cb_size = read_scalar<uint16_t>(input);
                if (cb_size < 22) {
                    throw std::runtime_error(
                        "malformed WAVEFORMATEXTENSIBLE fmt chunk (cbSize " +
                        std::to_string(cb_size) + ", needs at least 22)");
                }
                skip_bytes(input, 2);   // wValidBitsPerSample
                skip_bytes(input, 4);   // dwChannelMask
                // Only the first two bytes of the SubFormat GUID carry the real
                // format tag. The remaining fourteen are a fixed suffix shared by
                // every KSDATAFORMAT_SUBTYPE_*; checking them is what separates a
                // genuine format tag from an unrelated codec whose GUID merely
                // happens to start with the same two bytes.
                const uint16_t sub_format = read_scalar<uint16_t>(input);
                std::array<char, 14> guid_tail{};
                input.read(guid_tail.data(), static_cast<std::streamsize>(guid_tail.size()));
                if (!input) {
                    throw std::runtime_error("truncated WAVEFORMATEXTENSIBLE SubFormat GUID");
                }
                if (std::memcmp(guid_tail.data(), kKsDataFormatSubtypeTail.data(),
                                kKsDataFormatSubtypeTail.size()) != 0) {
                    throw std::runtime_error(
                        "unsupported WAV encoding (extensible SubFormat is not a "
                        "KSDATAFORMAT_SUBTYPE_* GUID); convert with "
                        "`ffmpeg -i input -ac 1 -ar 44100 -c:a pcm_s16le output.wav`");
                }
                audio_format = sub_format;
                consumed = 40;
            }
            if (chunk_size > consumed) {
                skip_bytes(input, static_cast<std::streamoff>(chunk_size) - consumed);
            }
        } else if (id == "data") {
            data_size = chunk_size;
            data.clear();
            wav.samples.clear();
            decoded_format = audio_format;
            decoded_bits = bits_per_sample;
            const auto encoding = find_encoding(audio_format, bits_per_sample);
            if (encoding.bytes != 0 && channels != 0 && sample_rate != 0) {
                data_start = input.tellg();
                input.clear();
                const auto available = available_bytes(input, data_start);
                // FFmpeg cannot patch either size when writing WAV to stdout.
                // In a completed upload the final data chunk extends to EOF.
                if (chunk_size == UINT32_MAX && load_sample<uint32_t>(header.data() + 4) == UINT32_MAX &&
                    available > 0 && available < UINT32_MAX) {
                    if (available % (encoding.bytes * channels) != 0) {
                        throw std::runtime_error("incomplete WAV audio frame");
                    }
                    data_size = static_cast<uint32_t>(available);
                }
                std::vector<char>().swap(data);
                read_decoded_data(input, data_size, encoding, available >= data_size, wav.samples);
            } else {
                std::vector<float>().swap(wav.samples);
                read_raw_data(input, chunk_size, data);
            }
        } else {
            skip_bytes(input, chunk_size);
        }
        if (chunk_size % 2 == 1) {
            // RIFF pads an odd-sized chunk to an even boundary, but plenty of
            // writers omit that byte when the chunk is the last thing in the
            // file. It carries no data, so a missing one at EOF is not an error.
            // This matters more than it used to: PCM8, A-law and mu-law are one
            // byte per sample, so odd data chunks are now common.
            if (!try_skip_bytes(input, 1)) {
                input.clear();
                break;
            }
        }
    }

    if (channels == 0 || sample_rate == 0 || bits_per_sample == 0 || data_size == 0) {
        throw std::runtime_error("incomplete WAV file");
    }

    const auto encoding = find_encoding(audio_format, bits_per_sample);
    if (encoding.bytes == 0) {
        throw std::runtime_error(
            "unsupported WAV encoding (" + describe_encoding(audio_format, bits_per_sample) +
            "); supported: PCM 8/16/24/32-bit, float 32/64-bit, A-law and mu-law. "
            "Convert with `ffmpeg -i input -ac 1 -ar 44100 -c:a pcm_s16le output.wav`");
    }
    // Validate only the final data chunk, after all declared bytes have been read.
    if (encoding.alignment_error && data_size % encoding.bytes != 0) {
        throw std::runtime_error(encoding.alignment_error);
    }

    wav.sample_rate = static_cast<int>(sample_rate);
    wav.channels = static_cast<int>(channels);
    if (!data.empty()) {
        wav.samples.resize(data.size() / encoding.bytes);
        if (encoding.decode) {
            encoding.decode(data.data(), wav.samples.data(), wav.samples.size());
        } else if (!wav.samples.empty()) {
            std::memcpy(wav.samples.data(), data.data(), wav.samples.size() * sizeof(float));
        }
    } else if (decoded_format != audio_format || decoded_bits != bits_per_sample) {
        // The last fmt chunk applies even if it follows the last data chunk.
        const auto state = input.rdstate();
        input.clear();
        const auto resume = input.tellg();
        if (data_start == kInvalidPosition || resume == kInvalidPosition) {
            throw std::runtime_error("failed to seek inside WAV file");
        }
        input.seekg(static_cast<std::streamoff>(data_start), std::ios::beg);
        if (!input) {
            input.clear();
            input.seekg(data_start - resume, std::ios::cur);
            if (!input) {
                throw std::runtime_error("failed to seek inside WAV file");
            }
        }
        wav.samples.clear();
        const bool backed = available_bytes(input, data_start) >= data_size;
        read_decoded_data(input, data_size, encoding, backed, wav.samples);
        input.seekg(resume - (data_start + static_cast<std::streamoff>(data_size)), std::ios::cur);
        input.clear(state);
    }
    return wav;
}

WavData read_wav_f32(std::string_view input) {
    ReadOnlyMemoryStreamBuffer buffer(input);
    std::istream stream(&buffer);
    return read_wav_f32(stream);
}

WavData read_wav_f32(const std::filesystem::path & path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("could not open WAV input: " + path.string());
    }

    return read_wav_f32(input);
}

}  // namespace engine::audio
