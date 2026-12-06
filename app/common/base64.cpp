#include "base64.h"

#include <array>
#include <limits>
#include <stdexcept>

namespace minitts::app {

namespace {

constexpr char kAlphabet[65] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

constexpr int8_t kInvalid = -1;
constexpr int8_t kWhitespace = -2;
constexpr int8_t kPadding = -3;

constexpr std::array<int8_t, 256> make_decode_table() {
    std::array<int8_t, 256> table{};
    for (auto & entry : table) {
        entry = kInvalid;
    }
    for (int c = 'A'; c <= 'Z'; ++c) {
        table[static_cast<size_t>(c)] = static_cast<int8_t>(c - 'A');
    }
    for (int c = 'a'; c <= 'z'; ++c) {
        table[static_cast<size_t>(c)] = static_cast<int8_t>(c - 'a' + 26);
    }
    for (int c = '0'; c <= '9'; ++c) {
        table[static_cast<size_t>(c)] = static_cast<int8_t>(c - '0' + 52);
    }
    table[static_cast<size_t>('+')] = 62;
    table[static_cast<size_t>('/')] = 63;
    table[static_cast<size_t>(' ')] = kWhitespace;
    table[static_cast<size_t>('\t')] = kWhitespace;
    table[static_cast<size_t>('\r')] = kWhitespace;
    table[static_cast<size_t>('\n')] = kWhitespace;
    table[static_cast<size_t>('=')] = kPadding;
    return table;
}

constexpr std::array<int8_t, 256> kDecodeTable = make_decode_table();

}  // namespace

std::string base64_encode(const uint8_t * data, size_t size) {
    if (size == 0) {
        return {};
    }
    if (size > (std::numeric_limits<size_t>::max() / 4) * 3) {
        throw std::length_error("base64_encode input too large");
    }
    const size_t out_size = ((size + 2) / 3) * 4;
    std::string out(out_size, '\0');
    char * dst = out.data();

    size_t i = 0;
    for (; i + 3 <= size; i += 3) {
        const uint32_t chunk =
            (static_cast<uint32_t>(data[i]) << 16) |
            (static_cast<uint32_t>(data[i + 1]) << 8) |
            static_cast<uint32_t>(data[i + 2]);
        dst[0] = kAlphabet[(chunk >> 18) & 0x3f];
        dst[1] = kAlphabet[(chunk >> 12) & 0x3f];
        dst[2] = kAlphabet[(chunk >> 6) & 0x3f];
        dst[3] = kAlphabet[chunk & 0x3f];
        dst += 4;
    }

    const size_t rem = size - i;
    if (rem == 1) {
        const uint32_t chunk = static_cast<uint32_t>(data[i]) << 16;
        dst[0] = kAlphabet[(chunk >> 18) & 0x3f];
        dst[1] = kAlphabet[(chunk >> 12) & 0x3f];
        dst[2] = '=';
        dst[3] = '=';
    } else if (rem == 2) {
        const uint32_t chunk =
            (static_cast<uint32_t>(data[i]) << 16) |
            (static_cast<uint32_t>(data[i + 1]) << 8);
        dst[0] = kAlphabet[(chunk >> 18) & 0x3f];
        dst[1] = kAlphabet[(chunk >> 12) & 0x3f];
        dst[2] = kAlphabet[(chunk >> 6) & 0x3f];
        dst[3] = '=';
    }
    return out;
}

std::string base64_encode(const std::vector<uint8_t> & bytes) {
    return base64_encode(bytes.data(), bytes.size());
}

std::string base64_encode(const std::vector<std::byte> & bytes) {
    return base64_encode(reinterpret_cast<const uint8_t *>(bytes.data()), bytes.size());
}

namespace {

template <typename Byte>
std::vector<Byte> decode(std::string_view input) {
    if (input.rfind("data:", 0) == 0) {
        const auto comma = input.find(',');
        if (comma == std::string_view::npos ||
            input.substr(0, comma).find(";base64") == std::string_view::npos) {
            throw std::runtime_error("malformed base64 data URI");
        }
        input = input.substr(comma + 1);
    }

    if (input.empty()) {
        return {};
    }

    // Upper bound on decoded bytes: at most 3 bytes per 4 input chars.
    std::vector<Byte> out(((input.size() + 3) / 4) * 3);
    Byte * dst = out.data();
    size_t out_len = 0;

    const char * src = input.data();
    const size_t n = input.size();
    uint32_t buffer = 0;
    int bits = 0;
    int padding = 0;
    size_t i = 0;

    while (i < n) {
        // Fast path: 4 contiguous valid base64 characters with no buffered bits or padding.
        if (bits == 0 && padding == 0) {
            while (i + 4 <= n) {
                const int8_t v0 = kDecodeTable[static_cast<unsigned char>(src[i])];
                const int8_t v1 = kDecodeTable[static_cast<unsigned char>(src[i + 1])];
                const int8_t v2 = kDecodeTable[static_cast<unsigned char>(src[i + 2])];
                const int8_t v3 = kDecodeTable[static_cast<unsigned char>(src[i + 3])];
                if ((v0 | v1 | v2 | v3) < 0) {
                    break;
                }
                const uint32_t chunk =
                    (static_cast<uint32_t>(v0) << 18) |
                    (static_cast<uint32_t>(v1) << 12) |
                    (static_cast<uint32_t>(v2) << 6) |
                    static_cast<uint32_t>(v3);
                dst[out_len++] = static_cast<Byte>((chunk >> 16) & 0xff);
                dst[out_len++] = static_cast<Byte>((chunk >> 8) & 0xff);
                dst[out_len++] = static_cast<Byte>(chunk & 0xff);
                i += 4;
            }
            if (i >= n) {
                break;
            }
        }

        const int8_t value = kDecodeTable[static_cast<unsigned char>(src[i++])];
        if (value == kWhitespace) {
            continue;
        }
        if (value == kPadding) {
            ++padding;
            if (padding > 2) {
                throw std::runtime_error("malformed base64 payload: excess padding");
            }
            continue;
        }
        if (padding > 0) {
            throw std::runtime_error("malformed base64 payload: data after padding");
        }
        if (value < 0) {
            throw std::runtime_error("malformed base64 payload: invalid character");
        }
        buffer = (buffer << 6) | static_cast<uint32_t>(value);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            dst[out_len++] = static_cast<Byte>((buffer >> bits) & 0xff);
        }
    }

    if (bits >= 6) {
        throw std::runtime_error("malformed base64 payload: truncated quartet");
    }
    out.resize(out_len);
    return out;
}

}  // namespace

std::vector<uint8_t> base64_decode(std::string_view input) {
    return decode<uint8_t>(input);
}

std::vector<std::byte> base64_decode_bytes(std::string_view input) {
    return decode<std::byte>(input);
}

}  // namespace minitts::app
