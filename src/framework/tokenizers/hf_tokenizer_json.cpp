#include "engine/framework/tokenizers/hf_tokenizer_json.h"

#include "engine/framework/io/json.h"

#include <algorithm>
#include <stdexcept>

#include <unordered_map>

namespace engine::tokenizers {
namespace {

std::string replace_all(std::string text, const std::string & needle, const std::string & replacement) {
    if (needle.empty()) {
        return text;
    }
    size_t pos = 0;
    while ((pos = text.find(needle, pos)) != std::string::npos) {
        text.replace(pos, needle.size(), replacement);
        pos += replacement.size();
    }
    return text;
}

std::unordered_map<uint32_t, uint8_t> build_unicode_to_bytes_map() {
    std::unordered_map<uint32_t, uint8_t> map;
    std::vector<int> bs;
    std::vector<int> cs;
    for (int b = '!'; b <= '~'; ++b) { bs.push_back(b); cs.push_back(b); }
    for (int b = 161; b <= 172; ++b) { bs.push_back(b); cs.push_back(b); }
    for (int b = 174; b <= 255; ++b) { bs.push_back(b); cs.push_back(b); }
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
            bs.push_back(b);
            cs.push_back(256 + n);
            ++n;
        }
    }
    for (size_t i = 0; i < bs.size(); ++i) {
        map[static_cast<uint32_t>(cs[i])] = static_cast<uint8_t>(bs[i]);
    }
    return map;
}

std::string decode_byte_level(const std::string & text) {
    static const auto map = build_unicode_to_bytes_map();
    std::string bytes;
    bytes.reserve(text.size());
    for (size_t i = 0; i < text.size(); ) {
        unsigned char c = static_cast<unsigned char>(text[i]);
        uint32_t cp = 0;
        size_t len = 0;
        if (c < 0x80) {
            cp = c;
            len = 1;
        } else if ((c & 0xE0) == 0xC0 && i + 1 < text.size()) {
            cp = ((c & 0x1F) << 6) | (static_cast<unsigned char>(text[i + 1]) & 0x3F);
            len = 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < text.size()) {
            cp = ((c & 0x0F) << 12) | ((static_cast<unsigned char>(text[i + 1]) & 0x3F) << 6) | (static_cast<unsigned char>(text[i + 2]) & 0x3F);
            len = 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < text.size()) {
            cp = ((c & 0x07) << 18) | ((static_cast<unsigned char>(text[i + 1]) & 0x3F) << 12) | ((static_cast<unsigned char>(text[i + 2]) & 0x3F) << 6) | (static_cast<unsigned char>(text[i + 3]) & 0x3F);
            len = 4;
        } else {
            bytes.push_back(text[i]);
            ++i;
            continue;
        }
        i += len;
        auto it = map.find(cp);
        if (it != map.end()) {
            bytes.push_back(static_cast<char>(it->second));
        } else {
            for (size_t k = i - len; k < i; ++k) {
                bytes.push_back(text[k]);
            }
        }
    }
    return bytes;
}

int hex_nibble(char ch) {
    if (ch >= '0' && ch <= '9') {
        return ch - '0';
    }
    if (ch >= 'a' && ch <= 'f') {
        return ch - 'a' + 10;
    }
    if (ch >= 'A' && ch <= 'F') {
        return ch - 'A' + 10;
    }
    return -1;
}

bool is_utf8_continuation(unsigned char byte) {
    return (byte & 0xC0) == 0x80;
}

// Matches the Hugging Face byte-fallback decoder: valid UTF-8 is kept, and each
// incomplete or illegal sequence becomes U+FFFD.
std::string utf8_lossy(const std::string & bytes) {
    static constexpr char kReplacement[] = "\xEF\xBF\xBD";
    std::string out;
    out.reserve(bytes.size());
    const auto * data = reinterpret_cast<const unsigned char *>(bytes.data());
    const size_t size = bytes.size();
    size_t index = 0;
    while (index < size) {
        const unsigned char lead = data[index];
        if (lead < 0x80) {
            out.push_back(static_cast<char>(lead));
            ++index;
            continue;
        }
        size_t width = 0;
        if (lead >= 0xC2 && lead <= 0xDF) {
            width = 2;
        } else if (lead >= 0xE0 && lead <= 0xEF) {
            width = 3;
        } else if (lead >= 0xF0 && lead <= 0xF4) {
            width = 4;
        }
        if (width == 0) {
            out.append(kReplacement);
            ++index;
            continue;
        }
        if (index + width > size) {
            out.append(kReplacement);
            break;
        }
        bool continuations = true;
        for (size_t offset = 1; offset < width; ++offset) {
            if (!is_utf8_continuation(data[index + offset])) {
                continuations = false;
                break;
            }
        }
        const bool overlong_or_illegal =
            (lead == 0xE0 && data[index + 1] < 0xA0) ||
            (lead == 0xED && data[index + 1] >= 0xA0) ||
            (lead == 0xF0 && data[index + 1] < 0x90) ||
            (lead == 0xF4 && data[index + 1] > 0x8F);
        if (!continuations) {
            out.append(kReplacement);
            ++index;
            continue;
        }
        if (overlong_or_illegal) {
            out.append(kReplacement);
            index += width;
            continue;
        }
        out.append(bytes, index, width);
        index += width;
    }
    return out;
}

// SentencePiece byte-fallback pieces are the six characters <0xHH>. Consecutive
// pieces are one UTF-8 sequence. A lone <0xC3> is an incomplete sequence.
std::string decode_byte_fallback(const std::string & text) {
    std::string out;
    out.reserve(text.size());
    std::string pending;
    const auto flush_pending = [&]() {
        if (pending.empty()) {
            return;
        }
        out += utf8_lossy(pending);
        pending.clear();
    };
    for (size_t i = 0; i < text.size();) {
        if (i + 6 <= text.size() &&
            text[i] == '<' && text[i + 1] == '0' && text[i + 2] == 'x' && text[i + 5] == '>') {
            const int hi = hex_nibble(text[i + 3]);
            const int lo = hex_nibble(text[i + 4]);
            if (hi >= 0 && lo >= 0) {
                pending.push_back(static_cast<char>((hi << 4) | lo));
                i += 6;
                continue;
            }
        }
        flush_pending();
        out.push_back(text[i]);
        ++i;
    }
    flush_pending();
    return out;
}

std::string decode_with_optional_skip(
    const std::vector<std::string> & id_to_token,
    const std::vector<int32_t> & ids,
    const std::string & metaspace_replacement,
    bool trim_leading_space,
    bool byte_level,
    bool byte_fallback,
    const int32_t * skip_token_id) {
    std::string text;
    for (const int32_t id : ids) {
        if (id < 0 || id >= static_cast<int32_t>(id_to_token.size())) {
            continue;
        }
        if (skip_token_id != nullptr && id == *skip_token_id) {
            continue;
        }
        text += id_to_token[static_cast<size_t>(id)];
    }
    if (byte_level) {
        text = decode_byte_level(text);
    }
    if (!metaspace_replacement.empty()) {
        text = replace_all(text, metaspace_replacement, " ");
    }
    if (byte_fallback) {
        text = decode_byte_fallback(text);
    }
    if (trim_leading_space) {
        while (!text.empty() && text.front() == ' ') {
            text.erase(text.begin());
        }
    }
    return text;
}

bool has_byte_level(const engine::io::json::Value & root) {
    if (const auto * decoder = root.find("decoder"); decoder != nullptr && decoder->is_object()) {
        if (const auto * type = decoder->find("type"); type != nullptr && type->as_string() == "ByteLevel") {
            return true;
        }
    }
    if (const auto * pre = root.find("pre_tokenizer"); pre != nullptr && pre->is_object()) {
        if (const auto * type = pre->find("type"); type != nullptr && type->as_string() == "ByteLevel") {
            return true;
        }
        if (const auto * pretokenizers = pre->find("pretokenizers"); pretokenizers != nullptr && pretokenizers->is_array()) {
            for (const auto & item : pretokenizers->as_array()) {
                if (item.is_object()) {
                    if (const auto * type = item.find("type"); type != nullptr && type->as_string() == "ByteLevel") {
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

}  // namespace

HuggingFaceTokenizerJson::HuggingFaceTokenizerJson(
    std::vector<std::string> id_to_token,
    std::string metaspace_replacement,
    bool trim_leading_space,
    bool byte_level,
    bool byte_fallback,
    std::vector<int32_t> special_token_ids)
    : id_to_token_(std::move(id_to_token)),
      metaspace_replacement_(std::move(metaspace_replacement)),
      trim_leading_space_(trim_leading_space),
      byte_level_(byte_level),
      byte_fallback_(byte_fallback),
      special_token_ids_(std::move(special_token_ids)) {
    std::sort(special_token_ids_.begin(), special_token_ids_.end());
}

const std::vector<std::string> & HuggingFaceTokenizerJson::id_to_token() const noexcept {
    return id_to_token_;
}

bool HuggingFaceTokenizerJson::is_special_token_id(int32_t id) const noexcept {
    return id >= 0 && std::binary_search(special_token_ids_.begin(), special_token_ids_.end(), id);
}

std::string HuggingFaceTokenizerJson::decode_ids(const std::vector<int32_t> & ids) const {
    return decode_with_optional_skip(
        id_to_token_, ids, metaspace_replacement_, trim_leading_space_, byte_level_, byte_fallback_, nullptr);
}

std::string HuggingFaceTokenizerJson::decode_ids(const std::vector<int32_t> & ids, int32_t skip_token_id) const {
    return decode_with_optional_skip(
        id_to_token_, ids, metaspace_replacement_, trim_leading_space_, byte_level_, byte_fallback_, &skip_token_id);
}

std::shared_ptr<HuggingFaceTokenizerJson> load_huggingface_tokenizer_json(
    const std::filesystem::path & path) {
    const engine::io::json::Value root = engine::io::json::parse_file(path);
    const engine::io::json::Value & model = root.require("model");
    const engine::io::json::Value & vocab = model.require("vocab");

    // Token ids come straight from the file and size the table below, so an id
    // of 10^12 is a request to allocate terabytes and a negative one becomes
    // ~SIZE_MAX on the cast. Neither is a model we could load; both are
    // out-of-memory conditions rather than parse errors, so bound them here.
    //
    // The largest published vocabularies are on the order of 256k entries.
    // 2^24 leaves two orders of magnitude of headroom while keeping the worst
    // case allocation bounded.
    constexpr int64_t kMaxTokenId = 1 << 24;

    size_t max_id = 0;
    for (const auto & [_, value] : vocab.as_object()) {
        const int64_t raw_id = value.as_i64();
        if (raw_id < 0 || raw_id > kMaxTokenId) {
            throw std::runtime_error(
                "token id out of range while loading huggingface tokenizer: " + std::to_string(raw_id));
        }
        max_id = std::max(max_id, static_cast<size_t>(raw_id));
    }

    std::vector<std::string> id_to_token(max_id + 1);
    for (const auto & [token, value] : vocab.as_object()) {
        const size_t id = static_cast<size_t>(value.as_i64());
        if (id >= id_to_token.size()) {
            throw std::runtime_error("token id is out of bounds while loading huggingface tokenizer");
        }
        id_to_token[id] = token;
    }

    std::vector<int32_t> special_token_ids;
    if (const auto * added = root.find("added_tokens")) {
        for (const auto & token : added->as_array()) {
            if (!engine::io::json::optional_bool(token, "special", false)) {
                continue;
            }
            const int64_t id = token.require("id").as_i64();
            if (id < 0 || id > kMaxTokenId) {
                throw std::runtime_error("special token id out of range while loading huggingface tokenizer");
            }
            special_token_ids.push_back(static_cast<int32_t>(id));
        }
    }

    struct DecoderFlags {
        std::string metaspace_replacement;
        bool trim_leading_space = false;
        bool byte_level = false;
        bool byte_fallback = false;
    };
    DecoderFlags flags;
    const auto read_decoder = [&](const auto & self, const engine::io::json::Value & decoder) -> void {
        if (!decoder.is_object()) {
            return;
        }
        const auto * type = decoder.find("type");
        if (type == nullptr || !type->is_string()) {
            return;
        }
        const std::string & kind = type->as_string();
        if (kind == "ByteLevel") {
            flags.byte_level = true;
        } else if (kind == "Metaspace") {
            flags.metaspace_replacement = decoder.require("replacement").as_string();
            flags.trim_leading_space = true;
        } else if (kind == "ByteFallback") {
            flags.byte_fallback = true;
        } else if (kind == "Replace") {
            const auto * pattern = decoder.find("pattern");
            const auto * content = decoder.find("content");
            if (pattern != nullptr && pattern->is_object() && content != nullptr && content->is_string()) {
                const auto * literal = pattern->find("String");
                if (literal != nullptr && literal->is_string() &&
                    literal->as_string() == "▁" && content->as_string() == " ") {
                    flags.metaspace_replacement = "▁";
                }
            }
        } else if (kind == "Sequence") {
            if (const auto * children = decoder.find("decoders"); children != nullptr && children->is_array()) {
                for (const auto & child : children->as_array()) {
                    self(self, child);
                }
            }
        }
    };
    if (const auto * decoder = root.find("decoder"); decoder != nullptr) {
        read_decoder(read_decoder, *decoder);
    }
    flags.byte_level = flags.byte_level || has_byte_level(root);

    return std::make_shared<HuggingFaceTokenizerJson>(
        std::move(id_to_token),
        std::move(flags.metaspace_replacement),
        flags.trim_leading_space,
        flags.byte_level,
        flags.byte_fallback,
        std::move(special_token_ids));
}

}  // namespace engine::tokenizers
