#pragma once

#include "engine/framework/text/codepoints.h"
#include "engine/framework/text/text_normalization.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace engine::models::voxcpm {

inline std::string normalize_text(std::string_view text) {
    const std::string space = "\xE2\x96\x81";
    std::string out = space;
    for (char ch : text) {
        if (ch == ' ') {
            out += space;
        } else {
            out.push_back(ch);
        }
    }
    return out;
}

inline std::string byte_fallback_token(unsigned char byte) {
    constexpr char kHex[] = "0123456789ABCDEF";
    std::string out = "<0x";
    out.push_back(kHex[(byte >> 4U) & 0x0FU]);
    out.push_back(kHex[byte & 0x0FU]);
    out.push_back('>');
    return out;
}

inline std::vector<std::string> bpe_initial_pieces(
    std::string_view normalized_text,
    const std::unordered_map<std::string, int32_t> & vocab) {
    std::vector<std::string> pieces;
    for (auto & piece : engine::text::split_codepoints(normalized_text)) {
        if (vocab.find(piece) != vocab.end()) {
            pieces.push_back(std::move(piece));
            continue;
        }
        for (const unsigned char byte : piece) {
            pieces.push_back(byte_fallback_token(byte));
        }
    }
    return pieces;
}

inline void build_cjk_split_map(
    std::unordered_map<int32_t, std::vector<int32_t>> & cjk_split_map,
    const std::unordered_map<int32_t, std::string> & id_to_token,
    const std::unordered_map<std::string, int32_t> & vocab) {
    static const std::vector<text::CodepointRange> ranges{
        text::cjk_unified_ideographs_block, text::cjk_extension_a_block,
        text::cjk_compatibility_ideographs_block, text::cjk_extension_b_block};
    for (const auto & [id, token] : id_to_token) {
        const std::string clean = text::replace_all(token, "\xE2\x96\x81", "");
        const auto characters = engine::text::split_codepoints(clean, ranges);
        if (characters.size() < 2) {
            continue;
        }
        std::vector<int32_t> char_ids;
        for (const auto & ch : characters) {
            const auto it = vocab.find(ch);
            if (it == vocab.end()) {
                char_ids.clear();
                break;
            }
            char_ids.push_back(it->second);
        }
        if (!char_ids.empty()) {
            cjk_split_map.emplace(id, std::move(char_ids));
        }
    }
}

}  // namespace engine::models::voxcpm
