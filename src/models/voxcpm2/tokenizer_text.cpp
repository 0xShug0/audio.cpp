#include "engine/models/voxcpm2/tokenizer_text.h"

#include "engine/framework/io/json.h"
#include "engine/framework/text/codepoints.h"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace engine::models::voxcpm2 {
namespace {

const std::vector<engine::text::CodepointRange> kCjkRanges{
    text::cjk_unified_ideographs_block, text::cjk_extension_a_block, text::cjk_compatibility_ideographs_block, text::cjk_extension_b_block};

std::string normalize_text(std::string_view text) {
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

std::string byte_fallback_token(unsigned char byte) {
    constexpr char kHex[] = "0123456789ABCDEF";
    std::string out = "<0x";
    out.push_back(kHex[(byte >> 4U) & 0x0FU]);
    out.push_back(kHex[byte & 0x0FU]);
    out.push_back('>');
    return out;
}

std::vector<std::string> bpe_initial_pieces(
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

std::string strip_sentencepiece_prefix(std::string token) {
    const std::string prefix = "\xE2\x96\x81";
    size_t pos = 0;
    while ((pos = token.find(prefix, pos)) != std::string::npos) {
        token.erase(pos, prefix.size());
    }
    return token;
}

bool starts_with_at(std::string_view text, size_t pos, std::string_view prefix) {
    return pos + prefix.size() <= text.size() && text.substr(pos, prefix.size()) == prefix;
}

std::string pair_key(const std::string & left, const std::string & right) {
    std::string key = left;
    key.push_back('\0');
    key += right;
    return key;
}

int32_t require_token_id(
    const std::unordered_map<std::string, int32_t> & vocab,
    const std::string & token) {
    const auto it = vocab.find(token);
    if (it == vocab.end()) {
        throw std::runtime_error("VoxCPM2 tokenizer missing token: " + token);
    }
    return it->second;
}

}  // namespace

struct VoxCPM2TextTokenizer::Impl {
    std::unordered_map<std::string, int32_t> vocab;
    std::unordered_map<int32_t, std::string> id_to_token;
    std::unordered_map<std::string, int32_t> special_tokens;
    std::unordered_map<std::string, int32_t> merge_ranks;
    std::unordered_map<int32_t, std::vector<int32_t>> cjk_split_map;
    int32_t audio_start_token_id = 101;
    int32_t audio_end_token_id = 102;
    int32_t reference_audio_start_token_id = 103;
    int32_t reference_audio_end_token_id = 104;

    std::vector<std::string> bpe(std::string_view normalized_text) const {
        std::vector<std::string> word = bpe_initial_pieces(normalized_text, vocab);
        if (word.size() <= 1) {
            return word;
        }
        while (true) {
            int32_t best_rank = std::numeric_limits<int32_t>::max();
            size_t best_index = word.size();
            for (size_t i = 0; i + 1 < word.size(); ++i) {
                const auto it = merge_ranks.find(pair_key(word[i], word[i + 1]));
                if (it != merge_ranks.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_index = i;
                }
            }
            if (best_index == word.size()) {
                break;
            }
            word[best_index] += word[best_index + 1];
            word.erase(word.begin() + static_cast<std::ptrdiff_t>(best_index + 1));
            if (word.size() <= 1) {
                break;
            }
        }
        return word;
    }

    void append_expanded_id(std::vector<int32_t> & ids, int32_t id) const {
        const auto split = cjk_split_map.find(id);
        if (split == cjk_split_map.end()) {
            ids.push_back(id);
            return;
        }
        ids.insert(ids.end(), split->second.begin(), split->second.end());
    }
};

namespace {

void load_tokenizer_json(const std::filesystem::path & path, VoxCPM2TextTokenizer::Impl & impl) {
    const auto root = engine::io::json::parse_file(path);
    const auto & model = root.require("model");
    if (model.require("type").as_string() != "BPE") {
        throw std::runtime_error("VoxCPM2 tokenizer expects BPE tokenizer.json");
    }
    const auto & vocab = model.require("vocab").as_object();
    for (const auto & [token, id_value] : vocab) {
        const int32_t id = static_cast<int32_t>(id_value.as_i64());
        impl.vocab.emplace(token, id);
        impl.id_to_token.emplace(id, token);
    }
    const auto & merges = model.require("merges").as_array();
    int32_t rank = 0;
    for (const auto & merge_value : merges) {
        const std::string merge = merge_value.as_string();
        const size_t split = merge.find(' ');
        if (split == std::string::npos) {
            throw std::runtime_error("invalid VoxCPM2 tokenizer merge: " + merge);
        }
        impl.merge_ranks.emplace(pair_key(merge.substr(0, split), merge.substr(split + 1)), rank);
        ++rank;
    }
}

void load_special_tokens(const std::filesystem::path & path, VoxCPM2TextTokenizer::Impl & impl) {
    const auto root = engine::io::json::parse_file(path);
    const auto * added = root.find("added_tokens_decoder");
    if (added == nullptr) {
        throw std::runtime_error("VoxCPM2 tokenizer_config missing added_tokens_decoder");
    }
    for (const auto & [id_text, token_config] : added->as_object()) {
        const auto * content = token_config.find("content");
        if (content == nullptr || !content->is_string()) {
            continue;
        }
        const int32_t id = static_cast<int32_t>(std::stoll(id_text));
        const std::string token = content->as_string();
        impl.vocab[token] = id;
        impl.id_to_token[id] = token;
        impl.special_tokens[token] = id;
    }
    impl.audio_start_token_id = require_token_id(impl.vocab, "<|audio_start|>");
    impl.audio_end_token_id = require_token_id(impl.vocab, "<|audio_end|>");
    impl.reference_audio_start_token_id = require_token_id(impl.vocab, "<|audio_prompt_start|>");
    impl.reference_audio_end_token_id = require_token_id(impl.vocab, "<|audio_prompt_end|>");
}

void build_cjk_split_map(VoxCPM2TextTokenizer::Impl & impl) {
    for (const auto & [id, token] : impl.id_to_token) {
        const std::string clean = strip_sentencepiece_prefix(token);
        const auto characters = engine::text::split_codepoints(clean, kCjkRanges);
        if (characters.size() < 2) {
            continue;
        }
        std::vector<int32_t> char_ids;
        for (const auto & ch : characters) {
            const auto it = impl.vocab.find(ch);
            if (it == impl.vocab.end()) {
                char_ids.clear();
                break;
            }
            char_ids.push_back(it->second);
        }
        if (!char_ids.empty()) {
            impl.cjk_split_map.emplace(id, std::move(char_ids));
        }
    }
}

std::shared_ptr<const VoxCPM2TextTokenizer::Impl> load_impl(const VoxCPM2Assets & assets) {
    auto impl = std::make_shared<VoxCPM2TextTokenizer::Impl>();
    load_tokenizer_json(assets.resources.require_file("tokenizer_json"), *impl);
    load_special_tokens(assets.resources.require_file("tokenizer_config"), *impl);
    build_cjk_split_map(*impl);
    return impl;
}

}  // namespace

VoxCPM2TextTokenizer::VoxCPM2TextTokenizer(std::shared_ptr<const VoxCPM2Assets> assets) {
    if (assets == nullptr) {
        throw std::runtime_error("VoxCPM2 text tokenizer requires assets");
    }
    impl_ = load_impl(*assets);
}

std::vector<int32_t> VoxCPM2TextTokenizer::encode(const std::string & text) const {
    std::vector<int32_t> ids;
    for (size_t i = 0; i < text.size();) {
        const auto special_it = std::find_if(
            impl_->special_tokens.begin(),
            impl_->special_tokens.end(),
            [&](const auto & item) { return starts_with_at(text, i, item.first); });
        if (special_it != impl_->special_tokens.end()) {
            impl_->append_expanded_id(ids, special_it->second);
            i += special_it->first.size();
            continue;
        }

        size_t next_special = text.size();
        for (const auto & [special, _] : impl_->special_tokens) {
            const size_t pos = text.find(special, i);
            if (pos != std::string::npos) {
                next_special = std::min(next_special, pos);
            }
        }
        const std::string normalized = normalize_text(std::string_view(
            text.data() + static_cast<std::ptrdiff_t>(i),
            next_special - i));
        for (const auto & bpe_token : impl_->bpe(normalized)) {
            const auto vocab_it = impl_->vocab.find(bpe_token);
            if (vocab_it == impl_->vocab.end()) {
                throw std::runtime_error("VoxCPM2 tokenizer produced token not present in vocab: " + bpe_token);
            }
            impl_->append_expanded_id(ids, vocab_it->second);
        }
        i = next_special;
    }
    return ids;
}

VoxCPM2TextPrompt VoxCPM2TextTokenizer::build_prompt(const std::string & text) const {
    if (text.empty()) {
        throw std::runtime_error("VoxCPM2 requires non-empty text input");
    }
    VoxCPM2TextPrompt prompt;
    prompt.text = text;
    prompt.input_ids = encode(text);
    if (prompt.input_ids.empty()) {
        throw std::runtime_error("VoxCPM2 tokenizer produced no tokens");
    }
    return prompt;
}

int32_t VoxCPM2TextTokenizer::audio_start_token_id() const noexcept {
    return impl_->audio_start_token_id;
}

int32_t VoxCPM2TextTokenizer::audio_end_token_id() const noexcept {
    return impl_->audio_end_token_id;
}

int32_t VoxCPM2TextTokenizer::reference_audio_start_token_id() const noexcept {
    return impl_->reference_audio_start_token_id;
}

int32_t VoxCPM2TextTokenizer::reference_audio_end_token_id() const noexcept {
    return impl_->reference_audio_end_token_id;
}

}  // namespace engine::models::voxcpm2
