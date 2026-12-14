#include "engine/framework/tokenizers/hf_unigram.h"

#include "engine/framework/text/codepoints.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace engine::tokenizers {
namespace json = engine::io::json;
namespace {

// Hugging Face tokenizers (like SentencePiece) scores a character with no
// piece of its own at the lowest score of the vocab minus this.
constexpr double kUnkPenalty = 10.0;

std::string byte_piece(unsigned char value) {
    constexpr char kHex[] = "0123456789ABCDEF";
    std::string out = "<0x";
    out.push_back(kHex[(value >> 4U) & 0x0FU]);
    out.push_back(kHex[value & 0x0FU]);
    out.push_back('>');
    return out;
}

std::string replace_spaces(std::string_view text, const std::string & replacement) {
    std::string out;
    out.reserve(text.size());
    for (const char c : text) {
        if (c == ' ') {
            out += replacement;
        } else {
            out.push_back(c);
        }
    }
    return out;
}

[[noreturn]] void unsupported(const std::string & what) {
    throw std::invalid_argument("Hugging Face Unigram tokenizer: unsupported " + what);
}

}  // namespace

HuggingFaceUnigramTokenizer::HuggingFaceUnigramTokenizer(const json::Value & root) {
    const auto & model = root.require("model");
    if (json::require_string(model, "type") != "Unigram") {
        throw std::invalid_argument("Hugging Face Unigram tokenizer: model type must be Unigram");
    }
    const auto * unk = model.find("unk_id");
    if (unk == nullptr || unk->is_null()) {
        unsupported("model without unk_id");
    }
    unk_id_ = static_cast<int32_t>(json::require_i64(model, "unk_id"));
    byte_fallback_ = json::optional_nullable_bool(model, "byte_fallback", false);
    const auto & vocab = model.require("vocab").as_array();
    pieces_.reserve(vocab.size());
    scores_.reserve(vocab.size());
    for (const auto & item : vocab) {
        const auto & pair = item.as_array();
        if (pair.size() != 2 || !pair[0].is_string() || !pair[1].is_number()) {
            throw std::invalid_argument("Hugging Face Unigram tokenizer: vocab entries must be [piece, score]");
        }
        pieces_.push_back(pair[0].as_string());
        scores_.push_back(pair[1].as_number());
        // The last of duplicate pieces takes the id, as in the Rust model.
        piece_ids_[pieces_.back()] = static_cast<int32_t>(pieces_.size() - 1);
        longest_piece_ = std::max(longest_piece_, pieces_.back().size());
    }
    if (pieces_.empty() || unk_id_ < 0 || static_cast<size_t>(unk_id_) >= pieces_.size()) {
        throw std::invalid_argument("Hugging Face Unigram tokenizer: unk_id is outside the vocab");
    }
    unk_score_ = *std::min_element(scores_.begin(), scores_.end()) - kUnkPenalty;

    if (const auto * normalizer = root.find("normalizer"); normalizer != nullptr && !normalizer->is_null()) {
        unsupported("normalizer");
    }
    if (const auto * pre = root.find("pre_tokenizer"); pre != nullptr && !pre->is_null()) {
        if (json::require_string(*pre, "type") != "Metaspace") {
            unsupported("pre_tokenizer " + json::require_string(*pre, "type"));
        }
        metaspace_ = true;
        replacement_ = json::optional_string(*pre, "replacement", "\xE2\x96\x81");
        if (text::count_codepoints(replacement_) != 1) {
            throw std::invalid_argument("Hugging Face Unigram tokenizer: Metaspace replacement must be one character");
        }
        split_ = json::optional_nullable_bool(*pre, "split", true);
        if (const auto * scheme = pre->find("prepend_scheme"); scheme != nullptr && !scheme->is_null()) {
            const auto value = scheme->as_string();
            if (value == "always") {
                prepend_scheme_ = PrependScheme::Always;
            } else if (value == "first") {
                prepend_scheme_ = PrependScheme::First;
            } else if (value == "never") {
                prepend_scheme_ = PrependScheme::Never;
            } else {
                unsupported("Metaspace prepend_scheme " + value);
            }
        } else {
            // Configurations written before prepend_scheme existed.
            prepend_scheme_ = json::optional_nullable_bool(*pre, "add_prefix_space", true) ? PrependScheme::Always
                                                                                            : PrependScheme::Never;
        }
    }

    if (const auto * tokens = root.find("added_tokens"); tokens != nullptr && !tokens->is_null()) {
        for (const auto & token : tokens->as_array()) {
            // Hugging Face matches normalized added tokens in a second pass, on the
            // pieces left between non-normalized ones; a single pass cannot
            // reproduce that order.
            for (const char * flag : {"single_word", "lstrip", "rstrip", "normalized"}) {
                if (json::optional_nullable_bool(token, flag, false)) {
                    unsupported(std::string("added token flag ") + flag);
                }
            }
            const auto content = json::require_string(token, "content");
            if (content.empty()) {
                continue;
            }
            // An added token that is also a vocab piece takes the piece's id.
            const auto piece = piece_ids_.find(content);
            added_tokens_[content] = piece != piece_ids_.end() ? piece->second
                                                                : static_cast<int32_t>(json::require_i64(token, "id"));
            longest_added_token_ = std::max(longest_added_token_, content.size());
        }
    }
}

std::vector<int32_t> HuggingFaceUnigramTokenizer::encode(std::string_view text) const {
    // Validates the whole input before any token is produced.
    (void)text::count_codepoints(text);
    std::vector<int32_t> out;
    auto encode_segment = [&](size_t begin, size_t end) {
        std::string_view segment = text.substr(begin, end - begin);
        if (!metaspace_) {
            encode_piece(segment, out);
            return;
        }
        std::string replaced = replace_spaces(segment, replacement_);
        const bool prepend = prepend_scheme_ == PrependScheme::Always ||
                             (prepend_scheme_ == PrependScheme::First && begin == 0);
        if (prepend && replaced.compare(0, replacement_.size(), replacement_) != 0) {
            replaced.insert(0, replacement_);
        }
        if (!split_) {
            encode_piece(replaced, out);
            return;
        }
        // Cut before every replacement; it starts the piece that follows.
        size_t start = 0;
        for (size_t pos = replaced.find(replacement_, 1); pos != std::string::npos;
             pos = replaced.find(replacement_, pos + 1)) {
            encode_piece(std::string_view(replaced).substr(start, pos - start), out);
            start = pos;
        }
        encode_piece(std::string_view(replaced).substr(start), out);
    };

    size_t segment_start = 0;
    for (size_t pos = 0; pos < text.size();) {
        size_t match_length = 0;
        int32_t match_id = -1;
        for (size_t length = std::min(longest_added_token_, text.size() - pos); length > 0; --length) {
            if (const auto it = added_tokens_.find(std::string(text.substr(pos, length))); it != added_tokens_.end()) {
                match_length = length;
                match_id = it->second;
                break;
            }
        }
        if (match_length == 0) {
            ++pos;
            continue;
        }
        if (pos > segment_start) {
            encode_segment(segment_start, pos);
        }
        out.push_back(match_id);
        pos += match_length;
        segment_start = pos;
    }
    if (segment_start < text.size()) {
        encode_segment(segment_start, text.size());
    }
    return out;
}

void HuggingFaceUnigramTokenizer::encode_piece(std::string_view piece, std::vector<int32_t> & out) const {
    const auto chars = text::split_codepoints(piece);
    const size_t n = chars.size();
    if (n == 0) {
        return;
    }
    std::vector<size_t> offsets(n + 1, 0);
    for (size_t i = 0; i < n; ++i) {
        offsets[i + 1] = offsets[i] + chars[i].size();
    }

    // Best path ending at each character boundary, built forward as the Rust
    // model's encode_optimized does: at equal scores the path that reached a
    // boundary first, through the piece that starts earliest, is kept.
    struct Node {
        double score = 0.0;
        size_t start = 0;
        int32_t id = -1;
    };
    std::vector<Node> best(n + 1);
    best[0].id = 0;
    auto offer = [&](size_t end, size_t start, int32_t id, double score) {
        Node & node = best[end];
        if (node.id < 0 || score > node.score) {
            node = {score, start, id};
        }
    };
    for (size_t i = 0; i < n; ++i) {
        const double base = best[i].score;
        bool has_single = false;
        for (size_t j = i + 1; j <= n; ++j) {
            const size_t length = offsets[j] - offsets[i];
            if (length > longest_piece_) {
                break;
            }
            const auto it = piece_ids_.find(std::string(piece.substr(offsets[i], length)));
            if (it == piece_ids_.end()) {
                continue;
            }
            has_single = has_single || j == i + 1;
            offer(j, i, it->second, scores_[static_cast<size_t>(it->second)] + base);
        }
        // A character with no piece of its own can stay unknown.
        if (!has_single) {
            offer(i + 1, i, unk_id_, unk_score_ + base);
        }
    }

    // Back to front; consecutive unk_id tokens are fused into one string, and
    // every token string is then looked up in the vocab again.
    std::vector<std::pair<size_t, size_t>> spans;
    bool previous_unk = false;
    for (size_t end = n; end > 0;) {
        const Node & node = best[end];
        const bool unk = node.id == unk_id_;
        if (unk && previous_unk) {
            spans.back().first = node.start;
        } else {
            spans.emplace_back(node.start, end);
        }
        previous_unk = unk;
        end = node.start;
    }
    for (auto it = spans.rbegin(); it != spans.rend(); ++it) {
        const size_t begin = offsets[it->first];
        const size_t length = offsets[it->second] - begin;
        const std::string token(piece.substr(begin, length));
        if (const auto found = piece_ids_.find(token); found != piece_ids_.end()) {
            out.push_back(found->second);
            continue;
        }
        bool written = false;
        if (byte_fallback_) {
            std::vector<int32_t> bytes;
            for (const char c : token) {
                const auto byte = piece_ids_.find(byte_piece(static_cast<unsigned char>(c)));
                if (byte == piece_ids_.end()) {
                    bytes.clear();
                    break;
                }
                bytes.push_back(byte->second);
            }
            if (!bytes.empty()) {
                out.insert(out.end(), bytes.begin(), bytes.end());
                written = true;
            }
        }
        if (!written) {
            out.push_back(unk_id_);
        }
    }
}

std::optional<int32_t> HuggingFaceUnigramTokenizer::token_id(std::string_view token) const {
    if (const auto added = added_token_id(token)) {
        return added;
    }
    if (const auto it = piece_ids_.find(std::string(token)); it != piece_ids_.end()) {
        return it->second;
    }
    return std::nullopt;
}

std::optional<int32_t> HuggingFaceUnigramTokenizer::added_token_id(std::string_view token) const {
    if (const auto it = added_tokens_.find(std::string(token)); it != added_tokens_.end()) {
        return it->second;
    }
    return std::nullopt;
}

int64_t HuggingFaceUnigramTokenizer::model_vocab_size() const noexcept {
    return static_cast<int64_t>(pieces_.size());
}

int32_t HuggingFaceUnigramTokenizer::unk_id() const noexcept {
    return unk_id_;
}

std::shared_ptr<const HuggingFaceUnigramTokenizer> load_huggingface_unigram_tokenizer(
    const std::filesystem::path & path) {
    return std::make_shared<const HuggingFaceUnigramTokenizer>(json::parse_file(path));
}

}  // namespace engine::tokenizers
