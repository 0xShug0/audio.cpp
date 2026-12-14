#pragma once

#include "engine/framework/io/json.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace engine::tokenizers {

// The Unigram model of a Hugging Face tokenizer.json, encoding text as
// `tokenizers` does with add_special_tokens=False:
//
// 1. Added tokens are cut out of the raw text first. At each position the
//    leftmost match wins, and of the tokens that start there the longest.
// 2. Each remaining segment goes through the Metaspace pre-tokenizer, if any:
//    spaces become the replacement, which is prepended per prepend_scheme,
//    and split=true cuts the segment before every replacement.
// 3. Each piece is encoded on the Unigram lattice. A character without a
//    vocabulary piece scores the lowest piece score minus 10; with
//    byte_fallback a run of such characters is written as its <0xXX> byte
//    pieces when all of them exist; otherwise the run is one unk_id.
//
// Supported configuration: no normalizer, a Metaspace or no pre-tokenizer, and
// added tokens without single_word, lstrip, rstrip or normalized. Anything else is
// rejected with std::invalid_argument. The post-processor and decoder are not
// read: callers add BOS/EOS framing themselves.
class HuggingFaceUnigramTokenizer {
public:
    explicit HuggingFaceUnigramTokenizer(const io::json::Value & tokenizer_json);

    // Throws std::invalid_argument on malformed UTF-8.
    std::vector<int32_t> encode(std::string_view text) const;

    // The id of an added token, or else of a vocabulary piece.
    std::optional<int32_t> token_id(std::string_view token) const;
    // The id of an added token only.
    std::optional<int32_t> added_token_id(std::string_view token) const;
    // Pieces of the Unigram model, without added tokens beyond it.
    int64_t model_vocab_size() const noexcept;
    int32_t unk_id() const noexcept;

private:
    enum class PrependScheme { Never, First, Always };

    void encode_piece(std::string_view piece, std::vector<int32_t> & out) const;

    std::vector<std::string> pieces_;
    std::vector<double> scores_;
    std::unordered_map<std::string, int32_t> piece_ids_;
    std::unordered_map<std::string, int32_t> added_tokens_;
    size_t longest_added_token_ = 0;
    size_t longest_piece_ = 0;
    double unk_score_ = 0.0;
    int32_t unk_id_ = 0;
    bool byte_fallback_ = false;
    bool metaspace_ = false;
    std::string replacement_;
    PrependScheme prepend_scheme_ = PrependScheme::Always;
    bool split_ = true;
};

std::shared_ptr<const HuggingFaceUnigramTokenizer> load_huggingface_unigram_tokenizer(
    const std::filesystem::path & path);

}  // namespace engine::tokenizers
