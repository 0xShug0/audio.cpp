#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace engine::tokenizers {
class LlamaBpeTokenizer;
}

namespace engine::models::zonos3 {

// ZONOS3's SuperBPE text tokenizer: the Split pre-tokenizer
// \p{N}{1,3}| ?[^\s\p{L}\p{N}]{2,}[\r\n/]*| +(?!\S) (Isolated), GPT-2 byte-level symbols and rank-ordered merges.
// Model ids are tokenizer ids + 4, framed by BOS 2 and EOS 3.
class Zonos3Tokenizer {
public:
    explicit Zonos3Tokenizer(const std::string & tokenizer_json);
    ~Zonos3Tokenizer();

    // [2] + (bpe ids + 4) + [3]. Rejects the U+E000 / U+E001 pronunciation groups (no phoneme rows).
    std::vector<int32_t> text_ids(const std::string & utf8) const;
    // Raw tokenizer ids: no +4 offset, no BOS/EOS, no pronunciation-group check.
    std::vector<int32_t> bpe_ids(const std::string & utf8) const;
    // The bytes of tokenizer id `id`: GPT-2 byte symbols decoded, added tokens (<|endoftext|>, <|pad|>) as their text.
    const std::string & token_bytes(int32_t id) const { return token_bytes_[static_cast<size_t>(id)]; }
    // Number of tokenizer ids.
    int32_t vocab_size() const { return static_cast<int32_t>(token_bytes_.size()); }
    // The pre-tokenizer's pieces of one fragment, as raw UTF-8.
    static std::vector<std::string> split(const std::string & utf8);

private:
    std::shared_ptr<tokenizers::LlamaBpeTokenizer> bpe_;
    std::vector<std::string> token_bytes_;
};

}  // namespace engine::models::zonos3
