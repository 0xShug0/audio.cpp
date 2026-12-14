#pragma once

#include "engine/framework/tokenizers/hf_unigram.h"
#include "engine/models/irodori_tts_v5/assets.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace engine::models::irodori_tts_v5 {

// Python Irodori-TTS normalize_text(text, preserve_tags=True): complete
// [description] and <tag> annotations are kept verbatim and the rest of the
// text is normalized. The result is not stripped.
std::string normalize_v5_text(const std::string & text);

// Python str.strip(): leading and trailing whitespace (str.isspace) removed.
std::string strip_python_whitespace(const std::string & text);

// The text without its [description] and <tag> annotations; the text they
// enclose stays.
std::string strip_v5_annotation_tags(const std::string & text);

// The transcript of the tag guidance branch: the text without annotations, or
// nothing when it has none or only whitespace would remain.
std::optional<std::string> v5_tag_dropout_text(const std::string & text);

// The checkpoint's tokenizer.json, as Python's PretrainedTextTokenizer uses
// it: BOS (with text_add_bos), then the Hugging Face encoding without special
// tokens. The model's scope tags must be added tokens at text_vocab_size + i.
class IrodoriV5Tokenizer {
public:
    IrodoriV5Tokenizer(std::shared_ptr<const tokenizers::HuggingFaceUnigramTokenizer> tokenizer,
                       const IrodoriV5Config & config);

    std::vector<int32_t> encode(const std::string & text) const;

private:
    std::shared_ptr<const tokenizers::HuggingFaceUnigramTokenizer> tokenizer_;
    int32_t bos_ = 1;
    bool add_bos_ = true;
};

}  // namespace engine::models::irodori_tts_v5
