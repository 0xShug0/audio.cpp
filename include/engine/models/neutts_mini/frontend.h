#pragma once

#include "engine/framework/tokenizers/hf_unigram.h"
#include "engine/framework/tokenizers/llama_bpe.h"
#include <gguf.h>

namespace engine::models::neutts_mini {

struct ReferenceText {
    std::vector<int32_t> ids;
    std::vector<int> piece_word;
};

struct Prompt {
    std::vector<int32_t> ids;
    std::vector<std::string> words;
    int max_frames;
};

struct Vocabulary {
    tokenizers::HuggingFaceUnigramTokenizer speech;
    tokenizers::LlamaBpeTokenizer budget;
    std::vector<std::string> languages;
    std::vector<double> frames_per_token;

    static Vocabulary load(const std::filesystem::path & path, const gguf_context * metadata);
    ReferenceText reference(const std::string & language, const std::string & transcript) const;
    Prompt encode(const std::string & language, const std::string & transcript, const std::string & text) const;
};

} // namespace engine::models::neutts_mini
