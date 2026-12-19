#pragma once

#include "engine/community_models/fish_drama3/assets.h"
#include "engine/community_models/fish_drama3/tokenizer_text.h"

#include <limits>

namespace engine::models::fish_drama3 {

struct Drama3Take {
    std::string text;
    codecs::FishDacCodes codes;
};

std::string drama3_chunk_text(const std::string & text, std::string & active_speaker);
void validate_drama3_text(const std::string & text, const char * location);
void validate_drama3_codes(const codecs::FishDacCodes & codes, int64_t codebook_size);
// Explicit references/history are required. Automatic history keeps the first and
// latest turns, dropping the latest then the first only when max_rows requires it.
std::vector<Drama3Frame> build_drama3_prompt(const Drama3Assets & assets,
    const Drama3TextTokenizer & tokenizer, const std::string & text,
    const std::vector<Drama3Take> & references, const std::vector<Drama3Take> & history,
    const std::vector<Drama3Take> & generated_history = {},
    size_t max_rows = std::numeric_limits<size_t>::max(), size_t * reference_end = nullptr);

}  // namespace engine::models::fish_drama3
