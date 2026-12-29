#pragma once

#include "engine/framework/text/chunking.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace engine::community_models::pokka_tts {

struct TokenChunkOptions {
    int64_t chunk_size = 240;                                // shared chunker code point budget
    text::TextChunkMode mode = text::TextChunkMode::Default;
    size_t max_tokens = 280;                                 // whole sequence, language/variety prefix included
    size_t prefix_tokens = 1;                                // a chunk with no tokens after the prefix is dropped
};

struct EncodedChunk {
    std::string text;  // source text of the chunk
    std::vector<int32_t> tokens;
};

// Source text to the full token sequence that synthesis uses.
using ChunkEncoder = std::function<std::vector<int32_t>(std::string_view text)>;

// Shared text chunks, each re-split until it encodes within max_tokens, as upstream's
// split_text_chunks guarantees. An oversized chunk is cut between words, at the last
// sentence end or clause break that fits when there is one; a single word over the
// budget is cut at code point boundaries. Inline pronunciations `[word](/ipa/)` are
// never cut unless one alone exceeds the budget. Throws std::runtime_error when one
// code point does not fit. The result depends only on the text, options and encoder.
std::vector<EncodedChunk> encode_text_chunks(std::string_view text, const TokenChunkOptions & options,
                                             const ChunkEncoder & encode);

}  // namespace engine::community_models::pokka_tts
