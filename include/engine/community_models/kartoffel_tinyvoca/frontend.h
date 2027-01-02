#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace engine::community_models::kartoffel_tinyvoca {

struct PhonemizedInput {
    std::vector<int32_t> ids;
    std::vector<int32_t> stress;
};

// Returns true if the token ID corresponds to a phoneme or <unk> (used for duration presence gate).
bool is_phone_token(int32_t token_id);

// Phonemizes German text into tiny_voca 73-symbol IDs and stress IDs (0, 1, 2).
// Uses EspeakPhonemizer ("de") with tiny_voca::FALLBACK mapping.
PhonemizedInput phonemize_german(const std::string & text);

} // namespace engine::community_models::kartoffel_tinyvoca
