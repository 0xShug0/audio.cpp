#pragma once

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/execution_context.h"
#include "engine/models/irodori_tts_v5/assets.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace engine::models::irodori_tts_v5 {

// Encoded condition states of one row, (tokens, dim) row-major; every token valid.
struct IrodoriV5States {
    std::vector<float> values;
    int64_t tokens = 0;
    int64_t dim = 0;
};

// Codec latent patches, as Python's patch_sequence_with_mask makes them: the
// frames (frames, latent_dim) in groups of `patch`, the last group padded with
// zeros. Every patch is valid.
std::vector<float> patch_v5_latent(const std::vector<float> & latent, int64_t frames, int64_t latent_dim,
                                   int64_t patch, int64_t & patches);

// The condition encoders of v5 checkpoints: the transcript and the two
// captions (each on its own ModernBERT backbone), the speaker reference and
// the audio that precedes the target.
class IrodoriV5ConditionEncoder {
public:
    IrodoriV5ConditionEncoder(std::shared_ptr<const IrodoriV5Assets> assets, core::ExecutionContext & execution_context,
                              size_t graph_arena_bytes, size_t weight_context_bytes,
                              assets::TensorStorageType weight_storage_type);
    ~IrodoriV5ConditionEncoder();

    // Transcript states after text_norm, (tokens, text_dim).
    IrodoriV5States encode_text(const std::vector<int32_t> & token_ids);
    // Voice (caption_encoder, caption_norm) or style (style_encoder, style_norm)
    // caption states, (tokens, caption_dim).
    IrodoriV5States encode_caption(const std::vector<int32_t> & token_ids, bool style);
    // Speaker states of a reference latent (frames, latent_dim): the masked mean
    // of the encoded patches followed by the patches, (1 + patches, speaker_dim).
    IrodoriV5States encode_speaker(const std::vector<float> & latent, int64_t frames);
    // States of the audio preceding the target, (patches, prefix_dim).
    IrodoriV5States encode_prefix(const std::vector<float> & latent, int64_t frames);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine::models::irodori_tts_v5
