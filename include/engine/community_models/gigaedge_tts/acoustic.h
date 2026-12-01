#pragma once

#include "engine/community_models/gigaedge_tts/assets.h"
#include "engine/framework/core/backend.h"
#include "engine/framework/modules/optimizations/conv1d_direct.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace engine::models::gigaedge_tts {

// The acoustic chain of GigaEdge TTS on ggml, stage by stage as the reference backend runs its ONNX graphs:
// BERT -> text encoder and prosody head (text_qf0) -> prior and duration predictor (full_text) -> length regulator ->
// flow and decoder windows with their states. Host-side layouts follow the ONNX tensors without the batch axis.
class GigaEdgeAcoustic {
public:
    // conv1d_direct: the policy of the direct convolutions (the session option gigaedge_tts.conv1d_direct); a forced
    // kernel on a non-CPU backend, or one the CPU lacks, throws std::runtime_error.
    GigaEdgeAcoustic(std::shared_ptr<const GigaEdgeTtsAssets> assets, core::BackendConfig backend,
                     modules::conv1d_direct::Policy conv1d_direct = modules::conv1d_direct::Policy::Auto);
    ~GigaEdgeAcoustic();

    // BERT encodings [tokens, 768] of WordPiece ids (no [CLS]/[SEP]); longer inputs go window by window (511).
    std::vector<float> bert(const std::vector<int32_t> & ids);
    // The pause logits [tokens, 2] of the pause model over the encodings.
    std::vector<float> pause_logits(const std::vector<float> & bert, int64_t tokens);

    struct TextOutput {
        std::vector<float> text_emb; // [symbols, 192]
        std::vector<float> qf0;      // [tokens, 6, 5]: classes by features
    };
    TextOutput text_qf0(const std::vector<int32_t> & symbols, const std::vector<float> & bert, int64_t tokens,
                        int64_t speaker);

    struct PriorOutput {
        std::vector<float> m_p;    // [192, symbols]
        std::vector<float> logs_p; // [192, symbols]
        std::vector<float> w_ceil; // [symbols]
        int64_t spec_frames = 0;   // y_lengths
    };
    // labels [symbols, features]; length_scale per symbol; noise of the duration flows from `seed`.
    PriorOutput full_text(const std::vector<float> & text_emb, const std::vector<int32_t> & labels,
                          const std::vector<float> & bert, int64_t tokens, int64_t speaker,
                          const std::vector<float> & length_scale, float noise_scale_w, uint32_t seed);

    // The streaming synthesis of one sentence: start, then next_chunk until finished.
    void start(const PriorOutput & prior, int64_t speaker, float noise_scale, uint32_t seed, float gain);
    bool finished() const;
    std::vector<float> next_chunk();
    void reset();

    // Debugging and parity checks: the latent of the started sentence [192, frames] and the flow outputs so far.
    const std::vector<float> & latent() const;
    const std::vector<float> & flow_outputs() const;
    int64_t sample_rate() const;

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace engine::models::gigaedge_tts
