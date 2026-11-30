#pragma once

#include "engine/community_models/nemo_conformer_ctc/assets.h"
#include "engine/community_models/nemo_conformer_ctc/frontend.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/runtime/session.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace engine::community_models::nemo_conformer_ctc {

struct NemoConformerCtcInferenceResult {
    std::vector<float> logits;
    int64_t input_frames = 0;
    int64_t output_frames = 0;
    int64_t vocab_size = 0;
};

struct NemoConformerCtcTranscription {
    std::string text;
    std::string language;
    std::vector<int32_t> token_ids;
    int64_t input_frames = 0;
    int64_t output_frames = 0;
};

[[nodiscard]] std::vector<float> make_relative_positional_encoding(
    int64_t hidden_size,
    int64_t frames,
    int64_t max_frames);

class NemoConformerCtcRuntime {
public:
    NemoConformerCtcRuntime(
        std::shared_ptr<const NemoConformerCtcAssets> assets,
        engine::core::ExecutionContext & execution_context);
    ~NemoConformerCtcRuntime();

    NemoConformerCtcRuntime(const NemoConformerCtcRuntime &) = delete;
    NemoConformerCtcRuntime & operator=(const NemoConformerCtcRuntime &) = delete;

    [[nodiscard]] NemoConformerCtcInferenceResult infer_features(
        const std::vector<float> & features,
        int64_t frames);

    [[nodiscard]] NemoConformerCtcTranscription transcribe_features(
        const std::vector<float> & features,
        int64_t frames);

    [[nodiscard]] NemoConformerCtcTranscription transcribe_audio(
        const engine::runtime::AudioBuffer & audio);

    [[nodiscard]] const NemoConformerCtcAssets & assets() const noexcept;

private:
    struct BackendWeights;
    class Graph;

    std::shared_ptr<const NemoConformerCtcAssets> assets_;
    engine::core::ExecutionContext & execution_context_;
    NemoConformerCtcFrontend frontend_;
    std::shared_ptr<const BackendWeights> backend_weights_;
    std::unique_ptr<Graph> cached_graph_;
};

}  // namespace engine::community_models::nemo_conformer_ctc
