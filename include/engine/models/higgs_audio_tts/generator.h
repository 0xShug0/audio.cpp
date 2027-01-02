#pragma once

#include "engine/models/higgs_audio_tts/ar.h"
#include "engine/models/higgs_audio_tts/codec.h"
#include "engine/models/higgs_audio_tts/sampler.h"
#include "engine/models/higgs_audio_tts/tokenizer_text.h"
#include "engine/framework/runtime/streaming_audio.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace engine::models::higgs_audio_tts {

struct HiggsGenerationOptions {
    int64_t max_tokens = 2048;
    bool allow_incomplete_generation = false;
    float temperature = 1.0F;
    std::optional<float> top_p;
    std::optional<int64_t> top_k;
    bool filter_nan_logits = false;
    float repetition_penalty = 1.0F;
    std::optional<uint64_t> seed;
    bool retry_on_token_limit = false;
};

struct HiggsGenerationRequest {
    std::string text;
    std::string reference_text;
    std::vector<int32_t> reference_codes;
    int64_t reference_frames = 0;
    int64_t reference_codebooks = 0;
    HiggsGenerationOptions options;
};

struct HiggsGenerationResult {
    HiggsCodecDecodeOutput audio;
    std::vector<int32_t> delayed_codes;
    int64_t delayed_frames = 0;
    std::vector<int32_t> raw_codes;
    int64_t raw_frames = 0;
};

class HiggsGenerator {
public:
    HiggsGenerator(std::shared_ptr<const HiggsAssets> assets,
                   std::shared_ptr<HiggsQwen3ARRuntime> ar,
                   std::shared_ptr<HiggsCodecRuntime> codec,
                   size_t ar_decode_graph_arena_bytes,
                   bool reuse_reference_kv = true);

    void prepare(const HiggsGenerationRequest & request);
    HiggsGenerationResult generate(
        const HiggsGenerationRequest & request,
        runtime::StreamingAudioController<int32_t> * stream = nullptr);

    // Decodes up to `lanes` requests per graph pass; a finished lane takes the
    // next request at once. Results come in the order they finish.
    void generate_batch(
        const std::vector<HiggsGenerationRequest> & requests,
        int64_t lanes,
        const std::function<void(size_t, HiggsGenerationResult)> & on_result);

private:
    HiggsGenerationResult generate_once(
        const HiggsGenerationRequest & request,
        runtime::StreamingAudioController<int32_t> * stream);
    void replace_kv_cache(int64_t steps, bool preserve_state);

    struct ReferencePrefixCache {
        std::string reference_text;
        std::vector<int32_t> reference_codes;
        int64_t reference_frames = 0;
        int64_t reference_codebooks = 0;
        std::vector<int32_t> delayed_reference_codes;
        int64_t delayed_reference_frames = 0;
        std::vector<int32_t> prefix_tokens;
        int64_t prefix_steps = 0;
    };

    std::shared_ptr<const HiggsAssets> assets_;
    std::shared_ptr<HiggsQwen3ARRuntime> ar_;
    std::shared_ptr<HiggsCodecRuntime> codec_;
    HiggsTextTokenizer tokenizer_;
    size_t ar_decode_graph_arena_bytes_ = 0;
    const bool reuse_reference_kv_;
    std::optional<ReferencePrefixCache> reference_prefix_cache_;
    bool reference_kv_ready_ = false;
    std::optional<HiggsCudaSamplingPolicy> cuda_sampling_policy_;
    std::unique_ptr<HiggsQwen3KVCache> ar_kv_cache_;
    std::unique_ptr<HiggsQwen3PrefillGraph> prefill_graph_;
    std::unique_ptr<HiggsQwen3DecodeGraph> decode_graph_;
    // Keep one previous capacity for repeated requests that grow their cache.
    // The graph must be destroyed before the cache that it references.
    std::unique_ptr<HiggsQwen3KVCache> spare_kv_cache_;
    std::unique_ptr<HiggsQwen3DecodeGraph> spare_decode_graph_;
    std::unique_ptr<HiggsQwen3KVCache> batch_prompt_cache_;
    std::unique_ptr<HiggsQwen3BatchDecodeGraph> batch_graph_;
};

} // namespace engine::models::higgs_audio_tts
