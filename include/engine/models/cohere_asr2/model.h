#pragma once

#include "engine/framework/assets/resource_bundle.h"
#include "engine/framework/audio/nemo_mel_frontend.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/modules/conformer_modules.h"
#include "engine/framework/modules/feed_forward_modules.h"
#include "engine/framework/runtime/cache_slots.h"
#include "engine/framework/runtime/model.h"
#include "engine/framework/tokenizers/hf_tokenizer_json.h"
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <tuple>
#include <functional>
#include <unordered_map>

namespace engine::models::cohere_asr2 {

struct Config {
    int64_t encoder_width = 0, encoder_layers = 0, encoder_heads = 0, encoder_ffn = 0;
    int64_t decoder_width = 0, decoder_layers = 0, decoder_heads = 0, decoder_kv_heads = 0, decoder_ffn = 0;
    int64_t head_dim = 0, vocab_size = 0, conv_kernel = 0, context_length = 0;
    float eps = 0, encoder_theta = 0, decoder_theta = 0;
    int32_t eos = 0;
    int64_t timestamp_layer = 0, alignment_vocab_size = 0, boundary_layer = 0, boundary_width = 0, boundary_kernel = 0;
    std::vector<int64_t> boundary_dilations;
};

// Vocabulary lookups for hotword segmentation, built once per loaded model
// (lazily, on first hotword use) instead of on every request.
struct HotwordVocabularyIndex {
    std::unordered_map<std::string, int32_t> pieces;
    std::unordered_map<uint32_t, uint32_t> upper;
    std::vector<char> weak_piece;
    size_t max_piece_length = 0;
};

struct Assets {
    assets::ResourceBundle resources;
    std::shared_ptr<const assets::TensorSource> source;
    Config config;
    std::shared_ptr<tokenizers::HuggingFaceTokenizerJson> tokenizer;
    std::shared_ptr<const audio::NemoMelFrontend> frontend;
    std::vector<int32_t> prompt(const std::string & language, const std::string & transcript_mode) const;
    std::shared_ptr<const HotwordVocabularyIndex> hotword_vocabulary_index() const;
    mutable std::once_flag hotword_vocabulary_once_;
    mutable std::shared_ptr<const HotwordVocabularyIndex> hotword_vocabulary_cache_;
};

struct AttentionWeights {
    modules::LinearWeights q, k, v, out;
    modules::NormWeights q_norm, k_norm;
};
struct EncoderLayer {
    modules::NormWeights ffn1_norm, attention_norm, conv_norm, ffn2_norm;
    modules::GatedFeedForwardWeights ffn1, ffn2;
    AttentionWeights attention;
    modules::ConformerConvModuleWeights conv;
};
struct DecoderLayer {
    modules::NormWeights self_norm, cross_norm, ffn_norm;
    AttentionWeights self, cross;
    modules::GatedFeedForwardWeights ffn;
};
struct Weights {
    std::unique_ptr<core::BackendWeightStore> store;
    modules::DepthwiseConvSubsamplingWeights subsampling;
    std::vector<EncoderLayer> encoder;
    std::vector<DecoderLayer> decoder;
    modules::NormWeights encoder_norm, decoder_norm;
    modules::LinearWeights bridge;
    core::TensorValue embedding;
};

struct AlignmentBlock {
    modules::NormWeights norm;
    modules::Conv1dWeights conv, pointwise;
};
struct AlignmentWeights {
    std::unique_ptr<core::BackendWeightStore> store;
    modules::LinearWeights ctc, encoder_projection;
    core::TensorValue subframes;
    modules::Conv1dWeights mel_projection, classifier;
    std::vector<AlignmentBlock> blocks;
};
struct AlignmentLogits {
    int64_t mel_frames = 0;
    std::vector<float> ctc, boundaries;
};

struct AlignedWords {
    // Spans are in 16 kHz samples; the session converts to the source clock.
    std::vector<runtime::WordTimestamp> words;
    std::vector<std::string> unaligned;
    std::string error;
};

class AlignmentProcessor {
public:
    // threads bounds the host threads used to normalize the CTC logits (the session's configured thread count).
    explicit AlignmentProcessor(const Assets & assets, int threads = 1);
    ~AlignmentProcessor();
    AlignedWords align(const std::string & text, const std::string & language,
        const std::vector<AlignmentLogits> & chunks);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

std::unique_ptr<AlignmentWeights> load_alignment_weights(const Assets & assets, core::ExecutionContext & execution);
std::pair<core::TensorValue, core::TensorValue> build_alignment_head(core::ModuleBuildContext & ctx,
    const Config & config, const AlignmentWeights & weights, const core::TensorValue & timestamp_states,
    const core::TensorValue & boundary_states, const core::TensorValue & features,
    const core::TensorValue & mask, const core::TensorValue & inverse_count);

std::shared_ptr<const Assets> load_assets(const std::filesystem::path & path);
std::unique_ptr<Weights> load_weights(const Assets & assets, core::ExecutionContext & execution);

// Cohere Transcribe 2.0 hotword biasing: a piece-level Aho-Corasick policy
// applied to decoder log-probabilities (greedy argmax and beam candidates).
// A token that starts a term receives the score as a bonus and a token that
// continues an open term receives twice the score, but only when the token
// extends the matched prefix (its trie depth increases by one, following the
// Phonon-2 policy). A token that merely completes a term and re-enters via a
// failure link -- for example "the" after "the tents" with hotwords
// ["the tents", "tents the"] -- is depth-neutral and earns no bonus, so
// overlapping terms cannot sustain a repetition loop on bonus alone. A first
// token with fewer than two letters or digits (for example "▁G" of GGUF)
// receives no start bonus, so unrelated words starting with the same letter
// are not rewritten; it can still be emitted on its own and then continues
// normally.
std::vector<std::string> parse_cohere_hotwords(const std::string & value);
// Recognition-context (prompt/text) hotwords: the same parsing as explicit
// hotwords, but best-effort. Bracket-led prose such as "[Music] A quiet
// conversation" is not a term list and yields no biasing, and malformed
// values are ignored instead of rejected, preserving the pre-hotword
// behaviour of the prompt field.
std::vector<std::string> parse_cohere_prompt_hotwords(const std::string & value);
std::shared_ptr<const HotwordVocabularyIndex> build_cohere_hotword_vocabulary(
    const std::vector<std::string> & vocabulary);

class HotwordAutomaton {
public:
    HotwordAutomaton(const std::vector<std::string> & terms,
                     const std::vector<std::string> & vocabulary, float score);
    HotwordAutomaton(const std::vector<std::string> & terms,
                     std::shared_ptr<const HotwordVocabularyIndex> vocabulary, float score);
    bool empty() const { return nodes_.size() <= 1; }
    // Next automaton state after emitting token; unknown and special tokens end any open term.
    int32_t step(int32_t state, int32_t token) const;
    // Bonus for token from state; nonzero only when the token extends the
    // matched prefix (start: score, continuation: twice the score).
    float bonus(int32_t state, int32_t token) const;
    // Tokens with a nonzero bonus from state (start tokens plus continuations).
    void biased_tokens(int32_t state, std::vector<int32_t> & out) const;
    // Add every bonus for state into a logit row in place.
    void apply(int32_t state, float * scores, size_t vocab) const;

private:
    void build(const std::vector<std::string> & terms, const HotwordVocabularyIndex & vocabulary, float score);
    struct Node {
        std::unordered_map<int32_t, int32_t> children;
        int32_t fail = 0;
        bool weak_start = false;
        int32_t depth = 0;
    };
    std::vector<Node> nodes_{1};
    float score_ = 0;
};

class Pipeline {
public:
    Pipeline(const Assets & assets, const Weights & weights, core::ExecutionContext & execution);
    ~Pipeline();
    std::vector<int32_t> transcribe(const std::vector<float> & samples,
        const std::vector<int32_t> & prompt, int64_t max_tokens, AlignmentLogits * alignment = nullptr,
        int64_t num_beams = 1, float length_penalty = 1.0f, const HotwordAutomaton * hotwords = nullptr);
    struct BatchItem {
        std::vector<float> samples;
        std::vector<int32_t> prompt;
        int64_t max_tokens = 512;
        float length_penalty = 1.0f;
        bool timestamps = false; // Transcription only; explicit alignment always returns logits.
        std::shared_ptr<const HotwordAutomaton> hotwords;
    };
    // All rows share a beam count; prompts, valid audio lengths and token limits are independent.
    void transcribe_batch(const std::vector<BatchItem> & items, int64_t num_beams,
        const std::function<void(size_t, std::vector<int32_t>, AlignmentLogits)> & on_result);
    std::vector<AlignmentLogits> alignment_batch(const std::vector<BatchItem> & items);
    AlignmentLogits alignment_logits(const std::vector<float> & samples);
    // Scores an explicit decoder sequence in one graph, without autoregressive sampling.
    std::vector<float> evaluate(const std::vector<float> & samples, const std::vector<int32_t> & decoder_tokens);
    std::vector<float> evaluate(const std::vector<float> & samples,
        const std::vector<std::vector<int32_t>> & decoder_tokens, const std::vector<int32_t> & final_parents);
private:
    struct Graphs;
    Graphs & encode(const std::vector<float> & samples, int64_t decoder_steps, bool alignment = false,
        int64_t num_beams = 1, int64_t cache_steps = 0);
    Graphs & encode_batch(const std::vector<BatchItem> & items, int64_t num_beams, int64_t capacity, bool decode);
    std::vector<AlignmentLogits> read_batch_alignment(Graphs & graph, const std::vector<BatchItem> & items, bool decode);
    std::vector<int32_t> beam_transcribe(const std::vector<float> & samples, const std::vector<int32_t> & prompt,
        int64_t max_tokens, int64_t num_beams, float length_penalty, AlignmentLogits * alignment,
        const HotwordAutomaton * hotwords);
    const Assets & assets_;
    const Weights & weights_;
    core::ExecutionContext & execution_;
    std::unique_ptr<AlignmentWeights> alignment_weights_;
    runtime::CacheSlots<std::tuple<int64_t, int64_t, bool, int64_t, int64_t>, std::unique_ptr<Graphs>> graphs_;
    runtime::CacheSlots<std::tuple<int64_t, int64_t, int64_t, bool, bool, int64_t>, std::unique_ptr<Graphs>> batch_graphs_;
};

std::shared_ptr<runtime::IVoiceModelLoader> make_cohere_asr2_loader();

}  // namespace engine::models::cohere_asr2
