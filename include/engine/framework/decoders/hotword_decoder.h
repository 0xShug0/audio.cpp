#pragma once

#include <cstdint>
#include <cstddef>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace engine::runtime { struct TaskRequest; }

namespace engine::decoders {

struct HotwordConfig {
    enum class Scoring { PrefixBonus, RefundIncomplete };
    enum class Encoding { CaseVariants, ShortestPath };
    enum class Input { Terms, SlashSeparated };

    float default_score = 2;
    float max_score = 100;
    size_t max_terms = 25;
    size_t max_input_bytes = 16384;
    size_t max_states = 8192;
    bool skip_disabled_input = false;
    bool spoken_aliases = true;
    int min_start_chars = 0;
    float continuation_multiplier = 1;
    Scoring scoring = Scoring::PrefixBonus;
    Encoding encoding = Encoding::CaseVariants;
    Input input = Input::Terms;
};

// Immutable across beams and requests. Each hypothesis starts at state zero.
class HotwordBias {
public:
    // Prefix scoring edits only matching logits. Pass the token count, excluding duration heads.
    int32_t select(float * logits, size_t vocab, int32_t & state) const;
    // Restore boosted candidates pruned by raw top-k. Bonuses apply after log normalization.
    void restore_candidates(int32_t state, const float * raw, std::vector<float> & top) const;
    // Apply to emitted tokens after transducer pruning. Refund unfinished prefixes on mismatch.
    float consume(int32_t & state, int32_t token) const;
    int32_t step(int32_t state, int32_t token) const;
    float bonus(int32_t state, int32_t token) const;
    size_t states() const { return nodes_.size(); }
    size_t terms() const { return terms_; }

private:
    friend class HotwordDecoder;
    struct Node {
        std::unordered_map<int32_t, int32_t> children;
        int32_t fail = 0;
        int32_t match = 0;
        float reward = 0;
        float total = 0;
    };
    std::vector<Node> nodes_{1};
    int32_t blank_ = -1;
    size_t terms_ = 0;
    bool refund_ = false;
};

// Owned by model assets. The tokenizer vocabulary must outlive this decoder.
// Index lazily and retain only the last request for rolling ASR snapshots.
class HotwordDecoder {
public:
    HotwordDecoder(const std::vector<std::string> & vocabulary, HotwordConfig config,
                   int32_t blank = -1, std::vector<int32_t> excluded = {});
    HotwordDecoder(std::vector<std::string> &&, HotwordConfig, int32_t = -1, std::vector<int32_t> = {}) = delete;
    std::shared_ptr<const HotwordBias> prepare(const runtime::TaskRequest & request, bool enabled = true) const;

private:
    const std::vector<std::string> & vocabulary_;
    HotwordConfig config_;
    int32_t blank_;
    std::vector<int32_t> excluded_;
    struct Index;
    mutable std::mutex mutex_;
    mutable std::shared_ptr<const Index> index_;
    mutable std::string cached_input_;
    mutable float cached_score_ = -1;
    mutable std::shared_ptr<const HotwordBias> cached_;
};

} // namespace engine::decoders
