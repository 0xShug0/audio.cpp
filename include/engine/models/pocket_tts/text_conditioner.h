#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace engine::models::pocket_tts {

struct PocketTTSAssets;
struct PocketTTSHostWeights;
struct PocketTTSModelConfig;
enum class PromptPunctuation;

// The reference's prepare_text_prompt under the model's text settings: the prompt the tokenizer sees.
std::string prepare_prompt_text(
    const PocketTTSModelConfig & config,
    const std::string & text,
    PromptPunctuation punctuation,
    bool * short_prompt = nullptr);

struct TextConditionerConfig {
    int64_t hidden_size = 1024;
};

struct TextConditioningResult {
    std::string prepared_text;
    std::vector<int32_t> tokens;
    std::vector<float> text_embeddings;
    bool short_prompt = false;
};

class TextConditioner {
public:
    explicit TextConditioner(TextConditionerConfig config = {});

    TextConditioningResult prepare(
        const PocketTTSAssets & manifest,
        const PocketTTSHostWeights & weights,
        const std::string & text) const;

    // Splits a prompt the way the reference implementation does (pocket_tts
    // split_into_best_sentences): sentence boundaries found on the model's own
    // end-of-sentence tokens, sentences longer than max_tokens split again on
    // ",;:", then regrouped into chunks of at most max_tokens tokens.
    std::vector<std::string> split_into_sentence_chunks(
        const PocketTTSAssets & manifest,
        const std::string & text,
        int64_t max_tokens) const;

    // The text after the config's replace_characters step (the first step of the reference
    // prepare_text_prompt), or `text` unchanged when the config has no table.
    std::string apply_replace_characters(const PocketTTSAssets & manifest, const std::string & text) const;

private:
    TextConditionerConfig config_;
};

}  // namespace engine::models::pocket_tts
