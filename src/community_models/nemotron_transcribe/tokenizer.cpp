#include "engine/community_models/nemotron_transcribe/tokenizer.h"

#include "engine/framework/io/json.h"
#include "engine/framework/tokenizers/llama_bpe.h"
#include "engine/framework/tokenizers/tekken_pre_tokenizer.h"

#include <utf8proc.h>

#include <algorithm>
#include <map>
#include <regex>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace engine::models::nemotron_transcribe {
namespace {

tokenizers::LlamaBpeTokenizerSpec make_spec(const std::filesystem::path & tokenizer_json,
    const std::filesystem::path & tokenizer_config) {
    tokenizers::LlamaBpeTokenizerSpec spec{{}, {}, tokenizer_config, tokenizer_json,
        tokenizers::LlamaBpePreTokenizer::Tekken, {}, {}, true};
    spec.pre_tokenize = tokenizers::split_tekken;
    return spec;
}

void require_id(const tokenizers::LlamaBpeTokenizer & tokenizer, const std::string & text, int32_t expected) {
    const auto actual = tokenizer.find_token_id(text);
    if (!actual || *actual != expected || tokenizer.encode(text, true) != std::vector<int32_t>{expected}) {
        throw std::runtime_error("Nemotron Transcribe tokenizer has an unexpected special token: " + text);
    }
}

bool transcript_tag(const std::string & text) {
    // These are the checkpoint's own transcript tags and are valid in a guide
    // such as "Put speaker tags <spk:0> <spk:1> on the transcription."
    static const std::regex pattern(R"(<spk:\d+>|<ev:[a-z_]+>|<sty:(?:stt|end):[a-z_]+>)");
    return std::regex_match(text, pattern);
}

}  // namespace

struct TextTokenizer::Impl {
    Impl(const std::filesystem::path & tokenizer_json, const std::filesystem::path & tokenizer_config)
        : bpe(make_spec(tokenizer_json, tokenizer_config)) {
        require_id(bpe, "<|im_start|>", 10);
        require_id(bpe, "<|im_end|>", TextTokenizer::end_of_turn_id);
        require_id(bpe, "<think>", 12);
        require_id(bpe, "</think>", 13);
        require_id(bpe, "<|audio|>", TextTokenizer::audio_locator_id);
        // Use checkpoint-declared specials for timestamp transcript cleanup.
        // Numeric order makes the result deterministic across JSON parsers.
        std::map<int64_t, std::string> specials;
        const auto metadata = io::json::parse_file(tokenizer_json);
        if (const auto * added = metadata.find("added_tokens")) {
            for (const auto & token : added->as_array()) {
                if (io::json::optional_bool(token, "special", false)) {
                    specials[token.require("id").as_i64()] = token.require("content").as_string();
                }
            }
        }
        const auto configuration = io::json::parse_file(tokenizer_config);
        if (const auto * added = configuration.find("added_tokens_decoder")) {
            for (const auto & [id, token] : added->as_object()) {
                if (io::json::optional_bool(token, "special", false)) {
                    specials[std::stoll(id)] = token.require("content").as_string();
                }
            }
        }
        for (auto & entry : specials) {
            special_ids.insert(static_cast<int32_t>(entry.first));
            special_tokens.push_back(std::move(entry.second));
        }
    }

    std::string special_token_in(const std::string & text) const {
        for (const auto token : bpe.encode(text, true)) {
            if (!bpe.is_special_token_id(token)) continue;
            const auto spelling = bpe.decode({token}, false);
            if (!transcript_tag(spelling)) return spelling;
        }
        return {};
    }

    tokenizers::LlamaBpeTokenizer bpe;
    std::vector<std::string> special_tokens;
    std::unordered_set<int32_t> special_ids;
};

TextTokenizer::TextTokenizer(const std::filesystem::path & tokenizer_json_path,
    const std::filesystem::path & tokenizer_config_path)
    : impl_(std::make_shared<Impl>(tokenizer_json_path, tokenizer_config_path)) {}

std::vector<int32_t> TextTokenizer::encode(const std::string & text, bool parse_special) const {
    return impl_->bpe.encode(text, parse_special);
}

std::string TextTokenizer::decode(const std::vector<int32_t> & ids, bool skip_special_tokens) const {
    if (!skip_special_tokens) return impl_->bpe.decode(ids, false);
    std::vector<int32_t> kept;
    kept.reserve(ids.size());
    for (auto id : ids) if (impl_->special_ids.count(id) == 0) kept.push_back(id);
    return impl_->bpe.decode(kept, false);
}

PromptTokens TextTokenizer::build_prompt(const std::string & instruction, const std::string & system_prompt) const {
    for (const auto * text : {&instruction, &system_prompt}) {
        const auto token = special_token_in(*text);
        if (!token.empty()) {
            throw std::runtime_error("Nemotron Transcribe prompt text contains a template control or audio locator: " + token);
        }
    }
    PromptTokens out;
    out.before_audio = encode("<|im_start|>system\n" + system_prompt +
        "<|im_end|>\n<|im_start|>user\n" + instruction + " ", true);
    out.after_audio = encode("<|im_end|>\n<|im_start|>assistant\n<think></think>", true);
    for (const auto * ids : {&out.before_audio, &out.after_audio}) {
        if (std::any_of(ids->begin(), ids->end(), [](int32_t id) { return id < 0 || id >= embedding_rows; })) {
            throw std::runtime_error("Nemotron Transcribe prompt contains a token outside the embedding vocabulary");
        }
    }
    return out;
}

std::string TextTokenizer::special_token_in(const std::string & text) const {
    return impl_->special_token_in(text);
}

const std::vector<std::string> & TextTokenizer::alignment_special_tokens() const noexcept {
    return impl_->special_tokens;
}

}  // namespace engine::models::nemotron_transcribe
