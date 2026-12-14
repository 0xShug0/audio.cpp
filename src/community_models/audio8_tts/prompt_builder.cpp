#include "engine/community_models/audio8_tts/prompt_builder.h"
#include "engine/framework/text/codepoints.h"
#include "engine/framework/text/preparation.h"

#include <utf8proc.h>

#include <regex>
#include <stdexcept>
#include <utility>

namespace engine::models::audio8_tts {
namespace {

void append_tokens(std::vector<int32_t> & out, const std::vector<int32_t> & tokens) {
    out.insert(out.end(), tokens.begin(), tokens.end());
}

struct CodeSpan {
    int64_t start = 0;
    const Audio8TtsCodes * codes = nullptr;
};

// Audio8 joins soft wraps across these blocks, including kana and Hangul.
bool is_cjk(char32_t cp) {
    static constexpr text::CodepointRange ranges[] = {
        {0x1100, 0x11FF}, {0x2E80, 0x2FDF}, {0x3000, 0x303F}, text::kana,
        {0x3100, 0x31FF}, text::cjk_extension_a, text::cjk_unified_ideographs, {0xA960, 0xA97F},
        text::hangul_syllables, {0xD7B0, 0xD7FF}, text::cjk_compatibility_ideographs, {0xFE30, 0xFE4F},
        {0xFF01, 0xFF9F}, {0x20000, 0x2FA1F}};
    for (const auto & range : ranges) {
        if (range.contains(cp)) return true;
    }
    return false;
}

std::string clean_text(const std::string & value, const char * field_name = "text") {
    namespace prep = text::normalization;
    auto chars = text::utf8_to_utf32(value);
    size_t written = 0, content_end = 0;
    bool line_break = false;
    for (const auto cp : chars) {
        if (text::is_extended_whitespace(cp)) {
            line_break |= (cp >= 0x0A && cp <= 0x0D) || (cp >= 0x1C && cp <= 0x1E) ||
                          cp == 0x85 || cp == 0x2028 || cp == 0x2029;
        } else {
            // Upstream excludes Unicode category C except whitespace.
            const auto category = utf8proc_category(cp);
            if (category == UTF8PROC_CATEGORY_CN || category >= UTF8PROC_CATEGORY_CC) continue;
            if (line_break && content_end && is_cjk(chars[content_end - 1]) && is_cjk(cp))
                written = content_end;
            content_end = written + 1;
            line_break = false;
        }
        chars[written++] = cp;
    }
    chars.resize(written);
    auto cleaned = prep::prepare_text(text::utf32_to_utf8(chars), {prep::UnicodeForm::Preserve});
    if (cleaned.empty()) {
        throw std::runtime_error(std::string(field_name) + " must not be empty");
    }
    return cleaned;
}

std::string reference_text_with_speakers(const std::string & text, int64_t speaker) {
    std::string cleaned = clean_text(text, "reference_text");
    static const std::regex speaker_re(R"(<\|speaker:\d+\|>)");
    if (std::regex_search(cleaned, speaker_re)) {
        return cleaned;
    }
    return "<|speaker:" + std::to_string(speaker) + "|>" + cleaned;
}

void append_code_span(
    std::vector<int32_t> & row0,
    std::vector<CodeSpan> & spans,
    const Audio8TtsTextTokenizer & tokenizer,
    const Audio8TtsCodes & codes,
    int64_t expected_codebooks) {
    if (codes.codebooks != expected_codebooks) {
        throw std::runtime_error("Audio8 TTS prompt codebook count mismatch");
    }
    const int64_t start = static_cast<int64_t>(row0.size());
    const int32_t semantic_begin = tokenizer.semantic_begin_id();
    for (int64_t frame = 0; frame < codes.frames; ++frame) {
        row0.push_back(semantic_begin + codes.codes[static_cast<size_t>(frame)]);
    }
    spans.push_back({start, &codes});
}

}  // namespace

Audio8TtsPromptBuilder::Audio8TtsPromptBuilder(
    std::shared_ptr<const Audio8TtsAssets> assets,
    Audio8TtsTextTokenizer tokenizer)
    : assets_(std::move(assets)),
      tokenizer_(std::move(tokenizer)) {
    if (assets_ == nullptr) {
        throw std::runtime_error("Audio8 TTS prompt builder requires assets");
    }
}

Audio8TtsPrompt Audio8TtsPromptBuilder::build(
    const Audio8TtsRequest & request,
    const std::vector<Audio8TtsCodes> & reference_codes,
    const std::optional<Audio8TtsConversationTurn> & previous_turn) const {
    if (request.text.empty()) {
        throw std::runtime_error("Audio8 TTS request text must not be empty");
    }
    const int64_t rows = assets_->config.fast.num_codebooks + 1;
    if (rows <= 1) {
        throw std::runtime_error("Audio8 TTS prompt rows are invalid");
    }

    std::vector<int32_t> row0;
    std::vector<CodeSpan> code_spans;
    if (!request.references.empty()) {
        if (reference_codes.size() != request.references.size()) {
            throw std::runtime_error("Audio8 TTS reference request requires one encoded code tensor per reference");
        }
        append_tokens(row0, tokenizer_.encode("<|im_start|>system\n"));
        append_tokens(row0, tokenizer_.encode("convert the provided text to speech reference to the following:\n\nText:\n"));
        for (size_t index = 0; index < request.references.size(); ++index) {
            if (index != 0) {
                append_tokens(row0, tokenizer_.encode("\n"));
            }
            append_tokens(
                row0,
                tokenizer_.encode(reference_text_with_speakers(
                    request.references[index].text,
                    static_cast<int64_t>(index))));
        }
        append_tokens(row0, tokenizer_.encode("\n\nSpeech:\n"));
        for (const auto & codes : reference_codes) {
            append_code_span(row0, code_spans, tokenizer_, codes, assets_->config.fast.num_codebooks);
        }
        append_tokens(row0, tokenizer_.encode("<|im_end|>\n"));
    } else {
        append_tokens(row0, tokenizer_.encode("<|im_start|>system\n"));
        append_tokens(row0, tokenizer_.encode("convert the provided text to speech"));
        append_tokens(row0, tokenizer_.encode("<|im_end|>\n"));
    }
    if (previous_turn.has_value()) {
        append_tokens(row0, tokenizer_.encode("<|im_start|>user\n"));
        append_tokens(row0, tokenizer_.encode(clean_text(previous_turn->text)));
        append_tokens(row0, tokenizer_.encode("<|im_end|>\n"));
        append_tokens(row0, tokenizer_.encode("<|im_start|>assistant\n<|voice|>"));
        append_code_span(row0, code_spans, tokenizer_, previous_turn->codes, assets_->config.fast.num_codebooks);
        append_tokens(row0, tokenizer_.encode("<|im_end|>\n"));
    }
    append_tokens(row0, tokenizer_.encode("<|im_start|>user\n"));
    append_tokens(row0, tokenizer_.encode(clean_text(request.text)));
    append_tokens(row0, tokenizer_.encode("<|im_end|>\n"));
    append_tokens(row0, tokenizer_.encode("<|im_start|>assistant\n<|voice|>"));

    Audio8TtsPrompt prompt;
    prompt.codebook_rows = rows;
    prompt.steps = static_cast<int64_t>(row0.size());
    prompt.text = request.text;
    prompt.matrix.assign(static_cast<size_t>(rows * prompt.steps), 0);
    for (int64_t step = 0; step < prompt.steps; ++step) {
        prompt.matrix[static_cast<size_t>(step)] = row0[static_cast<size_t>(step)];
    }
    for (const auto & span : code_spans) {
        if (span.codes == nullptr) {
            throw std::runtime_error("Audio8 TTS prompt code span is missing codes");
        }
        for (int64_t frame = 0; frame < span.codes->frames; ++frame) {
            const int64_t step = span.start + frame;
            if (step < 0 || step >= prompt.steps) {
                throw std::runtime_error("Audio8 TTS prompt code span exceeds prompt length");
            }
            for (int64_t codebook = 0; codebook < span.codes->codebooks; ++codebook) {
                prompt.matrix[static_cast<size_t>((codebook + 1) * prompt.steps + step)] =
                    span.codes->codes[static_cast<size_t>(codebook * span.codes->frames + frame)];
            }
        }
    }
    return prompt;
}

}  // namespace engine::models::audio8_tts
