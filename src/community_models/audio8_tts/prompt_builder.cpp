#include "engine/community_models/audio8_tts/prompt_builder.h"
#include "engine/framework/text/codepoints.h"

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

// Character sets from Audio8_TTS/audio8_tts_data.py and arktts_runtime/prompt.py.
const text::CodepointMatchOptions kCjk{{
    {0x1100, 0x11FF}, {0x2E80, 0x2FDF}, {0x3000, 0x303F}, {0x3040, 0x30FF},
    {0x3100, 0x31FF}, {0x3400, 0x4DBF}, {0x4E00, 0x9FFF}, {0xA960, 0xA97F},
    {0xAC00, 0xD7A3}, {0xD7B0, 0xD7FF}, {0xF900, 0xFAFF}, {0xFE30, 0xFE4F},
    {0xFF01, 0xFF9F}, {0x20000, 0x2FA1F}}};
const text::CodepointMatchOptions kLineBreaks{{
    {0x0A, 0x0D}, {0x1C, 0x1E}, {0x85, 0x85}, {0x2028, 0x2029}}};
const text::CodepointMatchOptions kSpaces{{
    {0x09, 0x0D}, {0x1C, 0x1E}, {0x20, 0x20}, {0x85, 0x85}, {0xA0, 0xA0},
    {0x1680, 0x1680}, {0x2000, 0x200A}, {0x2028, 0x2029}, {0x202F, 0x202F},
    {0x205F, 0x205F}, {0x3000, 0x3000}}};
// Whitespace is retained before considering the control set.
const text::CodepointMatchOptions kControls{{
    {0, 0x1F}, {0x7F, 0x9F}, {0x200B, 0x200F}, {0x202A, 0x202E},
    {0x2060, 0x206F}, {0xFEFF, 0xFEFF}}};

std::string normalize_whitespace(const std::string & text) {
    const auto cps = text::split_codepoints(text);
    std::vector<std::string> out;
    out.reserve(cps.size());
    size_t i = 0;
    while (i < cps.size()) {
        if (text::process_codepoints(cps[i], kSpaces)) {
            size_t j = i;
            bool has_line_break = false;
            while (j < cps.size() && text::process_codepoints(cps[j], kSpaces)) {
                if (text::process_codepoints(cps[j], kLineBreaks)) {
                    has_line_break = true;
                }
                ++j;
            }
            const bool left_cjk = i > 0 && text::process_codepoints(cps[i - 1], kCjk);
            const bool right_cjk = j < cps.size() && text::process_codepoints(cps[j], kCjk);
            if (!(has_line_break && left_cjk && right_cjk)) {
                out.emplace_back(" ");
            }
            i = j;
        } else {
            out.push_back(cps[i]);
            ++i;
        }
    }
    size_t start = 0;
    while (start < out.size() && out[start] == " ") {
        ++start;
    }
    size_t end = out.size();
    while (end > start && out[end - 1] == " ") {
        --end;
    }
    return text::slice_codepoints(out, start, end - start);
}

std::string clean_text(const std::string & value, const char * field_name = "text") {
    std::string filtered;
    filtered.reserve(value.size());
    for (const auto & cp : text::split_codepoints(value)) {
        if (text::process_codepoints(cp, kSpaces) || !text::process_codepoints(cp, kControls)) {
            filtered += cp;
        }
    }
    std::string cleaned = normalize_whitespace(filtered);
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
