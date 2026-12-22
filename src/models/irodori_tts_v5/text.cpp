#include "engine/models/irodori_tts_v5/text.h"

#include "engine/framework/runtime/errors.h"
#include "engine/framework/text/codepoints.h"
#include "engine/framework/text/preparation.h"
#include "engine/framework/text/text_normalization.h"

#include <algorithm>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace engine::models::irodori_tts_v5 {
namespace {

using Codepoints = std::vector<uint32_t>;

Codepoints decode(std::string_view text) {
    try {
        return engine::text::decode_codepoints(text);
    } catch (const std::invalid_argument & error) {
        throw runtime::InvalidRequestError(std::string("Irodori-TTS text is not valid UTF-8: ") + error.what());
    }
}

uint32_t closing_bracket(uint32_t c) {
    switch (c) {
    case 0x300C: return 0x300D;  // corner brackets
    case 0x300E: return 0x300F;  // white corner brackets
    case 0xFF08: return 0xFF09;  // full-width parentheses
    case 0x3010: return 0x3011;  // black lenticular brackets
    case U'(': return U')';
    default: return 0;
    }
}

// Python's strip_outer_brackets: remove brackets that enclose the whole text.
void strip_outer_brackets(Codepoints & text) {
    while (text.size() >= 2) {
        const auto start = text.front();
        const auto end = text.back();
        if (closing_bracket(start) == 0 || closing_bracket(start) != end) {
            break;
        }
        int64_t depth = 0;
        bool encloses_all = true;
        for (size_t i = 0; i < text.size(); ++i) {
            if (text[i] == start) {
                ++depth;
            } else if (text[i] == end) {
                --depth;
            }
            if (depth == 0 && i + 1 < text.size()) {
                encloses_all = false;
                break;
            }
        }
        if (!encloses_all || depth != 0) {
            break;
        }
        text = Codepoints(text.begin() + 1, text.end() - 1);
    }
}

// Both normalization and tag dropout use the same annotation grammar.
// A nonempty marker preserves each tag's position across bracket stripping.
std::string extract_annotations(std::string_view input, std::string_view marker,
                                std::vector<std::string_view> * tags) {
    std::string text;
    text.reserve(input.size());
    size_t start = 0;
    for (auto pos = input.find_first_of("[<"); pos != input.npos; pos = input.find_first_of("[<", pos)) {
        // A nested opener invalidates the outer tag. Resume at the next
        // opener of either kind, matching the original annotation grammar.
        const auto end = input.find_first_of(input[pos] == '[' ? "[]" : "<>", pos + 1);
        if (end == input.npos || input[end] == input[pos]) {
            ++pos;
            continue;
        }
        const size_t length = end + 1 - pos;
        text.append(input.substr(start, pos - start));
        if (tags) tags->push_back(input.substr(pos, length));
        text += marker;
        pos += length;
        start = pos;
    }
    text.append(input.substr(start));
    return text;
}

std::string normalize_body(std::string text) {
    // Both [n] and escaped [n] are already protected as annotations.
    // Apply the fixed character map and cap ellipsis runs in the same pass.
    // A deleted symbol does not interrupt a run.
    auto codepoints = decode(text);
    size_t kept = 0;
    for (auto cp : codepoints) {
        switch (cp) {
        case U'\t': case 0x3000: cp = U' '; break;
        case 0xFF1F: cp = U'?'; break;
        case 0xFF01: cp = U'!'; break;
        case 0x2665: cp = 0x2661; break;
        case 0x25CF: case 0x25EF: case 0x3007: cp = 0x25CB; break;
        case 0x25BC: case 0x2640: case 0x2642: case 0x300A: case 0x300B:
        case 0x226A: case 0x226B: case 0xE63E: case 0x2460: case 0x2461:
        case 0x2462: case 0x2463: case 0x2464: case 0x2465:
        case 0x23AF: case 0x23E4: case 0x2500: case 0x2501:
            continue;
        case 0x02D7: case 0x2010: case 0x2011: case 0x2012: case 0x2043: case 0x2212:
            cp = U'-';
            break;
        case 0x2015: case 0x2E3A: case 0x2E3B: cp = 0x2014; break;
        case 0xFF5E: case 0x301C: cp = 0x30FC; break;
        case 0x2026:
            if (kept >= 2 && codepoints[kept - 1] == cp && codepoints[kept - 2] == cp) continue;
            break;
        }
        codepoints[kept++] = cp;
    }
    codepoints.resize(kept);
    strip_outer_brackets(codepoints);
    text = engine::text::normalization::normalize_unicode(engine::text::encode_codepoints(codepoints),
                                                          engine::text::normalization::UnicodeForm::NFKC);
    text = engine::text::replace_all(std::move(text), "...", "\xE2\x80\xA6");
    text = engine::text::replace_all(std::move(text), "..", "\xE2\x80\xA6");

    return text;
}

}  // namespace

std::string normalize_v5_text(const std::string & input) {
    if (input.find_first_of("[<") == input.npos) return normalize_body(input);
    // Validate protected text too and choose a private-use marker absent from the input.
    const auto input_codepoints = decode(input);
    uint32_t marker_codepoint = 0xE000;
    while (marker_codepoint == 0xE63E ||
           std::find(input_codepoints.begin(), input_codepoints.end(), marker_codepoint) != input_codepoints.end()) {
        ++marker_codepoint;
    }
    const auto marker = engine::text::encode_codepoints({marker_codepoint});
    std::vector<std::string_view> tags;
    const auto text = normalize_body(extract_annotations(input, marker, &tags));
    if (tags.empty()) return text;
    std::string restored;
    restored.reserve(input.size());
    size_t start = 0;
    for (const auto tag : tags) {
        const auto pos = text.find(marker, start);
        if (pos == text.npos) throw std::logic_error("Irodori-TTS: missing annotation placeholder");
        restored.append(text, start, pos - start);
        restored += tag;
        start = pos + marker.size();
    }
    restored.append(text, start);
    return restored;
}

std::string strip_python_whitespace(const std::string & text) {
    namespace prep = engine::text::normalization;
    try {
        return prep::prepare_text(text, {prep::UnicodeForm::Preserve, prep::Whitespace::Trim});
    } catch (const std::invalid_argument & error) {
        throw runtime::InvalidRequestError(std::string("Irodori-TTS text is not valid UTF-8: ") + error.what());
    }
}

std::string strip_v5_annotation_tags(const std::string & text) {
    return extract_annotations(text, {}, nullptr);
}

std::optional<std::string> v5_tag_dropout_text(const std::string & text) {
    auto stripped = strip_v5_annotation_tags(text);
    if (stripped == text || strip_python_whitespace(stripped).empty()) {
        return std::nullopt;
    }
    return stripped;
}

IrodoriV5Tokenizer::IrodoriV5Tokenizer(std::shared_ptr<const tokenizers::HuggingFaceUnigramTokenizer> tokenizer,
                                       const IrodoriV5Config & config)
    : tokenizer_(std::move(tokenizer)), add_bos_(config.text_add_bos) {
    if (tokenizer_ == nullptr) {
        throw std::runtime_error("Irodori-TTS v5 requires a tokenizer");
    }
    if (tokenizer_->model_vocab_size() != config.text_vocab_size) {
        throw std::runtime_error("Irodori-TTS v5 text_vocab_size does not match the tokenizer vocab size");
    }
    const auto bos = tokenizer_->token_id("<s>");
    if (!bos) {
        throw std::runtime_error("Irodori-TTS v5 tokenizer has no <s> token");
    }
    bos_ = *bos;
    // The style tokens follow the tokenizer's own vocab, in config order.
    for (size_t i = 0; i < config.text_special_tokens.size(); ++i) {
        const auto id = tokenizer_->added_token_id(config.text_special_tokens[i]);
        if (!id || *id != static_cast<int32_t>(config.text_vocab_size + static_cast<int64_t>(i))) {
            throw std::runtime_error("Irodori-TTS v5 tokenizer.json does not hold the special token " +
                                     config.text_special_tokens[i] + " at the id the model config gives it");
        }
    }
}

std::vector<int32_t> IrodoriV5Tokenizer::encode(const std::string & text) const {
    std::vector<int32_t> out;
    if (add_bos_) {
        out.push_back(bos_);
    }
    const auto ids = tokenizer_->encode(text);
    out.insert(out.end(), ids.begin(), ids.end());
    return out;
}

}  // namespace engine::models::irodori_tts_v5
