#include "engine/models/irodori_tts_v5/text.h"

#include "engine/framework/runtime/errors.h"
#include "engine/framework/text/codepoints.h"
#include "engine/framework/text/preparation.h"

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

void replace_all(std::string & text, std::string_view from, std::string_view to) {
    size_t pos = 0;
    while ((pos = text.find(from, pos)) != std::string::npos) {
        text.replace(pos, from.size(), to);
        pos += to.size();
    }
}

// One match of Python's ANNOTATION_TAG_PATTERN, r"\[[^\[\]]*\]|<[^<>]*>",
// starting at `pos`: a complete [..] or <..> with no bracket of its own kind
// inside. Returns its length, or 0. The brackets are ASCII, so bytes will do.
size_t annotation_at(std::string_view text, size_t pos) {
    char open = 0;
    char close = 0;
    if (text[pos] == '[') {
        open = '[';
        close = ']';
    } else if (text[pos] == '<') {
        open = '<';
        close = '>';
    } else {
        return 0;
    }
    for (size_t i = pos + 1; i < text.size(); ++i) {
        if (text[i] == close) {
            return i - pos + 1;
        }
        if (text[i] == open) {
            return 0;
        }
    }
    return 0;
}

// The characters of REGEX_REPLACE_MAP, per character: symbols that are
// dropped (the class also holds U+E63E, a private-use character), hyphens and
// minus signs that become '-', bars that become U+2014, box-drawing lines that
// are dropped, and wave dashes that become the long-vowel mark.
void apply_character_rules(uint32_t c, Codepoints & out) {
    switch (c) {
    case 0x25BC: case 0x2640: case 0x2642: case 0x300A: case 0x300B:
    case 0x226A: case 0x226B: case 0xE63E: case 0x2460: case 0x2461:
    case 0x2462: case 0x2463: case 0x2464: case 0x2465:
    case 0x23AF: case 0x23E4: case 0x2500: case 0x2501:
        return;
    case 0x02D7: case 0x2010: case 0x2011: case 0x2012: case 0x2043:
    case 0x2212:
        out.push_back(U'-');
        return;
    case 0x2015: case 0x2E3A: case 0x2E3B:
        out.push_back(0x2014);
        return;
    case 0xFF5E: case 0x301C:
        out.push_back(0x30FC);
        return;
    default:
        out.push_back(c);
        return;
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

}  // namespace

std::string normalize_v5_text(const std::string & input) {
    // Protect the annotations, so that bracket stripping sees the whole text.
    const auto input_codepoints = decode(input);
    uint32_t marker_codepoint = 0xE000;
    while (std::find(input_codepoints.begin(), input_codepoints.end(), marker_codepoint) != input_codepoints.end()) {
        ++marker_codepoint;
    }
    const std::string marker = engine::text::encode_codepoints({marker_codepoint});
    std::vector<std::string> tags;
    std::string text;
    text.reserve(input.size());
    for (size_t pos = 0; pos < input.size();) {
        const size_t length = annotation_at(input, pos);
        if (length == 0) {
            text.push_back(input[pos++]);
            continue;
        }
        tags.push_back(input.substr(pos, length));
        text += marker + std::to_string(tags.size() - 1) + marker;
        pos += length;
    }

    replace_all(text, "\t", " ");
    replace_all(text, "\\[n\\]", "");
    replace_all(text, "[n]", "");
    replace_all(text, "\xE3\x80\x80", " ");
    replace_all(text, "\xEF\xBC\x9F", "?");
    replace_all(text, "\xEF\xBC\x81", "!");
    replace_all(text, "\xE2\x99\xA5", "\xE2\x99\xA1");
    replace_all(text, "\xE2\x97\x8F", "\xE2\x97\x8B");
    replace_all(text, "\xE2\x97\xAF", "\xE2\x97\x8B");
    replace_all(text, "\xE3\x80\x87", "\xE2\x97\x8B");

    Codepoints codepoints;
    for (const auto c : decode(text)) {
        apply_character_rules(c, codepoints);
    }
    // Runs of three or more U+2026 become two.
    constexpr uint32_t kEllipsis = 0x2026;
    Codepoints collapsed;
    collapsed.reserve(codepoints.size());
    for (size_t i = 0; i < codepoints.size();) {
        size_t run = 0;
        while (i + run < codepoints.size() && codepoints[i + run] == kEllipsis) {
            ++run;
        }
        if (run >= 3) {
            collapsed.insert(collapsed.end(), 2, kEllipsis);
            i += run;
        } else if (run > 0) {
            collapsed.insert(collapsed.end(), run, kEllipsis);
            i += run;
        } else {
            collapsed.push_back(codepoints[i++]);
        }
    }
    strip_outer_brackets(collapsed);
    text = engine::text::normalization::normalize_unicode(engine::text::encode_codepoints(collapsed),
                                                          engine::text::normalization::UnicodeForm::NFKC);
    replace_all(text, "...", "\xE2\x80\xA6");
    replace_all(text, "..", "\xE2\x80\xA6");

    for (size_t index = 0; index < tags.size(); ++index) {
        replace_all(text, marker + std::to_string(index) + marker, tags[index]);
    }
    return text;
}

std::string strip_python_whitespace(const std::string & text) {
    const auto codepoints = decode(text);
    size_t begin = 0;
    size_t end = codepoints.size();
    while (begin < end && engine::text::is_extended_whitespace(codepoints[begin])) {
        ++begin;
    }
    while (end > begin && engine::text::is_extended_whitespace(codepoints[end - 1])) {
        --end;
    }
    return engine::text::encode_codepoints(Codepoints(codepoints.begin() + static_cast<std::ptrdiff_t>(begin),
                                                      codepoints.begin() + static_cast<std::ptrdiff_t>(end)));
}

std::string strip_v5_annotation_tags(const std::string & text) {
    std::string out;
    out.reserve(text.size());
    for (size_t pos = 0; pos < text.size();) {
        const size_t length = annotation_at(text, pos);
        if (length == 0) {
            out.push_back(text[pos++]);
        } else {
            pos += length;
        }
    }
    return out;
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
