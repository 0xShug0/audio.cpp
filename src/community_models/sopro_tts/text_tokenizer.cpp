#include "engine/framework/text/codepoints.h"
#include "engine/community_models/sopro_tts/text_tokenizer.h"

#include "sentencepiece_processor.h"

#include "engine/framework/io/text.h"
#include "engine/framework/text/preparation.h"
#include "engine/framework/text/text_normalization.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace engine::community_models::sopro_tts {
namespace prep = engine::text::normalization;
namespace {

// sopro.text._pack: greedily join parts while they fit the codepoint budget.
std::vector<std::string> pack(const std::vector<std::string> & parts, int64_t max_chars) {
    std::vector<std::string> out;
    size_t current = 0;
    for (const auto & part : parts) {
        const size_t length = text::count_codepoints(part);
        if (out.empty() || current + 1 + length > static_cast<size_t>(max_chars)) {
            out.push_back(part);
            current = length;
        } else {
            out.back() += " ";
            out.back() += part;
            current += 1 + length;
        }
    }
    return out;
}

// Whitespace is already collapsed. Split after delimiters as in the
// Python lookbehind patterns (?<=[.!?…])\s+ and (?<=[,;:])\s+.
std::vector<std::string> split_after(
    const std::string & text,
    const std::vector<std::string> & delimiters) {
    std::vector<std::string> out;
    size_t start = 0;
    size_t index = 0;
    while (index < text.size()) {
        if (text[index] != ' ') {
            ++index;
            continue;
        }
        bool preceded = false;
        for (const auto & delimiter : delimiters) {
            if (index >= delimiter.size() &&
                text.compare(index - delimiter.size(), delimiter.size(), delimiter) == 0) {
                preceded = true;
                break;
            }
        }
        if (preceded) {
            out.push_back(text.substr(start, index - start));
            start = index + 1;
        }
        ++index;
    }
    out.push_back(text.substr(start));
    return out;
}

std::vector<std::string> split_on_spaces(const std::string & text) {
    std::vector<std::string> out;
    size_t start = 0;
    for (size_t index = 0; index <= text.size(); ++index) {
        if (index == text.size() || text[index] == ' ') {
            out.push_back(text.substr(start, index - start));
            start = index + 1;
        }
    }
    return out;
}

// Matches ^((?:<\|[^|\s]+?\|>\s*)+)(.*)$ — a run of leading <|...|> markers.
size_t special_prefix_end(const std::string & text) noexcept {
    size_t index = 0;
    while (index + 2 <= text.size() && text.compare(index, 2, "<|") == 0) {
        const size_t close = text.find("|>", index + 2);
        if (close == std::string::npos) {
            break;
        }
        bool valid = close > index + 2;
        for (size_t i = index + 2; i < close && valid; ++i) {
            if (text[i] == '|' || text[i] == ' ') {
                valid = false;
            }
        }
        if (!valid) {
            break;
        }
        index = close + 2;
        if (index < text.size() && text[index] == ' ') {
            ++index;
        }
    }
    return index;
}

}  // namespace

std::string language_tag(const std::string & language) {
    if (language.empty()) {
        return {};
    }
    const auto key = io::lowercase_ascii(io::trim_ascii_whitespace(language));
    if (key.empty()) {
        return {};
    }
    if (key == "en" || key == "pt" || key == "fr" || key == "de") {
        return "<|lang_" + key + "|>";
    }
    throw std::runtime_error(
        "Sopro: unsupported language '" + language + "'; expected one of de, en, fr, pt");
}

std::string normalize_text(const std::string & text) {
    auto flat = prep::prepare_text(text, {prep::UnicodeForm::Preserve, prep::Whitespace::Collapse});
    if (flat.empty()) return "You need to add some text for me to talk.";

    // Language and voice markers must never be capitalized or punctuated.
    const size_t start = special_prefix_end(flat);
    if (start == flat.size()) return flat;
    std::string body = start ? flat.substr(start) : std::move(flat);
    static constexpr std::pair<const char *, const char *> replacements[] = {
        {"…", "..."}, {" ,", ","}, {" .", "."}, {" !", "!"}, {" ?", "?"}, {" ;", ";"}, {" :", ":"},
    };
    for (const auto & [from, to] : replacements)
        body = engine::text::replace_all(std::move(body), from, to);

    static const prep::PreparationOptions finish{
        prep::UnicodeForm::Preserve, prep::Whitespace::Preserve, prep::LetterCase::UpperFirst, prep::Quotes::Ascii,
        prep::TerminalPunctuation{".", {"!", "?", "-", ",", ";", ":"}}};
    body = prep::prepare_text(body, finish);
    if (!start) return body;
    flat.resize(start);
    if (flat.back() != ' ') flat += ' ';
    flat += body;
    return flat;
}

std::vector<std::string> split_text(const std::string & text, int64_t max_chars) {
    const auto flat = prep::prepare_text(text, {prep::UnicodeForm::Preserve, prep::Whitespace::Collapse});
    if (max_chars < 1) {
        throw std::runtime_error("Sopro max_segment_chars must be positive");
    }
    if (static_cast<int64_t>(text::count_codepoints(flat)) <= max_chars) {
        return flat.empty() ? std::vector<std::string>{} : std::vector<std::string>{flat};
    }
    static const std::vector<std::string> kSentenceEnd = {".", "!", "?", "\xE2\x80\xA6"};
    static const std::vector<std::string> kClauseEnd = {",", ";", ":"};
    std::vector<std::string> segments;
    for (const auto & sentence : pack(split_after(flat, kSentenceEnd), max_chars)) {
        if (static_cast<int64_t>(text::count_codepoints(sentence)) <= max_chars) {
            segments.push_back(sentence);
            continue;
        }
        for (const auto & clause : pack(split_after(sentence, kClauseEnd), max_chars)) {
            if (static_cast<int64_t>(text::count_codepoints(clause)) <= max_chars) {
                segments.push_back(clause);
            } else {
                for (auto & piece : pack(split_on_spaces(clause), max_chars)) {
                    segments.push_back(std::move(piece));
                }
            }
        }
    }
    return segments;
}

class SoproTextTokenizer::Impl {
public:
    Impl(const std::filesystem::path & model_path, int64_t max_length)
        : max_length_(max_length) {
        const auto status = processor_.Load(model_path.string());
        if (!status.ok()) {
            throw std::runtime_error(
                "Sopro: failed to load SentencePiece model '" + model_path.string() +
                "': " + status.ToString());
        }
        bos_id_ = processor_.bos_id() >= 0 ? processor_.bos_id() : 1;
        eos_id_ = processor_.eos_id() >= 0 ? processor_.eos_id() : 2;
        unk_id_ = processor_.unk_id() >= 0 ? processor_.unk_id() : 0;
        if (max_length_ < 2) {
            throw std::runtime_error("Sopro tokenizer max_length must be at least 2");
        }
    }

    std::vector<int32_t> encode(const std::string & text, const std::string & language) const {
        const std::string tag = language_tag(language);
        const std::string normalized = normalize_text(tag.empty() ? text : tag + " " + text);
        std::vector<int> pieces;
        const auto status = processor_.Encode(normalized, &pieces);
        if (!status.ok()) {
            throw std::runtime_error("Sopro: SentencePiece encode failed: " + status.ToString());
        }
        std::vector<int32_t> ids;
        ids.reserve(pieces.size() + 2);
        ids.push_back(bos_id_);
        for (const int piece : pieces) {
            ids.push_back(static_cast<int32_t>(piece));
        }
        ids.push_back(eos_id_);
        if (static_cast<int64_t>(ids.size()) > max_length_) {
            // Drop overflowing text ids, not the EOS marker the LM keys on.
            // The constructor guarantees max_length_ >= 2.
            ids.resize(static_cast<size_t>(max_length_ - 1));
            ids.push_back(eos_id_);
        }
        if (ids.empty()) {
            ids.push_back(unk_id_);
        }
        return ids;
    }

    int32_t bos_id_ = 1;
    int32_t eos_id_ = 2;
    int32_t unk_id_ = 0;

private:
    sentencepiece::SentencePieceProcessor processor_;
    int64_t max_length_ = 512;
};

SoproTextTokenizer::SoproTextTokenizer(const std::filesystem::path & model_path, int64_t max_length)
    : impl_(std::make_unique<Impl>(model_path, max_length)) {}

SoproTextTokenizer::~SoproTextTokenizer() = default;

std::vector<int32_t> SoproTextTokenizer::encode(
    const std::string & text,
    const std::string & language) const {
    return impl_->encode(text, language);
}


}  // namespace engine::community_models::sopro_tts
