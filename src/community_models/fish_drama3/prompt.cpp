#include "engine/community_models/fish_drama3/prompt.h"
#include "engine/framework/text/codepoints.h"

#include "engine/framework/runtime/errors.h"
#include "engine/framework/debug/trace.h"

#include <utf8proc.h>

#include <algorithm>
#include <array>
#include <regex>
#include <stdexcept>

namespace engine::models::fish_drama3 {
namespace {

const std::regex speaker_pattern(R"(<\|speaker:([0-9]+)\|>)");

// Python's prompt builder uses Unicode White_Space, rather than ASCII trim.
size_t leading_space_bytes(const std::string & text) {
    size_t offset = 0;
    while (offset < text.size()) {
        utf8proc_int32_t cp;
        const auto width = utf8proc_iterate(
            reinterpret_cast<const utf8proc_uint8_t *>(text.data() + offset), text.size() - offset, &cp);
        if (width < 0) throw runtime::InvalidRequestError("Drama3: invalid UTF-8 in prompt");
        if (!text::is_unicode_whitespace(cp)) break;
        offset += width;
    }
    return offset;
}

std::string tagged(const std::string & text, bool reference) {
    const size_t leading = leading_space_bytes(text);
    const std::string body = text.substr(leading);
    std::smatch match;
    if (!std::regex_search(body, match, speaker_pattern, std::regex_constants::match_continuous)) {
        return "<|speaker:0|> " + text;
    }
    if (!reference) return text;
    return match.str() + text.substr(0, leading) + body.substr(match.length());
}

}  // namespace

std::string drama3_chunk_text(const std::string & text, std::string & active_speaker) {
    const auto leading = leading_space_bytes(text);
    if (leading == text.size()) return text;
    std::sregex_iterator tag(text.begin(), text.end(), speaker_pattern), end;
    const bool explicit_speaker = tag != end && static_cast<size_t>(tag->position()) == leading;
    auto result = explicit_speaker || active_speaker.empty() ? text : active_speaker + " " + text;
    for (; tag != end; ++tag) active_speaker = tag->str();
    return result;
}

void validate_drama3_text(const std::string & text, const char * location) {
    if (leading_space_bytes(text) == text.size()) throw runtime::InvalidRequestError(std::string(location) + ": text is empty");
    for (const auto * token : {"<|im_start|>", "<|im_end|>", "<|voice|>", "<|text|>", "<|interleave|>", "<|semantic:"}) {
        if (text.find(token) != std::string::npos) throw runtime::InvalidRequestError(std::string(location) + ": structural tokens are reserved for the prompt builder");
    }
    size_t offset = 0;
    while ((offset = text.find("<|speaker", offset)) != std::string::npos) {
        const auto body = text.substr(offset);
        std::smatch match;
        if (!std::regex_search(body, match, speaker_pattern, std::regex_constants::match_continuous) ||
            match[1].length() > 2 || (match[1].length() > 1 && match[1].str()[0] == '0') ||
            std::stoi(match[1].str()) > 15) {
            throw runtime::InvalidRequestError(std::string(location) + ": speaker tags require N in 0..15 without leading zeroes");
        }
        offset += match.length();
    }
}

void validate_drama3_codes(const codecs::FishDacCodes & codes, int64_t size) {
    if (codes.codebooks != 10 || codes.frames <= 0 ||
        codes.codes.size() != static_cast<size_t>(codes.frames * codes.codebooks)) {
        throw std::runtime_error("Drama 3 codes require a nonempty [10, frames] grid");
    }
    for (const auto code : codes.codes) {
        if (code < 0 || code >= size) throw std::runtime_error("Drama 3 audio code is outside the codebook");
    }
}

std::vector<Drama3Frame> build_drama3_prompt(const Drama3Assets & assets,
    const Drama3TextTokenizer & tokenizer, const std::string & text,
    const std::vector<Drama3Take> & references, const std::vector<Drama3Take> & history,
    const std::vector<Drama3Take> & generated_history, size_t max_rows, size_t * reference_end) {
    std::vector<Drama3Frame> frames;
    const auto append_text = [&](const std::string & segment) {
        for (const auto token : tokenizer.encode(segment)) {
            Drama3Frame row{};
            row[0] = token;
            frames.push_back(row);
        }
    };
    const auto append_codes = [&](const codecs::FishDacCodes & codes) {
        validate_drama3_codes(codes, assets.tower.codebook_size);
        for (int64_t frame = 0; frame < codes.frames; ++frame) {
            Drama3Frame row{};
            for (int64_t book = 0; book < 10; ++book) row[1 + book] = codes.codes[book * codes.frames + frame];
            row[0] = row[1] + assets.tower.semantic_begin;
            frames.push_back(row);
        }
    };
    append_text("<|im_start|>system\n");
    append_text(references.empty() ? "convert the provided text to speech" : "convert the provided text to speech reference to the following:");
    for (size_t index = 0; index < references.size(); ++index) {
        validate_drama3_text(references[index].text, "reference");
        append_text("\n\n[Reference " + std::to_string(index + 1) + "]\nText: " + tagged(references[index].text, true) + "\nSpeech: ");
        append_codes(references[index].codes);
    }
    append_text("<|im_end|>\n");
    if (reference_end) *reference_end = frames.size();
    const auto user_turn = [&](const std::string & value) {
        validate_drama3_text(value, "input");
        append_text("<|im_start|>user\n");
        append_text(tagged(value, false));
        append_text("<|im_end|>\n");
        append_text("<|im_start|>assistant\n<|voice|>");
    };
    const auto append_take = [&](const Drama3Take & take) {
        user_turn(take.text);
        append_codes(take.codes);
        append_text("<|im_end|>\n");
    };
    for (const auto & take : history) append_take(take);
    const auto first_begin = frames.size();
    if (!generated_history.empty()) append_take(generated_history.front());
    const auto latest_begin = frames.size();
    if (generated_history.size() > 1) append_take(generated_history.back());
    auto input_begin = frames.size();
    user_turn(text);
    size_t retained = std::min<size_t>(generated_history.size(), 2);
    if (frames.size() > max_rows && generated_history.size() > 1) {
        frames.erase(frames.begin() + latest_begin, frames.begin() + input_begin);
        input_begin = latest_begin;
        --retained;
    }
    if (frames.size() > max_rows && !generated_history.empty()) {
        frames.erase(frames.begin() + first_begin, frames.begin() + input_begin);
        retained = 0;
    }
    if (frames.size() > max_rows) {
        throw runtime::CapacityError("Drama 3 required prompt leaves no room to generate within fish_drama3.context_length");
    }
    debug::trace_log_scalar("drama3.history.generated_turns", retained);
    return frames;
}

}  // namespace engine::models::fish_drama3
