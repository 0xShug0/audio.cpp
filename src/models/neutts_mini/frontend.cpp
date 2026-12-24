#include "engine/models/neutts_mini/frontend.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/text/codepoints.h"
#include "engine/framework/text/language.h"
#include "engine/framework/text/preparation.h"

#include <algorithm>
#include <cmath>
#include <sstream>

namespace engine::models::neutts_mini {
namespace {
// Mini uses private-use IDs for the three Jamo positions of a composed syllable.
std::string encode_jamo(std::u32string_view word) {
    std::u32string result;
    for (auto cp : word) {
        if (!text::hangul_syllables.contains(cp)) {
            result.push_back(cp);
            continue;
        }
        auto index = cp - 0xac00;
        result.push_back(0xe000 + index / 588);
        result.push_back(0xe100 + index / 28 % 21);
        if (index % 28)
            result.push_back(0xe200 + index % 28);
    }
    return text::utf32_to_utf8(result);
}
} // namespace

ReferenceText Vocabulary::reference(const std::string & language, const std::string & transcript) const {
    const auto it = std::find(languages.begin(), languages.end(), language);
    if (it == languages.end())
        throw runtime::InvalidRequestError("Unsupported reference language");
    ReferenceText out;
    out.ids.push_back(4001 + (it - languages.begin()));
    std::istringstream words(text::normalization::prepare_text(
        transcript, {text::normalization::UnicodeForm::Preserve, text::normalization::Whitespace::Collapse}));
    int index = 0;
    for (std::string word; words >> word; ++index) {
        for (auto piece : speech.encode(encode_jamo(text::utf8_to_utf32(word)))) {
            out.ids.push_back(piece + 1);
            out.piece_word.push_back(index);
        }
    }
    if (out.piece_word.empty())
        throw runtime::InvalidRequestError("NeuTTS Mini cloning requires reference_text");
    return out;
}

Prompt Vocabulary::encode(const std::string & language, const std::string & transcript,
                          const std::string & input) const {
    namespace prep = text::normalization;
    auto key = text::language_key(language);
    const auto it = std::find(languages.begin(), languages.end(), key);
    if (it == languages.end())
        throw runtime::InvalidRequestError("Unsupported NeuTTS Mini language: " + language);
    const auto index = it - languages.begin();
    const prep::PreparationOptions options{prep::UnicodeForm::Preserve, prep::Whitespace::Collapse,
                                           prep::LetterCase::Preserve, prep::Quotes::Ascii};
    auto target = prep::prepare_text(input, options);
    auto reference = prep::prepare_text(transcript, options);
    if (key == "ja" && !reference.empty() &&
        std::u32string_view(U"。！？").find(text::last_codepoint(reference)) == std::u32string_view::npos)
        reference += " 。";
    Prompt result{{static_cast<int32_t>(4001 + index), 4011}, {}, 0};
    bool first = true, seen_speech = false;
    for (const auto * segment : {&reference, &target}) {
        std::istringstream words(*segment);
        for (std::string word; words >> word;) {
            auto cps = text::utf8_to_utf32(word);
            bool spoken = std::any_of(cps.begin(), cps.end(),
                                      [](auto c) { return text::is_unicode_letter(c) || text::is_unicode_number(c); });
            if (first || (spoken && seen_speech))
                result.ids.push_back(4010);
            if (spoken && segment == &target)
                result.words.push_back(word);
            first = false;
            seen_speech |= spoken;
            for (auto id : speech.encode(encode_jamo(cps)))
                result.ids.push_back(id + 1);
        }
    }
    if (result.words.empty())
        throw runtime::InvalidRequestError("NeuTTS Mini needs at least one spoken word");
    auto size =
        budget.tokenize("<|im_start|>assistant\n" + target + "<|im_end|>\n<|im_start|>assistant\n").token_ids.size();
    auto tokens = std::max<int64_t>(0, static_cast<int64_t>(size) - 8);
    result.max_frames = std::min(375, 50 + static_cast<int>(std::ceil(3 * frames_per_token[index] * tokens)));
    return result;
}
} // namespace engine::models::neutts_mini
