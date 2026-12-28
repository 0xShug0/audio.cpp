#include "engine/framework/text/transliteration/korean_hangul.h"
#include "engine/framework/text/word_segmentation.h"
#include "engine/models/neutts_mini/frontend.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/text/codepoints.h"
#include "engine/framework/text/language.h"
#include "engine/framework/text/preparation.h"

#include "engine/framework/assets/resource_bundle.h"
#include "engine/framework/text/TN/frontend.h"
#include "engine/framework/text/TN/languages.h"
#include "engine/framework/text/pronunciation/japanese.h"

#include <algorithm>
#include <cmath>

namespace engine::models::neutts_mini {
namespace {
// Mini uses private-use IDs for the three Jamo positions of a composed syllable.
constexpr text::JamoOffsets kJamo{0xe000, 0xe100, 0xe200};

template<class Emit>
void encode_words(const tokenizers::HuggingFaceUnigramTokenizer & speech,
                  const std::string & input, Emit emit) {
    for (auto & word : text::split_words(input)) {
        const auto cps = text::utf8_to_utf32(word);
        const bool hangul = std::any_of(cps.begin(), cps.end(), [](char32_t cp) {
            return text::hangul_syllables.contains(cp);
        });
        auto ids = hangul ? speech.encode(text::hangul_to_jamo(cps, kJamo)) : speech.encode(word);
        emit(word, cps, ids);
    }
}
} // namespace

std::string Pronunciation::normalize(const assets::ResourceBundle & resources, const std::string & language,
                                     const std::string & input) {
    namespace tn = text::normalization;
    std::string result;
    if (language == "zh") {
        if (!pinyin_)
            pinyin_.emplace(resources.require_file("pinyin_characters"), resources.require_file("pinyin_phrases"));
        if (!jieba_)
            jieba_.emplace(resources.require_file("jieba_dict"), resources.require_file("jieba_hmm"));
        static const tn::Frontend normalizer(tn::chinese());
        auto written = tn::prepare_text(normalizer.normalize(input), {tn::UnicodeForm::NFKC, tn::Whitespace::Collapse});
        text::PinyinOptions options;
        options.neutral_tone_with_five = false;
        return pinyin_->pinyin_text(written, *jieba_, options);
    } else if (language == "ja") {
        if (!japanese_)
            japanese_.emplace(resources.require_file("ipadic_analysis"));
        static const tn::Frontend normalizer(tn::japanese());
        const auto written = tn::prepare_text(normalizer.normalize(input), {tn::UnicodeForm::NFKC, tn::Whitespace::Collapse});
        result = text::japanese_spoken_kana(japanese_->analyze(
            written, true, text::IpadicKanjiReader::Segmentation::Speech));
        if (!result.empty() && std::u32string_view(U"。!?").find(text::last_codepoint(result)) == std::u32string_view::npos)
            result += " 。";
    } else {
        return input;
    }
    return result;
}

ReferenceText Vocabulary::reference(const std::string & language, const std::string & transcript) const {
    const auto it = std::find(languages.begin(), languages.end(), language);
    if (it == languages.end())
        throw runtime::InvalidRequestError("Unsupported reference language");
    ReferenceText out;
    out.ids.push_back(4001 + (it - languages.begin()));
    int index = 0;
    encode_words(speech, transcript, [&](const auto &, const auto &, const auto & ids) {
        for (auto id : ids) out.ids.push_back(id + 1);
        out.piece_word.insert(out.piece_word.end(), ids.size(), index);
        ++index;
    });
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
        encode_words(speech, *segment, [&](auto & word, const auto & cps, const auto & ids) {
            const bool spoken = std::any_of(cps.begin(), cps.end(), [](auto c) {
                return text::is_unicode_letter(c) || text::is_unicode_number(c);
            });
            if (first || (spoken && seen_speech)) result.ids.push_back(4010);
            if (spoken && segment == &target) result.words.push_back(std::move(word));
            first = false;
            seen_speech |= spoken;
            for (auto id : ids) result.ids.push_back(id + 1);
        });
    }
    if (result.words.empty())
        throw runtime::InvalidRequestError("NeuTTS Mini needs at least one spoken word");
    // Upstream budgets Japanese in continuous kana, before unit separators.
    if (key == "ja")
        target.erase(std::remove(target.begin(), target.end(), ' '), target.end());
    auto size =
        budget.tokenize("<|im_start|>assistant\n" + target + "<|im_end|>\n<|im_start|>assistant\n").token_ids.size();
    auto tokens = std::max<int64_t>(0, static_cast<int64_t>(size) - 8);
    result.max_frames = std::min(375, 50 + static_cast<int>(std::ceil(3 * frames_per_token[index] * tokens)));
    return result;
}
} // namespace engine::models::neutts_mini
