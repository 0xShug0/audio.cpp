#include "engine/models/neutts_mini/frontend.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/text/codepoints.h"
#include "engine/framework/text/language.h"
#include "engine/framework/text/preparation.h"

#include "engine/framework/assets/resource_bundle.h"
#include "engine/framework/text/TN/frontend.h"
#include "engine/framework/text/TN/languages.h"
#include "engine/framework/text/transliteration/japanese_kana.h"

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
        for (const auto & unit : pinyin_->lazy_pinyin(jieba_->cut(written), options)) {
            if (unit.empty() || unit == " ") continue;
            if (unit == "。") {
                result += '.';
                continue;
            }
            if (!result.empty() && std::string_view(",.!?:;").find(unit) == std::string_view::npos)
                result += ' ';
            result += unit;
        }
    } else if (language == "ja") {
        if (!japanese_)
            japanese_.emplace(resources.require_file("ipadic_analysis"));
        static const tn::Frontend normalizer(tn::japanese());
        const auto written = tn::prepare_text(normalizer.normalize(input), {tn::UnicodeForm::NFKC, tn::Whitespace::Collapse});
        const auto tokens = japanese_->analyze(written);
        for (size_t i = 0; i < tokens.size(); ++i) {
            const auto & token = tokens[i];
            const auto & unit = token.pronunciation.empty() || token.pronunciation == "*"
                                   ? token.surface : token.pronunciation;
            auto kana = text::utf8_to_utf32(text::to_hiragana(unit, {true, false, false}));
            // Open JTalk treats the quotative particle and verb as separate units.
            if (token.surface == "という") kana = U"と いう";
            if (token.surface == "七" && i + 1 < tokens.size() && tokens[i + 1].surface == "時")
                kana = U"しち";
            // The volitional auxiliary lengthens the preceding mora.
            if (i && token.surface == "う" && tokens[i - 1].inflection_form == "未然ウ接続")
                kana = U"ー";
            constexpr std::u32string_view e_row = U"えけげせぜてでねへべぺめれぇ";
            for (size_t j = 1; j < kana.size(); ++j)
                if (kana[j] == U'い' && e_row.find(kana[j - 1]) != e_row.npos)
                    kana[j] = U'ー';
            if (!result.empty() && kana != U"ー") result += ' ';
            result += text::utf32_to_utf8(kana);
        }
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
