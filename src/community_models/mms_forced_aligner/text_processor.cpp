#include "engine/community_models/mms_forced_aligner/text_processor.h"

#include "engine/framework/text/codepoints.h"
#include "engine/framework/text/preparation.h"

#include "unicode.h"

#include <cstdint>
#include <utility>
#include <stdexcept>
#include <string>
#include <vector>

namespace engine::community_models::mms_forced_aligner {

namespace prep = engine::text::normalization;
namespace {

constexpr int32_t kStarId = MmsVocabulary::kStarId;
constexpr int32_t kNoWord = -1;

std::string normalize_word(const std::string & word, MmsTextNormalization mode) {
    const bool latin = mode == MmsTextNormalization::Latin;
    const auto form = latin ? prep::UnicodeForm::NFKD : prep::UnicodeForm::Preserve;
    const auto prepared = prep::prepare_text(word, {form, prep::Whitespace::Preserve, prep::LetterCase::Lower});
    std::string out;
    for (const auto cp : engine::text::decode_codepoints(prepared)) {
        if ((cp >= 'a' && cp <= 'z') || cp == '\'') {
            out.push_back(static_cast<char>(cp));
        } else if (unicode_cpt_flags_from_cpt(cp).is_letter) {
            if (latin) {
                throw std::runtime_error(
                    "MMS forced aligner latin normalization does not support the non-Latin letter in '" +
                    word + "'; use text_normalization=pre_romanized or romanize the transcript first");
            }
            throw std::runtime_error(
                "MMS forced aligner pre_romanized input must be ASCII romanized text; '" + word +
                "' contains a non-ASCII letter");
        }
    }
    return out;
}

int32_t target_id(const MmsVocabulary & vocab, char letter) {
    const std::string token(1, letter);
    const auto it = vocab.token_to_id.find(token);
    if (it == vocab.token_to_id.end()) {
        throw std::runtime_error("MMS forced aligner vocab is missing the '" + token + "' target");
    }
    return it->second;
}

}  // namespace

std::string mms_canonical_language(const std::string & language) {
    if (language == "nl" || language == "nld") {
        return "nld";
    }
    if (language == "en" || language == "eng") {
        return "eng";
    }
    throw std::runtime_error(
        "MMS forced aligner supports nl/nld and en/eng transcripts, got '" + language +
        "'; other languages require pre-romanized text");
}

MmsPreparedText prepare_mms_text(
    const MmsVocabulary & vocab,
    const std::string & text,
    const std::string & language,
    const MmsTextProcessorOptions & options) {
    MmsPreparedText prepared;
    if (options.normalization == MmsTextNormalization::Latin) {
        prepared.canonical_language = mms_canonical_language(language);
    } else {
        if (language.empty()) {
            throw std::runtime_error("MMS forced aligner pre_romanized input requires a language code");
        }
        // Pre-romanized targets are language-agnostic; keep the caller's code
        // for metadata, canonicalizing only the natively supported pair.
        try {
            prepared.canonical_language = mms_canonical_language(language);
        } catch (const std::runtime_error &) {
            prepared.canonical_language = language;
        }
    }

    // Split before decomposition so timestamps retain the original word spelling.
    const auto words = prep::prepare_text(text, {prep::UnicodeForm::Preserve, prep::Whitespace::Collapse});
    for (size_t begin = 0; begin < words.size();) {
        const auto end = words.find(' ', begin);
        auto original = words.substr(begin, end - begin);
        begin += original.size() + 1;
        auto normalized = normalize_word(original, options.normalization);
        if (normalized.empty()) continue;
        prepared.original_words.push_back(std::move(original));
        prepared.normalized_words.push_back(std::move(normalized));
    }
    if (prepared.original_words.empty()) {
        throw std::runtime_error("MMS forced aligner transcript contains no alignable words");
    }

    const auto append_word_targets = [&](size_t word_index) {
        for (const char letter : prepared.normalized_words[word_index]) {
            prepared.target_ids.push_back(target_id(vocab, letter));
            prepared.target_to_word.push_back(static_cast<int32_t>(word_index));
        }
    };
    const auto append_star = [&]() {
        prepared.target_ids.push_back(kStarId);
        prepared.target_to_word.push_back(kNoWord);
    };

    if (options.star_frequency == MmsStarFrequency::Segment) {
        for (size_t index = 0; index < prepared.original_words.size(); ++index) {
            append_star();
            append_word_targets(index);
        }
    } else {
        append_star();
        for (size_t index = 0; index < prepared.original_words.size(); ++index) {
            append_word_targets(index);
        }
        append_star();
    }
    return prepared;
}

}  // namespace engine::community_models::mms_forced_aligner
