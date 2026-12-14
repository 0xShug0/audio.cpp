#include "engine/models/irodori_tts/duration.h"
#include "engine/framework/text/codepoints.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string_view>

namespace engine::models::irodori_tts {
namespace {

float log1p_cap(int count, int cap) {
    const int bounded = std::min(std::max(count, 0), cap);
    return std::log1p(static_cast<float>(bounded)) / std::log1p(static_cast<float>(cap));
}

float log1p_cap_float(float value, float cap) {
    const float bounded = std::min(std::max(value, 0.0F), cap);
    return std::log1p(bounded) / std::log1p(cap);
}

int count_substring(const std::string & text, const std::string & needle) {
    if (needle.empty()) {
        return 0;
    }
    int count = 0;
    size_t pos = 0;
    while ((pos = text.find(needle, pos)) != std::string::npos) {
        ++count;
        pos += needle.size();
    }
    return count;
}


}  // namespace

IrodoriOutputLength resolve_irodori_output_length(
    const IrodoriGenerationOptions & generation,
    bool use_duration_predictor,
    float predicted_frames,
    int64_t sample_rate,
    int64_t hop_length) {
    // The Python runtime does this arithmetic in double precision; only the
    // predicted frame count is float32.
    IrodoriOutputLength length;
    if (generation.duration_seconds_specified) {
        const double seconds =
            std::min(generation.max_seconds, std::max(generation.min_seconds, generation.duration_seconds));
        length.target_samples = std::max<int64_t>(1, static_cast<int64_t>(seconds * sample_rate));
        length.latent_steps = (length.target_samples + hop_length - 1) / hop_length;
    } else if (!use_duration_predictor) {
        // As the Python runtime does for checkpoints without a duration
        // predictor: generate 30 s and let trim_tail cut the trailing silence.
        length.target_samples = 30 * sample_rate;
        length.latent_steps = (length.target_samples + hop_length - 1) / hop_length;
    } else {
        const double scaled_frames = static_cast<double>(predicted_frames) * generation.duration_scale;
        const int64_t min_frames = std::max<int64_t>(
            1, static_cast<int64_t>(std::ceil(generation.min_seconds * sample_rate / hop_length)));
        const int64_t max_frames = std::max<int64_t>(
            1, static_cast<int64_t>(std::floor(generation.max_seconds * sample_rate / hop_length)));
        // Halves round to even, as Python's round() does.
        length.latent_steps = static_cast<int64_t>(std::nearbyint(scaled_frames));
        length.latent_steps = std::max(min_frames, std::min(max_frames, length.latent_steps));
        length.target_samples = length.latent_steps * hop_length;
    }
    return length;
}

std::vector<float> build_irodori_duration_features(
    const std::string & text,
    int64_t token_count,
    int64_t max_text_len,
    bool has_speaker) {
    if (max_text_len <= 0) {
        throw std::runtime_error("Irodori-TTS duration max_text_len must be positive");
    }
    static const std::vector<std::u32string_view> kAnnotationEmojis{
        U"\u23E9", U"\u23F1\uFE0F", U"\u23F8\uFE0F",
        U"\U0001F32C\uFE0F", U"\U0001F36D", U"\U0001F39B\uFE0F",
        U"\U0001F3AD", U"\U0001F3B5", U"\U0001F422", U"\U0001F431",
        U"\U0001F442", U"\U0001F443", U"\U0001F445", U"\U0001F44C",
        U"\U0001F44F", U"\U0001F48B", U"\U0001F4A5", U"\U0001F4A6",
        U"\U0001F4AA", U"\U0001F4C4", U"\U0001F4DE", U"\U0001F4E2",
        U"\U0001F4E3", U"\U0001F606", U"\U0001F60A", U"\U0001F60C",
        U"\U0001F60E", U"\U0001F60F", U"\U0001F612", U"\U0001F616",
        U"\U0001F61F", U"\U0001F620", U"\U0001F62A", U"\U0001F62D",
        U"\U0001F62E", U"\U0001F62E\u200D\U0001F4A8", U"\U0001F630",
        U"\U0001F631", U"\U0001F632", U"\U0001F634", U"\U0001F644",
        U"\U0001F64F", U"\U0001F910", U"\U0001F914", U"\U0001F922",
        U"\U0001F927", U"\U0001F92D", U"\U0001F964", U"\U0001F971",
        U"\U0001F974", U"\U0001F975", U"\U0001F979", U"\U0001F97A",
        U"\U0001FAE3", U"\U0001FAF6", U"\U0001F4D6",
    };
    // Preserve the checkpoint's duration feature ranges as model data.
    static const std::vector<std::vector<engine::text::CodepointRange>> kFeatureRanges{
        {text::hiragana_block, text::katakana_block},
        {text::cjk_extension_a_block, text::cjk_unified_ideographs_block, text::cjk_compatibility_ideographs_block, {0x20000, 0x2FA1F}},
        {text::ascii_digits, text::ascii_upper, text::ascii_lower},
    };
    const auto codepoints = engine::text::utf8_to_utf32(text);
    const auto counts = engine::text::count_codepoints(codepoints, kFeatureRanges);
    const auto kana_count = counts[0];
    const auto kanji_count = counts[1];
    const auto alnum_count = counts[2];
    const auto char_count = std::max<int64_t>(static_cast<int64_t>(codepoints.size()), 1);
    const auto emoji_count = engine::text::count_codepoint_sequences(codepoints, kAnnotationEmojis);
    const int period_count = count_substring(text, "\xE3\x80\x82") + count_substring(text, ".");
    const int comma_count = count_substring(text, "\xE3\x80\x81") + count_substring(text, ",");
    const int long_vowel_count = count_substring(text, "\xE3\x83\xBC");
    const int ellipsis_count = count_substring(text, "\xE2\x80\xA6");
    const int exclamation_count = count_substring(text, "\xEF\xBC\x81") + count_substring(text, "!");
    const int question_count = count_substring(text, "\xEF\xBC\x9F") + count_substring(text, "?");

    return {
        std::min(std::max(static_cast<float>(token_count), 0.0F), static_cast<float>(max_text_len)) /
            static_cast<float>(max_text_len),
        log1p_cap_float(static_cast<float>(char_count), 512.0F),
        static_cast<float>(token_count) / static_cast<float>(char_count),
        log1p_cap(period_count, 8),
        log1p_cap(comma_count, 16),
        log1p_cap(long_vowel_count, 8),
        log1p_cap(ellipsis_count, 8),
        log1p_cap(exclamation_count, 8),
        log1p_cap(question_count, 8),
        log1p_cap(emoji_count, 8),
        static_cast<float>(kana_count) / static_cast<float>(char_count),
        static_cast<float>(kanji_count) / static_cast<float>(char_count),
        static_cast<float>(alnum_count) / static_cast<float>(char_count),
        has_speaker ? 1.0F : 0.0F,
    };
}

}  // namespace engine::models::irodori_tts
