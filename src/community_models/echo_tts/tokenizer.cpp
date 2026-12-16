#include "engine/community_models/echo_tts/tokenizer.h"
#include "engine/framework/text/codepoints.h"

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace engine::models::echo_tts {

std::string normalize_echo_text(const std::string & text) {
    // Upstream rewrites right quotes only.
    static const std::vector<text::CodepointReplacement> substitutions{
        {{0x2026, 0x2026}, "..."}, {{0x2019, 0x2019}, "'"}, {{0x201D, 0x201D}, "\""},
        {{'\n', '\n'}, " "}, {{':', ';'}, ","}, {{0x2014, 0x2014}, ", "},
    };
    auto out = text::replace_codepoints(text, substitutions);
    const bool has_bracket = !out.empty() && (out.front() == '[' || out.front() == '(');
    const bool has_speaker_tag =
        out.find("S1") != std::string::npos || out.find("S2") != std::string::npos;
    if (!has_bracket && !has_speaker_tag) {
        out = "[S1] " + out;
    }
    return out;
}

EchoTokenizedText tokenize_echo_text(
    const std::string & text,
    int64_t max_length,
    bool normalize,
    bool pad_to_max) {
    if (max_length <= 0) {
        throw std::runtime_error("Echo-TTS tokenizer requires a positive max_length");
    }

    EchoTokenizedText out;
    out.normalized_text = normalize ? normalize_echo_text(text) : text;

    std::vector<int32_t> ids;
    ids.reserve(out.normalized_text.size() + 1);
    ids.push_back(0);  // BOS
    for (const char byte : out.normalized_text) {
        ids.push_back(static_cast<int32_t>(static_cast<unsigned char>(byte)));
    }

    const auto encoded_length = static_cast<int64_t>(ids.size());
    const int64_t length = std::min<int64_t>(encoded_length, max_length);
    out.truncated = encoded_length > max_length;

    const int64_t output_length = pad_to_max ? max_length : length;
    out.input_ids.assign(static_cast<size_t>(output_length), 0);
    out.mask.assign(static_cast<size_t>(output_length), 0.0F);
    for (int64_t i = 0; i < length; ++i) {
        out.input_ids[static_cast<size_t>(i)] = ids[static_cast<size_t>(i)];
        out.mask[static_cast<size_t>(i)] = 1.0F;
    }
    return out;
}

}  // namespace engine::models::echo_tts
