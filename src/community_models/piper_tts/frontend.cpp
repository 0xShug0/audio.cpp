#include "engine/community_models/piper_tts/frontend.h"
#include "engine/framework/text/codepoints.h"
#include "engine/framework/text/espeak_phonemizer.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace engine::models::piper_tts {

struct PiperTtsFrontend::Impl {
    audio::EspeakPhonemizer phonemizer;

    Impl(
        std::filesystem::path library,
        std::filesystem::path data,
        std::string voice)
        : phonemizer(
              std::move(library),
              std::move(data),
              {std::move(voice)}) {}
};

PiperTtsFrontend::PiperTtsFrontend(
    std::filesystem::path espeak_library_path,
    std::filesystem::path espeak_data_path,
    std::string espeak_voice,
    std::unordered_map<std::string, int32_t> phoneme_id_map,
    int64_t max_tokens)
    : impl_(std::make_unique<Impl>(
          std::move(espeak_library_path),
          std::move(espeak_data_path),
          std::move(espeak_voice))),
      id_map_(std::move(phoneme_id_map)),
      max_tokens_(std::max<int64_t>(max_tokens, 3)) {}

PiperTtsFrontend::~PiperTtsFrontend() = default;

PiperTtsEncoded PiperTtsFrontend::encode(const std::string & text) const {
    const auto restored = impl_->phonemizer.phonemize(text, {"!'(),-.:;?\""});

    PiperTtsEncoded output;
    output.token_ids = {1, 0};
    for (const auto & symbol : engine::text::split_codepoints(restored)) {
        const auto found = id_map_.find(symbol);
        if (found == id_map_.end()) {
            continue;
        }
        output.token_ids.push_back(found->second);
        output.token_ids.push_back(0);
    }
    if (output.token_ids.size() == 2) {
        throw std::runtime_error(
            "Piper TTS phonemization produced no recognized symbols");
    }
    output.token_ids.push_back(2);
    if (static_cast<int64_t>(output.token_ids.size()) > max_tokens_) {
        throw std::runtime_error(
            "Piper TTS phoneme sequence exceeds the model token limit");
    }
    return output;
}

}  // namespace engine::models::piper_tts
