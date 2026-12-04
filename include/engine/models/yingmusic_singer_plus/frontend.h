#pragma once
#include "engine/framework/text/espeak_phonemizer.h"
#include "engine/models/yingmusic_singer_plus/mandarin.h"
#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace engine::models::yingmusic_singer_plus {
class TextFrontend {
public:
    TextFrontend(const assets::TensorSource &, const std::filesystem::path & vocabulary, core::ExecutionContext &,
        std::filesystem::path espeak_library = {}, std::filesystem::path espeak_data = {});
    std::vector<int32_t> tokenize(const std::string & text) const;
    std::vector<int32_t> align(const std::string & reference, const std::string & target,
        int64_t reference_frames, int64_t frames, const std::string & mode) const;
    std::vector<int32_t> align(const std::vector<std::pair<int64_t, std::string>> & lines,
        int64_t frames) const;
private:
    std::string english_phonemes(const std::string &) const;
    const assets::TensorSource & source_;
    core::ExecutionContext & execution_;
    std::filesystem::path mandarin_resources_;
    mutable std::unique_ptr<MandarinFrontend> mandarin_;
    std::filesystem::path espeak_library_, espeak_data_;
    mutable std::unique_ptr<audio::EspeakPhonemizer> english_;
    std::unordered_map<std::string, int32_t> vocabulary_;
    std::vector<std::pair<char32_t, char32_t>> word_ranges_;
    std::vector<char32_t> whitespace_;
    int32_t separator_ = 0;
};
}
