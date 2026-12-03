#pragma once

#include "engine/framework/codecs/fish_dac_codec_runtime.h"
#include "engine/models/fish_audio/ar.h"
#include "engine/models/fish_audio/prompt_builder.h"
#include "engine/models/fish_audio/tokenizer_text.h"

#include <memory>
#include <functional>
#include <optional>

namespace engine::models::fish_audio {

struct FishAudioGenerationResult {
    runtime::AudioBuffer audio;
    engine::codecs::FishDacCodes codes;
};

// One request of a native batch: what generate() takes, by value.
struct FishAudioBatchItem {
    FishAudioRequest request;
    std::vector<engine::codecs::FishDacCodes> reference_codes;
    std::optional<FishAudioConversationTurn> previous_turn;
};

class FishAudioGenerator {
public:
    static constexpr int64_t kDefaultCodecWindowFrames = 0;

    FishAudioGenerator(
        std::shared_ptr<const FishAudioAssets> assets,
        std::unique_ptr<FishAudioDualARRuntime> ar,
        std::unique_ptr<engine::codecs::FishDacCodecRuntime> codec);
    ~FishAudioGenerator();

    engine::codecs::FishDacCodes encode_reference(const runtime::AudioBuffer & audio);
    FishAudioGenerationResult generate(
        const FishAudioRequest & request,
        const std::vector<engine::codecs::FishDacCodes> & reference_codes,
        const std::optional<FishAudioConversationTurn> & previous_turn,
        bool mem_saver,
        bool streaming = false,
        const std::function<void(const runtime::AudioBuffer &)> & on_audio = {});
    // Whether generate_batch() can take a request with these generation options.
    bool supports_batch(const FishAudioGenerationOptions & options) const;
    // 2 to FishAudioDualARRuntime::kMaxBatch offline requests generated together. Each request's codes are
    // decoded as soon as its sequence ends and handed to on_result(index, result), so results arrive in the
    // order the sequences finish.
    void generate_batch(
        const std::vector<FishAudioBatchItem> & items,
        bool mem_saver,
        const std::function<void(size_t, FishAudioGenerationResult)> & on_result);
    // Offline decode window in codec frames; 0 decodes the whole generation in one graph.
    void set_codec_window_frames(int64_t frames);
    // Decode offline windows on a worker while the AR model generates (needs a window).
    void set_codec_overlap(bool enabled) { codec_overlap_ = enabled; }

private:
    std::shared_ptr<const FishAudioAssets> assets_;
    FishAudioTextTokenizer tokenizer_;
    FishAudioPromptBuilder prompt_builder_;
    std::unique_ptr<FishAudioDualARRuntime> ar_;
    std::unique_ptr<engine::codecs::FishDacCodecRuntime> codec_;
    int64_t codec_window_frames_ = kDefaultCodecWindowFrames;
    bool codec_overlap_ = false;
};

}  // namespace engine::models::fish_audio
