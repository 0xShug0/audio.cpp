#pragma once

#include "engine/framework/runtime/session.h"

#include <cstddef>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace minitts::app {

struct AppRequest {
    std::string id;
    engine::runtime::TaskRequest request;
};

struct AppRequestResult {
    std::string id;
    engine::runtime::TaskResult result;
    double wall_ms = 0.0;
    // Set when the primary samples have been released after the callback.
    std::optional<size_t> released_audio_samples;
};

struct AudioChapter {
    std::string id;
    int64_t start_sample = 0;
    int64_t end_sample = 0;
};

struct AppBatchRequest {
    std::vector<AppRequest> requests;
};

struct AppBatchResult {
    std::vector<AppRequestResult> results;
    std::optional<engine::runtime::AudioBuffer> merged_audio;
    std::vector<AudioChapter> chapters;
    double prepare_ms = 0.0;
    double session_wall_ms = 0.0;
};

enum class AudioMergeMode {
    None,
    Concat,
};

AudioMergeMode parse_audio_merge_mode(const std::string & value);

// Release primary samples only after on_result returns and only when not merging.
AppBatchResult run_offline_batch(
    engine::runtime::IVoiceTaskSession & session,
    engine::runtime::IOfflineVoiceTaskSession & offline,
    AppBatchRequest & batch,
    AudioMergeMode audio_merge_mode,
    const std::function<void(size_t, const AppRequestResult &)> & on_result = {},
    bool release_audio_after_callback = false);

}  // namespace minitts::app
