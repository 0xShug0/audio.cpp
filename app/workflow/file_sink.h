#pragma once

#include "execution.h"

#include "engine/framework/audio/wav_writer.h"

#include <cstddef>
#include <filesystem>
#include <iosfwd>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace minitts::app {

struct AudioMetricsInfo {
    int sample_rate = 0;
    int channels = 0;
    size_t samples = 0;
};

struct FileOutputPolicy {
    std::optional<std::filesystem::path> audio_out;
    std::optional<std::filesystem::path> output_dir;
    std::optional<std::filesystem::path> segments_base;
    std::optional<std::filesystem::path> turns_base;
    std::optional<std::filesystem::path> words_base;
    std::optional<std::filesystem::path> batch_manifest_out;
    engine::audio::WavWriteOptions wav_options{};
};

// True when --out selects stdout ("-") rather than a filesystem path.
bool is_stdout_output_target(const std::filesystem::path & path);
// True for Win32 device namespace paths such as \\.\pipe\name or \\.\CONOUT$.
bool is_windows_device_path(std::string_view path);
// True for non-regular targets (FIFOs, character devices, sockets, and Win32
// device namespace paths on Windows) that must be written directly instead of
// via a sibling .tmp file and rename.
bool is_special_output_target(const std::filesystem::path & path);
void copy_file_to_stdout(
    const std::filesystem::path & src,
    std::ostream * binary_out = nullptr);
void copy_file_to_special_target(
    const std::filesystem::path & src,
    const std::filesystem::path & dst);

std::string safe_output_name(const std::string & value);
std::string word_timestamps_to_json(const std::vector<engine::runtime::WordTimestamp> & words);
void write_json_file(const std::filesystem::path & path, std::string_view json);
void emit_task_result(
    const engine::runtime::TaskResult & result,
    const std::optional<std::filesystem::path> & audio_out,
    const std::optional<std::filesystem::path> & audio_out_dir,
    const std::optional<std::filesystem::path> & artifact_out_dir,
    const std::optional<std::filesystem::path> & segments_out,
    const std::optional<std::filesystem::path> & turns_out,
    const std::optional<std::filesystem::path> & words_out,
    const engine::audio::WavWriteOptions & wav_options = {},
    std::ostream * status_out = nullptr,
    std::ostream * binary_out = nullptr);
void emit_task_metrics(
    const engine::runtime::TaskResult & result,
    const std::optional<AudioMetricsInfo> & input_audio,
    double wall_ms,
    const std::string & prefix = "metrics",
    std::ostream * status_out = nullptr);
void emit_batch_item_result(
    size_t index,
    const AppRequestResult & item,
    const FileOutputPolicy & policy,
    std::ostream * status_out = nullptr,
    std::ostream * binary_out = nullptr);
void emit_batch_summary(
    const AppBatchResult & batch,
    const FileOutputPolicy & policy,
    std::ostream * status_out = nullptr,
    std::ostream * binary_out = nullptr);
void emit_batch_result(
    const AppBatchResult & batch,
    const FileOutputPolicy & policy,
    std::ostream * status_out = nullptr,
    std::ostream * binary_out = nullptr);

}  // namespace minitts::app
