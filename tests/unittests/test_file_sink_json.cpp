#include "../../app/workflow/file_sink.h"

#include "engine/framework/audio/wav_writer.h"
#include "engine/framework/debug/trace.h"
#include "engine/framework/io/json.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

std::string read_file(const std::filesystem::path & path) {
    std::ifstream input(path, std::ios::binary);
    require(input.good(), "failed to open test output " + path.string());
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

std::string multiline_text() {
    return "He said \"hello\".\nPath: C:\\audio\r\nSpeaker\ttext: \xc3\xa9";
}

void test_word_timestamp_json_escapes_control_characters() {
    engine::runtime::WordTimestamp word;
    word.span.start_sample = 1;
    word.span.end_sample = 2;
    word.word = multiline_text();

    const std::string json = minitts::app::word_timestamps_to_json({word});
    const auto parsed = engine::io::json::parse(json);
    require(parsed.as_array()[0].require("word").as_string() == word.word, "word text must round-trip exactly");

    require(json.find("\\\"hello\\\"") != std::string::npos, "quotes must be escaped");
    require(json.find("C:\\\\audio") != std::string::npos, "backslashes must be escaped");
    require(json.find("\\n") != std::string::npos, "newline must be escaped");
    require(json.find("\\r") != std::string::npos, "carriage return must be escaped");
    require(json.find("\\t") != std::string::npos, "tab must be escaped");
    require(json.find("\xc3\xa9") != std::string::npos, "ordinary UTF-8 must be retained");
    require(json.find("start_sample\":1") != std::string::npos, "word start number schema");
    require(json.find("end_sample\":2") != std::string::npos, "word end number schema");
}

void test_emit_task_result_serializes_all_file_outputs() {
    const auto root = std::filesystem::temp_directory_path() /
        ("audio_cpp_file_sink_json_test_" + std::to_string(std::random_device{}()));
    // Refuse a collision instead of deleting or reusing another test's files.
    require(std::filesystem::create_directory(root), "could not create isolated output directory");
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() {
            std::error_code ignored;
            std::filesystem::remove_all(path, ignored);
        }
    } cleanup{root};
    const auto artifact_dir = root / "artifacts";
    const auto segments_path = root / "segments.json";
    const auto turns_path = root / "turns.json";
    const auto words_path = root / "words.json";

    const std::string value = multiline_text();
    engine::runtime::TaskResult result;
    result.speech_segments.push_back({{10, 20}, 0.75f, value});
    result.speaker_turns.push_back({{30, 40}, value, 0.5f, value});
    result.word_timestamps.push_back({{50, 60}, value, 0.25f});
    engine::runtime::VoiceArtifact artifact;
    artifact.kind = engine::runtime::ArtifactKind::Custom;
    artifact.id = value;
    artifact.payload = {std::byte{0x01}, std::byte{0x02}, std::byte{0x03}};
    artifact.meta.emplace("label\"key", value);
    result.output_artifacts.push_back(std::move(artifact));

    minitts::app::emit_task_result(
        result,
        std::nullopt,
        std::nullopt,
        artifact_dir,
        segments_path,
        turns_path,
        words_path);

    const auto segments = engine::io::json::parse(read_file(segments_path));
    const auto turns = engine::io::json::parse(read_file(turns_path));
    const auto words = engine::io::json::parse(read_file(words_path));
    require(segments.is_array() && segments.as_array().size() == 1, "speech segment output schema");
    require(turns.is_array() && turns.as_array().size() == 1, "speaker turn output schema");
    require(words.is_array() && words.as_array().size() == 1, "word output schema");
    require(segments.as_array()[0].require("start_sample").as_i64() == 10, "segment start number");
    require(turns.as_array()[0].require("end_sample").as_i64() == 40, "turn end number");
    require(words.as_array()[0].require("start_sample").as_i64() == 50, "word start number");

    require(segments.as_array()[0].require("text").as_string() == value, "segment text round-trip");
    require(turns.as_array()[0].require("text").as_string() == value, "speaker text round-trip");
    require(words.as_array()[0].require("word").as_string() == value, "word output round-trip");

    const auto artifact_path = artifact_dir / (minitts::app::safe_output_name(value) + ".json");
    const std::string artifact_json = read_file(artifact_path);
    const auto artifact_value = engine::io::json::parse(artifact_json);
    require(artifact_value.require("bytes").as_i64() == 3, "artifact byte count schema");
    require(artifact_json.find("label\\\"key") != std::string::npos, "artifact metadata key escape");

    require(artifact_value.require("meta").require("label\"key").as_string() == value,
            "artifact metadata text round-trip");

    minitts::app::AppBatchResult batch;
    minitts::app::AppRequestResult item;
    item.id = value;
    item.result.audio_output = engine::runtime::AudioBuffer{24000, 1, {}};
    item.released_audio_samples = 17;
    batch.results.push_back(std::move(item));
    batch.chapters.push_back({"chapter\"1", 7, 9});
    const auto manifest_path = root / "batch.json";
    minitts::app::FileOutputPolicy policy;
    policy.batch_manifest_out = manifest_path;
    minitts::app::emit_batch_result(batch, policy);
    const std::string manifest_json = read_file(manifest_path);
    const auto manifest = engine::io::json::parse(manifest_json);
    require(manifest.require("requests").as_array().size() == 1, "batch request schema");
    require(manifest.require("requests").as_array()[0].require("samples").as_i64() == 17,
            "manifest keeps released audio sample count");
    require(manifest.require("chapters").as_array()[0].require("start_sample").as_i64() == 7,
            "batch chapter start number");
    require(manifest.require("requests").as_array()[0].require("id").as_string() == value,
            "batch request text round-trip");
    require(manifest_json.find("chapter\\\"1") != std::string::npos, "chapter id quote escape");

    const auto require_manifest_failure = [&](const std::filesystem::path & path) {
        policy.batch_manifest_out = path;
        std::ostringstream status;
        try {
            minitts::app::emit_batch_summary(batch, policy, &status);
        } catch (const std::runtime_error & error) {
            require(std::string(error.what()).find(path.string()) != std::string::npos,
                    "manifest error must identify the destination");
            require(status.str().find("batch_manifest_out=") == std::string::npos,
                    "failed manifest must not report success");
            return;
        }
        throw std::runtime_error("manifest output should fail for " + path.string());
    };
    require_manifest_failure(root);
#ifdef __linux__
    if (std::filesystem::exists("/dev/full")) {
        require_manifest_failure("/dev/full");
    }
#endif
}

void test_stdout_and_special_output_targets() {
    require(minitts::app::is_stdout_output_target("-"), "'-' must be recognized as stdout");
    require(!minitts::app::is_stdout_output_target("./-"), "'./-' must stay a literal file path");
    require(!minitts::app::is_stdout_output_target("out.wav"), "'out.wav' must not be stdout");
    require(!minitts::app::is_stdout_output_target(""), "empty path must not be stdout");

    require(minitts::app::is_windows_device_path(R"(\\.\pipe\acpp_pcm)"), "Win32 named pipe path must match");
    require(minitts::app::is_windows_device_path(R"(\\.\CONOUT$)"), "Win32 CONOUT$ device path must match");
    require(minitts::app::is_windows_device_path("//./pipe/acpp_pcm"), "forward-slash Win32 device path must match");
    require(!minitts::app::is_windows_device_path(R"(C:\tmp\out.wav)"), "regular Windows path must not match");
    require(!minitts::app::is_windows_device_path("/dev/stdout"), "POSIX path must not match Win32 device path");

    // Verify --out - writes pure WAV bytes to binary_out and routes status lines to status_out,
    // without creating literal '-' or '-.tmp' files in the working directory.
    const auto isolated = std::filesystem::temp_directory_path() /
        ("audio_cpp_stdout_sink_test_" + std::to_string(std::random_device{}()));
    require(std::filesystem::create_directory(isolated), "could not create isolated directory");
    const auto previous_cwd = std::filesystem::current_path();
    struct DirGuard {
        std::filesystem::path prev;
        std::filesystem::path dir;
        ~DirGuard() {
            std::error_code ignored;
            std::filesystem::current_path(prev, ignored);
            std::filesystem::remove_all(dir, ignored);
        }
    } guard{previous_cwd, isolated};
    std::filesystem::current_path(isolated);

    engine::runtime::TaskResult audio_result;
    audio_result.audio_output = engine::runtime::AudioBuffer{16000, 1, {0.0F, 0.25F, -0.25F, 0.5F}};
    audio_result.text_output.emplace();
    audio_result.text_output->text = "hello";

    engine::audio::WavWriteOptions float_opts;
    float_opts.format = engine::audio::WavSampleFormat::Float32;
    std::ostringstream expected_wav(std::ios::binary);
    engine::audio::write_wav(expected_wav, 16000, 1, audio_result.audio_output->samples, float_opts);

    std::ostringstream binary_out(std::ios::binary);
    std::ostringstream status_out;
    minitts::app::emit_task_result(
        audio_result,
        std::filesystem::path("-"),
        std::nullopt,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        float_opts,
        &status_out,
        &binary_out);

    require(binary_out.str() == expected_wav.str(), "stdout WAV bytes must match write_wav exactly");
    require(binary_out.str().rfind("RIFF", 0) == 0, "stdout WAV stream must start with RIFF header");
    require(status_out.str().find("audio_out=-\n") != std::string::npos, "status output must record audio_out=-");
    require(status_out.str().find("text_output=hello\n") != std::string::npos, "status output must receive text_output");
    require(!std::filesystem::exists(isolated / "-"), "must not create literal '-' file");
    require(!std::filesystem::exists(isolated / "-.tmp"), "must not create '-.tmp' file");

    // Artifact output to --out - writes raw bytes to binary_out and metadata to status_out.
    engine::runtime::TaskResult artifact_result;
    engine::runtime::VoiceArtifact midi;
    midi.kind = engine::runtime::ArtifactKind::Midi;
    midi.id = "track";
    midi.payload = {std::byte{'M'}, std::byte{'T'}, std::byte{'h'}, std::byte{'d'}, std::byte{0x0a}, std::byte{0x00}};
    artifact_result.artifact_output = midi;

    std::ostringstream artifact_binary(std::ios::binary);
    std::ostringstream artifact_status;
    minitts::app::emit_task_result(
        artifact_result,
        std::filesystem::path("-"),
        std::nullopt,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        {},
        &artifact_status,
        &artifact_binary);
    require(artifact_binary.str() == std::string("MThd\x0a\x00", 6), "artifact bytes must stream cleanly to stdout");
    require(artifact_status.str().find("artifact_out=-\n") != std::string::npos, "status output must record artifact_out=-");

    // Batch merged audio to --out - writes merged WAV to binary_out and all batch status lines to status_out.
    minitts::app::AppBatchResult batch;
    batch.merged_audio = engine::runtime::AudioBuffer{16000, 1, {0.1F, -0.1F}};
    minitts::app::AppRequestResult batch_item;
    batch_item.id = "req1";
    batch.results.push_back(std::move(batch_item));
    minitts::app::FileOutputPolicy batch_policy;
    batch_policy.audio_out = std::filesystem::path("-");

    std::ostringstream batch_binary(std::ios::binary);
    std::ostringstream batch_status;
    minitts::app::emit_batch_result(batch, batch_policy, &batch_status, &batch_binary);
    std::ostringstream expected_batch_wav(std::ios::binary);
    engine::audio::write_wav(expected_batch_wav, 16000, 1, batch.merged_audio->samples);
    require(batch_binary.str() == expected_batch_wav.str(), "batch merged WAV must stream to stdout");
    require(batch_status.str().find("merged_audio_out=-\n") != std::string::npos, "batch status must record merged_audio_out=-");
    require(batch_status.str().find("request_id=req1\n") != std::string::npos, "batch item status must stay off stdout");

    // copy_file_to_stdout streams binary contents cleanly.
    const auto src_file = isolated / "sample.bin";
    const std::string payload("RIFF\x00\x0a\x0dWAVE", 11);
    {
        std::ofstream out(src_file, std::ios::binary);
        out.write(payload.data(), static_cast<std::streamsize>(payload.size()));
    }
    std::ostringstream copied(std::ios::binary);
    minitts::app::copy_file_to_stdout(src_file, &copied);
    require(copied.str() == payload, "copy_file_to_stdout must preserve exact binary bytes");

    // LoggingConfig::use_stderr routes framework logs away from std::cout.
    std::ostringstream captured_cout;
    std::ostringstream captured_cerr;
    auto * old_cout = std::cout.rdbuf(captured_cout.rdbuf());
    auto * old_cerr = std::cerr.rdbuf(captured_cerr.rdbuf());
    struct StreamRestore {
        std::streambuf * out_buf;
        std::streambuf * err_buf;
        ~StreamRestore() {
            engine::debug::reset_logging();
            std::cout.rdbuf(out_buf);
            std::cerr.rdbuf(err_buf);
        }
    } restore{old_cout, old_cerr};
    engine::debug::configure_logging(engine::debug::LoggingConfig{true, std::nullopt, true});
    engine::debug::log_message("piped_log_probe");
    require(captured_cout.str().empty(), "use_stderr logging must not write to std::cout");
    require(captured_cerr.str().find("piped_log_probe") != std::string::npos, "use_stderr logging must write to std::cerr");
}

}  // namespace

int main() {
    try {
        test_word_timestamp_json_escapes_control_characters();
        test_emit_task_result_serializes_all_file_outputs();
        test_stdout_and_special_output_targets();
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    std::cout << "file_sink_json_test passed\n";
    return 0;
}
