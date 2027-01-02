#include "file_sink.h"

#include "engine/framework/audio/output.h"
#include "engine/framework/core/host_memory.h"
#include "engine/framework/io/json.h"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>

#ifdef _WIN32
#include <cstdio>
#include <fcntl.h>
#include <io.h>
#endif

namespace minitts::app {
namespace {

struct MetricsAudioView {
    int sample_rate = 0;
    int channels = 0;
    size_t samples = 0;
    const char * source = "";
};

std::string quote_json(const std::string & value) {
    return engine::io::json::stringify_string(value);
}

std::string speech_segments_to_json(const std::vector<engine::runtime::SpeechSegment> & segments) {
    std::ostringstream out;
    out << "[";
    for (size_t i = 0; i < segments.size(); ++i) {
        if (i != 0) {
            out << ",";
        }
        out << "{\"start_sample\":" << segments[i].span.start_sample
            << ",\"end_sample\":" << segments[i].span.end_sample
            << ",\"confidence\":" << segments[i].confidence;
        if (!segments[i].text.empty()) {
            out << ",\"text\":" << quote_json(segments[i].text);
        }
        out << "}";
    }
    out << "]";
    return out.str();
}

std::string speaker_turns_to_json(const std::vector<engine::runtime::SpeakerTurn> & turns) {
    std::ostringstream out;
    out << "[";
    for (size_t i = 0; i < turns.size(); ++i) {
        if (i != 0) {
            out << ",";
        }
        out << "{\"start_sample\":" << turns[i].span.start_sample
            << ",\"end_sample\":" << turns[i].span.end_sample
            << ",\"speaker_id\":" << quote_json(turns[i].speaker_id)
            << ",\"confidence\":" << turns[i].confidence;
        if (!turns[i].text.empty()) {
            out << ",\"text\":" << quote_json(turns[i].text);
        }
        out << "}";
    }
    out << "]";
    return out.str();
}

const char * artifact_kind_name(engine::runtime::ArtifactKind kind) {
    switch (kind) {
    case engine::runtime::ArtifactKind::SpeakerEmbedding:
        return "speaker_embedding";
    case engine::runtime::ArtifactKind::StyleEmbedding:
        return "style_embedding";
    case engine::runtime::ArtifactKind::PromptEmbedding:
        return "prompt_embedding";
    case engine::runtime::ArtifactKind::AcousticTokens:
        return "acoustic_tokens";
    case engine::runtime::ArtifactKind::Midi:
        return "midi";
    case engine::runtime::ArtifactKind::TranscriptAlignment:
        return "transcript_alignment";
    case engine::runtime::ArtifactKind::DiarizationState:
        return "diarization_state";
    case engine::runtime::ArtifactKind::VadState:
        return "vad_state";
    case engine::runtime::ArtifactKind::Custom:
        return "custom";
    }
    return "unknown";
}

std::string bytes_to_hex(const std::vector<std::byte> & bytes) {
    constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(bytes.size() * 2);
    for (const std::byte byte : bytes) {
        const auto value = std::to_integer<unsigned int>(byte);
        out.push_back(kHex[(value >> 4) & 0x0f]);
        out.push_back(kHex[value & 0x0f]);
    }
    return out;
}

std::string artifact_to_json(const engine::runtime::VoiceArtifact & artifact) {
    std::vector<std::string> meta_keys;
    meta_keys.reserve(artifact.meta.size());
    for (const auto & [key, _] : artifact.meta) {
        meta_keys.push_back(key);
    }
    std::sort(meta_keys.begin(), meta_keys.end());

    std::ostringstream out;
    out << "{"
        << "\"id\":" << quote_json(artifact.id)
        << ",\"kind\":" << quote_json(artifact_kind_name(artifact.kind))
        << ",\"bytes\":" << artifact.payload.size()
        << ",\"meta\":{";
    for (size_t i = 0; i < meta_keys.size(); ++i) {
        if (i != 0) {
            out << ",";
        }
        const auto & key = meta_keys[i];
        out << quote_json(key) << ":" << quote_json(artifact.meta.at(key));
    }
    out << "},\"payload_hex\":" << quote_json(bytes_to_hex(artifact.payload)) << "}";
    return out.str();
}

double audio_duration_ms(const MetricsAudioView & audio) {
    if (audio.sample_rate <= 0 || audio.channels <= 0) {
        return 0.0;
    }
    return 1000.0 * static_cast<double>(audio.samples) /
        static_cast<double>(audio.sample_rate * audio.channels);
}

std::optional<MetricsAudioView> select_metrics_audio(
    const engine::runtime::TaskResult & result,
    const std::optional<AudioMetricsInfo> & input_audio) {
    if (result.audio_output.has_value()) {
        const auto & audio = *result.audio_output;
        return MetricsAudioView{audio.sample_rate, audio.channels, audio.samples.size(), "output"};
    }
    if (result.named_audio_outputs.size() == 1) {
        const auto & audio = result.named_audio_outputs.front().audio;
        return MetricsAudioView{audio.sample_rate, audio.channels, audio.samples.size(), "output"};
    }
    if (input_audio.has_value()) {
        return MetricsAudioView{input_audio->sample_rate, input_audio->channels, input_audio->samples, "input"};
    }
    return std::nullopt;
}

std::optional<std::filesystem::path> suffixed_json_path(
    const std::optional<std::filesystem::path> & base,
    const std::string & request_id) {
    if (!base.has_value()) {
        return std::nullopt;
    }
    return base->parent_path() / (base->stem().string() + "_" + request_id + base->extension().string());
}

// Required on Windows, where stdout defaults to text mode and translates
// 0x0A bytes into 0x0D 0x0A, corrupting piped binary WAV/artifact output.
void set_stdout_binary_mode() {
#ifdef _WIN32
    if (_setmode(_fileno(stdout), _O_BINARY) == -1) {
        throw std::runtime_error("failed to switch stdout to binary mode");
    }
#endif
}

void write_wav_output(
    const std::filesystem::path & path,
    int sample_rate,
    int channels,
    const std::vector<float> & samples,
    const engine::audio::WavWriteOptions & wav_options,
    std::ostream * binary_out) {
    if (is_stdout_output_target(path)) {
        std::ostream & out = binary_out != nullptr ? *binary_out : std::cout;
        if (&out == &std::cout) {
            set_stdout_binary_mode();
        }
        engine::audio::write_wav(out, sample_rate, channels, samples, wav_options);
        out.flush();
        if (!out) {
            throw std::runtime_error("failed to write WAV output: -");
        }
        return;
    }
    if (is_special_output_target(path)) {
        engine::audio::write_wav(path, sample_rate, channels, samples, wav_options);
        return;
    }
    if (!path.parent_path().empty()) {
        std::filesystem::create_directories(path.parent_path());
    }
    const auto tmp = path.parent_path() / (path.filename().string() + ".tmp");
    std::filesystem::remove(tmp);
    engine::audio::write_wav(tmp, sample_rate, channels, samples, wav_options);
    if (std::filesystem::exists(path)) {
        std::filesystem::remove(path);
    }
    std::filesystem::rename(tmp, path);
}

std::string artifact_extension(const engine::runtime::VoiceArtifact & artifact) {
    if (artifact.kind == engine::runtime::ArtifactKind::Midi) {
        return ".mid";
    }
    const auto it = artifact.meta.find("extension");
    if (it != artifact.meta.end() && !it->second.empty()) {
        std::string ext = it->second;
        if (ext.front() != '.') {
            ext.insert(ext.begin(), '.');
        }
        return ext;
    }
    return ".json";
}

bool artifact_is_json_payload(const engine::runtime::VoiceArtifact & artifact) {
    const auto it = artifact.meta.find("mime");
    if (it == artifact.meta.end() || it->second.empty()) {
        return true;
    }
    return it->second.rfind("application/json", 0) == 0;
}

void write_artifact_output(
    const std::filesystem::path & path,
    const engine::runtime::VoiceArtifact & artifact,
    std::ostream * binary_out) {
    if (is_stdout_output_target(path)) {
        std::ostream & out = binary_out != nullptr ? *binary_out : std::cout;
        if (&out == &std::cout) {
            set_stdout_binary_mode();
        }
        out.write(
            reinterpret_cast<const char *>(artifact.payload.data()),
            static_cast<std::streamsize>(artifact.payload.size()));
        out.flush();
        if (!out) {
            throw std::runtime_error("failed to write artifact output: -");
        }
        return;
    }
    if (is_special_output_target(path)) {
        std::ofstream output(path, std::ios::binary);
        if (!output) {
            throw std::runtime_error("failed to open artifact output: " + path.string());
        }
        output.write(
            reinterpret_cast<const char *>(artifact.payload.data()),
            static_cast<std::streamsize>(artifact.payload.size()));
        output.flush();
        if (!output) {
            throw std::runtime_error("failed to write artifact output: " + path.string());
        }
        return;
    }
    if (!path.parent_path().empty()) {
        std::filesystem::create_directories(path.parent_path());
    }
    const auto tmp = path.parent_path() / (path.filename().string() + ".tmp");
    std::filesystem::remove(tmp);
    std::ofstream output(tmp, std::ios::binary);
    if (!output) {
        throw std::runtime_error("failed to open artifact output: " + tmp.string());
    }
    output.write(
        reinterpret_cast<const char *>(artifact.payload.data()),
        static_cast<std::streamsize>(artifact.payload.size()));
    if (!output) {
        throw std::runtime_error("failed to write artifact output: " + tmp.string());
    }
    output.close();
    if (std::filesystem::exists(path)) {
        std::filesystem::remove(path);
    }
    std::filesystem::rename(tmp, path);
}

std::string batch_manifest_to_json(const AppBatchResult & batch) {
    std::ostringstream out;
    out << "{\"requests\":[";
    for (size_t i = 0; i < batch.results.size(); ++i) {
        if (i != 0) {
            out << ",";
        }
        const auto & item = batch.results[i];
        out << "{\"id\":" << quote_json(item.id);
        if (item.result.custom_schema_output.has_value()) {
            out << ",\"custom_schema_output\":{\"schema\":" << quote_json(item.result.custom_schema_output->schema)
                << ",\"data\":" << engine::io::json::stringify(item.result.custom_schema_output->data) << "}";
        }
        if (item.result.audio_output.has_value()) {
            out << ",\"sample_rate\":" << item.result.audio_output->sample_rate
                << ",\"channels\":" << item.result.audio_output->channels
                << ",\"samples\":" << item.released_audio_samples.value_or(item.result.audio_output->samples.size());
        }
        out << "}";
    }
    out << "],\"chapters\":[";
    for (size_t i = 0; i < batch.chapters.size(); ++i) {
        if (i != 0) {
            out << ",";
        }
        out << "{\"id\":" << quote_json(batch.chapters[i].id)
            << ",\"start_sample\":" << batch.chapters[i].start_sample
            << ",\"end_sample\":" << batch.chapters[i].end_sample
            << "}";
    }
    out << "]}";
    return out.str();
}

}  // namespace

void write_json_file(const std::filesystem::path & path, std::string_view json) {
    if (!path.parent_path().empty()) {
        std::error_code error;
        std::filesystem::create_directories(path.parent_path(), error);
        if (error) {
            throw std::runtime_error("failed to create parent directories for JSON output: " +
                path.string() + ": " + error.message());
        }
    }
    std::ofstream output(path);
    if (!output) {
        throw std::runtime_error("failed to open JSON output: " + path.string());
    }
    output << json;
    output.close();
    if (!output) {
        throw std::runtime_error("failed to write JSON output: " + path.string());
    }
}

bool is_stdout_output_target(const std::filesystem::path & path) {
    return path == std::filesystem::path("-");
}

bool is_windows_device_path(std::string_view path) {
    return path.rfind("\\\\.\\", 0) == 0 || path.rfind("//./", 0) == 0;
}

// FIFOs, /dev/stdout and other char/socket special files (plus Win32 device
// namespace paths like \\.\pipe\name on Windows) can't go through the
// temp-file + rename dance: rename() would unlink a special file or fail on
// a device namespace path instead of writing into it.
bool is_special_output_target(const std::filesystem::path & path) {
#ifdef _WIN32
    if (is_windows_device_path(path.string())) {
        return true;
    }
#endif
    std::error_code ec;
    const auto status = std::filesystem::status(path, ec);
    if (ec) {
        return false;
    }
    switch (status.type()) {
        case std::filesystem::file_type::fifo:
        case std::filesystem::file_type::character:
        case std::filesystem::file_type::socket:
            return true;
        default:
            return false;
    }
}

void copy_file_to_stdout(
    const std::filesystem::path & src,
    std::ostream * binary_out) {
    std::ifstream input(src, std::ios::binary);
    if (!input) {
        throw std::runtime_error("failed to open output source file: " + src.string());
    }
    std::ostream & out = binary_out != nullptr ? *binary_out : std::cout;
    if (&out == &std::cout) {
        set_stdout_binary_mode();
    }
    std::vector<char> buffer(64U * 1024U);
    while (input) {
        input.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
        const auto count = input.gcount();
        if (count > 0) {
            out.write(buffer.data(), count);
            if (!out) {
                throw std::runtime_error("failed to write output to stdout");
            }
        }
    }
    if (!input.eof()) {
        throw std::runtime_error("failed to read output source file: " + src.string());
    }
    out.flush();
    if (!out) {
        throw std::runtime_error("failed to write output to stdout");
    }
}

void copy_file_to_special_target(
    const std::filesystem::path & src,
    const std::filesystem::path & dst) {
    std::ifstream input(src, std::ios::binary);
    if (!input) {
        throw std::runtime_error("failed to open output source file: " + src.string());
    }
    std::ofstream out(dst, std::ios::binary);
    if (!out) {
        throw std::runtime_error("failed to open special output target: " + dst.string());
    }
    std::vector<char> buffer(64U * 1024U);
    while (input) {
        input.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
        const auto count = input.gcount();
        if (count > 0) {
            out.write(buffer.data(), count);
            if (!out) {
                throw std::runtime_error("failed to write special output target: " + dst.string());
            }
        }
    }
    if (!input.eof()) {
        throw std::runtime_error("failed to read output source file: " + src.string());
    }
    out.flush();
    if (!out) {
        throw std::runtime_error("failed to write special output target: " + dst.string());
    }
}

std::string word_timestamps_to_json(const std::vector<engine::runtime::WordTimestamp> & words) {
    std::ostringstream out;
    out << "[";
    for (size_t i = 0; i < words.size(); ++i) {
        if (i != 0) {
            out << ",";
        }
        out << "{\"start_sample\":" << words[i].span.start_sample
            << ",\"end_sample\":" << words[i].span.end_sample
            << ",\"word\":" << quote_json(words[i].word)
            << ",\"confidence\":" << words[i].confidence
            << "}";
    }
    out << "]";
    return out.str();
}

std::string safe_output_name(const std::string & value) {
    std::string out;
    out.reserve(value.size());
    for (const char ch : value) {
        const unsigned char uch = static_cast<unsigned char>(ch);
        out.push_back(std::isalnum(uch) != 0 || ch == '-' || ch == '_' ? ch : '_');
    }
    return out.empty() ? "request" : out;
}

void emit_task_metrics(
    const engine::runtime::TaskResult & result,
    const std::optional<AudioMetricsInfo> & input_audio,
    double wall_ms,
    const std::string & prefix,
    std::ostream * status_out) {
    std::ostream & out = status_out != nullptr ? *status_out : std::cout;
    out << prefix << ".wall_ms=" << wall_ms << "\n";
    // Process-wide high-water marks, so in a batch every item reports the
    // peak reached so far, not its own.
    const auto peak = engine::core::process_memory_peak();
    if (peak.rss_bytes > 0) {
        out << prefix << ".memory.peak_rss_mb=" << (peak.rss_bytes >> 20) << "\n";
    }
    if (peak.footprint_bytes > 0) {
        out << prefix << ".memory.peak_footprint_mb=" << (peak.footprint_bytes >> 20) << "\n";
        out << prefix << ".memory.peak_footprint_source=" << peak.footprint_source << "\n";
    }
    const auto audio = select_metrics_audio(result, input_audio);
    if (!audio.has_value()) {
        return;
    }
    const double duration_ms = audio_duration_ms(*audio);
    out << prefix << ".audio_duration_ms=" << duration_ms << "\n";
    if (duration_ms > 0.0) {
        const double rtf = wall_ms / duration_ms;
        out << prefix << ".rtf=" << rtf << "\n";
        if (rtf > 0.0) {
            out << prefix << ".x_realtime=" << (1.0 / rtf) << "\n";
        }
    }
    out << prefix << ".audio_duration_source=" << audio->source << "\n";
    out << prefix << ".sample_rate=" << audio->sample_rate << "\n";
    out << prefix << ".channels=" << audio->channels << "\n";
}

void emit_task_result(
    const engine::runtime::TaskResult & result,
    const std::optional<std::filesystem::path> & audio_out,
    const std::optional<std::filesystem::path> & audio_out_dir,
    const std::optional<std::filesystem::path> & artifact_out_dir,
    const std::optional<std::filesystem::path> & segments_out,
    const std::optional<std::filesystem::path> & turns_out,
    const std::optional<std::filesystem::path> & words_out,
    const engine::audio::WavWriteOptions & wav_options,
    std::ostream * status_out,
    std::ostream * binary_out) {
    const bool to_stdout = audio_out.has_value() && is_stdout_output_target(*audio_out);
    std::ostream & status = status_out != nullptr ? *status_out : (to_stdout ? std::cerr : std::cout);

    if (result.audio_output.has_value() && audio_out.has_value()) {
        write_wav_output(*audio_out, result.audio_output->sample_rate, result.audio_output->channels,
            result.audio_output->samples, wav_options, binary_out);
        status << "audio_out=" << audio_out->string() << "\n";
    } else if (!result.named_audio_outputs.empty() && audio_out.has_value()) {
        if (result.named_audio_outputs.size() != 1) {
            throw std::runtime_error("--out requires exactly one audio output");
        }
        const auto & audio = result.named_audio_outputs.front().audio;
        write_wav_output(*audio_out, audio.sample_rate, audio.channels,
            audio.samples, wav_options, binary_out);
        status << "audio_out=" << audio_out->string() << "\n";
    } else if (result.artifact_output.has_value() && audio_out.has_value()) {
        write_artifact_output(*audio_out, *result.artifact_output, binary_out);
        status << "artifact_out=" << audio_out->string() << "\n";
    }

    if (!result.named_audio_outputs.empty()) {
        if (audio_out_dir.has_value()) {
            std::filesystem::create_directories(*audio_out_dir);
            for (const auto & output : result.named_audio_outputs) {
                const auto path = *audio_out_dir / (output.id + ".wav");
                write_wav_output(path, output.audio.sample_rate, output.audio.channels,
                    output.audio.samples, wav_options, binary_out);
                status << "audio_out[" << output.id << "]=" << path.string() << "\n";
            }
        } else {
            status << "audio_outputs=" << result.named_audio_outputs.size() << "\n";
            for (const auto & output : result.named_audio_outputs) {
                status << "audio_output_id=" << output.id
                       << " sample_rate=" << output.audio.sample_rate
                       << " channels=" << output.audio.channels
                       << " samples=" << output.audio.samples.size()
                       << "\n";
            }
        }
    }

    if (!result.speech_segments.empty()) {
        const auto json = speech_segments_to_json(result.speech_segments);
        if (segments_out.has_value()) {
            write_json_file(*segments_out, json);
            status << "segments_out=" << segments_out->string() << "\n";
        } else {
            status << "speech_segments=" << json << "\n";
        }
    }

    if (!result.speaker_turns.empty()) {
        const auto json = speaker_turns_to_json(result.speaker_turns);
        if (turns_out.has_value()) {
            write_json_file(*turns_out, json);
            status << "turns_out=" << turns_out->string() << "\n";
        } else {
            status << "speaker_turns=" << json << "\n";
        }
    }

    if (!result.word_timestamps.empty()) {
        const auto json = word_timestamps_to_json(result.word_timestamps);
        if (words_out.has_value()) {
            write_json_file(*words_out, json);
            status << "words_out=" << words_out->string() << "\n";
        } else {
            status << "word_timestamps=" << json << "\n";
        }
    }

    if (result.text_output.has_value()) {
        status << "text_output=" << result.text_output->text << "\n";
    }
    if (result.custom_schema_output.has_value()) {
        status << "custom_schema_output={\"schema\":" << quote_json(result.custom_schema_output->schema)
               << ",\"data\":" << engine::io::json::stringify(result.custom_schema_output->data)
               << "}\n";
    }
    if (result.artifact_output.has_value()) {
        const auto & artifact = *result.artifact_output;
        status << "artifact=" << artifact.id
               << " kind=" << artifact_kind_name(artifact.kind)
               << " bytes=" << artifact.payload.size() << "\n";
        if (artifact_out_dir.has_value()) {
            std::filesystem::create_directories(*artifact_out_dir);
            const auto path = *artifact_out_dir / (safe_output_name(artifact.id) + artifact_extension(artifact));
            write_artifact_output(path, artifact, binary_out);
            status << "artifact_out[" << artifact.id << "]=" << path.string() << "\n";
        }
    }
    if (!result.output_artifacts.empty()) {
        status << "artifacts=" << result.output_artifacts.size() << "\n";
        for (const auto & artifact : result.output_artifacts) {
            status << "artifact=" << artifact.id
                   << " kind=" << artifact_kind_name(artifact.kind)
                   << " bytes=" << artifact.payload.size() << "\n";
            if (artifact_out_dir.has_value()) {
                std::filesystem::create_directories(*artifact_out_dir);
                const auto path = *artifact_out_dir / (safe_output_name(artifact.id) + artifact_extension(artifact));
                if (artifact.kind == engine::runtime::ArtifactKind::Midi ||
                    !artifact_is_json_payload(artifact)) {
                    write_artifact_output(path, artifact, binary_out);
                } else {
                    write_json_file(path, artifact_to_json(artifact) + "\n");
                }
                status << "artifact_out[" << artifact.id << "]=" << path.string() << "\n";
            }
        }
    }
}

void emit_batch_result(
    const AppBatchResult & batch,
    const FileOutputPolicy & policy,
    std::ostream * status_out,
    std::ostream * binary_out) {
    const bool to_stdout = policy.audio_out.has_value() && is_stdout_output_target(*policy.audio_out);
    std::ostream & status = status_out != nullptr ? *status_out : (to_stdout ? std::cerr : std::cout);
    emit_batch_summary(batch, policy, &status, binary_out);
    for (size_t i = 0; i < batch.results.size(); ++i) {
        emit_batch_item_result(i, batch.results[i], policy, &status, binary_out);
    }

    status << "[TIMING] session.prepare_ms " << batch.prepare_ms << "\n";
    status << "[TIMING] session.wall_ms " << batch.session_wall_ms << "\n";
}

void emit_batch_summary(
    const AppBatchResult & batch,
    const FileOutputPolicy & policy,
    std::ostream * status_out,
    std::ostream * binary_out) {
    const bool to_stdout = policy.audio_out.has_value() && is_stdout_output_target(*policy.audio_out);
    std::ostream & status = status_out != nullptr ? *status_out : (to_stdout ? std::cerr : std::cout);
    if (batch.merged_audio.has_value()) {
        if (!policy.audio_out.has_value()) {
            throw std::runtime_error("merged batch audio requires --out");
        }
        write_wav_output(*policy.audio_out, batch.merged_audio->sample_rate, batch.merged_audio->channels,
            batch.merged_audio->samples, policy.wav_options, binary_out);
        status << "merged_audio_out=" << policy.audio_out->string() << "\n";
    }

    if (policy.batch_manifest_out.has_value()) {
        write_json_file(*policy.batch_manifest_out, batch_manifest_to_json(batch) + "\n");
        status << "batch_manifest_out=" << policy.batch_manifest_out->string() << "\n";
    }
}

void emit_batch_item_result(
    size_t index,
    const AppRequestResult & item,
    const FileOutputPolicy & policy,
    std::ostream * status_out,
    std::ostream * binary_out) {
    const bool to_stdout = policy.audio_out.has_value() && is_stdout_output_target(*policy.audio_out);
    std::ostream & status = status_out != nullptr ? *status_out : (to_stdout ? std::cerr : std::cout);
    const std::string request_id = safe_output_name(item.id);
    status << "request_index=" << index << "\n";
    status << "request_id=" << request_id << "\n";
    status << "[TIMING] request." << request_id << ".wall_ms " << item.wall_ms << "\n";

    std::optional<std::filesystem::path> audio_out;
    std::optional<std::filesystem::path> named_out_dir;
    std::optional<std::filesystem::path> artifact_out_dir;
    if (policy.output_dir.has_value()) {
        if (item.result.audio_output.has_value()) {
            audio_out = *policy.output_dir / (request_id + ".wav");
        }
        if (!item.result.named_audio_outputs.empty()) {
            named_out_dir = *policy.output_dir / request_id;
        }
        if (item.result.artifact_output.has_value()) {
            audio_out = *policy.output_dir / (request_id + artifact_extension(*item.result.artifact_output));
        }
        if (!item.result.output_artifacts.empty()) {
            artifact_out_dir = *policy.output_dir / request_id;
        }
    }
    emit_task_result(
        item.result,
        audio_out,
        named_out_dir,
        artifact_out_dir,
        suffixed_json_path(policy.segments_base, request_id),
        suffixed_json_path(policy.turns_base, request_id),
        suffixed_json_path(policy.words_base, request_id),
        policy.wav_options,
        &status,
        binary_out);
}

}  // namespace minitts::app
