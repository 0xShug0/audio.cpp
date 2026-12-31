#include "workflow.h"

#include "file_sink.h"
#include "../cli/args.h"
#include "../cli/request.h"

#include "engine/framework/audio/activity.h"
#include "engine/framework/audio/mixing.h"
#include "engine/framework/audio/output.h"
#include "engine/framework/audio/wav_reader.h"
#include "engine/framework/io/json.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/text/subtitle.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <process.h>
#include <windows.h>
#elif !defined(__EMSCRIPTEN__)
#include <spawn.h>
#include <sys/wait.h>
extern char ** environ;
#endif

namespace minitts::app {
namespace {

std::ostream & workflow_status_out(const WorkflowContext & context) {
    return (context.options.final_audio_out.has_value() &&
            is_stdout_output_target(*context.options.final_audio_out))
        ? std::cerr
        : std::cout;
}

void finish_workflow_output(std::ofstream & out, const std::filesystem::path & path) {
    out.close();
    if (!out) {
        throw std::runtime_error("failed to write workflow output: " + path.string());
    }
}

std::string workflow_string(const engine::io::json::Value & object, const std::string & key) {
    const auto * value = object.find(key);
    if (value == nullptr || value->is_null()) {
        throw std::runtime_error("workflow object missing required string field: " + key);
    }
    return value->as_string();
}

std::istringstream workflow_buffer(const engine::io::json::Value & object, const std::string & key) {
    const auto str = workflow_string(object, key);
    return std::istringstream(str);
}

std::string workflow_string_or(
    const engine::io::json::Value & object,
    const std::string & key,
    std::string fallback) {
    const auto * value = object.find(key);
    return value == nullptr || value->is_null() ? std::move(fallback) : value->as_string();
}

bool workflow_has_field(const engine::io::json::Value & object, const std::string & key) {
    const auto * value = object.find(key);
    return value != nullptr && !value->is_null();
}

std::optional<std::string> workflow_optional_string(
    const engine::io::json::Value & object,
    const std::string & key) {
    const auto * value = object.find(key);
    if (value == nullptr || value->is_null()) {
        return std::nullopt;
    }
    return value->as_string();
}

std::optional<double> workflow_optional_number(
    const engine::io::json::Value & object,
    const std::string & key) {
    const auto * value = object.find(key);
    if (value == nullptr || value->is_null()) {
        return std::nullopt;
    }
    return value->as_number();
}

bool workflow_optional_bool(
    const engine::io::json::Value & object,
    const std::string & key,
    bool fallback) {
    const auto * value = object.find(key);
    if (value == nullptr || value->is_null()) {
        return fallback;
    }
    if (value->is_bool()) {
        return value->as_bool();
    }
    if (value->is_string()) {
        const std::string & text = value->as_string();
        if (text == "true") {
            return true;
        }
        if (text == "false") {
            return false;
        }
    }
    throw std::runtime_error("workflow field must be a bool: " + key);
}

std::string replace_all(std::string text, const std::string & from, const std::string & to) {
    if (from.empty()) {
        return text;
    }
    size_t pos = 0;
    while ((pos = text.find(from, pos)) != std::string::npos) {
        text.replace(pos, from.size(), to);
        pos += to.size();
    }
    return text;
}

std::string expand_value(std::string value, const WorkflowContext & context) {
    value = replace_all(value, "${out_dir}", context.output_dir.string());
    value = replace_all(value, "${workflow_dir}", context.workflow_dir.string());
    for (const auto & [key, item] : context.values) {
        value = replace_all(value, "${" + key + "}", item);
    }
    return value;
}

std::filesystem::path resolve_workflow_path(const std::string & value, const WorkflowContext & context) {
    std::filesystem::path path(expand_value(value, context));
    if (path.is_absolute()) {
        return path;
    }
    if (value.find("${out_dir}") != std::string::npos ||
        value.find("${workflow_dir}") != std::string::npos ||
        value.find("${") != std::string::npos) {
        throw std::runtime_error(
            "workflow path inputs expanded from placeholders must be absolute: " + value +
            " -> " + path.string());
    }
    return context.workflow_dir / path;
}

void load_workflow_inputs(
    const engine::io::json::Value & root,
    const WorkflowRunOptions & options,
    WorkflowContext & context) {
    const auto * inputs = root.find("inputs");
    if (inputs != nullptr && !inputs->is_null()) {
        if (!inputs->is_object()) {
            throw std::runtime_error("workflow inputs must be an object");
        }
        for (const auto & [key, value] : inputs->as_object()) {
            if (!value.is_string()) {
                throw std::runtime_error("workflow input default must be a string: " + key);
            }
            context.values[key] = value.as_string();
        }
    }
    for (const auto & [key, value] : options.workflow_inputs) {
        context.values[key] = value;
    }
    for (auto & [_, value] : context.values) {
        value = expand_value(value, context);
    }
}

std::string parse_foreach_source(const engine::io::json::Value & step) {
    std::string value = workflow_string(step, "foreach");
    if (value.size() >= 3 && value.front() == '$' && value[1] == '{' && value.back() == '}') {
        value = value.substr(2, value.size() - 3);
    }
    const std::string suffix = ".items";
    if (value.size() <= suffix.size() ||
        value.compare(value.size() - suffix.size(), suffix.size(), suffix) != 0) {
        throw std::runtime_error("workflow foreach must reference ${step_id.items}: " + value);
    }
    return value.substr(0, value.size() - suffix.size());
}

void run_foreach(const engine::io::json::Value & step, WorkflowContext & context,
                 const WorkflowHandler::Callback & run) {
    const auto id = workflow_string(step, "id");
    const std::string source_id = parse_foreach_source(step);
    if (source_id == id) {
        throw std::runtime_error("workflow foreach cannot reference the current step: " + id);
    }
    const auto source_it = context.batches.find(source_id);
    if (source_it == context.batches.end()) {
        throw std::runtime_error("workflow foreach source is not a batch: " + source_id);
    }
    const auto source_items = source_it->second;
    const auto base_values = context.values;
    std::vector<std::unordered_map<std::string, std::string>> output_items;
    output_items.reserve(source_items.size());
    for (const auto & item : source_items) {
        context.values = base_values;
        for (const auto & [key, value] : item) {
            context.values["item." + key] = value;
        }

        run(step, context);

        auto output_item = item;
        const std::string prefix = id + ".";
        for (const auto & [key, value] : context.values) {
            if (key.rfind(prefix, 0) == 0) {
                output_item[key.substr(prefix.size())] = value;
            }
        }
        output_items.push_back(std::move(output_item));
    }

    context.values = base_values;
    context.values[id + ".count"] = std::to_string(output_items.size());
    context.batches[id] = std::move(output_items);
    workflow_status_out(context) << "workflow_step=" << id << "\n";
    workflow_status_out(context) << "batch_items=" << context.values[id + ".count"] << "\n";
}

// Built-in step handlers. Register new step types in builtin_step_handlers below.
namespace handlers {

std::string safe_workflow_id(std::string value) {
    if (value.empty()) {
        throw std::runtime_error("workflow batch item id must not be empty");
    }
    for (char & ch : value) {
        const unsigned char uch = static_cast<unsigned char>(ch);
        if (std::isalnum(uch) == 0 && ch != '-' && ch != '_') {
            ch = '_';
        }
    }
    return value;
}

std::string lowercase_extension(const std::filesystem::path & path) {
    std::string ext = path.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    return ext;
}

bool is_wav_path(const std::filesystem::path & path) {
    return lowercase_extension(path) == ".wav";
}

std::string read_text_file(const std::filesystem::path & path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("failed to open workflow batch text file: " + path.string());
    }
    std::ostringstream raw;
    raw << input.rdbuf();
    return raw.str();
}

std::string normalize_text_as_paragraph(const std::string & text) {
    std::string normalized;
    bool in_space = false;
    for (unsigned char ch : text) {
        if (std::isspace(ch) != 0) {
            in_space = !normalized.empty();
            continue;
        }
        if (in_space) {
            normalized.push_back(' ');
            in_space = false;
        }
        normalized.push_back(static_cast<char>(ch));
    }
    return normalized;
}

std::string read_batch_text_payload(const std::filesystem::path & path) {
    const auto ext = lowercase_extension(path);
    if (ext == ".txt" || ext == ".md") {
        return normalize_text_as_paragraph(read_text_file(path));
    }
    if (ext == ".json") {
        const auto root = engine::io::json::parse_file(path);
        if (root.is_string()) {
            return normalize_text_as_paragraph(root.as_string());
        }
        if (root.is_object()) {
            if (const auto * input = root.find("input"); input != nullptr && input->is_string()) {
                return normalize_text_as_paragraph(input->as_string());
            }
            if (const auto * text = root.find("text"); text != nullptr && text->is_string()) {
                return normalize_text_as_paragraph(text->as_string());
            }
        }
        throw std::runtime_error("workflow batch JSON text file requires a string root, input, or text: " + path.string());
    }
    throw std::runtime_error("unsupported workflow batch text extension: " + ext);
}

bool is_text_batch_path(const std::filesystem::path & path) {
    const auto ext = lowercase_extension(path);
    return ext == ".txt" || ext == ".md" || ext == ".json";
}

void validate_unique_batch_ids(
    const std::vector<std::unordered_map<std::string, std::string>> & items,
    const std::string & step_id) {
    std::unordered_set<std::string> ids;
    for (const auto & item : items) {
        const auto it = item.find("id");
        if (it == item.end()) {
            throw std::runtime_error("workflow batch item missing id: " + step_id);
        }
        if (!ids.insert(it->second).second) {
            throw std::runtime_error("workflow batch item id collision in " + step_id + ": " + it->second);
        }
    }
}

void handle_batch_inputs(
    const engine::io::json::Value & step,
    WorkflowContext & context) {
    const std::string id = workflow_string(step, "id");
    if (workflow_has_field(step, "foreach")) {
        throw std::runtime_error("batch_inputs cannot use foreach: " + id);
    }
    const bool has_audio_dir = workflow_has_field(step, "audio_dir");
    const bool has_text_dir = workflow_has_field(step, "text_dir");
    if ((has_audio_dir ? 1 : 0) + (has_text_dir ? 1 : 0) != 1) {
        throw std::runtime_error("batch_inputs requires exactly one of audio_dir or text_dir: " + id);
    }

    std::vector<std::filesystem::path> paths;
    std::vector<std::unordered_map<std::string, std::string>> items;
    if (has_audio_dir) {
        const auto dir = resolve_workflow_path(workflow_string(step, "audio_dir"), context);
        if (!std::filesystem::is_directory(dir)) {
            throw std::runtime_error("batch_inputs audio_dir must be an existing directory: " + dir.string());
        }
        for (const auto & entry : std::filesystem::directory_iterator(dir)) {
            if (entry.is_regular_file() && is_wav_path(entry.path())) {
                paths.push_back(entry.path());
            }
        }
        std::sort(paths.begin(), paths.end());
        if (paths.empty()) {
            throw std::runtime_error("batch_inputs audio_dir contains no .wav files: " + dir.string());
        }
        items.reserve(paths.size());
        for (const auto & path : paths) {
            items.push_back({
                {"id", safe_workflow_id(path.stem().string())},
                {"audio_path", path.string()},
            });
        }
    } else {
        const auto dir = resolve_workflow_path(workflow_string(step, "text_dir"), context);
        if (!std::filesystem::is_directory(dir)) {
            throw std::runtime_error("batch_inputs text_dir must be an existing directory: " + dir.string());
        }
        for (const auto & entry : std::filesystem::directory_iterator(dir)) {
            if (entry.is_regular_file() && is_text_batch_path(entry.path())) {
                paths.push_back(entry.path());
            }
        }
        std::sort(paths.begin(), paths.end());
        if (paths.empty()) {
            throw std::runtime_error("batch_inputs text_dir contains no .txt, .md, or .json files: " + dir.string());
        }
        items.reserve(paths.size());
        for (const auto & path : paths) {
            items.push_back({{"id", safe_workflow_id(path.stem().string())}, {"text_path", path.string()}});
        }
        const auto load_text = [](WorkflowBatch & batch) {
            for (auto & item : batch) {
                const auto & path = item.at("text_path");
                auto text = read_batch_text_payload(path);
                if (text.empty()) {
                    throw std::runtime_error("batch_inputs text file contains no non-whitespace text: " + path);
                }
                item.emplace("text", std::move(text));
            }
        };
        if (context.batch_size && items.size() > context.batch_size) context.materialize[id] = load_text;
        else load_text(items);
    }

    validate_unique_batch_ids(items, id);
    context.values[id + ".count"] = std::to_string(items.size());
    context.batches[id] = std::move(items);
    workflow_status_out(context) << "workflow_step=" << id << "\n";
    workflow_status_out(context) << "batch_items=" << context.values[id + ".count"] << "\n";
}

std::string path_arg(const std::filesystem::path & path) {
    return path.string();
}

std::string format_process_args(const std::string & program, const std::vector<std::string> & args) {
    std::ostringstream out;
    out << program;
    for (const std::string & arg : args) {
        out << ' ' << arg;
    }
    return out.str();
}

int run_process(const std::string & program, const std::vector<std::string> & args) {
#if defined(_WIN32)
    std::vector<std::wstring> wide_args;
    wide_args.reserve(args.size() + 1);
    wide_args.push_back(std::filesystem::path(program).wstring());
    for (const std::string & arg : args) {
        wide_args.push_back(std::filesystem::path(arg).wstring());
    }

    std::vector<const wchar_t *> argv;
    argv.reserve(wide_args.size() + 1);
    for (const std::wstring & arg : wide_args) {
        argv.push_back(arg.c_str());
    }
    argv.push_back(nullptr);

    const intptr_t rc = _wspawnvp(_P_WAIT, wide_args.front().c_str(), argv.data());
    if (rc == -1) {
        throw std::runtime_error(
            "failed to launch process: " + format_process_args(program, args) + ": " + std::strerror(errno));
    }
    return static_cast<int>(rc);
#elif defined(__EMSCRIPTEN__)
    throw std::runtime_error("external processes are unavailable in the browser: " + format_process_args(program, args));
#else
    std::vector<char *> argv;
    argv.reserve(args.size() + 2);
    argv.push_back(const_cast<char *>(program.c_str()));
    for (const std::string & arg : args) {
        argv.push_back(const_cast<char *>(arg.c_str()));
    }
    argv.push_back(nullptr);

    pid_t pid = 0;
    const int spawn_rc = posix_spawnp(&pid, program.c_str(), nullptr, nullptr, argv.data(), environ);
    if (spawn_rc != 0) {
        throw std::runtime_error(
            "failed to launch process: " + format_process_args(program, args) + ": " + std::strerror(spawn_rc));
    }

    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) {
            throw std::runtime_error("failed waiting for process: " + program + ": " + std::strerror(errno));
        }
    }
    if (WIFEXITED(status)) {
        return WEXITSTATUS(status);
    }
    if (WIFSIGNALED(status)) {
        return 128 + WTERMSIG(status);
    }
    throw std::runtime_error("process exited unexpectedly: " + program);
#endif
}

void handle_convert_audio(
    const engine::io::json::Value & step,
    WorkflowContext & context) {
    const std::string id = workflow_string(step, "id");
    const auto input = resolve_workflow_path(workflow_string(step, "input"), context);
    const auto output = resolve_workflow_path(workflow_string(step, "output"), context);
    if (!output.parent_path().empty()) {
        std::filesystem::create_directories(output.parent_path());
    }
    const int sample_rate = static_cast<int>(workflow_optional_number(step, "sample_rate").value_or(48000.0));
    const int channels = static_cast<int>(workflow_optional_number(step, "channels").value_or(2.0));
    if (sample_rate <= 0 || channels <= 0) {
        throw std::runtime_error("convert_audio step requires positive sample_rate and channels");
    }

    std::vector<std::string> args{
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
    };
    if (const auto start = workflow_optional_number(step, "start_seconds")) {
        args.push_back("-ss");
        args.push_back(std::to_string(*start));
    }
    if (const auto duration = workflow_optional_number(step, "duration_seconds")) {
        if (!(*duration > 0.0)) {
            throw std::runtime_error("convert_audio duration_seconds must be positive");
        }
        args.push_back("-t");
        args.push_back(std::to_string(*duration));
    }
    args.push_back("-i");
    args.push_back(path_arg(input));
    args.push_back("-ac");
    args.push_back(std::to_string(channels));
    args.push_back("-ar");
    args.push_back(std::to_string(sample_rate));
    args.push_back(path_arg(output));

    const int rc = run_process(context.options.audio_converter, args);
    if (rc != 0) {
        throw std::runtime_error("convert_audio step failed: " + id);
    }
    context.values[id + ".audio_path"] = output.string();
    workflow_status_out(context) << "workflow_step=" << id << "\n";
    workflow_status_out(context) << "audio_path=" << output.string() << "\n";
}

void write_runtime_audio(
    const std::filesystem::path & path,
    const engine::runtime::AudioBuffer & audio) {
    if (!path.parent_path().empty()) {
        std::filesystem::create_directories(path.parent_path());
    }
    engine::audio::WavPcm16Sink().write(path, engine::audio::AudioBuffer{
        audio.sample_rate,
        audio.channels,
        audio.samples,
    });
}

engine::io::json::Value expanded_json(const engine::io::json::Value & value, const WorkflowContext & context) {
    if (value.is_string()) {
        return engine::io::json::Value::make_string(expand_value(value.as_string(), context));
    }
    if (value.is_array()) {
        engine::io::json::Value::Array out;
        for (const auto & item : value.as_array()) {
            out.push_back(expanded_json(item, context));
        }
        return engine::io::json::Value::make_array(std::move(out));
    }
    if (value.is_object()) {
        engine::io::json::Value::Object out;
        for (const auto & [key, item] : value.as_object()) {
            out.emplace(key, expanded_json(item, context));
        }
        return engine::io::json::Value::make_object(std::move(out));
    }
    return value;
}

std::unordered_map<std::string, std::string> merged_options(
    const std::unordered_map<std::string, std::string> & base,
    const engine::io::json::Value * value,
    const WorkflowContext & context) {
    auto out = base;
    if (value == nullptr || value->is_null()) {
        return out;
    }
    for (const auto & [key, child] : value->as_object()) {
        out[key] = expand_value(minitts::cli::json_option_string(child), context);
    }
    return out;
}

void record_result_paths(
    const std::string & id,
    const engine::runtime::TaskResult & result,
    const std::optional<std::filesystem::path> & audio_out,
    const std::optional<std::filesystem::path> & text_out,
    const std::optional<std::filesystem::path> & words_out,
    const std::filesystem::path & step_dir,
    WorkflowContext & context,
    bool write_files) {
    if (result.audio_output.has_value() && audio_out.has_value()) {
        context.values[id + ".audio_path"] = audio_out->string();
    }
    if (write_files) {
        for (const auto & output : result.named_audio_outputs) {
            const auto path = step_dir / (output.id + ".wav");
            context.values[id + "." + output.id + "_path"] = path.string();
        }
    }
    if (result.text_output.has_value()) {
        context.values[id + ".text"] = result.text_output->text;
    }
    if (text_out.has_value()) {
        context.values[id + ".text_path"] = text_out->string();
    }
    if (words_out.has_value()) {
        context.values[id + ".words_path"] = words_out->string();
    }
}

void write_text_result(
    const engine::runtime::TaskResult & result,
    const std::filesystem::path & path,
    const std::string & id,
    std::ostream & status_out) {
    if (!result.text_output.has_value()) {
        throw std::runtime_error("workflow model step requested text_out but produced no text: " + id);
    }
    if (!path.parent_path().empty()) {
        std::filesystem::create_directories(path.parent_path());
    }
    std::ofstream out(path);
    out << result.text_output->text << "\n";
    finish_workflow_output(out, path);
    status_out << "text_out=" << path.string() << "\n";
}

void write_words_result(
    const engine::runtime::TaskResult & result,
    const std::filesystem::path & path,
    const std::string & id,
    std::ostream & status_out) {
    if (result.word_timestamps.empty()) {
        throw std::runtime_error("workflow model step requested words_out but produced no word timestamps: " + id);
    }
    if (!path.parent_path().empty()) {
        std::filesystem::create_directories(path.parent_path());
    }
    std::ofstream out(path);
    out << word_timestamps_to_json(result.word_timestamps) << "\n";
    finish_workflow_output(out, path);
    status_out << "words_out=" << path.string() << "\n";
}

engine::core::BackendConfig parse_step_backend(
    const engine::io::json::Value & step,
    engine::core::BackendConfig fallback) {
    const auto backend = workflow_optional_string(step, "backend");
    const auto impl = workflow_optional_string(step, "backend_impl");
    const auto device = workflow_optional_number(step, "device");
    const auto device_name = workflow_optional_string(step, "device_name");
    if (device.has_value() && device_name.has_value()) {
        throw std::runtime_error("workflow step cannot specify both device and device_name");
    }
    if (backend.has_value()) {
        fallback.type = minitts::cli::parse_backend(*backend);
        fallback.impl.clear();
    }
    if (device_name.has_value()) {
        const std::optional<engine::core::BackendType> filter =
            backend.has_value() ? std::optional<engine::core::BackendType>(fallback.type) : std::nullopt;
        const auto resolved = engine::core::resolve_backend_device(*device_name, filter);
        if (resolved.type != fallback.type) {
            fallback.impl.clear();
        }
        fallback.type = resolved.type;
        fallback.device = resolved.device;
    } else if (device.has_value()) {
        fallback.device = static_cast<int>(*device);
    }
    if (impl.has_value()) {
        fallback.impl = *impl;
    }
    if (const auto threads = workflow_optional_number(step, "threads")) {
        fallback.threads = static_cast<int>(*threads);
    }
    if (fallback.threads <= 0) {
        throw std::runtime_error("workflow step threads must be positive");
    }
    return fallback;
}

void plan_model_session(const engine::io::json::Value & step, WorkflowContext & context) {
    const auto name = workflow_optional_string(step, "session_id");
    if (!name) return;
    if (name->empty() || name->find("${") != std::string::npos) {
        throw std::runtime_error("session_id requires a literal nonempty name on a model step");
    }
    auto & slot = context.sessions[*name];
    context.step_sessions.emplace(&step, &slot);
    if (slot.remaining_steps++ == 0) {
        if (!workflow_has_field(step, "model") || !workflow_has_field(step, "task")) {
            throw std::runtime_error("first use of session_id requires model and task: " + *name);
        }
        return;
    }
    for (const char * key : {"model", "family", "config", "weight", "task", "mode", "backend",
                             "backend_impl", "device", "device_name", "threads", "load_options", "session_options"}) {
        if (step.find(key)) {
            throw std::runtime_error("cannot override " + std::string(key) + " for session_id: " + *name);
        }
    }
}

void plan_model(const engine::io::json::Value & step, WorkflowContext & context) {
    plan_model_session(step, context);
    const auto * inputs = step.find("inputs");
    if (!inputs) return;
    for (const auto & [key, value] : inputs->as_object()) {
        const auto & ref = value.as_string();
        const auto field = ref.substr(ref.find('.') + 1);
        const bool audio = field == "audio" || (field.rfind("outputs.", 0) == 0 && field.size() > 8);
        if (!((key == "audio" || key == "voice_ref") && audio) &&
            !(key == "artifacts" && field == "artifacts")) {
            throw std::runtime_error("incompatible workflow input " + key + ": " + ref);
        }
        if (workflow_has_field(step.require("request"), key)) {
            throw std::runtime_error("duplicate workflow input: " + key);
        }
    }
}

void plan_format_subtitles(const engine::io::json::Value & step, WorkflowContext &) {
    const auto * inputs = step.find("inputs");
    if (!inputs) return;
    for (const auto & [key, value] : inputs->as_object()) {
        const auto & ref = value.as_string();
        if (key != "words" || ref.substr(ref.find('.') + 1) != "words" || workflow_has_field(step, key)) {
            throw std::runtime_error("invalid subtitle input: " + key);
        }
    }
}

engine::runtime::IOfflineVoiceTaskSession & acquire_session(
    const engine::io::json::Value & step,
    WorkflowContext & context,
    WorkflowSession & local,
    bool chunked) {
    const auto & options = context.options;
    const auto name = workflow_optional_string(step, "session_id");
    auto & slot = name ? context.sessions.at(*name) : local;
    if (slot.session) {
        return dynamic_cast<engine::runtime::IOfflineVoiceTaskSession &>(*slot.session);
    }
    const auto id = workflow_string(step, "id");
    engine::runtime::ModelLoadRequest load_request;
    load_request.model_path = resolve_workflow_path(workflow_string(step, "model"), context);
    load_request.model_spec_override = options.model_spec_override;
    if (const auto family = workflow_optional_string(step, "family")) {
        load_request.family_hint = *family;
    }
    if (!chunked) {
        if (const auto config = workflow_optional_string(step, "config")) {
            load_request.config_id = *config;
        }
        if (const auto weight = workflow_optional_string(step, "weight")) {
            load_request.weight_id = *weight;
        }
    }
    load_request.options = merged_options(options.load_options, step.find("load_options"), context);

    engine::runtime::SessionOptions session_options;
    session_options.backend = parse_step_backend(step, options.backend);
    session_options.options = merged_options(options.session_options, step.find("session_options"), context);

    const engine::runtime::TaskSpec task_spec{
        engine::runtime::parse_voice_task_kind(workflow_string(step, "task")),
        engine::runtime::parse_run_mode(workflow_string_or(step, "mode", "offline")),
    };
    if (task_spec.mode != engine::runtime::RunMode::Offline) {
        throw std::runtime_error((chunked ? "chunked_model steps require offline mode: " :
                                           "workflow model steps currently require offline mode: ") + id);
    }

    slot.model = context.registry.load(load_request);
    slot.session = slot.model->create_task_session(task_spec, session_options);
    auto * offline = dynamic_cast<engine::runtime::IOfflineVoiceTaskSession *>(slot.session.get());
    if (!offline) {
        throw std::runtime_error((chunked ? "chunked_model step does not support offline execution: " :
                                           "workflow model step does not support offline execution: ") + id);
    }
    return *offline;
}

void run_model_request(
    const engine::io::json::Value & step,
    const engine::io::json::Value & request_value,
    WorkflowContext & context,
    engine::runtime::IOfflineVoiceTaskSession & offline,
    std::filesystem::path step_dir,
    bool & prepared,
    bool & prepare_per_item) {
    const auto id = workflow_string(step, "id");
    auto request = minitts::cli::build_request_from_json(expanded_json(request_value, context), context.workflow_dir);
    if (const auto * inputs = step.find("inputs")) {
        for (const auto & [key, value] : inputs->as_object()) {
            const auto & ref = value.as_string();
            const auto dot = ref.find('.');
            const auto & result = context.outputs.at(ref.substr(0, dot)).result;
            const auto field = ref.substr(dot + 1);
            if (key == "artifacts") {
                if (result.artifact_output) request.input_artifacts.push_back(*result.artifact_output);
                request.input_artifacts.insert(request.input_artifacts.end(),
                    result.output_artifacts.begin(), result.output_artifacts.end());
                if (request.input_artifacts.empty()) throw std::runtime_error("missing workflow artifacts: " + ref);
                continue;
            }
            const engine::runtime::AudioBuffer * audio = nullptr;
            if (field == "audio") {
                if (result.audio_output) audio = &*result.audio_output;
            } else {
                for (const auto & output : result.named_audio_outputs) {
                    if (output.id == field.substr(8)) audio = &output.audio;
                }
            }
            if (!audio) throw std::runtime_error("missing workflow audio: " + ref);
            if (key == "audio") {
                request.audio_input = *audio;
            } else {
                if (!request.voice) request.voice.emplace();
                if (!request.voice->speaker) request.voice->speaker.emplace();
                request.voice->speaker->audio = *audio;
            }
        }
    }
    const auto text_out_value = workflow_optional_string(step, "text_out");
    const auto words_out_value = workflow_optional_string(step, "words_out");
    std::optional<std::filesystem::path> text_out;
    std::optional<std::filesystem::path> words_out;
    if (text_out_value.has_value()) {
        text_out = resolve_workflow_path(*text_out_value, context);
    }
    if (words_out_value.has_value()) {
        words_out = resolve_workflow_path(*words_out_value, context);
    }
    const auto retained = context.outputs.find(id);
    if (words_out || (retained != context.outputs.end() && retained->second.fields.count("words"))) {
        request.options["return_timestamps"] = "true";
    }
    prepare_per_item = engine::runtime::resolve_random_seed(request.options) || prepare_per_item;
    if (!prepared || prepare_per_item) {
        offline.prepare(engine::runtime::build_preparation_request(request));
        prepared = true;
    }
    auto result = offline.run(request);
    if (retained != context.outputs.end() && retained->second.fields.count("words") && result.word_timestamps.empty()) {
        throw std::runtime_error("workflow model step produced no requested word timestamps: " + id);
    }
    const bool write_files = retained == context.outputs.end() || workflow_has_field(step, "out_dir") ||
        workflow_has_field(step, "audio_out");
    if (const auto out_dir = workflow_optional_string(step, "out_dir")) {
        step_dir = resolve_workflow_path(*out_dir, context);
    }
    std::optional<std::filesystem::path> audio_out;
    if (write_files) {
        if (const auto audio = workflow_optional_string(step, "audio_out")) {
            audio_out = resolve_workflow_path(*audio, context);
        } else if (result.audio_output || result.named_audio_outputs.size() == 1) {
            audio_out = step_dir / (id + ".wav");
        }
        auto & status = workflow_status_out(context);
        emit_task_result(result, audio_out, step_dir, step_dir, std::nullopt, std::nullopt, std::nullopt, {}, &status);
    }
    if (text_out.has_value()) {
        write_text_result(result, *text_out, id, workflow_status_out(context));
    }
    if (words_out.has_value()) {
        write_words_result(result, *words_out, id, workflow_status_out(context));
    }
    record_result_paths(id, result, audio_out, text_out, words_out, step_dir, context, write_files);

    if (retained != context.outputs.end()) retained->second.result = std::move(result);
}

std::vector<engine::runtime::WordTimestamp> read_word_timestamps_json(const std::filesystem::path & path) {
    const auto root = engine::io::json::parse_file(path);
    if (!root.is_array()) {
        throw std::runtime_error("word timestamp input must be a JSON array: " + path.string());
    }
    std::vector<engine::runtime::WordTimestamp> words;
    for (const auto & item : root.as_array()) {
        engine::runtime::WordTimestamp word;
        word.span.start_sample = engine::io::json::require_i64(item, "start_sample");
        word.span.end_sample = engine::io::json::require_i64(item, "end_sample");
        word.word = engine::io::json::require_string(item, "word");
        const auto * confidence = item.find("confidence");
        if (confidence != nullptr && !confidence->is_null()) {
            word.confidence = confidence->as_f32();
        }
        words.push_back(std::move(word));
    }
    return words;
}

void handle_format_subtitles(
    const engine::io::json::Value & step,
    WorkflowContext & context) {
    const std::string id = workflow_string(step, "id");
    const std::string format = workflow_string(step, "format");
    if (format != "srt") {
        throw std::runtime_error("format_subtitles currently supports only format=srt: " + id);
    }
    const auto * inputs = step.find("inputs");
    const auto * words_ref = inputs ? inputs->find("words") : nullptr;
    const auto output = resolve_workflow_path(workflow_string(step, "output"), context);
    const auto sample_rate_value = workflow_optional_number(step, "sample_rate");
    if (!sample_rate_value.has_value()) {
        throw std::runtime_error("format_subtitles requires sample_rate: " + id);
    }
    const int sample_rate = static_cast<int>(*sample_rate_value);
    engine::text::SubtitleFormatOptions format_options;
    format_options.sample_rate = sample_rate;
    format_options.max_chars_per_line =
        static_cast<int>(workflow_optional_number(step, "max_chars_per_line").value_or(42.0));
    format_options.max_lines =
        static_cast<int>(workflow_optional_number(step, "max_lines").value_or(2.0));
    format_options.max_block_seconds = workflow_optional_number(step, "max_block_seconds").value_or(6.0);
    format_options.max_gap_seconds = workflow_optional_number(step, "max_gap_seconds").value_or(1.0);

    std::string srt;
    if (words_ref) {
        const auto & ref = words_ref->as_string();
        const auto & result = context.outputs.at(ref.substr(0, ref.find('.'))).result;
        srt = engine::text::format_srt(result.word_timestamps, format_options);
    } else {
        const auto path = resolve_workflow_path(workflow_string(step, "words"), context);
        srt = engine::text::format_srt(read_word_timestamps_json(path), format_options);
    }
    if (!output.parent_path().empty()) {
        std::filesystem::create_directories(output.parent_path());
    }
    std::ofstream out(output);
    out << srt;
    finish_workflow_output(out, output);
    context.values[id + ".srt_path"] = output.string();
    workflow_status_out(context) << "workflow_step=" << id << "\n";
    workflow_status_out(context) << "srt_out=" << output.string() << "\n";
}

void plan_chunked_model(const engine::io::json::Value & step, WorkflowContext & context) {
    plan_model_session(step, context);
    const auto name = workflow_optional_string(step, "session_id");
    if (name && context.sessions.at(*name).remaining_steps == 1 && workflow_has_field(step, "foreach")) {
        throw std::runtime_error("declare session_id before a chunked_model foreach: " + *name);
    }
}

void handle_chunked_model(
    const engine::io::json::Value & step,
    WorkflowContext & context) {
    const std::string id = workflow_string(step, "id");
    const auto request_value = step.find("request");
    if (request_value == nullptr || request_value->is_null()) {
        throw std::runtime_error("chunked_model step requires request object: " + id);
    }
    const std::string audio_key = workflow_string_or(step, "audio_key", "audio");
    engine::audio::WavData input_wav;
    if (workflow_has_field(*request_value, "audio_data")) {
        auto input_audio_data = workflow_buffer(*request_value, "audio_data");
        input_wav = engine::audio::read_wav_f32(input_audio_data);
    } else {
        const auto input_audio_path = resolve_workflow_path(workflow_string(*request_value, audio_key), context);
        input_wav = engine::audio::read_wav_f32(input_audio_path);
    }
    if (input_wav.channels <= 0 || input_wav.sample_rate <= 0 || input_wav.samples.empty()) {
        throw std::runtime_error("chunked_model input audio is invalid: " + id);
    }
    const int64_t total_frames = static_cast<int64_t>(input_wav.samples.size() / static_cast<size_t>(input_wav.channels));
    const double chunk_seconds = workflow_optional_number(step, "chunk_seconds").value_or(30.0);
    const double overlap_seconds = workflow_optional_number(step, "overlap_seconds").value_or(0.0);
    if (!(chunk_seconds > 0.0) || overlap_seconds != 0.0) {
        throw std::runtime_error("chunked_model requires chunk_seconds > 0 and overlap_seconds == 0");
    }
    const int64_t chunk_frames = static_cast<int64_t>(chunk_seconds * static_cast<double>(input_wav.sample_rate));
    const int64_t step_frames = chunk_frames;
    if (chunk_frames <= 0 || step_frames <= 0) {
        throw std::runtime_error("chunked_model computed invalid chunk frame count");
    }
    std::optional<engine::audio::WavData> timing_wav;
    if (const auto timing_audio = workflow_optional_string(step, "timing_audio")) {
        timing_wav = engine::audio::read_wav_f32(resolve_workflow_path(*timing_audio, context));
        if (timing_wav->sample_rate != input_wav.sample_rate || timing_wav->channels != input_wav.channels) {
            throw std::runtime_error("chunked_model timing_audio must match the source sample rate and channel count");
        }
        const int64_t timing_frames =
            static_cast<int64_t>(timing_wav->samples.size() / static_cast<size_t>(timing_wav->channels));
        if (timing_frames < total_frames) {
            throw std::runtime_error("chunked_model timing_audio is shorter than the source audio");
        }
    }
    const bool use_timing_repaint_window = workflow_optional_bool(step, "set_repaint_window_from_timing", false);
    if (use_timing_repaint_window && !timing_wav.has_value()) {
        throw std::runtime_error("chunked_model set_repaint_window_from_timing requires timing_audio");
    }
    const float timing_threshold_dbfs =
        static_cast<float>(workflow_optional_number(step, "timing_threshold_dbfs").value_or(-40.0));
    const double timing_window_seconds = workflow_optional_number(step, "timing_window_seconds").value_or(0.1);
    const double timing_margin_seconds = workflow_optional_number(step, "timing_margin_seconds").value_or(0.25);

    WorkflowSession local;
    auto & offline = acquire_session(step, context, local, true);
    const auto step_dir = context.output_dir / id;
    const auto chunk_dir = step_dir / "chunks";
    std::filesystem::create_directories(chunk_dir);
    engine::runtime::AudioBuffer merged;
    std::vector<std::string> text_chunks;
    std::string text_language;
    int64_t chunk_index = 0;
    for (int64_t start = 0; start < total_frames; start += step_frames) {
        const int64_t frames = std::min(chunk_frames, total_frames - start);
        if (frames <= 0) {
            break;
        }
        engine::runtime::AudioBuffer chunk_audio;
        chunk_audio.sample_rate = input_wav.sample_rate;
        chunk_audio.channels = input_wav.channels;
        chunk_audio.samples.resize(static_cast<size_t>(frames * input_wav.channels), 0.0F);
        const auto copy_begin = input_wav.samples.begin() + static_cast<std::ptrdiff_t>(start * input_wav.channels);
        const auto copy_end = copy_begin + static_cast<std::ptrdiff_t>(frames * input_wav.channels);
        std::copy(copy_begin, copy_end, chunk_audio.samples.begin());
        const auto chunk_path = chunk_dir / ("chunk_" + std::to_string(chunk_index) + ".wav");
        write_runtime_audio(chunk_path, chunk_audio);

        auto request_object = expanded_json(*request_value, context).as_object();
        request_object[audio_key] = engine::io::json::Value::make_string(chunk_path.string());
        request_object["duration_seconds"] =
            engine::io::json::Value::make_number(static_cast<double>(frames) / static_cast<double>(input_wav.sample_rate));
        if (use_timing_repaint_window) {
            const auto active = engine::audio::find_interleaved_audio_activity_region(
                timing_wav->samples,
                timing_wav->channels,
                timing_wav->sample_rate,
                start,
                frames,
                timing_threshold_dbfs,
                timing_window_seconds,
                timing_margin_seconds);
            const double start_seconds = active.has_activity
                ? static_cast<double>(active.start_frame - start) / static_cast<double>(input_wav.sample_rate)
                : static_cast<double>(frames) / static_cast<double>(input_wav.sample_rate);
            const double end_seconds = active.has_activity
                ? static_cast<double>(active.end_frame - start) / static_cast<double>(input_wav.sample_rate)
                : static_cast<double>(frames) / static_cast<double>(input_wav.sample_rate);
            request_object["repaint_start"] = engine::io::json::Value::make_number(start_seconds);
            request_object["repaint_end"] = engine::io::json::Value::make_number(end_seconds);
        } else if (workflow_optional_bool(step, "set_repaint_window", false)) {
            request_object["repaint_start"] = engine::io::json::Value::make_number(0.0);
            request_object["repaint_end"] = request_object["duration_seconds"];
        }
        auto request = minitts::cli::build_request_from_json(
            engine::io::json::Value::make_object(std::move(request_object)),
            context.workflow_dir);
        const bool random_seed = engine::runtime::resolve_random_seed(request.options);
        if (chunk_index == 0 || random_seed) {
            offline.prepare(engine::runtime::build_preparation_request(request));
        }
        auto result = offline.run(request);
        if (result.text_output.has_value()) {
            text_chunks.push_back(result.text_output->text);
            if (text_language.empty()) {
                text_language = result.text_output->language;
            }
        }
        if (result.audio_output.has_value()) {
            const auto & audio = *result.audio_output;
            if (merged.sample_rate == 0) {
                merged.sample_rate = audio.sample_rate;
                merged.channels = audio.channels;
            }
            if (merged.sample_rate != audio.sample_rate || merged.channels != audio.channels) {
                throw std::runtime_error("chunked_model output sample rate/channel count changed across chunks: " + id);
            }
            merged.samples.insert(merged.samples.end(), audio.samples.begin(), audio.samples.end());
        }
        ++chunk_index;
    }
    if (merged.samples.empty() && text_chunks.empty()) {
        throw std::runtime_error("chunked_model produced no audio or text: " + id);
    }
    if (!merged.samples.empty()) {
        const auto * audio_out_value = step.find("audio_out");
        if (audio_out_value == nullptr || audio_out_value->is_null()) {
            throw std::runtime_error("chunked_model audio output requires audio_out: " + id);
        }
        const auto audio_out = resolve_workflow_path(audio_out_value->as_string(), context);
        write_runtime_audio(audio_out, merged);
        context.values[id + ".audio_path"] = audio_out.string();
        workflow_status_out(context) << "audio_out=" << audio_out.string() << "\n";
    }
    if (!text_chunks.empty()) {
        std::ostringstream joined;
        for (size_t index = 0; index < text_chunks.size(); ++index) {
            if (index != 0) {
                joined << ' ';
            }
            joined << text_chunks[index];
        }
        const std::string text = joined.str();
        context.values[id + ".text"] = text;
        if (!text_language.empty()) {
            context.values[id + ".language"] = text_language;
        }
        const auto text_out_option = workflow_optional_string(step, "text_out");
        const auto text_out = text_out_option.has_value()
            ? resolve_workflow_path(*text_out_option, context)
            : step_dir / (id + ".txt");
        if (!text_out.parent_path().empty()) {
            std::filesystem::create_directories(text_out.parent_path());
        }
        std::ofstream out(text_out);
        out << text << "\n";
        finish_workflow_output(out, text_out);
        context.values[id + ".text_path"] = text_out.string();
        workflow_status_out(context) << "text_out=" << text_out.string() << "\n";
    }
    workflow_status_out(context) << "workflow_step=" << id << "\n";
}

void handle_mix_audio(
    const engine::io::json::Value & step,
    WorkflowContext & context) {
    const std::string id = workflow_string(step, "id");
    const auto * inputs_value = step.find("inputs");
    if (inputs_value == nullptr || !inputs_value->is_array()) {
        throw std::runtime_error("mix_audio step requires inputs array: " + id);
    }
    std::vector<engine::audio::AudioMixInput> inputs;
    for (const auto & item : inputs_value->as_array()) {
        engine::audio::AudioMixInput input;
        input.audio = engine::audio::read_wav_f32(resolve_workflow_path(workflow_string(item, "path"), context));
        input.gain = static_cast<float>(workflow_optional_number(item, "gain").value_or(1.0));
        if (const auto activity_ref = workflow_optional_string(item, "activity_ref")) {
            input.activity_reference = engine::audio::read_wav_f32(resolve_workflow_path(*activity_ref, context));
            input.activity_threshold_dbfs =
                static_cast<float>(workflow_optional_number(item, "activity_threshold_dbfs").value_or(-40.0));
            input.activity_window_seconds = workflow_optional_number(item, "activity_window_seconds").value_or(0.1);
            input.activity_margin_seconds = workflow_optional_number(item, "activity_margin_seconds").value_or(0.35);
            input.activity_fade_seconds = workflow_optional_number(item, "activity_fade_seconds").value_or(0.03);
        }
        inputs.push_back(std::move(input));
    }
    const bool normalize = workflow_optional_bool(step, "normalize_peak", true);
    const auto mixed = engine::audio::mix_audio_to_reference_shape(inputs, normalize);
    const auto output = resolve_workflow_path(workflow_string(step, "output"), context);
    if (!output.parent_path().empty()) {
        std::filesystem::create_directories(output.parent_path());
    }
    engine::audio::WavPcm16Sink().write(output, engine::audio::AudioBuffer{
        mixed.sample_rate,
        mixed.channels,
        mixed.samples,
    });
    context.values[id + ".audio_path"] = output.string();
    workflow_status_out(context) << "workflow_step=" << id << "\n";
    workflow_status_out(context) << "audio_path=" << output.string() << "\n";
}

void handle_model(
    const engine::io::json::Value & step,
    WorkflowContext & context) {
    const std::string id = workflow_string(step, "id");
    const auto request_value = step.find("request");
    if (request_value == nullptr || request_value->is_null()) {
        throw std::runtime_error("model step requires request object: " + id);
    }

    struct State {
        WorkflowSession local;
        bool prepared = false;
        bool prepare_per_item = false;
    };
    State local;
    auto & state = context.slice_state(local);
    auto & offline = acquire_session(step, context, state.local, false);
    const bool batch = workflow_has_field(step, "foreach");
    const auto run = [&](const auto &, WorkflowContext & current) {
        auto dir = current.output_dir / id;
        if (batch) dir /= current.values.at("item.id");
        run_model_request(step, *request_value, current, offline, dir, state.prepared, state.prepare_per_item);
        workflow_status_out(current) << "workflow_step=" << id << "\n";
    };
    if (batch) run_foreach(step, context, run);
    else run(step, context);
}

void finish_model_session(const engine::io::json::Value & step, WorkflowContext & context) {
    if (const auto name = workflow_optional_string(step, "session_id")) {
        if (--context.sessions.at(*name).remaining_steps == 0) context.sessions.erase(*name);
    }
}

void handle_speaker_verification(const engine::io::json::Value & step, WorkflowContext & context) {
    const auto source = parse_foreach_source(step);
    const auto batch = context.batches.find(source);
    if (source == workflow_string(step, "id") || batch == context.batches.end()) {
        throw std::runtime_error("speaker_verification requires a previous audio batch: " + source);
    }
    namespace json = engine::io::json;
    using Value = json::Value;
    const auto id = workflow_string(step, "id");
    const auto reference = resolve_workflow_path(workflow_string(step, "reference"), context);
    const auto & cutoff = step.require("threshold");
    double threshold;
    if (cutoff.is_string()) {
        const auto value = expand_value(cutoff.as_string(), context);
        if (value.empty()) throw std::runtime_error("speaker_verification requires a threshold");
        threshold = json::parse(value).as_number();
    } else {
        threshold = cutoff.as_number();
    }
    if (!std::isfinite(threshold) || threshold < -1 || threshold > 1) {
        throw std::runtime_error("speaker_verification threshold must be between -1 and 1");
    }

    struct State {
        WorkflowSession local;
        std::vector<float> enrolled;
        Value::Array scores;
    };
    State local;
    auto & state = context.slice_state(local);
    auto & session = acquire_session(step, context, state.local, false);
    const auto embed = [&](const std::filesystem::path & path) {
        engine::runtime::TaskRequest request;
        auto wav = engine::audio::read_wav_f32(path);
        // Score only the first 30 seconds. Keep the original file for downstream steps.
        const uint64_t limit = uint64_t{30} * wav.sample_rate * wav.channels;
        if (wav.samples.size() > limit) wav.samples.resize(static_cast<size_t>(limit));
        request.audio_input = engine::runtime::AudioBuffer{wav.sample_rate, wav.channels, std::move(wav.samples)};
        session.prepare(engine::runtime::build_preparation_request(request));
        const auto result = session.run(request);
        const auto & artifacts = result.output_artifacts;
        if (artifacts.size() != 1 || artifacts.front().kind != engine::runtime::ArtifactKind::SpeakerEmbedding ||
            artifacts.front().meta.at("normalization") != "l2") {
            throw std::runtime_error("speaker_verification requires one L2-normalized speaker embedding");
        }
        const auto & bytes = artifacts.front().payload;
        if (bytes.empty() || bytes.size() % sizeof(float) != 0) {
            throw std::runtime_error("invalid speaker embedding for " + path.string());
        }
        std::vector<float> embedding(bytes.size() / sizeof(float));
        std::memcpy(embedding.data(), bytes.data(), bytes.size());
        return embedding;
    };

    auto & enrolled = state.enrolled;
    if (enrolled.empty()) enrolled = embed(reference);
    // Account for float32 rounding even when comparing a clip with itself at threshold 1.
    double reference_norm2 = 0;
    for (float v : enrolled) reference_norm2 += double(v) * v;
    auto & scores = state.scores;
    WorkflowBatch accepted;
    for (const auto & item : batch->second) {
        if (!item.count("audio_path")) throw std::runtime_error("missing audio_path for " + item.at("id"));
        const std::filesystem::path path = item.at("audio_path");
        const auto candidate = embed(path);
        if (candidate.size() != enrolled.size()) throw std::runtime_error("speaker embedding dimension mismatch");
        double dot = 0, norm2 = 0;
        for (size_t i = 0; i < enrolled.size(); ++i) {
            dot += double(enrolled[i]) * candidate[i];
            norm2 += double(candidate[i]) * candidate[i];
        }
        double score = dot / std::sqrt(reference_norm2 * norm2);
        if (!std::isfinite(score)) throw std::runtime_error("non-finite speaker similarity for " + path.string());
        score = std::clamp(score, -1.0, 1.0);
        scores.push_back(Value::make_object({
            {"id", Value::make_string(item.at("id"))},
            {"audio_path", Value::make_string(path.string())},
            {"similarity", Value::make_number(score)},
            {"accepted", Value::make_bool(score >= threshold)},
        }));
        if (score >= threshold) {
            accepted.push_back(item);
            accepted.back()["similarity"] = json::stringify_number(score);
        }
    }
    context.values[id + ".count"] = std::to_string(accepted.size());
    workflow_status_out(context) << "workflow_step=" << id << "\nbatch_items=" << accepted.size() << "\n";
    context.batches[id] = std::move(accepted);
    if (!context.last_slice) return;
    const auto report = context.output_dir / (safe_workflow_id(id) + "_scores.json");
    std::ofstream out(report);
    out << json::stringify(Value::make_object({
        {"family", Value::make_string(session.family())},
        {"reference", Value::make_string(reference.string())},
        {"threshold", Value::make_number(threshold)},
        {"items", Value::make_array(std::move(scores))},
    })) << '\n';
    out.close();
    if (!out) throw std::runtime_error("failed to write speaker scores: " + report.string());
    context.values[id + ".report_path"] = report.string();
}

// Register a new step with {"name", {handle_name}}. Only run is required.
// Field order matches WorkflowHandler in workflow.h.
// {type, {run, plan, produces_result, handles_foreach, finish, supports_slices}}
const std::pair<const char *, WorkflowHandler> builtin_step_handlers[] = {
    {"batch_inputs",     {handle_batch_inputs, {}, false, true}},
    {"convert_audio",    {handle_convert_audio}},
    {"model",            {handle_model, plan_model, true, true, finish_model_session, true}},
    {"format_subtitles", {handle_format_subtitles, plan_format_subtitles}},
    {"chunked_model",    {handle_chunked_model, plan_chunked_model, false, false, finish_model_session}},
    {"mix_audio",        {handle_mix_audio}},
    {"speaker_verification", {handle_speaker_verification, plan_model_session, false, true, finish_model_session, true}},
};

}  // namespace handlers

// Workflow core. Plan dependencies and dispatch steps without interpreting handler parameters.
struct PlannedStep {
    const engine::io::json::Value & step;
    const WorkflowHandler & handler;
    std::vector<std::string> sources;
};

std::vector<PlannedStep> plan_workflow(const engine::io::json::Value & steps,
                                       const WorkflowHandlers & handlers, WorkflowContext & context) {
    std::vector<PlannedStep> plan;
    std::unordered_set<std::string> producers;
    std::unordered_map<std::string, size_t> id_counts;
    for (const auto & step : steps.as_array()) {
        const auto type = workflow_string(step, "type");
        const auto id = workflow_string(step, "id");
        ++id_counts[id];
        const auto it = handlers.find(type);
        if (it == handlers.end()) throw std::runtime_error("unsupported workflow step type: " + type);
        const auto & handler = it->second;
        plan.push_back({step, handler, {}});
        // Object inputs are typed links. Other forms belong to the handler.
        const auto * inputs = step.find("inputs");
        if (inputs && inputs->is_object()) {
            for (const auto & entry : inputs->as_object()) {
                const auto & ref = entry.second.as_string();
                const auto dot = ref.find('.');
                const auto source = ref.substr(0, dot);
                if (dot == std::string::npos || dot + 1 == ref.size() || !producers.count(source)) {
                    throw std::runtime_error("workflow input requires a previous single result: " + ref);
                }
                auto & output = context.outputs[source];
                ++output.remaining_inputs;
                output.fields.insert(ref.substr(dot + 1));
                plan.back().sources.push_back(source);
            }
        }
        if (handler.plan) handler.plan(step, context);
        if (handler.produces_result && !workflow_has_field(step, "foreach")) producers.insert(id);
    }
    // Legacy file-based steps can reuse IDs. Only typed links require a unique producer.
    for (const auto & entry : context.outputs) {
        if (id_counts.at(entry.first) != 1) {
            throw std::runtime_error("ambiguous workflow input source: " + entry.first);
        }
    }
    return plan;
}

bool references_step(const engine::io::json::Value & value, const std::vector<std::string> & ids) {
    if (value.is_string()) {
        const auto & text = value.as_string();
        for (const auto & id : ids) {
            if (text.find("${" + id + ".") != std::string::npos) return true;
        }
    } else if (value.is_array()) {
        for (const auto & child : value.as_array()) if (references_step(child, ids)) return true;
    } else if (value.is_object()) {
        for (const auto & entry : value.as_object()) if (references_step(entry.second, ids)) return true;
    }
    return false;
}

void run_plan(const std::vector<PlannedStep> & plan, WorkflowContext & context) {
    const auto batch_size = context.batch_size;
    const auto execute = [&](const PlannedStep & entry) {
        const auto & handler = entry.handler;
        if (!handler.handles_foreach && workflow_has_field(entry.step, "foreach")) {
            run_foreach(entry.step, context, handler.run);
        } else {
            handler.run(entry.step, context);
        }
    };
    // Only fuse adjacent foreach steps linked by their immediate predecessor.
    // Retain complete batches only for consumers outside the current chain.
    std::unordered_map<std::string, size_t> last_use;
    if (batch_size) {
        for (size_t i = 0; i < plan.size(); ++i) {
            if (workflow_has_field(plan[i].step, "foreach")) last_use[parse_foreach_source(plan[i].step)] = i;
        }
    }
    for (size_t begin = 0; begin < plan.size();) {
        size_t end = begin;
        std::string source;
        std::vector<std::string> ids;
        std::unordered_set<const WorkflowSession *> sessions;
        while (batch_size && end < plan.size()) {
            const auto & entry = plan[end];
            if (!workflow_has_field(entry.step, "foreach") ||
                (entry.handler.handles_foreach && !entry.handler.supports_slices)) break;
            // Do not interleave steps that prepare the same session with different requests.
            const auto slot = context.step_sessions.find(&entry.step);
            if (slot != context.step_sessions.end() && !sessions.insert(slot->second).second) break;
            const auto input = parse_foreach_source(entry.step);
            if (end == begin) source = input;
            else {
                if (input != ids.back()) break;
                // A scalar reference (count, report path, etc.) needs the completed producer.
                bool needs_complete = false;
                for (const auto & [key, value] : entry.step.as_object()) {
                    if (key != "foreach" && references_step(value, ids)) {
                        needs_complete = true;
                        break;
                    }
                }
                if (needs_complete) break;
            }
            const auto id = workflow_string(entry.step, "id");
            if (id == source || std::find(ids.begin(), ids.end(), id) != ids.end()) break;
            ids.push_back(id);
            ++end;
        }
        if (ids.empty() || !context.batches.count(source) || context.batches.at(source).size() <= batch_size) {
            end = begin + 1;
            if (batch_size && workflow_has_field(plan[begin].step, "foreach")) {
                const auto key = parse_foreach_source(plan[begin].step);
                if (auto load = context.materialize.find(key); load != context.materialize.end()) {
                    load->second(context.batches.at(key));
                    context.materialize.erase(load);
                }
            }
            execute(plan[begin]);
        } else {
            auto input = std::move(context.batches.at(source));
            const bool keep_input = last_use.at(source) >= end;
            const auto load = context.materialize.find(source);
            std::vector<std::shared_ptr<void>> states(ids.size());
            std::vector<WorkflowBatch> retained(ids.size());
            std::vector<size_t> counts(ids.size());
            for (size_t offset = 0; offset < input.size(); offset += batch_size) {
                const auto stop = std::min(input.size(), offset + batch_size);
                context.last_slice = stop == input.size();
                auto & slice = context.batches[source];
                if (keep_input) slice.assign(input.begin() + offset, input.begin() + stop);
                else slice.assign(std::make_move_iterator(input.begin() + offset), std::make_move_iterator(input.begin() + stop));
                if (load != context.materialize.end()) load->second(slice);
                for (size_t j = 0; j < ids.size(); ++j) {
                    context.batch_state = std::move(states[j]);
                    execute(plan[begin + j]);
                    states[j] = std::move(context.batch_state);
                    if (j) context.batches.erase(ids[j - 1]);
                    else slice.clear();
                    auto & batch = context.batches.at(ids[j]);
                    counts[j] += batch.size();
                    if (last_use[ids[j]] >= end) {
                        retained[j].insert(retained[j].end(), batch.begin(), batch.end());
                    }
                }
                context.batches.erase(ids.back());
                // A slice count is a step result, never metadata for the next slice.
                if (!context.last_slice) {
                    for (const auto & id : ids) context.values.erase(id + ".count");
                }
            }
            if (keep_input) context.batches[source] = std::move(input);
            else {
                context.batches.erase(source);
                context.materialize.erase(source);
            }
            for (size_t j = 0; j < ids.size(); ++j) {
                context.values[ids[j] + ".count"] = std::to_string(counts[j]);
                if (last_use[ids[j]] >= end) context.batches[ids[j]] = std::move(retained[j]);
            }
        }
        for (; begin < end; ++begin) {
            const auto & entry = plan[begin];
            for (const auto & source_id : entry.sources) {
                if (--context.outputs.at(source_id).remaining_inputs == 0) context.outputs.erase(source_id);
            }
            if (entry.handler.finish) entry.handler.finish(entry.step, context);
        }
    }
}

void write_workflow_manifest(const WorkflowContext & context) {
    const auto path = context.output_dir / "workflow_manifest.json";
    std::filesystem::create_directories(context.output_dir);
    std::ofstream out(path);
    out << "{";
    bool first = true;
    for (const auto & [key, value] : context.values) {
        if (!first) {
            out << ",";
        }
        first = false;
        out << "\n  " << engine::io::json::stringify_string(key)
            << ": " << engine::io::json::stringify_string(value);
    }
    out << "\n}\n";
    finish_workflow_output(out, path);
    workflow_status_out(context) << "workflow_manifest_out=" << path.string() << "\n";
}

}  // namespace

void run_json_workflow(
    const engine::runtime::ModelRegistry & registry,
    const WorkflowRunOptions & options,
    const WorkflowHandlers & extra_handlers) {
    if (options.workflow_path.empty()) {
        throw std::runtime_error("workflow path is required");
    }
    if (options.output_dir.empty()) {
        throw std::runtime_error("workflow --out-dir is required");
    }
    const auto root = engine::io::json::parse_file(options.workflow_path);
    const auto * steps = root.find("steps");
    if (steps == nullptr || !steps->is_array()) {
        throw std::runtime_error("workflow JSON requires a steps array");
    }
    WorkflowContext context{
        registry,
        options,
        {},
        options.workflow_path.parent_path().empty()
            ? std::filesystem::current_path()
            : std::filesystem::absolute(options.workflow_path.parent_path()),
        std::filesystem::absolute(options.output_dir),
        {},
        {},
        {},
    };
    auto step_handlers = extra_handlers;
    for (const auto & [name, handler] : handlers::builtin_step_handlers) {
        if (!step_handlers.emplace(name, handler).second) {
            throw std::runtime_error(std::string("duplicate workflow handler: ") + name);
        }
    }
    for (const auto & [name, handler] : extra_handlers) {
        if (!handler.run) {
            throw std::runtime_error("invalid workflow handler: " + name);
        }
    }
    const double size = workflow_optional_number(root, "batch_size").value_or(0);
    if (!(size >= 0 && size <= std::numeric_limits<int>::max()) || std::floor(size) != size) {
        throw std::runtime_error("workflow batch_size must be a nonnegative integer");
    }
    context.batch_size = static_cast<size_t>(size);
    const auto plan = plan_workflow(*steps, step_handlers, context);
    load_workflow_inputs(root, options, context);
    std::filesystem::create_directories(context.output_dir);
    run_plan(plan, context);
    if (options.final_audio_out.has_value()) {
        const auto * final_key = root.find("final_audio");
        if (final_key == nullptr || final_key->is_null()) {
            throw std::runtime_error("--out with workflow requires final_audio in workflow JSON");
        }
        const auto src = resolve_workflow_path(final_key->as_string(), context);
        if (is_stdout_output_target(*options.final_audio_out)) {
            copy_file_to_stdout(src);
            workflow_status_out(context) << "audio_out=" << options.final_audio_out->string() << "\n";
        } else if (is_special_output_target(*options.final_audio_out)) {
            copy_file_to_special_target(src, *options.final_audio_out);
            workflow_status_out(context) << "audio_out=" << options.final_audio_out->string() << "\n";
        } else {
            if (!options.final_audio_out->parent_path().empty()) {
                std::filesystem::create_directories(options.final_audio_out->parent_path());
            }
            std::filesystem::copy_file(src, *options.final_audio_out, std::filesystem::copy_options::overwrite_existing);
            workflow_status_out(context) << "audio_out=" << options.final_audio_out->string() << "\n";
        }
    }
    write_workflow_manifest(context);
}

}  // namespace minitts::app
