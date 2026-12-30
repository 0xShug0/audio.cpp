#include "config.h"
#include "cors.h"

#include "../cli/args.h"
#include "../cli/request.h"

#include "engine/framework/io/json.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>

namespace minitts::server {

namespace {
engine::audio::AudioOutputOptions parse_audio_output(
    const engine::io::json::Value & object, engine::audio::AudioOutputOptions options) {
    options.output_gain_db = engine::io::json::optional_f32(object, "output_gain_db", options.output_gain_db);
    options.ceiling_dbfs = engine::io::json::optional_f32(object, "ceiling_dbfs", options.ceiling_dbfs);
    if (const auto * value = object.find("peak_policy"))
        options.peak_policy = engine::audio::parse_wav_peak_policy(value->as_string());
    options.validate();
    return options;
}
}  // namespace

// The request reader caps the artifact payloads of one request at the default
// body limit, so the two have to move together.
static_assert(minitts::cli::kMaxRequestArtifactBytes == kDefaultMaxRequestBodyBytes,
              "request artifact payload limit differs from the default request body limit");

namespace {

std::filesystem::path resolve_path(const std::filesystem::path & base, const std::filesystem::path & path) {
    return path.is_absolute() ? path : base / path;
}

std::unordered_map<std::string, std::string> options_from_object(const engine::io::json::Value * value) {
    return minitts::cli::json_options_map(value);
}

uint64_t parse_max_request_body_bytes(const engine::io::json::Value & value) {
    if (!value.is_number()) {
        throw std::runtime_error("server max_request_body_bytes must be a number");
    }
    const double parsed = value.as_number();
    constexpr double kMaxSafeJsonInteger = 9007199254740991.0;  // 2^53 - 1
    if (parsed < 0.0) {
        throw std::runtime_error("server max_request_body_bytes must be non-negative");
    }
    if (std::floor(parsed) != parsed) {
        throw std::runtime_error("server max_request_body_bytes must be an integer");
    }
    if (parsed > kMaxSafeJsonInteger) {
        throw std::runtime_error("server max_request_body_bytes must be <= 2^53 - 1");
    }
    return static_cast<uint64_t>(parsed);
}

ServerModelConfig::VoicePreset parse_voice_preset(
    const std::filesystem::path & base,
    const engine::io::json::Value & value,
    const std::string & context) {
    if (!value.is_object()) {
        throw std::runtime_error(context + " must be an object");
    }
    ServerModelConfig::VoicePreset preset;
    if (const auto * voice_id = value.find("voice_id")) {
        preset.voice_id = voice_id->as_string();
    }
    if (const auto * voice_ref = value.find("voice_ref")) {
        preset.voice_ref = resolve_path(base, voice_ref->as_string());
    }
    if (const auto * reference_text = value.find("reference_text")) {
        preset.reference_text = reference_text->as_string();
    }
    if (const auto * options = value.find("options")) {
        if (!options->is_object()) {
            throw std::runtime_error(context + " options must be an object");
        }
        preset.options = options_from_object(options);
    }
    if (!preset.voice_id.has_value() && !preset.voice_ref.has_value() && !preset.reference_text.has_value() &&
        preset.options.empty()) {
        throw std::runtime_error(context + " must set voice_id, voice_ref, reference_text, or options");
    }
    return preset;
}

// Every live-ingest bound uses 0 to mean "disabled", matching busy_timeout_ms, so
// only a negative value is malformed. Rejected at parse time rather than clamped:
// a negative deadline is a typo, and silently treating it as "no bound" would
// remove a guard the operator believed they had set.
//
// Read and validated by hand rather than through optional_i32/optional_i64, both
// of which are wrong here in two ways. They return the supplied fallback for a
// present-but-wrong-typed field, so `"max_body_bytes": "oops"` in a MODEL override
// would silently record the compiled default as a deliberate override and widen a
// stricter server policy. And optional_i32 narrows to int before anything checks
// the range, so on a 32-bit int a value of 4294967296 becomes 0 — which here means
// "disabled", quietly removing the bound the operator was trying to set.
double live_ingest_number(
    const engine::io::json::Value & value,
    const char * key,
    const std::string & context) {
    const auto * field = value.find(key);
    if (field == nullptr || !field->is_number()) {
        throw std::runtime_error(context + " " + key + " must be a number");
    }
    const double parsed = field->as_number();
    constexpr double kMaxSafeJsonInteger = 9007199254740991.0;  // 2^53 - 1
    if (std::floor(parsed) != parsed) {
        throw std::runtime_error(context + " " + key + " must be an integer");
    }
    if (parsed < 0.0) {
        throw std::runtime_error(context + " " + key + " must be >= 0 (0 disables the bound)");
    }
    if (parsed > kMaxSafeJsonInteger) {
        throw std::runtime_error(context + " " + key + " must be <= 2^53 - 1");
    }
    return parsed;
}

int live_ingest_ms(
    const engine::io::json::Value & value,
    const char * key,
    int fallback,
    const std::string & context) {
    if (value.find(key) == nullptr) {
        return fallback;
    }
    const double parsed = live_ingest_number(value, key, context);
    if (parsed > static_cast<double>(std::numeric_limits<int>::max())) {
        throw std::runtime_error(
            context + " " + key + " must be <= " + std::to_string(std::numeric_limits<int>::max()) + " ms");
    }
    return static_cast<int>(parsed);
}

size_t live_ingest_bytes(
    const engine::io::json::Value & value,
    const char * key,
    size_t fallback,
    const std::string & context) {
    if (value.find(key) == nullptr) {
        return fallback;
    }
    const double parsed = live_ingest_number(value, key, context);
    // Range-checked against size_t rather than cast blindly: on a 32-bit target a
    // legal-looking 4294967296 would otherwise truncate to 0 and disable the bound.
    if (parsed > static_cast<double>(std::numeric_limits<size_t>::max())) {
        throw std::runtime_error(context + " " + key + " is too large for this platform");
    }
    return static_cast<size_t>(parsed);
}

LiveIngestLimits parse_live_ingest_limits(
    const engine::io::json::Value & value,
    const LiveIngestLimits & fallback,
    const std::string & context) {
    if (!value.is_object()) {
        throw std::runtime_error(context + " must be an object");
    }
    LiveIngestLimits limits;
    limits.idle_timeout_ms = live_ingest_ms(value, "idle_timeout_ms", fallback.idle_timeout_ms, context);
    limits.total_timeout_ms = live_ingest_ms(value, "total_timeout_ms", fallback.total_timeout_ms, context);
    limits.max_body_bytes = live_ingest_bytes(value, "max_body_bytes", fallback.max_body_bytes, context);
    limits.max_chunk_bytes = live_ingest_bytes(value, "max_chunk_bytes", fallback.max_chunk_bytes, context);
    // The one bound that cannot be disabled. A chunk is materialized in memory
    // before it is served, so "unbounded" is not implementable — and a 0 here would
    // underflow the overflow guard in the chunk-size parser, re-admitting a declared
    // size of SIZE_MAX. Rejected rather than quietly substituted.
    if (limits.max_chunk_bytes == 0) {
        throw std::runtime_error(
            context + " max_chunk_bytes must be > 0: a chunk is held in memory, so it cannot be unbounded");
    }
    limits.send_timeout_ms = live_ingest_ms(value, "send_timeout_ms", fallback.send_timeout_ms, context);
    return limits;
}

LiveIngestOverrides parse_live_ingest_overrides(
    const engine::io::json::Value & value,
    const std::string & context) {
    if (!value.is_object()) {
        throw std::runtime_error(context + " must be an object");
    }
    // Parsed against the compiled-in defaults purely to reuse the validation; only
    // the keys actually present are recorded, so the rest still fall through to
    // whatever server policy is at the time the override is applied.
    const LiveIngestLimits defaults;
    const auto parsed = parse_live_ingest_limits(value, defaults, context);
    LiveIngestOverrides overrides;
    if (value.find("idle_timeout_ms") != nullptr) {
        overrides.idle_timeout_ms = parsed.idle_timeout_ms;
    }
    if (value.find("total_timeout_ms") != nullptr) {
        overrides.total_timeout_ms = parsed.total_timeout_ms;
    }
    if (value.find("max_body_bytes") != nullptr) {
        overrides.max_body_bytes = parsed.max_body_bytes;
    }
    if (value.find("max_chunk_bytes") != nullptr) {
        overrides.max_chunk_bytes = parsed.max_chunk_bytes;
    }
    if (value.find("send_timeout_ms") != nullptr) {
        overrides.send_timeout_ms = parsed.send_timeout_ms;
    }
    return overrides;
}

}  // namespace

LiveIngestLimits resolve_live_ingest_limits(
    const LiveIngestLimits & base,
    const LiveIngestOverrides & overrides) {
    LiveIngestLimits limits = base;
    if (overrides.idle_timeout_ms.has_value()) {
        limits.idle_timeout_ms = *overrides.idle_timeout_ms;
    }
    if (overrides.total_timeout_ms.has_value()) {
        limits.total_timeout_ms = *overrides.total_timeout_ms;
    }
    if (overrides.max_body_bytes.has_value()) {
        limits.max_body_bytes = *overrides.max_body_bytes;
    }
    if (overrides.max_chunk_bytes.has_value()) {
        limits.max_chunk_bytes = *overrides.max_chunk_bytes;
    }
    if (overrides.send_timeout_ms.has_value()) {
        limits.send_timeout_ms = *overrides.send_timeout_ms;
    }
    return limits;
}

engine::core::BackendType parse_server_backend(const std::string & value) {
    auto backend = minitts::cli::parse_backend(value);
    if (backend == engine::core::BackendType::BestAvailable) {
        throw std::runtime_error("unsupported server backend: " + value);
    }
    return backend;
}

ServerConfig parse_server_config(const std::filesystem::path & path, bool parallel_jobs) {
    const auto root = engine::io::json::parse_file(path);
    const auto base = path.parent_path();
    ServerConfig config;
    config.host = engine::io::json::optional_string(root, "host", config.host);
    config.port = engine::io::json::optional_i32(root, "port", config.port);
    if (const auto * value = root.find("cors_origins")) {
        if (value->is_string()) {
            config.cors_origins = value->as_string();
        } else if (value->is_array()) {
            std::string joined;
            for (size_t i = 0; i < value->as_array().size(); ++i) {
                const auto & item = value->as_array()[i];
                if (!item.is_string()) {
                    throw std::runtime_error("server cors_origins array entries must be strings");
                }
                const auto & origin = item.as_string();
                if (origin.find(',') != std::string::npos) {
                    throw std::runtime_error(
                        "server cors_origins array entry must not contain commas: " + origin);
                }
                if (i > 0) {
                    joined.push_back(',');
                }
                joined += origin;
            }
            config.cors_origins = std::move(joined);
        } else {
            throw std::runtime_error("server cors_origins must be a string or array of strings");
        }
    }
    (void) CorsOriginPolicy::parse(config.cors_origins);
    config.ui_enabled = engine::io::json::optional_bool(root, "ui", config.ui_enabled);
    config.ui_requested = engine::io::json::optional_bool(root, "ui", false);
    config.ui_management = engine::io::json::optional_bool(root, "ui_management", config.ui_management);
    if (const auto * value = root.find("models_root")) {
        if (!value->is_string() || value->as_string().empty()) {
            throw std::runtime_error("server models_root must be a non-empty string");
        }
        config.models_root = resolve_path(base, value->as_string());
    }
    config.audio_output = parse_audio_output(root, config.audio_output);
    config.backend_explicit = root.find("backend") != nullptr;
    config.backend = parse_server_backend(engine::io::json::optional_string(root, "backend", "cuda"));
    config.backend_impl = engine::io::json::optional_string(root, "backend_impl", "");
    const bool has_device = root.find("device") != nullptr;
    const auto * device_name = root.find("device_name");
    if (has_device && device_name != nullptr) {
        throw std::runtime_error("server config cannot specify both device and device_name");
    }
    if (device_name != nullptr) {
        if (!device_name->is_string()) {
            throw std::runtime_error("server device_name must be a string");
        }
        config.device_name = device_name->as_string();
    }
    config.device = engine::io::json::optional_i32(root, "device", config.device);
    config.threads = engine::io::json::optional_i32(root, "threads", config.threads);
    config.lazy_load = engine::io::json::optional_bool(root, "lazy_load", config.lazy_load);
    config.eager_load_thread = engine::io::json::optional_bool(root, "eager_load_thread", config.eager_load_thread);
    config.log_request_body = engine::io::json::optional_bool(root, "log_request_body", config.log_request_body);
    if (const auto * value = root.find("max_request_body_bytes")) {
        config.max_request_body_bytes = parse_max_request_body_bytes(*value);
    }
    config.busy_timeout_ms = engine::io::json::optional_i32(root, "busy_timeout_ms", config.busy_timeout_ms);
    if (const auto * value = root.find("cancel_on_disconnect"); value != nullptr && value->is_bool()) {
        config.cancel_on_disconnect = value->as_bool();
    }
    config.stream_send_timeout_ms =
        live_ingest_ms(root, "stream_send_timeout_ms", config.stream_send_timeout_ms, "server");
    config.max_loaded_models = engine::io::json::optional_i32(root, "max_loaded_models", config.max_loaded_models);
    config.idle_unload_ms = engine::io::json::optional_i32(root, "idle_unload_ms", config.idle_unload_ms);
    config.min_free_memory_mb = engine::io::json::optional_i32(root, "min_free_memory_mb", config.min_free_memory_mb);
    if (const auto * value = root.find("resample_kernel_cache_mb")) {
        // Not require_i32: it narrows first, so 4294967296 would become 0 and disable the cache.
        const double mb = value->is_number() ? value->as_number() : -1.0;
        if (mb < 0.0 || mb > std::numeric_limits<int>::max() || std::floor(mb) != mb) {
            throw std::runtime_error(
                "server resample_kernel_cache_mb must be an integer in 0.." +
                std::to_string(std::numeric_limits<int>::max()) + " (0 disables the cache)");
        }
        config.resample_kernel_cache_mb = static_cast<int>(mb);
    }
    if (const auto * value = root.find("live_ingest")) {
        config.live_ingest = parse_live_ingest_limits(*value, config.live_ingest, "server live_ingest");
    }
    if (const auto * value = root.find("model_spec_override")) {
        const auto & selection = value->as_string();
        config.model_spec_override = selection == "embedded"
            ? std::filesystem::path(selection) : resolve_path(base, selection);
    }
    if (const auto * value = root.find("default_session_options")) {
        if (!value->is_object()) {
            throw std::runtime_error("server default_session_options must be an object");
        }
        config.default_session_options = options_from_object(value);
        for (const auto & [key, option] : config.default_session_options) {
            (void) option;
            const auto dot = key.find('.');
            if (dot == std::string::npos || dot == 0 || dot + 1 == key.size()) {
                throw std::runtime_error(
                    "server default_session_options key must be <family>.<option>: " + key);
            }
        }
    }
    if (const auto * value = root.find("voice_dir")) {
        if (!value->is_string()) {
            throw std::runtime_error("server voice_dir must be a string");
        }
        config.voice_dir = resolve_path(base, value->as_string());
    }
    config.frontend_listener = engine::io::json::optional_string(root, "frontend_listener", config.frontend_listener);
    if (const auto * value = root.find("frontend_options")) {
        if (!value->is_object()) {
            throw std::runtime_error("server frontend_options must be an object");
        }
        for (const auto & [key, option] : value->as_object()) {
            if (!option.is_string()) {
                throw std::runtime_error("server frontend_options values must be strings");
            }
            config.frontend_options[key] = option.as_string();
        }
    }
    if (config.port <= 0 || config.port > 65535) {
        throw std::runtime_error("server port must be in 1..65535");
    }
    if (config.busy_timeout_ms < 0) {
        throw std::runtime_error("server busy_timeout_ms must be >= 0 (0 disables the guard)");
    }
    if (config.max_loaded_models < 0) {
        throw std::runtime_error("server max_loaded_models must be >= 0 (0 disables the limit)");
    }
    if (config.idle_unload_ms < 0) {
        throw std::runtime_error("server idle_unload_ms must be >= 0 (0 disables idle unload)");
    }
    if (config.min_free_memory_mb < 0) {
        throw std::runtime_error("server min_free_memory_mb must be >= 0 (0 disables the memory guard)");
    }
    if (config.frontend_listener.empty() && !config.frontend_options.empty()) {
        throw std::runtime_error("server frontend_options requires frontend_listener");
    }
    if (config.threads <= 0) {
        throw std::runtime_error("server threads must be positive");
    }

    const auto * models = root.find("models");
    if (models == nullptr || !models->is_array()) {
        throw std::runtime_error("server config requires a models array");
    }
    if (models->as_array().empty() && !config.ui_management) {
        throw std::runtime_error("server config requires a non-empty models array unless ui_management is enabled");
    }
    for (const auto & item : models->as_array()) {
        ServerModelConfig model;
        model.id = engine::io::json::require_string(item, "id");
        model.family = engine::io::json::require_string(item, "family");
        const auto raw_path = engine::io::json::require_string(item, "path");
        model.path = resolve_path(base, raw_path);
        if (const auto * value = item.find("model_spec_override")) {
            const auto & selection = value->as_string();
            model.model_spec_override = selection == "embedded"
                ? std::filesystem::path(selection) : resolve_path(base, selection);
        }
        model.task = engine::io::json::optional_string(item, "task", model.task);
        model.mode = engine::io::json::optional_string(item, "mode", model.mode);
        model.lazy = engine::io::json::optional_bool(item, "lazy", config.lazy_load);
        const bool has_model_device = item.find("device") != nullptr;
        const auto * model_device_name = item.find("device_name");
        if (has_model_device && model_device_name != nullptr) {
            throw std::runtime_error("model " + model.id + " cannot specify both device and device_name");
        }
        if (has_model_device) {
            const int device = engine::io::json::optional_i32(item, "device", config.device);
            if (device < 0) {
                throw std::runtime_error("device for model " + model.id + " must be >= 0");
            }
            model.device = device;
        }
        if (model_device_name != nullptr) {
            if (!model_device_name->is_string()) {
                throw std::runtime_error("device_name for model " + model.id + " must be a string");
            }
            model.device_name = model_device_name->as_string();
        }
        if (!parallel_jobs && item.find("slots") != nullptr) {
            throw std::runtime_error("slots requires --parallel-jobs at server startup");
        }
        if (parallel_jobs) {
            if (const auto * value = item.find("slots")) {
                if (!value->is_number() || !std::isfinite(value->as_number()) ||
                    std::floor(value->as_number()) != value->as_number() ||
                    value->as_number() < 1 || value->as_number() > 16) {
                    throw std::runtime_error("model slots must be an integer between 1 and 16");
                }
                model.slots = static_cast<int>(value->as_number());
            }
        }
        if (item.find("busy_timeout_ms") != nullptr) {
            const auto busy_timeout_ms = engine::io::json::optional_i32(item, "busy_timeout_ms", 0);
            if (busy_timeout_ms < 0) {
                throw std::runtime_error(
                    "busy_timeout_ms for model " + model.id + " must be >= 0 (0 disables the guard)");
            }
            model.busy_timeout_ms = busy_timeout_ms;
        }
        if (const auto * value = item.find("live_ingest")) {
            model.live_ingest = parse_live_ingest_overrides(*value, "live_ingest for model " + model.id);
        }
        if (const auto * value = item.find("config")) {
            model.config_id = value->as_string();
        }
        if (const auto * value = item.find("weight")) {
            model.weight_id = value->as_string();
        }
        if (item.find("output_gain_db") || item.find("peak_policy") || item.find("ceiling_dbfs")) {
            model.audio_output = parse_audio_output(item, config.audio_output);
        }
        model.load_options = options_from_object(item.find("load_options"));
        model.session_options = options_from_object(item.find("session_options"));
        model.default_request_options = options_from_object(item.find("default_request_options"));
        if (const auto * value = item.find("instruct")) {
            if (model.default_request_options.find("instruct") != model.default_request_options.end() ||
                model.default_request_options.find("instruction") != model.default_request_options.end()) {
                throw std::runtime_error(
                    "instruct for model " + model.id
                    + " conflicts with an instruction in default_request_options");
            }
            model.default_request_options.emplace("instruct", value->as_string());
        }
        if (const auto * voice_presets = item.find("voice_presets")) {
            if (!voice_presets->is_object()) {
                throw std::runtime_error("voice_presets for model " + model.id + " must be an object");
            }
            for (const auto & [name, preset_value] : voice_presets->as_object()) {
                if (name.empty()) {
                    throw std::runtime_error("voice_presets for model " + model.id + " cannot use an empty preset name");
                }
                auto [it, inserted] = model.voice_presets.emplace(
                    name,
                    parse_voice_preset(base, preset_value, "voice preset " + name + " for model " + model.id));
                if (!inserted) {
                    throw std::runtime_error("duplicate voice preset for model " + model.id + ": " + name);
                }
                (void) it;
            }
        }
        if (const auto * default_voice_preset = item.find("default_voice_preset")) {
            if (default_voice_preset->is_string()) {
                model.default_voice_preset_id = default_voice_preset->as_string();
                if (model.default_voice_preset_id->empty()) {
                    throw std::runtime_error("default_voice_preset for model " + model.id + " cannot be empty");
                }
                if (model.voice_presets.find(*model.default_voice_preset_id) == model.voice_presets.end()) {
                    throw std::runtime_error(
                        "default_voice_preset for model " + model.id +
                        " does not match a configured voice_presets entry: " +
                        *model.default_voice_preset_id);
                }
            } else {
                model.default_voice_preset =
                    parse_voice_preset(base, *default_voice_preset, "default_voice_preset for model " + model.id);
            }
        }
        config.models.push_back(std::move(model));
    }
    for (auto & model : config.models) {
        apply_default_session_options(config, model);
    }
    return config;
}

void resolve_model_device(
    engine::core::BackendType server_backend,
    ServerModelConfig & model,
    const std::vector<engine::core::BackendDeviceInfo> & devices) {
    if (!model.device_name.has_value()) {
        return;
    }
    try {
        const auto resolved = engine::core::resolve_backend_device(*model.device_name, server_backend, devices);
        model.device = resolved.device;
        model.device_name.reset();
    } catch (const std::exception & error) {
        throw std::runtime_error("device_name for model " + model.id + ": " + error.what());
    }
}

void resolve_model_device(engine::core::BackendType server_backend, ServerModelConfig & model) {
    if (!model.device_name.has_value()) {
        return;
    }
    resolve_model_device(server_backend, model, engine::core::list_backend_devices(false));
}

void resolve_server_devices(
    ServerConfig & config,
    const std::vector<engine::core::BackendDeviceInfo> & devices) {
    if (config.device_name.has_value()) {
        const std::optional<engine::core::BackendType> filter =
            config.backend_explicit ? std::optional<engine::core::BackendType>(config.backend) : std::nullopt;
        const auto resolved = engine::core::resolve_backend_device(*config.device_name, filter, devices);
        config.backend = resolved.type;
        config.device = resolved.device;
        config.device_name.reset();
    }
    for (auto & model : config.models) {
        resolve_model_device(config.backend, model, devices);
    }
}

void resolve_server_devices(ServerConfig & config) {
    const bool needs_resolution = config.device_name.has_value() ||
        std::any_of(config.models.begin(), config.models.end(), [](const ServerModelConfig & model) {
            return model.device_name.has_value();
        });
    if (!needs_resolution) {
        return;
    }
    resolve_server_devices(config, engine::core::list_backend_devices(false));
}

ServerConfig load_server_config(const std::filesystem::path & path) {
    return load_server_config(path, false);
}

ServerConfig load_server_config(const std::filesystem::path & path, bool parallel_jobs) {
    auto config = parse_server_config(path, parallel_jobs);
    resolve_server_devices(config);
    return config;
}

ServerConfig load_server_config(
    const std::filesystem::path & path,
    bool parallel_jobs,
    const std::vector<engine::core::BackendDeviceInfo> & devices) {
    auto config = parse_server_config(path, parallel_jobs);
    resolve_server_devices(config, devices);
    return config;
}

void apply_default_session_options(const ServerConfig & config, ServerModelConfig & model) {
    const std::string prefix = model.family + ".";
    for (const auto & [key, value] : config.default_session_options) {
        if (key.rfind(prefix, 0) == 0) {
            model.session_options.emplace(key, value);
        }
    }
}

void apply_model_cli_options(ServerConfig & config, int argc, char ** argv) {
    std::unordered_map<std::string, std::string> fields, load, session, request;
    const auto & request_aliases = minitts::cli::request_option_aliases();
    const auto & session_aliases = minitts::cli::moe_session_option_aliases();
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        if (flag == "--text") {
            throw std::runtime_error("--text is request input; send input to /v1/audio/speech or enter text in Studio");
        }
        const bool field = flag == "--model" || flag == "--model-id" || flag == "--family" ||
                           flag == "--task" || flag == "--mode" || flag == "--voice-ref" || flag == "--voice-id";
        const bool options = flag == "--load-option" || flag == "--session-option" || flag == "--request-option";
        const auto request_alias = request_aliases.find(flag);
        const auto session_alias = session_aliases.find(flag);
        if (!field && !options && request_alias == request_aliases.end() && session_alias == session_aliases.end()) {
            continue;
        }
        if (i + 1 == argc || std::string(argv[i + 1]).empty() ||
            ((field || options) && std::string(argv[i + 1]).rfind("--", 0) == 0)) {
            throw std::runtime_error(flag + " requires a value");
        }
        const std::string value = argv[++i];
        if (field) {
            fields[flag] = value;
        } else if (options) {
            const auto separator = value.find('=');
            if (separator == std::string::npos || separator == 0 || separator + 1 == value.size()) {
                throw std::runtime_error(flag + " requires key=value");
            }
            auto & target = flag == "--load-option" ? load : flag == "--session-option" ? session : request;
            minitts::cli::set_option(target, value.substr(0, separator), value.substr(separator + 1));
        } else if (request_alias != request_aliases.end()) {
            minitts::cli::set_option(request, request_alias->second, value);
        } else {
            minitts::cli::set_option(session, session_alias->second, value);
        }
    }
    if (fields.empty() && load.empty() && session.empty() && request.empty()) {
        return;
    }

    const auto id = fields.find("--model-id");
    if (config.models.empty()) {
        if (fields.count("--model") == 0 || fields.count("--family") == 0) {
            throw std::runtime_error("creating a server model requires --model and --family");
        }
        ServerModelConfig model;
        model.id = id != fields.end() ? id->second : fields.at("--family");
        model.lazy = config.lazy_load;
        config.models.push_back(std::move(model));
    }
    auto selected = config.models.begin();
    if (id != fields.end()) {
        selected = std::find_if(config.models.begin(), config.models.end(), [&](const ServerModelConfig & model) {
            return model.id == id->second;
        });
        if (selected == config.models.end()) {
            throw std::runtime_error("unknown --model-id: " + id->second);
        }
    } else if (config.models.size() != 1) {
        throw std::runtime_error("model overrides require --model-id when the config contains multiple models");
    }
    auto & model = *selected;
    if (fields.count("--model")) model.path = std::filesystem::absolute(fields.at("--model"));
    if (fields.count("--family")) model.family = fields.at("--family");
    if (fields.count("--task")) model.task = fields.at("--task");
    if (fields.count("--mode")) model.mode = fields.at("--mode");
    for (const auto & [key, value] : load) model.load_options[key] = value;
    for (const auto & [key, value] : session) model.session_options[key] = value;
    for (const auto & [key, value] : request) model.default_request_options[key] = value;
    apply_default_session_options(config, model);

    const bool voice_source = fields.count("--voice-ref") || fields.count("--voice-id");
    if (voice_source || request.count("reference_text") ||
        (!request.empty() && (model.default_voice_preset || model.default_voice_preset_id))) {
        auto preset = voice_source ? ServerModelConfig::VoicePreset{} : model.default_voice_preset_id
            ? model.voice_presets.at(*model.default_voice_preset_id)
            : model.default_voice_preset.value_or(ServerModelConfig::VoicePreset{});
        if (fields.count("--voice-ref")) {
            preset.voice_ref = std::filesystem::absolute(fields.at("--voice-ref"));
        }
        if (fields.count("--voice-id")) preset.voice_id = fields.at("--voice-id");
        if (request.count("reference_text")) preset.reference_text = request.at("reference_text");
        // CLI defaults supersede the configured default preset too. Explicit
        // request voices still select the original, unmodified named presets.
        for (const auto & [key, value] : request) {
            (void) value;
            preset.options.erase(key);
        }
        model.default_voice_preset = std::move(preset);
        model.default_voice_preset_id.reset();
    }
}

void inherit_configured_model_fields(const ServerModelConfig & configured, ServerModelConfig & model) {
    if (configured.family != model.family || configured.task != model.task) {
        return;
    }
    model.audio_output = configured.audio_output;
    model.busy_timeout_ms = configured.busy_timeout_ms;
    model.live_ingest = configured.live_ingest;
    model.default_request_options = configured.default_request_options;
    model.voice_presets = configured.voice_presets;
    model.default_voice_preset = configured.default_voice_preset;
    model.default_voice_preset_id = configured.default_voice_preset_id;
}

}  // namespace minitts::server
