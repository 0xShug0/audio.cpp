#include "engine/framework/core/backend.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/core/host_memory.h"
#include "engine/framework/io/json.h"
#include "engine/framework/io/text.h"

#include <ggml-cpp.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <ostream>
#include <stdexcept>
#include <string>

namespace engine::core {

void ensure_backends_loaded() {
    if (ggml_backend_reg_count() == 0) {
        ggml_backend_load_all();
    }
}

namespace {

// A backend is identified by the name of the ggml registry that owns it. The device type
// (GPU/IGPU/ACCEL) deliberately plays no part in that: Metal reports GPU rather than ACCEL,
// Vulkan reports IGPU on integrated GPUs, and those values are free to change upstream.
//
// The CUDA registry name depends on how ggml was built - GGML_CUDA_NAME is "MUSA" under
// MUSA - so every alias has to be accepted. HIP builds share the ggml CUDA backend but
// register as "ROCm" and get their own BackendType::Hip. The names are spelled out here
// instead of pulled from ggml-cuda.h/ggml-vulkan.h because those headers resolve against the
// backend's own build flags, which are not visible from this translation unit.
struct BackendRegNames {
    BackendType  type;
    const char * option;    // the --backend value
    const char * names[3];  // unused entries are nullptr
};

constexpr BackendRegNames k_backend_reg_names[] = {
    {BackendType::Cpu,    "cpu",    {"CPU", nullptr, nullptr}},
    {BackendType::Cuda,   "cuda",   {"CUDA", "MUSA", nullptr}},
    {BackendType::Hip,    "hip",    {"ROCm", nullptr, nullptr}},
    {BackendType::Vulkan, "vulkan", {"Vulkan", nullptr, nullptr}},
    {BackendType::Metal,  "metal",  {"MTL", nullptr, nullptr}},
    {BackendType::WebGPU, "webgpu", {"WebGPU", nullptr, nullptr}},
    {BackendType::Sycl,   "sycl",   {"SYCL", nullptr, nullptr}},
};

bool reg_name_matches(BackendType type, const char * reg_name) {
    if (reg_name == nullptr) {
        return false;
    }
    for (const BackendRegNames & entry : k_backend_reg_names) {
        if (entry.type != type) {
            continue;
        }
        for (const char * name : entry.names) {
            if (name != nullptr && std::strcmp(reg_name, name) == 0) {
                return true;
            }
        }
        return false;
    }
    return false;
}

// The --backend value that selects this registry's devices, or "" when none does (BLAS,
// RPC). --backend cpu takes ggml's CPU device, which the "CPU" registry owns.
std::string backend_option_for_reg(const char * reg_name) {
    if (reg_name == nullptr) {
        return {};
    }
    if (std::strcmp(reg_name, "CPU") == 0) {
        return "cpu";
    }
    for (const BackendRegNames & entry : k_backend_reg_names) {
        if (reg_name_matches(entry.type, reg_name)) {
            return entry.option;
        }
    }
    return {};
}

std::optional<BackendType> backend_type_for_option(const std::string & option) {
    if (option == "cpu") {
        return BackendType::Cpu;
    }
    for (const BackendRegNames & entry : k_backend_reg_names) {
        if (option == entry.option) {
            return entry.type;
        }
    }
    return std::nullopt;
}

std::string trim_ascii(const std::string & value) {
    size_t start = 0;
    while (start < value.size() && std::isspace(static_cast<unsigned char>(value[start])) != 0) {
        ++start;
    }
    size_t end = value.size();
    while (end > start && std::isspace(static_cast<unsigned char>(value[end - 1])) != 0) {
        --end;
    }
    return value.substr(start, end - start);
}

std::string format_selectable_devices(const std::vector<BackendDeviceInfo> & devices) {
    std::string out;
    for (const auto & device : devices) {
        if (!out.empty()) {
            out += ", ";
        }
        const std::string & prefix = !device.backend_option.empty() ? device.backend_option : device.backend;
        out += prefix + ":" + std::to_string(device.index);
        const std::string & desc = !device.description.empty() ? device.description : device.name;
        if (!device.device_name.empty() && !desc.empty() && desc != device.device_name) {
            out += " (" + device.device_name + ": \"" + desc + "\")";
        } else if (!device.device_name.empty()) {
            out += " (" + device.device_name + ")";
        } else if (!desc.empty()) {
            out += " (\"" + desc + "\")";
        }
    }
    return out.empty() ? "none" : out;
}

bool backend_handle_matches(ggml_backend_t backend, BackendType type) {
    if (backend == nullptr) return false;
    ggml_backend_dev_t device = ggml_backend_get_device(backend);
    if (device == nullptr) return false;
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(device);
    return reg != nullptr && reg_name_matches(type, ggml_backend_reg_name(reg));
}

bool is_cuda_backend_handle(ggml_backend_t backend) {
    return backend_handle_matches(backend, BackendType::Cuda);
}

bool is_hip_backend_handle(ggml_backend_t backend) {
    return backend_handle_matches(backend, BackendType::Hip);
}

bool is_vulkan_backend_handle(ggml_backend_t backend) {
    return backend_handle_matches(backend, BackendType::Vulkan);
}

bool is_metal_backend_handle(ggml_backend_t backend) {
    return backend_handle_matches(backend, BackendType::Metal);
}

ggml_backend_reg_t find_reg_by_backend_type(BackendType type) {
    for (size_t i = 0; i < ggml_backend_reg_count(); ++i) {
        ggml_backend_reg_t reg = ggml_backend_reg_get(i);
        if (reg != nullptr && reg_name_matches(type, ggml_backend_reg_name(reg))) {
            return reg;
        }
    }
    return nullptr;
}

// Device indices are relative to the owning registry, matching how ggml itself numbers the
// devices of a backend.
ggml_backend_dev_t find_device_by_backend_type(BackendType type, int device_index) {
    if (device_index < 0) {
        return nullptr;
    }
    ggml_backend_reg_t reg = find_reg_by_backend_type(type);
    if (reg == nullptr) {
        return nullptr;
    }
    if (static_cast<size_t>(device_index) >= ggml_backend_reg_dev_count(reg)) {
        return nullptr;
    }
    return ggml_backend_reg_dev_get(reg, static_cast<size_t>(device_index));
}

const char * backend_dev_type_label(enum ggml_backend_dev_type type) {
    switch (type) {
        case GGML_BACKEND_DEVICE_TYPE_CPU:   return "CPU";
        case GGML_BACKEND_DEVICE_TYPE_GPU:   return "GPU";
        case GGML_BACKEND_DEVICE_TYPE_IGPU:  return "IGPU";
        case GGML_BACKEND_DEVICE_TYPE_ACCEL: return "ACCEL";
        case GGML_BACKEND_DEVICE_TYPE_META:  return "META";
    }
    return "UNKNOWN";
}

// Not available when the device reports no total (BLAS reports 0/0) or a free figure above it.
BackendMemorySnapshot memory_snapshot(size_t free_bytes, size_t total_bytes) {
    BackendMemorySnapshot snapshot;
    if (total_bytes > 0 && free_bytes <= total_bytes) {
        snapshot.available = true;
        snapshot.total_bytes = static_cast<int64_t>(total_bytes);
        snapshot.free_bytes = static_cast<int64_t>(free_bytes);
        snapshot.used_bytes = static_cast<int64_t>(total_bytes - free_bytes);
    }
    return snapshot;
}

// What ggml_backend_dev_memory reports for one device.
BackendMemorySnapshot query_device_memory(ggml_backend_dev_t device) {
    if (device == nullptr) {
        return {};
    }
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    ggml_backend_dev_memory(device, &free_bytes, &total_bytes);
    return memory_snapshot(free_bytes, total_bytes);
}

// ggml aborts the process when a CUDA or HIP device cannot give it a context (CUDA_CHECK
// in get_memory). Its default abort handler forks gdb, whose backtrace goes to stdout;
// print only the message, on stderr, so stdout never holds anything but the document.
void print_abort_message_to_stderr(const char * message) {
    std::fprintf(stderr, "%s\n", message);
    std::fflush(stderr);
}

struct AbortCallbackScope {
    ggml_abort_callback_t previous;
    explicit AbortCallbackScope(ggml_abort_callback_t callback) : previous(ggml_set_abort_callback(callback)) {}
    ~AbortCallbackScope() { ggml_set_abort_callback(previous); }
    AbortCallbackScope(const AbortCallbackScope &) = delete;
    AbortCallbackScope & operator=(const AbortCallbackScope &) = delete;
};

bool cancel_abort_callback(void * data) {
    auto * state = static_cast<BackendCancellationState *>(data);
    if (state == nullptr) return false;
    auto run = current_run_cancellation_state();
    if (run != nullptr) {
        if (!state->observes_run_id(run->run_id.load(std::memory_order_relaxed))) return false;
        if (!run->cancellation_requested.load(std::memory_order_acquire)) return false;
        run->run_stopped.store(true, std::memory_order_release);
        return true;
    }
    // ggml may invoke the hook on its own worker threads.
    return state->abort_if_all_observers_cancelled();
}

std::string describe_available_devices() {
    std::string description;
    for (const auto & device : list_backend_devices()) {
        if (!description.empty()) {
            description += ", ";
        }
        description += device.backend + ":" + std::to_string(device.index);
        if (!device.name.empty()) {
            description += " \"" + device.name + "\"";
        }
        description += " [" + device.type + "]";
    }
    return description.empty() ? "none" : description;
}

std::string describe_missing_device(BackendType type, const char * label, int device_index) {
    ggml_backend_reg_t reg = find_reg_by_backend_type(type);
    std::string message = std::string(label) + " backend requested but ";
    if (reg == nullptr) {
        message += "it is not registered in this build";
    } else {
        message += "registry '" + std::string(ggml_backend_reg_name(reg)) +
            "' has no device " + std::to_string(device_index);
    }
    return message + " (available: " + describe_available_devices() + ")";
}

ggml_backend_t init_device_backend(BackendType type, const char * label, const BackendConfig & config) {
    if (config.device < 0) {
        throw std::runtime_error(
            std::string(label) + " backend requested with negative device index");
    }
    ggml_backend_dev_t device = find_device_by_backend_type(type, config.device);
    if (device == nullptr) {
        throw std::runtime_error(describe_missing_device(type, label, config.device));
    }
    ggml_backend_t backend = ggml_backend_dev_init_with_impl(
        device, config.impl.c_str(), nullptr);
    if (backend == nullptr) {
        throw std::runtime_error(
            "Failed to initialize " + std::string(label) + " backend on device " +
            std::to_string(config.device) + " with implementation '" +
            (config.impl.empty() ? "default" : config.impl) + "'");
    }
    return backend;
}


#ifndef NDEBUG
bool backend_graph_validation_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("ENGINE_VALIDATE_BACKEND_GRAPH");
        return value != nullptr && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}
#endif

}  // namespace

std::vector<BackendDeviceInfo> list_backend_devices(bool query_properties) {
    ensure_backends_loaded();
    std::vector<BackendDeviceInfo> devices;
    for (size_t i = 0; i < ggml_backend_reg_count(); ++i) {
        ggml_backend_reg_t reg = ggml_backend_reg_get(i);
        if (reg == nullptr) {
            continue;
        }
        const char * reg_name = ggml_backend_reg_name(reg);
        for (size_t j = 0; j < ggml_backend_reg_dev_count(reg); ++j) {
            ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, j);
            if (dev == nullptr) {
                continue;
            }
            BackendDeviceInfo info;
            info.backend = reg_name != nullptr ? reg_name : "<unnamed>";
            info.index = static_cast<int>(j);
            // Prefer the description: ggml's device name is a generic handle
            // ("CUDA0", "ROCm0"), while the description carries the hardware
            // name ("NVIDIA GeForce RTX 2080 Ti") that tells identical cards apart.
            const char * dev_description = ggml_backend_dev_description(dev);
            const char * dev_name = ggml_backend_dev_name(dev);
            if (dev_description != nullptr && dev_description[0] != '\0') {
                info.name = dev_description;
            } else if (dev_name != nullptr) {
                info.name = dev_name;
            }
            info.type = backend_dev_type_label(ggml_backend_dev_type(dev));
            info.backend_option = backend_option_for_reg(reg_name);
            info.device_name = dev_name != nullptr ? dev_name : "";
            info.description = dev_description != nullptr ? dev_description : "";
            if (query_properties) {
                ggml_backend_dev_props props{};
                ggml_backend_dev_get_props(dev, &props);
                if (props.device_id != nullptr && props.device_id[0] != '\0') {
                    info.pci_bus_id = props.device_id;
                }
                info.caps = props.caps;
                // get_props already read the memory; reading it again would repeat the driver call.
                info.memory = memory_snapshot(props.memory_free, props.memory_total);
                // Outside Windows, ggml's CPU device reports all of RAM as free. Report what the
                // host can still allocate instead (on Windows that is the figure ggml already
                // reports), which the server's memory guard also checks.
                if (info.memory.available && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    const auto available = static_cast<int64_t>(available_host_memory_bytes());
                    if (available > 0 && available <= info.memory.total_bytes) {
                        info.memory.free_bytes = available;
                        info.memory.used_bytes = info.memory.total_bytes - available;
                    } else {
                        info.memory = BackendMemorySnapshot{};
                    }
                }
            }
            devices.push_back(std::move(info));
        }
    }
    return devices;
}

ResolvedBackendDevice resolve_backend_device(
    const std::string & query,
    std::optional<BackendType> backend_filter,
    const std::vector<BackendDeviceInfo> & devices) {
    const std::string trimmed = trim_ascii(query);
    if (trimmed.empty()) {
        throw std::runtime_error("device name must not be empty");
    }
    if (backend_filter.has_value() && *backend_filter == BackendType::BestAvailable) {
        throw std::runtime_error("device name selection cannot be combined with backend 'best'");
    }

    std::vector<BackendDeviceInfo> selectable;
    std::vector<BackendDeviceInfo> candidates;
    for (const auto & device : devices) {
        const auto type = backend_type_for_option(device.backend_option);
        if (!type.has_value()) {
            continue;
        }
        selectable.push_back(device);
        if (!backend_filter.has_value() || *type == *backend_filter) {
            candidates.push_back(device);
        }
    }

    const std::string lower_query = engine::io::lowercase_ascii(trimmed);
    const auto match_description = [](const BackendDeviceInfo & device) -> const std::string & {
        return !device.description.empty() ? device.description : device.name;
    };

    // Tier 1: exact case-insensitive match on ggml device name (e.g. "CUDA0", "Vulkan1", "CPU").
    std::vector<BackendDeviceInfo> matches;
    for (const auto & device : candidates) {
        if (!device.device_name.empty() && engine::io::lowercase_ascii(device.device_name) == lower_query) {
            matches.push_back(device);
        }
    }
    // Tier 2: exact case-insensitive match on description (prevents "RTX 4090" colliding with "RTX 4090 D").
    if (matches.empty()) {
        for (const auto & device : candidates) {
            const std::string & desc = match_description(device);
            if (!desc.empty() && engine::io::lowercase_ascii(desc) == lower_query) {
                matches.push_back(device);
            }
        }
    }
    // Tier 3: case-insensitive substring match on description.
    if (matches.empty()) {
        for (const auto & device : candidates) {
            const std::string & desc = match_description(device);
            if (!desc.empty() && engine::io::lowercase_ascii(desc).find(lower_query) != std::string::npos) {
                matches.push_back(device);
            }
        }
    }

    if (matches.size() == 1) {
        const auto & matched = matches.front();
        const auto type = backend_type_for_option(matched.backend_option);
        return ResolvedBackendDevice{*type, matched.index, matched};
    }

    if (matches.size() > 1) {
        std::string message = "device name \"" + trimmed + "\" is ambiguous";
        if (backend_filter.has_value()) {
            message += " for backend '" + std::string(backend_option_label(*backend_filter)) + "'";
        }
        message += "; matches: " + format_selectable_devices(matches);
        if (!backend_filter.has_value()) {
            const std::string example = matches.front().device_name.empty()
                ? "CUDA0"
                : matches.front().device_name;
            message += " (specify --backend or an exact device name such as " + example + ")";
        } else {
            message += " (specify an exact device name or --device <index>)";
        }
        throw std::runtime_error(message);
    }

    std::string message = "no ";
    if (backend_filter.has_value()) {
        message += std::string(backend_option_label(*backend_filter)) + " ";
    }
    message += "device matches \"" + trimmed + "\" (available: " + format_selectable_devices(selectable) + ")";
    throw std::runtime_error(message);
}

ResolvedBackendDevice resolve_backend_device(
    const std::string & query,
    std::optional<BackendType> backend_filter) {
    return resolve_backend_device(query, backend_filter, list_backend_devices(false));
}

const char * backend_option_label(BackendType type) noexcept {
    if (type == BackendType::Cpu) {
        return "cpu";
    }
    if (type == BackendType::BestAvailable) {
        return "best";
    }
    for (const BackendRegNames & entry : k_backend_reg_names) {
        if (entry.type == type) {
            return entry.option;
        }
    }
    return "unknown";
}

ResolvedBackendDevice resolve_best_backend_device(const std::vector<BackendDeviceInfo> & devices) {
    for (const char * wanted_type : {"GPU", "IGPU", "CPU"}) {
        for (const auto & device : devices) {
            if (device.type == wanted_type) {
                const BackendType resolved_type =
                    backend_type_for_option(device.backend_option).value_or(BackendType::BestAvailable);
                return ResolvedBackendDevice{resolved_type, device.index, device};
            }
        }
    }
    throw std::runtime_error("no selectable backend device available for 'best'");
}

ResolvedBackendDevice resolve_best_backend_device() {
    return resolve_best_backend_device(list_backend_devices(false));
}

ResolvedBackendDevice resolve_effective_backend_device(
    const BackendConfig & config,
    const std::vector<BackendDeviceInfo> & devices) {
    if (config.type == BackendType::BestAvailable) {
        return resolve_best_backend_device(devices);
    }
    const int target_index =
        (config.type == BackendType::Cpu && (config.impl.empty() || config.impl == "default"))
            ? 0
            : config.device;
    for (const auto & device : devices) {
        const auto type = backend_type_for_option(device.backend_option);
        if (type.has_value() && *type == config.type && device.index == target_index) {
            return ResolvedBackendDevice{config.type, device.index, device};
        }
    }
    ResolvedBackendDevice fallback;
    fallback.type = config.type;
    fallback.device = target_index;
    fallback.info.index = target_index;
    fallback.info.backend_option = backend_option_label(config.type);
    return fallback;
}

ResolvedBackendDevice resolve_effective_backend_device(const BackendConfig & config) {
    return resolve_effective_backend_device(config, list_backend_devices(false));
}

void print_backend_devices(std::ostream & out) {
    const auto devices = list_backend_devices();
    out << "available_devices=" << devices.size() << "\n";
    for (const auto & device : devices) {
        out << device.backend << ":" << device.index;
        if (!device.name.empty()) {
            out << " \"" << device.name << "\"";
        }
        out << " [" << device.type << "]\n";
    }
    out << "select with: --backend <cuda|hip|vulkan|metal|webgpu|sycl|cpu> --device <index>\n";
}

void print_backend_devices_json(std::ostream & out) {
    std::vector<BackendDeviceInfo> devices;
    {
        const AbortCallbackScope abort_to_stderr(print_abort_message_to_stderr);
        devices = list_backend_devices(true);
    }
    print_backend_devices_json(out, devices);
}

// Written by hand, not through json::Value, so the keys keep this order and byte counts
// stay exact integers (json::Value holds numbers as double). Unknown values are null.
void print_backend_devices_json(std::ostream & out, const std::vector<BackendDeviceInfo> & devices) {
    const auto string_or_null = [](const std::string & value) {
        return value.empty() ? std::string("null") : engine::io::json::stringify_string(value);
    };
    const auto boolean = [](bool value) { return value ? "true" : "false"; };
    std::string text = "{\"schema_version\":1,\"devices\":[";
    for (size_t i = 0; i < devices.size(); ++i) {
        const BackendDeviceInfo & device = devices[i];
        std::string type = device.type == "UNKNOWN" ? "" : device.type;
        for (char & c : type) {
            c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        }
        text += i == 0 ? "{" : ",{";
        text += "\"backend\":" + string_or_null(device.backend_option);
        text += ",\"registry\":" + string_or_null(device.backend);
        text += ",\"index\":" + std::to_string(device.index);
        text += ",\"name\":" + string_or_null(device.device_name);
        text += ",\"description\":" + string_or_null(device.description);
        text += ",\"type\":" + string_or_null(type);
        text += ",\"pci_bus_id\":" + string_or_null(device.pci_bus_id.value_or(""));
        text += ",\"memory\":";
        if (device.memory.available) {
            text += "{\"free_bytes\":" + std::to_string(device.memory.free_bytes) +
                ",\"total_bytes\":" + std::to_string(device.memory.total_bytes) + "}";
        } else {
            text += "null";
        }
        text += ",\"caps\":{\"async\":" + std::string(boolean(device.caps.async)) +
            ",\"host_buffer\":" + boolean(device.caps.host_buffer) +
            ",\"buffer_from_host_ptr\":" + boolean(device.caps.buffer_from_host_ptr) +
            ",\"events\":" + boolean(device.caps.events) + "}}";
    }
    text += "]}\n";
    out << text;
}

ggml_backend_t init_backend(const BackendConfig & config) {
    ensure_backends_loaded();
    ggml_backend_t backend = nullptr;
    switch (config.type) {
        case BackendType::Cpu: {
            if (!config.impl.empty() && config.impl != "default") {
                backend = init_device_backend(BackendType::Cpu, "CPU", config);
            } else {
                backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error("Failed to initialize CPU backend");
                }
            }
            break;
        }
        case BackendType::Hip:
            backend = init_device_backend(BackendType::Hip, "HIP", config);
            break;
        case BackendType::Cuda:
            backend = init_device_backend(BackendType::Cuda, "CUDA", config);
            break;
        case BackendType::Vulkan:
            backend = init_device_backend(BackendType::Vulkan, "Vulkan", config);
            break;
        case BackendType::Metal:
            backend = init_device_backend(BackendType::Metal, "Metal", config);
            break;
        case BackendType::WebGPU:
            backend = init_device_backend(BackendType::WebGPU, "WebGPU", config);
            break;
        case BackendType::Sycl:
            backend = init_device_backend(BackendType::Sycl, "SYCL", config);
            break;
        case BackendType::BestAvailable: {
            if (!config.impl.empty() && config.impl != "default") {
                throw std::runtime_error("A named backend implementation requires an explicit backend");
            }
            backend = ggml_backend_init_best();
            if (backend == nullptr) {
                throw std::runtime_error("Failed to initialize best backend");
            }
            break;
        }
        default:
            throw std::runtime_error("Unsupported backend type");
    }
    install_backend_cancellation_abort_hook(backend);
    return backend;
}

void install_backend_cancellation_abort_hook(ggml_backend_t backend) {
    if (backend == nullptr) return;
    auto state = register_backend_cancellation_state(backend);
    if (state == nullptr || !is_host_backend(backend)) return;
    // The registry proc table exposes the hook in static and all-variants builds.
    ggml_backend_dev_t device = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = device != nullptr ? ggml_backend_dev_backend_reg(device) : nullptr;
    auto fn = (ggml_backend_set_abort_callback_t)ggml_backend_reg_get_proc_address(
        reg, "ggml_backend_set_abort_callback");
    if (fn != nullptr) {
        fn(backend, cancel_abort_callback, state.get());
    }
}

void free_backend(ggml_backend_t backend) {
    if (backend == nullptr) {
        return;
    }
    // Keep the abort callback's state alive until ggml frees the backend.
    auto state = detach_backend_cancellation_state(backend);
    ggml_backend_free(backend);
    state.reset();
}

void set_backend_threads(ggml_backend_t backend, int threads) {
    if (backend == nullptr) {
        return;
    }
    ggml_backend_dev_t device = ggml_backend_get_device(backend);
    if (device == nullptr || ggml_backend_dev_type(device) != GGML_BACKEND_DEVICE_TYPE_CPU) {
        return;
    }
    // Use generic proc-address lookup for thread-setting (works with GGML_BACKEND_DL)
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(device);
    void * fn = ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
    if (fn != nullptr) {
        ((ggml_backend_set_n_threads_t)fn)(backend, threads);
    }
}

bool cpu_backend_has_feature(ggml_backend_t backend, const char * feature) {
    if (!is_host_backend(backend)) {
        return false;
    }
    // Through the proc address, like the thread count (works with GGML_BACKEND_DL)
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    auto fn = (ggml_backend_get_features_t)ggml_backend_reg_get_proc_address(reg, "ggml_backend_get_features");
    for (const auto * entry = fn != nullptr ? fn(reg) : nullptr; entry != nullptr && entry->name != nullptr; ++entry) {
        if (std::strcmp(entry->name, feature) == 0) {
            return true;
        }
    }
    return false;
}

bool is_host_backend(ggml_backend_t backend) {
    if (backend == nullptr) {
        return false;
    }
    ggml_backend_dev_t device = ggml_backend_get_device(backend);
    return device != nullptr && ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_CPU;
}

std::vector<ggml_backend_buffer_type_t> cpu_extra_buffer_types(ggml_backend_t backend) {
    std::vector<ggml_backend_buffer_type_t> out;
    if (!is_host_backend(backend)) {
        return out;
    }
    // Through the proc address, like the thread count (works with GGML_BACKEND_DL)
    ggml_backend_dev_t device = ggml_backend_get_device(backend);
    auto fn = (ggml_backend_dev_get_extra_bufts_t)ggml_backend_reg_get_proc_address(
        ggml_backend_dev_backend_reg(device), "ggml_backend_dev_get_extra_bufts");
    if (fn == nullptr) {
        return out;
    }
    for (ggml_backend_buffer_type_t * buffer_type = fn(device); buffer_type != nullptr && *buffer_type != nullptr; ++buffer_type) {
        out.push_back(*buffer_type);
    }
    return out;
}

bool buffer_type_supports_matmul_weight(
    ggml_backend_t backend, ggml_backend_buffer_type_t buffer_type, ggml_type type, int64_t ne0, int64_t ne1) {
    ggml_backend_dev_t device = backend != nullptr ? ggml_backend_get_device(backend) : nullptr;
    if (device == nullptr || buffer_type == nullptr || ne0 <= 0 || ne1 <= 0 || ne0 % ggml_blck_size(type) != 0) {
        return false;
    }
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init({4 * ggml_tensor_overhead(), nullptr, true}), ggml_free);
    if (ctx == nullptr) {
        throw std::runtime_error("failed to initialize the weight buffer probe context");
    }
    ggml_tensor * weight = ggml_new_tensor_2d(ctx.get(), type, ne0, ne1);
    ggml_tensor * op = ggml_mul_mat(ctx.get(), weight, ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, ne0, 512));
    // supports_op looks at the buffer type of the weight's buffer, so an
    // empty buffer of the candidate type stands in for the real one.
    weight->buffer = ggml_backend_buft_alloc_buffer(buffer_type, 0);
    const bool supported = ggml_backend_dev_supports_op(device, op);
    ggml_backend_buffer_free(weight->buffer);
    weight->buffer = nullptr;
    return supported;
}

bool supports_embedding(ggml_backend_t backend, ggml_type type, EmbeddingProbeConfig config) {
    const auto block = ggml_blck_size(type);
    const auto width = config.width == 0 ? block : config.width;
    if (!backend || width <= 0 || config.vocab_size <= 0 || config.tokens <= 0 || width % block != 0) {
        return false;
    }
    ggml_context_ptr ctx(ggml_init({5 * ggml_tensor_overhead(), nullptr, true}));
    if (!ctx) throw std::runtime_error("failed to initialize the embedding probe context");

    auto * table = ggml_new_tensor_2d(ctx.get(), type, width, config.vocab_size);
    if (config.usage == EmbeddingUsage::TiedOutput) {
        auto * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, config.tokens);
        if (!ggml_backend_supports_op(backend, ggml_mul_mat(ctx.get(), table, input))) return false;
    }
    auto * ids = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, config.tokens);
    return ggml_backend_supports_op(backend, ggml_get_rows(ctx.get(), table, ids));
}

namespace {

// ggml_backend_supports_op() does not filter lowering tags by backend family:
// CPU and Vulkan ignore unknown tags on GGML_OP_MUL_MAT, so the probe must
// reject a lowering requested on a backend that cannot execute it.
bool lowering_matches_backend(ggml_mul_mat_lowering lowering, BackendType type) {
    switch (lowering) {
        case GGML_MUL_MAT_LOWERING_DEFAULT:
            return true;
        case GGML_MUL_MAT_LOWERING_METAL_F32_INPUTS:
        case GGML_MUL_MAT_LOWERING_METAL_Q8_0_PAIR:
            return type == BackendType::Metal;
        case GGML_MUL_MAT_LOWERING_VULKAN_F32_INPUTS:
        case GGML_MUL_MAT_LOWERING_VULKAN_Q4_0_F32_INPUTS:
            return type == BackendType::Vulkan;
        case GGML_MUL_MAT_LOWERING_CUDA_NVFP4_F16_ACTIVATION:
        case GGML_MUL_MAT_LOWERING_CUDA_TILE_F16_ACCUM_OUTPUT:
            return uses_ggml_cuda_or_hip_backend(type);
        default:
            return false;
    }
}

}  // namespace

bool supports_mul_mat_lowering(
    ggml_backend_t backend,
    ggml_mul_mat_lowering lowering,
    ggml_type weight_type,
    MulMatLoweringProbeConfig config) {
    if (!backend || config.in_features < 0 || config.out_features <= 0 || config.rows <= 0) {
        return false;
    }
    const auto block = ggml_blck_size(weight_type);
    const auto in_features = config.in_features == 0 ? block : config.in_features;
    if (in_features <= 0 || in_features % block != 0 ||
        !lowering_matches_backend(lowering, backend_type(backend))) {
        return false;
    }
    ggml_context_ptr ctx(ggml_init({4 * ggml_tensor_overhead(), nullptr, true}));
    if (!ctx) throw std::runtime_error("failed to initialize the matmul lowering probe context");

    auto * weight = ggml_new_tensor_2d(ctx.get(), weight_type, in_features, config.out_features);
    auto * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, in_features, config.rows);
    auto * op = ggml_mul_mat(ctx.get(), weight, input);
    ggml_mul_mat_set_lowering(op, lowering);
    return ggml_backend_supports_op(backend, op);
}

bool is_hip_buffer(ggml_backend_buffer_t buffer) {
    if (buffer == nullptr) return false;
    ggml_backend_buffer_type_t buffer_type = ggml_backend_buffer_get_type(buffer);
    ggml_backend_dev_t device = buffer_type != nullptr ? ggml_backend_buft_get_device(buffer_type) : nullptr;
    if (device == nullptr) return false;
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(device);
    return reg != nullptr && reg_name_matches(BackendType::Hip, ggml_backend_reg_name(reg));
}

BackendType backend_type(ggml_backend_t backend) {
    if (is_host_backend(backend)) {
        return BackendType::Cpu;
    }
    if (is_hip_backend_handle(backend)) {
        return BackendType::Hip;
    }
    if (is_cuda_backend_handle(backend)) {
        return BackendType::Cuda;
    }
    if (is_vulkan_backend_handle(backend)) {
        return BackendType::Vulkan;
    }
    if (is_metal_backend_handle(backend)) {
        return BackendType::Metal;
    }
    if (backend_handle_matches(backend, BackendType::WebGPU)) {
        return BackendType::WebGPU;
    }
    if (backend_handle_matches(backend, BackendType::Sycl)) {
        return BackendType::Sycl;
    }
    return BackendType::BestAvailable;
}

bool uses_host_graph_plan(BackendType type) {
    return type == BackendType::Cpu;
}

bool uses_host_graph_plan(ggml_backend_t backend) {
    return is_host_backend(backend);
}

bool requested_backend_uses_host_graph_plan(const BackendConfig & config) {
    return uses_host_graph_plan(config.type);
}

static void cuda_clear_graph(ggml_backend_t backend, ggml_cgraph * graph) {
    if (backend == nullptr || graph == nullptr) return;
    ggml_backend_dev_t device = ggml_backend_get_device(backend);
    if (device == nullptr) return;
    auto fn = (void (*)(ggml_backend_t, const ggml_cgraph *))
        ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(device),
            "ggml_backend_cuda_clear_graph");
    if (fn != nullptr) fn(backend, graph);
}

static void cuda_trim_pools(ggml_backend_t backend) {
    if (backend == nullptr) return;
    ggml_backend_dev_t device = ggml_backend_get_device(backend);
    if (device == nullptr) return;
    auto fn = (void (*)(ggml_backend_t))
        ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(device),
            "ggml_backend_cuda_trim_pools");
    if (fn != nullptr) fn(backend);
}

void trim_backend_pools(ggml_backend_t backend) {
    if (is_cuda_backend_handle(backend) || is_hip_backend_handle(backend)) cuda_trim_pools(backend);
}

void set_backend_stream_priority(ggml_backend_t backend, int priority) {
    if (backend == nullptr) return;
    if (!is_cuda_backend_handle(backend) && !is_hip_backend_handle(backend)) return;
    ggml_backend_dev_t device = ggml_backend_get_device(backend);
    if (device == nullptr) return;
    auto fn = (void (*)(ggml_backend_t, int))
        ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(device),
            "ggml_backend_cuda_set_stream_priority");
    if (fn != nullptr) fn(backend, priority);
}

void set_backend_round_bf16_fusion(ggml_backend_t backend, bool enabled) {
    if (backend == nullptr || !is_cuda_backend_handle(backend)) return;
    ggml_backend_dev_t device = ggml_backend_get_device(backend);
    if (device == nullptr) return;
    auto fn = (void (*)(ggml_backend_t, bool))
        ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(device),
            "ggml_backend_cuda_set_round_bf16_fusion");
    if (fn != nullptr) fn(backend, enabled);
}

void * backend_cuda_stream(ggml_backend_t backend) {
    if (backend == nullptr) return nullptr;
    if (!is_cuda_backend_handle(backend) && !is_hip_backend_handle(backend)) return nullptr;
    ggml_backend_dev_t device = ggml_backend_get_device(backend);
    if (device == nullptr) {
        throw std::runtime_error("CUDA backend stream lookup failed: backend has no device");
    }
    auto fn = (void * (*)(ggml_backend_t))
        ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(device),
            "ggml_backend_cuda_get_stream");
    if (fn == nullptr) {
        throw std::runtime_error("CUDA backend stream lookup failed: backend does not export ggml_backend_cuda_get_stream");
    }
    return fn(backend);
}

// evict_cuda_graph_cache defaults to false, preserving historical behavior
// for existing call sites: before the CUDA backend exported
// ggml_backend_cuda_clear_graph the lookup resolved nothing, and families
// that rebuild same-shape graphs between requests inherit a warm CUDA-graph
// cache from that. Families that prefer bounded memory over the warm
// carry-over opt in with true.
void release_backend_graph_resources(ggml_backend_t backend, ggml_cgraph * graph, bool evict_cuda_graph_cache) {
    if (!evict_cuda_graph_cache) return;  // existing callsite/behavior unchanged
    if (is_cuda_backend_handle(backend) || is_hip_backend_handle(backend)) cuda_clear_graph(backend, graph);
}

void release_backend_graph_resources(BackendType backend_type, ggml_backend_t backend, ggml_cgraph * graph, bool evict_cuda_graph_cache) {
    if (!evict_cuda_graph_cache) return;  // existing callsite/behavior unchanged
    if (backend_type == BackendType::Cuda || backend_type == BackendType::Hip) cuda_clear_graph(backend, graph);
}

void validate_backend_graph_supported(ggml_backend_t backend, ggml_cgraph * graph, const char * label) {
    if (backend == nullptr || graph == nullptr) {
        throw std::runtime_error("Cannot validate backend graph support for null backend or graph");
    }
    const int nodes = ggml_graph_n_nodes(graph);
    for (int i = 0; i < nodes; ++i) {
        ggml_tensor * node = ggml_graph_node(graph, i);
        if (node != nullptr && !ggml_backend_supports_op(backend, node)) {
            const char * graph_label = label != nullptr ? label : "graph";
            std::string op_name = ggml_op_name(node->op);
            if (node->op == GGML_OP_UNARY) {
                op_name += "/";
                op_name += ggml_unary_op_name(ggml_get_unary_op(node));
            }
            throw std::runtime_error(
                std::string(graph_label) +
                " contains unsupported backend op '" +
                op_name +
                "' at node " +
                std::to_string(i) +
                " tensor '" +
                (node->name[0] != '\0' ? node->name : "<unnamed>") +
                "'");
        }
    }
}

// Whether `tensor` is held in a buffer of one of `buffer_types`.
static bool held_in(const ggml_tensor * tensor, const std::vector<ggml_backend_buffer_type_t> & buffer_types) {
    if (tensor == nullptr || tensor->buffer == nullptr) {
        return false;
    }
    const ggml_backend_buffer_type_t buffer_type = ggml_backend_buffer_get_type(tensor->buffer);
    return std::find(buffer_types.begin(), buffer_types.end(), buffer_type) != buffer_types.end();
}

static std::string tensor_name_of(const ggml_tensor * tensor) {
    return tensor->name[0] != '\0' ? tensor->name : "<unnamed>";
}

void validate_backend_graph_with_cpu_extra_buffers(ggml_backend_t backend, ggml_cgraph * graph, const char * label) {
    if (backend == nullptr || graph == nullptr) {
        throw std::runtime_error("Cannot validate backend graph support for null backend or graph");
    }
    // A weight in a CPU extra buffer is laid out for that buffer type's own
    // matmul kernels, which read it whole. The CPU backend accepts views, and
    // a matmul on a view before the view has a buffer, so a view of such a
    // weight would read misplaced rows without failing. CPU_REPACK's kernels
    // also read the input's rows as if each followed the last, whatever its
    // strides, and its supports_op does not check them. These checks come
    // before validate_backend_graph_supported, so they name the weight even
    // where the buffer type's own supports_op (AMX's) turns such a matmul
    // down.
    const auto extra_buffer_types = cpu_extra_buffer_types(backend);
    const int nodes = extra_buffer_types.empty() ? 0 : ggml_graph_n_nodes(graph);
    for (int i = 0; i < nodes; ++i) {
        ggml_tensor * node = ggml_graph_node(graph, i);
        if (node == nullptr) {
            continue;
        }
        const auto misuse = [&](const ggml_tensor * weight, const std::string & what) {
            throw std::runtime_error(
                std::string(label != nullptr ? label : "graph") + " " + what + " weight '" + tensor_name_of(weight) + "', held in a " +
                ggml_backend_buffer_name(weight->buffer) + " buffer, at node " + std::to_string(i) + " tensor '" + tensor_name_of(node) +
                "'");
        };
        // The node itself, or a source that is a view but no node (ggml_view_tensor).
        for (int src = -1; src < GGML_MAX_SRC; ++src) {
            const ggml_tensor * tensor = src < 0 ? node : node->src[src];
            if (tensor != nullptr && held_in(tensor->view_src, extra_buffer_types)) {
                misuse(tensor->view_src, "views");
            }
        }
        if (node->op == GGML_OP_MUL_MAT && held_in(node->src[0], extra_buffer_types) && !ggml_is_contiguous(node->src[1])) {
            misuse(node->src[0], "multiplies a non-contiguous input by");
        }
    }
    validate_backend_graph_supported(backend, graph, label);
}

BackendMemorySnapshot query_backend_memory(ggml_backend_t backend, int device_hint) {
    (void)device_hint;
    if (backend == nullptr) {
        return BackendMemorySnapshot{};
    }
    return query_device_memory(ggml_backend_get_device(backend));
}

BackendMemorySnapshot query_backend_memory(const BackendConfig & config) {
    BackendMemorySnapshot snapshot;
    switch (config.type) {
        case BackendType::Cpu:
            return snapshot;
        case BackendType::BestAvailable:
            return snapshot;
        default:
            break;
    }
    return query_device_memory(find_device_by_backend_type(config.type, config.device));
}

ggml_backend_graph_plan_t create_backend_graph_plan_if_host(ggml_backend_t backend, ggml_cgraph * graph) {
    if (backend == nullptr || graph == nullptr || !is_host_backend(backend)) {
        return nullptr;
    }
    return ggml_backend_graph_plan_create(backend, graph);
}

void free_backend_graph_plan(ggml_backend_t backend, ggml_backend_graph_plan_t & plan) {
    if (plan != nullptr) {
        ggml_backend_graph_plan_free(backend, plan);
        plan = nullptr;
    }
}

ggml_status compute_backend_graph(
    ggml_backend_t backend,
    ggml_cgraph * graph,
    ggml_backend_graph_plan_t plan,
    const char * label) {
    if (backend == nullptr || graph == nullptr) {
        return GGML_STATUS_FAILED;
    }
    if (should_refuse_dispatch(backend)) {
        return GGML_STATUS_ABORTED;
    }
#ifndef NDEBUG
    if (plan == nullptr && backend_graph_validation_enabled()) {
        validate_backend_graph_supported(backend, graph, label);
    } else {
        (void)label;
    }
#else
    (void)label;
#endif
    return plan != nullptr
        ? ggml_backend_graph_plan_compute(backend, plan)
        : ggml_backend_graph_compute(backend, graph);
}

ggml_status compute_backend_sched_graph(ggml_backend_sched_t sched, ggml_cgraph * graph) {
    if (sched == nullptr || graph == nullptr) {
        return GGML_STATUS_FAILED;
    }
    const int n_backends = ggml_backend_sched_get_n_backends(sched);
    for (int i = 0; i < n_backends; ++i) {
        if (should_refuse_dispatch(ggml_backend_sched_get_backend(sched, i))) {
            return GGML_STATUS_ABORTED;
        }
    }
    return ggml_backend_sched_graph_compute(sched, graph);
}

ggml_status compute_backend_graph_async(
    ggml_backend_t backend,
    ggml_cgraph * graph,
    const char * label) {
    if (backend == nullptr || graph == nullptr) {
        return GGML_STATUS_FAILED;
    }
    if (should_refuse_dispatch(backend)) {
        return GGML_STATUS_ABORTED;
    }
#ifndef NDEBUG
    if (backend_graph_validation_enabled()) {
        validate_backend_graph_supported(backend, graph, label);
    } else {
        (void)label;
    }
#else
    (void)label;
#endif
    return ggml_backend_graph_compute_async(backend, graph);
}

void prepare_host_graph_plan(const ExecutionContext & execution_context, ggml_cgraph * graph, HostGraphPlan & plan) {
    plan.reset();
    if (!execution_context.uses_host_graph_plan()) {
        return;
    }
    ggml_backend_t backend = execution_context.backend();
    if (backend == nullptr) {
        return;
    }
    ggml_backend_graph_plan_t new_plan = ggml_backend_graph_plan_create(backend, graph);
    if (new_plan != nullptr) {
        plan.plan = new_plan;
        plan.backend = backend;
    }
}

ggml_status compute_graph(
    const ExecutionContext & execution_context,
    ggml_cgraph * graph,
    HostGraphPlan & plan,
    const char * label) {
    if (plan.active()) {
        if (should_refuse_dispatch(plan.backend)) {
            return GGML_STATUS_ABORTED;
        }
        return ggml_backend_graph_plan_compute(plan.backend, plan.plan);
    }
    return compute_backend_graph(execution_context.backend(), graph, nullptr, label);
}

void write_tensor_f32(const TensorValue & tensor, const float * values, size_t count) {
    if (tensor.type != GGML_TYPE_F32) {
        throw std::runtime_error("write_tensor_f32 requires GGML_TYPE_F32 tensor");
    }
    if (tensor.shape.num_elements() != static_cast<int64_t>(count)) {
        throw std::runtime_error(
            "write_tensor_f32 value count does not match tensor shape for tensor '" +
            std::string(tensor.tensor != nullptr ? tensor.tensor->name : "<null>") +
            "': expected " + std::to_string(tensor.shape.num_elements()) +
            ", got " + std::to_string(count));
    }
    ggml_backend_tensor_set(tensor.tensor, values, 0, count * sizeof(float));
}

void write_tensor_f32_slice(const TensorValue & tensor, size_t element_offset, const float * values, size_t count) {
    if (tensor.type != GGML_TYPE_F32) {
        throw std::runtime_error("write_tensor_f32_slice requires GGML_TYPE_F32 tensor");
    }
    const size_t total = static_cast<size_t>(tensor.shape.num_elements());
    if (element_offset > total || count > total - element_offset) {
        throw std::runtime_error("write_tensor_f32_slice range exceeds tensor shape");
    }
    ggml_backend_tensor_set(
        tensor.tensor,
        values,
        element_offset * sizeof(float),
        count * sizeof(float));
}

void write_tensor_f32(const TensorValue & tensor, const std::vector<float> & values) {
    write_tensor_f32(tensor, values.data(), values.size());
}

void write_tensor_f16(const TensorValue & tensor, const float * values, size_t count) {
    if (tensor.type != GGML_TYPE_F16) {
        throw std::runtime_error("write_tensor_f16 requires GGML_TYPE_F16 tensor");
    }
    if (tensor.shape.num_elements() != static_cast<int64_t>(count)) {
        throw std::runtime_error(
            "write_tensor_f16 value count does not match tensor shape for tensor '" +
            std::string(tensor.tensor != nullptr ? tensor.tensor->name : "<null>") +
            "': expected " + std::to_string(tensor.shape.num_elements()) +
            ", got " + std::to_string(count));
    }
    std::vector<ggml_fp16_t> fp16_values(count);
    ggml_fp32_to_fp16_row(values, fp16_values.data(), static_cast<int64_t>(count));
    ggml_backend_tensor_set(tensor.tensor, fp16_values.data(), 0, count * sizeof(ggml_fp16_t));
}

void write_tensor_f16(const TensorValue & tensor, const std::vector<float> & values) {
    write_tensor_f16(tensor, values.data(), values.size());
}

void write_tensor_bf16(const TensorValue & tensor, const float * values, size_t count) {
    if (tensor.type != GGML_TYPE_BF16) {
        throw std::runtime_error("write_tensor_bf16 requires GGML_TYPE_BF16 tensor");
    }
    if (tensor.shape.num_elements() != static_cast<int64_t>(count)) {
        throw std::runtime_error(
            "write_tensor_bf16 value count does not match tensor shape for tensor '" +
            std::string(tensor.tensor != nullptr ? tensor.tensor->name : "<null>") +
            "': expected " + std::to_string(tensor.shape.num_elements()) +
            ", got " + std::to_string(count));
    }
    std::vector<ggml_bf16_t> bf16_values(count);
    ggml_fp32_to_bf16_row(values, bf16_values.data(), static_cast<int64_t>(count));
    ggml_backend_tensor_set(tensor.tensor, bf16_values.data(), 0, count * sizeof(ggml_bf16_t));
}

void write_tensor_bf16(const TensorValue & tensor, const std::vector<float> & values) {
    write_tensor_bf16(tensor, values.data(), values.size());
}

void write_tensor_float(const TensorValue & tensor, const float * values, size_t count) {
    switch (tensor.type) {
        case GGML_TYPE_F32:
            write_tensor_f32(tensor, values, count);
            return;
        case GGML_TYPE_F16:
            write_tensor_f16(tensor, values, count);
            return;
        case GGML_TYPE_BF16:
            write_tensor_bf16(tensor, values, count);
            return;
        default:
            throw std::runtime_error("write_tensor_float supports only f32/f16/bf16 tensors");
    }
}

void write_tensor_float(const TensorValue & tensor, const std::vector<float> & values) {
    write_tensor_float(tensor, values.data(), values.size());
}

void write_tensor_bytes(const TensorValue & tensor, const std::vector<std::byte> & bytes) {
    if (tensor.tensor == nullptr) {
        throw std::runtime_error("write_tensor_bytes requires non-null tensor");
    }
    const size_t expected = static_cast<size_t>(ggml_nbytes(tensor.tensor));
    if (bytes.size() != expected) {
        throw std::runtime_error(
            "write_tensor_bytes byte count does not match tensor '" +
            std::string(tensor.tensor->name) +
            "': expected " + std::to_string(expected) +
            ", got " + std::to_string(bytes.size()));
    }
    ggml_backend_tensor_set(tensor.tensor, bytes.data(), 0, bytes.size());
}

void round_f32_to_bf16_in_place(float * values, size_t count) {
    if (count == 0) {
        return;
    }
    std::vector<ggml_bf16_t> bf16_values(count);
    ggml_fp32_to_bf16_row(values, bf16_values.data(), static_cast<int64_t>(count));
    ggml_bf16_to_fp32_row(bf16_values.data(), values, static_cast<int64_t>(count));
}

void round_f32_to_bf16_in_place(std::vector<float> & values) {
    round_f32_to_bf16_in_place(values.data(), values.size());
}

void write_tensor_i32(const TensorValue & tensor, const int32_t * values, size_t count) {
    if (tensor.type != GGML_TYPE_I32) {
        throw std::runtime_error("write_tensor_i32 requires GGML_TYPE_I32 tensor");
    }
    if (tensor.shape.num_elements() != static_cast<int64_t>(count)) {
        throw std::runtime_error("write_tensor_i32 value count does not match tensor shape");
    }
    ggml_backend_tensor_set(tensor.tensor, values, 0, count * sizeof(int32_t));
}

void write_tensor_i32(const TensorValue & tensor, const std::vector<int32_t> & values) {
    write_tensor_i32(tensor, values.data(), values.size());
}

template <typename T>
void read_tensor_typed_into(const ggml_tensor * tensor, ggml_type expected_type, std::vector<T> & values) {
    if (tensor->type != expected_type) {
        throw std::runtime_error("read_tensor_typed type mismatch");
    }
    const size_t element_count = static_cast<size_t>(ggml_nelements(tensor));
    values.resize(element_count);
    const size_t byte_count = static_cast<size_t>(ggml_nbytes(tensor));
    if (ggml_is_contiguous(tensor) && tensor->nb[0] == sizeof(T)) {
        ggml_backend_tensor_get(tensor, values.data(), 0, byte_count);
        return;
    }

    std::vector<uint8_t> raw(byte_count);
    ggml_backend_tensor_get(tensor, raw.data(), 0, raw.size());
    size_t out_index = 0;
    const char * base = reinterpret_cast<const char *>(raw.data());
    for (int64_t i3 = 0; i3 < tensor->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < tensor->ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < tensor->ne[1]; ++i1) {
                for (int64_t i0 = 0; i0 < tensor->ne[0]; ++i0) {
                    const char * ptr = base
                        + i0 * tensor->nb[0]
                        + i1 * tensor->nb[1]
                        + i2 * tensor->nb[2]
                        + i3 * tensor->nb[3];
                    std::memcpy(&values[out_index++], ptr, sizeof(T));
                }
            }
        }
    }
}

template <typename T>
std::vector<T> read_tensor_typed(const ggml_tensor * tensor, ggml_type expected_type) {
    std::vector<T> values;
    read_tensor_typed_into(tensor, expected_type, values);
    return values;
}

void read_tensor_f32_into(const ggml_tensor * tensor, std::vector<float> & values) {
    read_tensor_typed_into<float>(tensor, GGML_TYPE_F32, values);
}
std::vector<float> read_tensor_f32(const ggml_tensor * tensor) {
    return read_tensor_typed<float>(tensor, GGML_TYPE_F32);
}

void read_tensor_f16_into(const ggml_tensor * tensor, std::vector<float> & values) {
    const auto fp16_values = read_tensor_typed<ggml_fp16_t>(tensor, GGML_TYPE_F16);
    values.resize(fp16_values.size());
    ggml_fp16_to_fp32_row(fp16_values.data(), values.data(), static_cast<int64_t>(values.size()));
}

std::vector<float> read_tensor_f16(const ggml_tensor * tensor) {
    std::vector<float> values;
    read_tensor_f16_into(tensor, values);
    return values;
}

void read_tensor_bf16_into(const ggml_tensor * tensor, std::vector<float> & values) {
    const auto bf16_values = read_tensor_typed<ggml_bf16_t>(tensor, GGML_TYPE_BF16);
    values.resize(bf16_values.size());
    ggml_bf16_to_fp32_row(bf16_values.data(), values.data(), static_cast<int64_t>(values.size()));
}

std::vector<float> read_tensor_bf16(const ggml_tensor * tensor) {
    std::vector<float> values;
    read_tensor_bf16_into(tensor, values);
    return values;
}

void read_tensor_float_into(const ggml_tensor * tensor, std::vector<float> & values) {
    switch (tensor->type) {
        case GGML_TYPE_F32:
            read_tensor_f32_into(tensor, values);
            return;
        case GGML_TYPE_F16:
            read_tensor_f16_into(tensor, values);
            return;
        case GGML_TYPE_BF16:
            read_tensor_bf16_into(tensor, values);
            return;
        default:
            throw std::runtime_error("read_tensor_float supports only f32/f16/bf16 tensors");
    }
}

std::vector<float> read_tensor_float(const ggml_tensor * tensor) {
    std::vector<float> values;
    read_tensor_float_into(tensor, values);
    return values;
}

void read_tensor_bytes_into(const ggml_tensor * tensor, std::vector<std::byte> & bytes) {
    if (tensor == nullptr) {
        throw std::runtime_error("read_tensor_bytes requires non-null tensor");
    }
    const size_t byte_count = static_cast<size_t>(ggml_nbytes(tensor));
    bytes.resize(byte_count);
    ggml_backend_tensor_get(tensor, bytes.data(), 0, byte_count);
}

std::vector<std::byte> read_tensor_bytes(const ggml_tensor * tensor) {
    std::vector<std::byte> bytes;
    read_tensor_bytes_into(tensor, bytes);
    return bytes;
}

void read_tensor_i32_into(const ggml_tensor * tensor, std::vector<int32_t> & values) {
    read_tensor_typed_into<int32_t>(tensor, GGML_TYPE_I32, values);
}
std::vector<int32_t> read_tensor_i32(const ggml_tensor * tensor) {
    return read_tensor_typed<int32_t>(tensor, GGML_TYPE_I32);
}

}  // namespace engine::core
