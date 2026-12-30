#pragma once

#include "engine/framework/core/module.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace engine::core {

class ExecutionContext;

struct BackendConfig {
    BackendType type = BackendType::Cpu;
    int device = 0;
    int threads = 1;
    // Empty selects the backend's default implementation.
    std::string impl = {};
};

struct BackendMemorySnapshot {
    bool available = false;
    int64_t total_bytes = 0;
    int64_t used_bytes = 0;
    int64_t free_bytes = 0;
};

struct BackendDeviceInfo {
    std::string backend;    // ggml registry name, e.g. "CUDA", "ROCm", "Vulkan", "CPU"
    int index = 0;          // device index within the owning registry (the value --device takes)
    std::string name;       // display name for the text listing: the description, else the ggml device name
    std::string type;       // CPU, GPU, IGPU, ACCEL, or META
    std::string backend_option;  // --backend value that selects this registry; empty when none does (BLAS, RPC)
    std::string device_name;     // ggml device name, e.g. "CUDA0" (the JSON "name")
    std::string description;     // ggml device description, e.g. "NVIDIA GeForce RTX 5090"

    // Filled only by list_backend_devices(true).
    std::optional<std::string> pci_bus_id;  // ggml props device_id, e.g. "0000:01:00.0"
    BackendMemorySnapshot memory;           // not available when the device reports no total, or free above it
    ggml_backend_dev_caps caps{};
};

struct ResolvedBackendDevice {
    BackendType type = BackendType::Cpu;
    int device = 0;
    BackendDeviceInfo info;
};

// Enumerates every device of every loaded ggml backend registry, in registry order.
// query_properties also reads each device's PCI id, memory and caps. On CUDA and HIP
// that creates the device's primary context, so the plain listing leaves it off.
std::vector<BackendDeviceInfo> list_backend_devices(bool query_properties = false);
// Resolves a user-supplied device name (from --device-name / "device_name") to a
// concrete (BackendType, device index) pair without probing device properties
// (avoiding CUDA/HIP context creation on unused GPUs). Matches selectable devices
// (optionally filtered to backend_filter) by:
//   1. exact case-insensitive ggml device_name (e.g. "CUDA0", "Vulkan1", "CPU")
//   2. exact case-insensitive description (or display name)
//   3. unique case-insensitive substring of description (or display name)
// Throws std::runtime_error listing available devices on empty, missing, or ambiguous matches.
ResolvedBackendDevice resolve_backend_device(
    const std::string & query,
    std::optional<BackendType> backend_filter,
    const std::vector<BackendDeviceInfo> & devices);
ResolvedBackendDevice resolve_backend_device(
    const std::string & query,
    std::optional<BackendType> backend_filter = std::nullopt);
// Canonical --backend option label for a BackendType (e.g. "cpu", "cuda", "best").
const char * backend_option_label(BackendType type) noexcept;
// Resolves which device `BackendType::BestAvailable` ("best") selects,
// mirroring ggml_backend_init_best() (first GPU, then IGPU, then CPU in GGML
// registry order, ignoring ACCEL/META) without probing properties or creating
// a backend context. Throws std::runtime_error if no GPU, IGPU, or CPU device
// is present.
ResolvedBackendDevice resolve_best_backend_device(const std::vector<BackendDeviceInfo> & devices);
ResolvedBackendDevice resolve_best_backend_device();
// Resolves the concrete backend and device that `init_backend(config)` selects
// without creating a backend context. Delegates to resolve_best_backend_device()
// for BackendType::BestAvailable; for explicit backends, looks up the matching
// (type, device) entry (using device 0 for default-impl CPU, matching
// ggml_backend_init_by_type) and falls back to the canonical option label if no
// enumerated device matches.
ResolvedBackendDevice resolve_effective_backend_device(
    const BackendConfig & config,
    const std::vector<BackendDeviceInfo> & devices);
ResolvedBackendDevice resolve_effective_backend_device(const BackendConfig & config);
void print_backend_devices(std::ostream & out);
// --list-devices --json: schema_version 1, documented in docs/usage.md.
void print_backend_devices_json(std::ostream & out);
void print_backend_devices_json(std::ostream & out, const std::vector<BackendDeviceInfo> & devices);

// Load every registered ggml backend registry (idempotent). Needed before
// query_backend_memory() can report GPU memory on a process that has not yet
// initialized a backend.
void ensure_backends_loaded();

ggml_backend_t init_backend(const BackendConfig & config);
void free_backend(ggml_backend_t backend);
void set_backend_threads(ggml_backend_t backend, int threads);
// The CPU backend's extra weight buffer types, in ggml's order of preference
// (AMX and KleidiAI when built, then CPU_REPACK). Their weights are laid out
// for their own matmul kernels. Empty for other backends.
std::vector<ggml_backend_buffer_type_t> cpu_extra_buffer_types(ggml_backend_t backend);
// Whether the CPU kernels behind `backend` were built with `feature`, a name
// from ggml's CPU feature list such as "AVX512_BF16". False for other backends.
bool cpu_backend_has_feature(ggml_backend_t backend, const char * feature);
// Whether `backend` runs ggml_mul_mat(w, F32 x) for a 2-D `type` weight w of
// [ne0, ne1] (ggml order) held in `buffer_type`; llama.cpp's
// weight_buft_supported probe.
bool buffer_type_supports_matmul_weight(
    ggml_backend_t backend, ggml_backend_buffer_type_t buffer_type, ggml_type type, int64_t ne0, int64_t ne1);

// Probe MUL_MAT_ID with a [ne0, ne1, experts] bank in GGML order and
// one F32 input vector per token, broadcast across the selected experts.
bool buffer_type_supports_matmul_id_weight(
    ggml_backend_t backend, ggml_backend_buffer_type_t buffer_type, ggml_type type,
    int64_t ne0, int64_t ne1, int64_t experts, int64_t selected, int64_t tokens);

enum class EmbeddingUsage { Lookup, TiedOutput };

struct EmbeddingProbeConfig {
    int64_t width = 0;  // Zero selects one block of the weight type.
    int64_t vocab_size = 1;
    int64_t tokens = 1;
    EmbeddingUsage usage = EmbeddingUsage::Lookup;
};

// Metadata-only GET_ROWS check. TiedOutput also checks an F32-input projection
// with the same weight. Supply the actual shape to check backend size limits.
bool supports_embedding(ggml_backend_t backend, ggml_type type, EmbeddingProbeConfig config = {});

// Metadata-only check for GGML_MUL_MAT_LOWERING_METAL_Q8_0_PAIR on Metal with a
// Q8_0 [in_features, out_features] weight and two F32 activation rows.
bool supports_metal_q8_0_pair(ggml_backend_t backend, int64_t in_features, int64_t out_features);

BackendType backend_type(ggml_backend_t backend);
// Whether `buffer` lives on a device owned by the HIP (ROCm) registry.
bool is_hip_buffer(ggml_backend_buffer_t buffer);
bool is_host_backend(ggml_backend_t backend);

struct BackendCancellationState;

struct RunCancellationState {
    std::atomic<uint64_t> run_id{0};
    std::atomic<bool> run_active{false};
    std::atomic<bool> cancellation_requested{false};
    std::atomic<bool> run_stopped{false};
    std::mutex backend_states_mutex;
    std::unordered_map<ggml_backend_t, std::shared_ptr<BackendCancellationState>> backend_states;
};

struct BackendCancellationState {
    std::mutex observing_runs_mutex;
    std::unordered_map<uint64_t, std::weak_ptr<RunCancellationState>> observing_run_states;

    bool observes_run_id(uint64_t run_id);
    bool abort_if_all_observers_cancelled();
};

struct RunCancellationScope {
    std::shared_ptr<RunCancellationState> run_state;
    std::shared_ptr<RunCancellationState> previous_run_state;

    RunCancellationScope() = default;
    ~RunCancellationScope();
    RunCancellationScope(RunCancellationScope && other) noexcept;
    RunCancellationScope(const RunCancellationScope &) = delete;
    RunCancellationScope & operator=(const RunCancellationScope &) = delete;
};

RunCancellationScope enter_cancellable_run_scope(
    const std::shared_ptr<RunCancellationState> & run);
void request_run_cancellation(const std::shared_ptr<RunCancellationState> & run);
bool is_run_cancelled() noexcept;
bool should_refuse_dispatch(ggml_backend_t backend);
std::shared_ptr<BackendCancellationState> register_backend_cancellation_state(
    ggml_backend_t backend);
std::shared_ptr<BackendCancellationState> detach_backend_cancellation_state(
    ggml_backend_t backend);
void install_backend_cancellation_abort_hook(ggml_backend_t backend);
std::shared_ptr<RunCancellationState> current_run_cancellation_state() noexcept;
void set_thread_run_cancellation_state(std::shared_ptr<RunCancellationState> run);

bool uses_host_graph_plan(BackendType type);
bool uses_host_graph_plan(ggml_backend_t backend);
bool requested_backend_uses_host_graph_plan(const BackendConfig & config);
// Drop the CUDA/HIP context's cached (idle) pool memory back to the driver.
// No-op on other backends. For use on allocation-failure paths before a retry.
void trim_backend_pools(ggml_backend_t backend);

// Sets the CUDA stream-creation priority for this backend instance (lower =
// higher priority, 0 = default). No-op on non-CUDA backends and on builds
// whose CUDA backend does not export the hook.
void set_backend_stream_priority(ggml_backend_t backend, int priority);
// Opts this CUDA backend instance into folding bf16-reference rounding into
// RMS_NORM*MUL, ADD and SwiGLU kernels (bit-identical, fewer launches). No-op
// on other backends and on builds whose CUDA backend does not export the hook.
void set_backend_round_bf16_fusion(ggml_backend_t backend, bool enabled);
void * backend_cuda_stream(ggml_backend_t backend);
// evict_cuda_graph_cache=false (the default) is the historical no-op;
// true drops the backend's cached compiled-graph state (CUDA/HIP graph
// cache) for this cgraph at destruction — opt in per family.
void release_backend_graph_resources(ggml_backend_t backend, ggml_cgraph * graph, bool evict_cuda_graph_cache = false);
void release_backend_graph_resources(BackendType backend_type, ggml_backend_t backend, ggml_cgraph * graph, bool evict_cuda_graph_cache = false);
void validate_backend_graph_supported(ggml_backend_t backend, ggml_cgraph * graph, const char * label);
// validate_backend_graph_supported for a graph whose weights may be held in
// CPU extra buffers: first throws for a node that views such a weight, or a
// matmul of one with a non-contiguous input.
void validate_backend_graph_with_cpu_extra_buffers(ggml_backend_t backend, ggml_cgraph * graph, const char * label);
BackendMemorySnapshot query_backend_memory(ggml_backend_t backend, int device_hint);
BackendMemorySnapshot query_backend_memory(const BackendConfig & config);
ggml_backend_graph_plan_t create_backend_graph_plan_if_host(ggml_backend_t backend, ggml_cgraph * graph);
void free_backend_graph_plan(ggml_backend_t backend, ggml_backend_graph_plan_t & plan);
ggml_status compute_backend_graph(
    ggml_backend_t backend,
    ggml_cgraph * graph,
    ggml_backend_graph_plan_t plan = nullptr,
    const char * label = nullptr);
ggml_status compute_backend_sched_graph(ggml_backend_sched_t sched, ggml_cgraph * graph);
ggml_status compute_backend_graph_async(
    ggml_backend_t backend,
    ggml_cgraph * graph,
    const char * label = nullptr);

struct HostGraphPlan {
    ggml_backend_graph_plan_t plan = nullptr;
    ggml_backend_t backend = nullptr;

    ~HostGraphPlan() { reset(); }

    bool active() const noexcept { return plan != nullptr; }
    void reset() {
        if (plan != nullptr && backend != nullptr) {
            ggml_backend_graph_plan_free(backend, plan);
        }
        plan = nullptr;
        backend = nullptr;
    }
};

void prepare_host_graph_plan(const ExecutionContext & execution_context, ggml_cgraph * graph, HostGraphPlan & plan);
ggml_status compute_graph(
    const ExecutionContext & execution_context,
    ggml_cgraph * graph,
    HostGraphPlan & plan,
    const char * label = nullptr);

void write_tensor_f32(const TensorValue & tensor, const float * values, size_t count);
void write_tensor_f32_slice(const TensorValue & tensor, size_t element_offset, const float * values, size_t count);
void write_tensor_f32(const TensorValue & tensor, const std::vector<float> & values);
void write_tensor_f16(const TensorValue & tensor, const float * values, size_t count);
void write_tensor_f16(const TensorValue & tensor, const std::vector<float> & values);
void write_tensor_bf16(const TensorValue & tensor, const float * values, size_t count);
void write_tensor_bf16(const TensorValue & tensor, const std::vector<float> & values);
void write_tensor_float(const TensorValue & tensor, const float * values, size_t count);
void write_tensor_float(const TensorValue & tensor, const std::vector<float> & values);
void write_tensor_bytes(const TensorValue & tensor, const std::vector<std::byte> & bytes);
void round_f32_to_bf16_in_place(float * values, size_t count);
void round_f32_to_bf16_in_place(std::vector<float> & values);
void write_tensor_i32(const TensorValue & tensor, const int32_t * values, size_t count);
void write_tensor_i32(const TensorValue & tensor, const std::vector<int32_t> & values);
void read_tensor_f32_into(const ggml_tensor * tensor, std::vector<float> & values);
std::vector<float> read_tensor_f32(const ggml_tensor * tensor);
void read_tensor_f16_into(const ggml_tensor * tensor, std::vector<float> & values);
std::vector<float> read_tensor_f16(const ggml_tensor * tensor);
void read_tensor_bf16_into(const ggml_tensor * tensor, std::vector<float> & values);
std::vector<float> read_tensor_bf16(const ggml_tensor * tensor);
void read_tensor_float_into(const ggml_tensor * tensor, std::vector<float> & values);
std::vector<float> read_tensor_float(const ggml_tensor * tensor);
void read_tensor_bytes_into(const ggml_tensor * tensor, std::vector<std::byte> & bytes);
std::vector<std::byte> read_tensor_bytes(const ggml_tensor * tensor);
void read_tensor_i32_into(const ggml_tensor * tensor, std::vector<int32_t> & values);
std::vector<int32_t> read_tensor_i32(const ggml_tensor * tensor);

}  // namespace engine::core
