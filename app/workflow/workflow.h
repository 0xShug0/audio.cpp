#pragma once

#include "file_sink.h"

#include "engine/framework/core/backend.h"
#include "engine/framework/io/json.h"
#include "engine/framework/runtime/registry.h"

#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace minitts::app {

struct WorkflowRunOptions {
    std::filesystem::path workflow_path;
    std::filesystem::path output_dir;
    engine::core::BackendConfig backend;
    std::optional<std::filesystem::path> final_audio_out;
    std::unordered_map<std::string, std::string> load_options;
    std::unordered_map<std::string, std::string> session_options;
    std::unordered_map<std::string, std::string> workflow_inputs;
    std::optional<std::filesystem::path> model_spec_override;
    std::string audio_converter = "ffmpeg";
};

struct WorkflowSession {
    std::unique_ptr<engine::runtime::ILoadedVoiceModel> model;
    std::unique_ptr<engine::runtime::IVoiceTaskSession> session;
    size_t remaining_steps = 0;
};

struct WorkflowOutput {
    engine::runtime::TaskResult result;
    size_t remaining_inputs = 0;
    std::unordered_set<std::string> fields;
};

struct WorkflowContext {
    const engine::runtime::ModelRegistry & registry;
    const WorkflowRunOptions & options;
    std::unordered_map<std::string, WorkflowSession> sessions;
    std::filesystem::path workflow_dir;
    std::filesystem::path output_dir;
    std::unordered_map<std::string, std::string> values;
    std::unordered_map<std::string, std::vector<std::unordered_map<std::string, std::string>>> batches;
    std::unordered_map<std::string, WorkflowOutput> outputs;
};

// Supply extra handlers to run_json_workflow or register built-ins in handlers::builtin_step_handlers.
struct WorkflowHandler {
    using Callback = std::function<void(const engine::io::json::Value &, WorkflowContext &)>;
    // Required. Execute once per step, or once per item with automatic foreach.
    Callback run;
    // Called once per step in JSON order, before input expansion or execution.
    // Check raw settings or count shared uses here. For example, model steps count
    // each session_id once per step, including foreach. Run loads on first use
    // and finish releases the session after its last use.
    Callback plan = {};
    // Allow typed links to this single step. Store requested results in context.outputs.at(id).result.
    bool produces_result = false;
    // Receive the whole step once and implement or reject foreach inside the handler.
    bool handles_foreach = false;
    // Run once after success and release of last-use inputs. Use RAII for cleanup on exceptions.
    Callback finish = {};
};

using WorkflowHandlers = std::unordered_map<std::string, WorkflowHandler>;

void run_json_workflow(
    const engine::runtime::ModelRegistry & registry,
    const WorkflowRunOptions & options,
    const WorkflowHandlers & extra_handlers = {});

}  // namespace minitts::app
