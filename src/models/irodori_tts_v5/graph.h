#pragma once

#include "engine/framework/core/backend.h"
#include "engine/framework/core/module.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace engine::models::irodori_tts_v5 {

struct GgmlContextDeleter {
  void operator()(ggml_context *ctx) const noexcept {
    if (ctx != nullptr) {
      ggml_free(ctx);
    }
  }
};

// A graph built once and computed any number of times. Its inputs and outputs
// live in the graph allocator's buffer: write every input before each
// compute(), read the outputs before the next one.
class StaticGraph {
public:
  StaticGraph(ggml_backend_t backend, core::BackendType backend_type, int threads,
              size_t arena_bytes, std::string label)
      : backend_(backend), backend_type_(backend_type), threads_(threads),
        label_(std::move(label)) {
    ggml_init_params params{arena_bytes, nullptr, true};
    ctx_.reset(ggml_init(params));
    if (ctx_ == nullptr) {
      throw std::runtime_error("failed to initialize " + label_ + " graph context");
    }
  }

  StaticGraph(const StaticGraph &) = delete;
  StaticGraph &operator=(const StaticGraph &) = delete;

  ~StaticGraph() {
    if (graph_ != nullptr) {
      core::release_backend_graph_resources(backend_, graph_);
    }
    if (gallocr_ != nullptr) {
      ggml_gallocr_free(gallocr_);
    }
  }

  core::ModuleBuildContext context() {
    return core::ModuleBuildContext{ctx_.get(), label_.c_str(), backend_type_};
  }

  core::TensorValue input(ggml_type type, const core::TensorShape &shape) {
    auto build_ctx = context();
    auto tensor = core::make_tensor(build_ctx, type, shape);
    ggml_set_input(tensor.tensor);
    return tensor;
  }

  // Makes `outputs` addressable outputs of the graph and allocates it.
  void finalize(std::vector<core::TensorValue *> outputs, int graph_size = 131072) {
    auto build_ctx = context();
    graph_ = ggml_new_graph_custom(ctx_.get(), graph_size, false);
    for (auto *output : outputs) {
      *output = core::ensure_backend_addressable_layout(build_ctx, *output);
      ggml_set_output(output->tensor);
      ggml_build_forward_expand(graph_, output->tensor);
    }
    gallocr_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
    if (gallocr_ == nullptr || !ggml_gallocr_reserve(gallocr_, graph_) ||
        !ggml_gallocr_alloc_graph(gallocr_, graph_)) {
      throw std::runtime_error("failed to allocate " + label_ + " graph");
    }
  }

  void compute() {
    core::set_backend_threads(backend_, threads_);
    const ggml_status status = core::compute_backend_graph(backend_, graph_, nullptr, label_.c_str());
    ggml_backend_synchronize(backend_);
    if (status != GGML_STATUS_SUCCESS) {
      throw std::runtime_error(label_ + " graph compute failed");
    }
  }

private:
  ggml_backend_t backend_ = nullptr;
  core::BackendType backend_type_ = core::BackendType::Cpu;
  int threads_ = 1;
  std::string label_;
  std::unique_ptr<ggml_context, GgmlContextDeleter> ctx_;
  ggml_cgraph *graph_ = nullptr;
  ggml_gallocr_t gallocr_ = nullptr;
};

}  // namespace engine::models::irodori_tts_v5
