#include "engine/framework/core/graph_workspace.h"
#include "engine/framework/core/prepared_graph.h"
#include <algorithm>
#include <stdexcept>

namespace engine::core {

GraphWorkspace::GraphWorkspace(ggml_backend_t backend)
    : backend_(backend), allocator_(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)), ggml_gallocr_free) {
    if (!allocator_) throw std::runtime_error("cannot create graph activation workspace");
}
GraphWorkspace::~GraphWorkspace() { reset(); }

void GraphWorkspace::add(ggml_cgraph * graph) {
    if (prepared_) throw std::logic_error("cannot register graphs after workspace preparation");
    graphs_.push_back(graph);
}

void GraphWorkspace::add(PreparedGraph & graph) {
    if (prepared_) throw std::logic_error("cannot register graphs after workspace preparation");
    register_graph(graph);
}

bool GraphWorkspace::try_append(PreparedGraph & graph) {
    if (!prepared_) throw std::logic_error("appending requires a prepared workspace");
    for (size_t i = 1; i < graph.graph_count(); ++i) {
        if (graph.allocation_graph(i) != 0) throw std::logic_error("appending requires one allocation graph");
    }
    auto * type = ggml_backend_get_default_buffer_type(backend_);
    if (bytes() > ggml_backend_buft_get_max_size(type)) return false;
    // A sizing pass can free an undersized buffer, so never probe the live allocator.
    decltype(allocator_) planner(ggml_gallocr_new(type), ggml_gallocr_free);
    if (!planner) throw AllocationError("cannot create graph workspace planner");
    register_graph(graph);
    size_t required = 0;
    ggml_gallocr_reserve_n_size(planner.get(), graph.graph(), nullptr, nullptr, &required);
    if (required > bytes()) {
        forget(graph);
        return false;
    }
    if (!ggml_gallocr_reserve(allocator_.get(), graph.graph()) ||
        !ggml_gallocr_alloc_graph(allocator_.get(), graph.graph()))
        throw AllocationError("cannot allocate cached graph");
    graph.prepare_shared_allocation();
    return true;
}

void GraphWorkspace::register_graph(PreparedGraph & graph) {
    if (graph.graph_count() == 0 || !graph.graph() || graph.workspace_ || graph.scheduler_ || graph.allocated() || graph.allocation_started_ ||
        graph.execution().backend() != backend_)
        throw std::logic_error("shared graph workspace requires an unallocated, unregistered graph on its backend");
    if (graph.persistent_context_ && !graph.persistent_buffer_)
        throw std::logic_error("persistent tensors must be allocated before graph registration");
    graph.bind_regions();
    graph.validate_graphs();
    // Reserve both lists before registration so allocation failure cannot leave
    // half of a graph set registered.
    prepared_graphs_.reserve(prepared_graphs_.size() + 1);
    graphs_.reserve(graphs_.size() + graph.graph_count());
    for (size_t id = 0; id < graph.graph_count(); ++id) {
        if (graph.allocation_graph(id) == id) graphs_.push_back(graph.graph(id));
    }
    prepared_graphs_.push_back(&graph);
    graph.workspace_ = this;
}

void GraphWorkspace::forget(PreparedGraph & graph) {
    for (size_t id = 0; id < graph.graph_count(); ++id) {
        if (graph.allocation_graph(id) == id)
            graphs_.erase(std::remove(graphs_.begin(), graphs_.end(), graph.graph(id)), graphs_.end());
    }
    prepared_graphs_.erase(std::remove(prepared_graphs_.begin(), prepared_graphs_.end(), &graph), prepared_graphs_.end());
    graph.workspace_ = nullptr;
}

void GraphWorkspace::prepare() {
    if (prepared_ || graphs_.empty()) throw std::logic_error("workspace preparation requires unprepared graphs");
    // Only shared workspaces need to size the allocation for the largest graph first.
    if (graphs_.size() > 1) {
        ggml_cgraph * largest = nullptr;
        size_t maximum = 0;
        for (auto * graph : graphs_) {
            size_t bytes = 0;
            ggml_gallocr_reserve_n_size(allocator_.get(), graph, nullptr, nullptr, &bytes);
            if (!largest || bytes > maximum) { largest = graph; maximum = bytes; }
        }
        if (!ggml_gallocr_reserve(allocator_.get(), largest)) throw std::runtime_error("cannot reserve graph activation workspace");
    }
    for (auto * graph : graphs_) {
        if (!ggml_gallocr_reserve(allocator_.get(), graph) || !ggml_gallocr_alloc_graph(allocator_.get(), graph))
            throw AllocationError("cannot allocate graph activation workspace");
    }
    for (auto * graph : prepared_graphs_) graph->prepare_shared_allocation();
    prepared_ = true;
}

void GraphWorkspace::reset() {
    if (!prepared_graphs_.empty()) ggml_backend_synchronize(backend_);
    for (auto * graph : prepared_graphs_) {
        graph->release_graphs();
        graph->workspace_ = nullptr;
    }
    graphs_.clear();
    prepared_graphs_.clear();
    prepared_ = false;
}

size_t GraphWorkspace::bytes() const { return ggml_gallocr_get_buffer_size(allocator_.get(), 0); }

} // namespace engine::core
