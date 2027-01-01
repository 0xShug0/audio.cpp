#pragma once

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace engine::core {

class PreparedGraph;

// Shared activation allocation for graphs that execute serially. Graph owners
// retain their contexts, plans and backend captures; this owns only scratch.
class GraphWorkspace {
public:
    class AllocationError : public std::runtime_error {
    public:
        using std::runtime_error::runtime_error;
    };

    explicit GraphWorkspace(ggml_backend_t backend);
    ~GraphWorkspace();
    GraphWorkspace(const GraphWorkspace &) = delete;
    GraphWorkspace & operator=(const GraphWorkspace &) = delete;
    void add(ggml_cgraph * graph);
    void add(PreparedGraph & graph);
    // Register every graph before preparing; allocation addresses remain fixed
    // afterward. Graphs must stay alive through this call.
    void prepare();
    // Append one serially executed shape (plus its entry points) only if the
    // existing single buffer can hold it without moving any cached tensors.
    bool try_append(PreparedGraph & graph);
    // Start a new graph plan without dropping allocation capacity. Registered
    // PreparedGraphs are drained, invalidated and detached; reset them before
    // rebuilding. Raw graph callers must release their graphs/resources first.
    void reset();
    size_t bytes() const;
private:
    friend class PreparedGraph;
    void register_graph(PreparedGraph & graph);
    void forget(PreparedGraph & graph);
    ggml_backend_t backend_;
    std::unique_ptr<std::remove_pointer_t<ggml_gallocr_t>, decltype(&ggml_gallocr_free)> allocator_;
    std::vector<ggml_cgraph *> graphs_;
    std::vector<PreparedGraph *> prepared_graphs_;
    bool prepared_ = false;
};

} // namespace engine::core
