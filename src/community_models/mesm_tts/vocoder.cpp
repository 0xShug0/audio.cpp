#include "engine/community_models/mesm_tts/vocoder.h"

#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/core/prepared_graph.h"
#include "vocoder_values.h"

#include <ggml.h>
#include <ggml-alloc.h>

#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include <cstdio>
#include <fstream>

namespace engine::community_models::mesm_tts {

namespace {

// Tensor roles after the fold/classify passes.
enum class VocRole : uint8_t {
    kConst,   // value known at build time (folded); materialized once per graph build
    kInput,   // boundary input; set per run
    kPrefix,  // host-executed node over boundary inputs; output set per run
    kGGML,    // emitted ggml node
};

struct VocNodePlan {
    VocRole role = VocRole::kGGML;
    std::vector<int64_t> shape;  // logical shape (numpy order), valid for every role
    VocDType type = kVocF32;
    bool has_value = false;  // folded value (kConst only)
    std::vector<double> values;
    int64_t count() const {
        int64_t total = 1;
        for (auto dim : shape) total *= dim;
        return total;
    }
};

// ggml's 4-D view of a logical shape (numpy order -> fastest-first).
core::TensorShape shape_of_dims(const std::vector<int64_t> & dims) {
    if (dims.empty() || dims.size() > 4) throw std::runtime_error("mesm-tts vocoder ggml: tensor rank above 4");
    core::TensorShape shape;
    shape.rank = dims.size();
    for (size_t d = 0; d < dims.size(); ++d) shape.dims[d] = dims[d];
    return shape;
}

std::array<int64_t, 4> to_ne(const std::vector<int64_t> & shape) {
    if (shape.size() > 4) throw std::runtime_error("mesm-tts vocoder ggml: tensor rank above 4");
    std::array<int64_t, 4> ne{1, 1, 1, 1};
    for (size_t d = 0; d < shape.size(); ++d) ne[d] = shape[shape.size() - 1 - d];
    return ne;
}

bool same_ne(const ggml_tensor * t, const std::vector<int64_t> & shape) {
    if (t == nullptr) return false;
    const auto ne = to_ne(shape);
    for (int d = 0; d < 4; ++d)
        if (t->ne[d] != ne[static_cast<size_t>(d)]) return false;
    return true;
}

// numpy bool tensors travel as f32 0/1 masks inside ggml.
bool is_f32_like(VocDType type) { return type == kVocF32 || type == kVocBool; }

// The data-path i64/i32 tensors of these exports carry raw f32 values (the
// reference semantics store everything in doubles and only round integer
// reads, which are structural and fold at build time), so ggml may treat them
// as f32 numerics. f64 tensors never qualify: their precision is
// load-bearing.
// ggml dim holding numpy axis `axis` of a rank-`rank` tensor.
int ggml_dim_of(int rank, int axis) { return rank - 1 - axis; }

// Permutation bringing ggml dim `gdim` to position 0, plus its inverse.
void rotate_to_front(int rank, int gdim, std::array<int, 4> & perm, std::array<int, 4> & inv) {
    perm = {0, 1, 2, 3};
    inv = {0, 1, 2, 3};
    std::vector<int> order;
    order.push_back(gdim);
    for (int d = 0; d < rank; ++d)
        if (d != gdim) order.push_back(d);
    for (size_t d = 0; d < order.size() && d < 4; ++d) {
        perm[d] = order[d];
        inv[static_cast<size_t>(order[d])] = static_cast<int>(d);
    }
}

// Product of the dims before `axis` (the outer gather loop extent).
int64_t stdaccumulate_prefix(const std::vector<int64_t> & shape, int64_t axis) {
    int64_t total = 1;
    for (int64_t d = 0; d < axis; ++d) total *= shape[static_cast<size_t>(d)];
    return total;
}

bool is_numeric(VocDType type) {
    return is_f32_like(type) || type == kVocI32 || type == kVocI64;
}

const VocProgram *select_program(const assets::TensorSource & source) {
    // Phonon carries the content-noise modulation matrices; v2g is the
    // variant whose GGUF carries the gup front projection.
    if (source.has_tensor("dec.content.mod.weight")) return &prog_phonon::kProgram;
    if (source.has_tensor("dec.gfront.weight")) return &prog_v2g::kProgram;
    return &prog_v2f::kProgram;
}

}  // namespace

class Vocoder::Impl {
  public:
    Impl(const assets::TensorSource & source, const core::ExecutionContext & execution)
        : weights_(execution.backend(), execution.backend_type(), "mesm_tts.vocoder.weights", 8 * 1024 * 1024),
          graph_(execution, core::PreparedGraphConfig{"mesm_tts.vocoder", 64 * 1024 * 1024, 65536}) {
        program_ = select_program(source);
        for (int i = 0; i < program_->input_count; ++i)
            input_ids_[program_->input_names[i]] = program_->input_ids[i];
        for (int entry_index = 0; entry_index < program_->const_count; ++entry_index) {
            const auto & entry = program_->consts[entry_index];
            VocValue value;
            if (entry.gguf != nullptr) {
                auto tensor = source.require_f32_tensor(entry.gguf);
                value.type = kVocF32;
                value.data.assign(tensor.values.size(), 0.0);
                for (size_t i = 0; i < tensor.values.size(); ++i) value.data[i] = tensor.values[i];
                for (size_t d = 0; d < tensor.shape.rank; ++d)
                    value.shape.push_back(tensor.shape.dims[d]);
            } else {
                value.type = entry.type;
                value.shape.assign(entry.dims, entry.dims + entry.rank);
                value.data.assign(static_cast<size_t>(entry.count), 0.0);
                switch (entry.type) {
                    case kVocF32: {
                        const auto * src = static_cast<const float *>(entry.inline_data);
                        for (int64_t i = 0; i < entry.count; ++i) value.data[i] = static_cast<double>(src[i]);
                        break;
                    }
                    case kVocF64: {
                        const auto * src = static_cast<const double *>(entry.inline_data);
                        for (int64_t i = 0; i < entry.count; ++i) value.data[i] = src[i];
                        break;
                    }
                    case kVocI64: {
                        const auto * src = static_cast<const int64_t *>(entry.inline_data);
                        for (int64_t i = 0; i < entry.count; ++i) value.data[i] = i64_to_double(src[i]);
                        break;
                    }
                    default: {
                        const auto * src = static_cast<const int32_t *>(entry.inline_data);
                        for (int64_t i = 0; i < entry.count; ++i) value.data[i] = static_cast<double>(src[i]);
                        break;
                    }
                }
            }
            constants_[static_cast<size_t>(entry.id)] = std::move(value);
        }
        // Bind the program's immutable constants once through the framework
        // weight store -- including the transposed layouts ggml_mul_mat needs
        // -- so the runtime graph references persistent weight tensors and no
        // request ever restages them. Only the dynamic boundary inputs and
        // the shape-dependent folded values (gather indices, the length
        // scalar) are written per run.
        bind_weights();
    }

    // One store tensor per program constant, mirroring the staged layout the
    // runtime path used before (i32 stays i32, everything else is f32).
    ggml_tensor * store_constant(const core::TensorShape & shape, const VocValue & value) {
        if (value.type == kVocI32) {
            std::vector<int32_t> ints(value.data.size());
            for (size_t i = 0; i < ints.size(); ++i) ints[i] = static_cast<int32_t>(std::llround(value.data[i]));
            return weights_.make_tensor(shape, GGML_TYPE_I32, ints.data(), ints.size() * sizeof(int32_t)).tensor;
        }
        std::vector<float> floats(value.data.size());
        for (size_t i = 0; i < floats.size(); ++i) floats[i] = static_cast<float>(value.data[i]);
        return weights_.make_f32(shape, std::move(floats)).tensor;
    }

    void bind_weights() {
        for (const auto & [id, value] : constants_) {
            // Higher-rank constants never reach the ggml body (they fold or
            // stay in the host prefix); keep them out of the store as before.
            if (value.shape.size() > 4) continue;
            // Rank-0 scalars bind as {1}: to_ne() maps them to ne{1,1,1,1}
            // either way, and TensorShape requires rank >= 1.
            weight_tensors_[id] =
                store_constant(value.shape.empty() ? core::TensorShape::from_dims({1}) : shape_of_dims(value.shape),
                               value);
        }
        // Pre-transpose the matmul weights whose values are program constants
        // (frame-independent by construction). Folded-data weights are not
        // known until fold() runs and keep their per-build path.
        for (int node_index = 0; node_index < program_->node_count; ++node_index) {
            const auto & node = program_->nodes[static_cast<size_t>(node_index)];
            if (node.op != VocOp::MatMul || node.n_in < 2 || node.inputs[1] == 65535) continue;
            const size_t weight_id = static_cast<size_t>(node.inputs[1]);
            auto constant = constants_.find(weight_id);
            if (constant == constants_.end()) continue;
            std::vector<int64_t> weight_shape = constant->second.shape;
            while (weight_shape.size() > 2 && weight_shape[0] == 1) weight_shape.erase(weight_shape.begin());
            if (weight_shape.size() == 3 && weight_shape[0] > 1) {
                const int64_t batch = weight_shape[0], bk = weight_shape[1], bn = weight_shape[2];
                auto & slabs = matmul_batch_tensors_[weight_id];
                for (int64_t b = 0; b < batch; ++b) {
                    std::vector<float> transposed(static_cast<size_t>(bk) * bn);
                    for (int64_t i = 0; i < bk; ++i)
                        for (int64_t j = 0; j < bn; ++j)
                            transposed[static_cast<size_t>(j) * bk + i] =
                                static_cast<float>(constant->second.data[static_cast<size_t>(b) * bk * bn + i * bn + j]);
                    slabs.push_back(weights_.make_f32(core::TensorShape::from_dims({bn, bk}), std::move(transposed)).tensor);
                }
            } else if (weight_shape.size() == 2) {
                const int64_t k = weight_shape[0], n = weight_shape[1];
                std::vector<float> transposed(static_cast<size_t>(k) * n);
                for (int64_t i = 0; i < k; ++i)
                    for (int64_t j = 0; j < n; ++j)
                        transposed[static_cast<size_t>(j) * k + i] =
                            static_cast<float>(constant->second.data[static_cast<size_t>(i) * n + j]);
                // make_f32 reverses the logical shape: {n, k} stores the
                // row-major [N, K] mul_mat layout.
                matmul_weight_tensors_[weight_id] =
                    weights_.make_f32(core::TensorShape::from_dims({n, k}), std::move(transposed)).tensor;
            }
        }
        weights_.upload();
    }

    VocoderResult run(const VocoderInput & input) {
        auto resolved = resolve_input(input);
        const int64_t frames = resolved.frames;
        if (frames_ != frames) {
            try {
                build(frames);
            } catch (...) {
                frames_ = 0;  // the build reset the graph; force the next run to rebuild
                throw;
            }
        }        // Host prefix: the boundary-only control cone (f64 time base, integer
        // clamps, the ops ggml cannot represent) evaluated with the reference
        // semantics over the real boundary values.
        std::vector<VocValue> env(static_cast<size_t>(program_->tensor_count));
        for (size_t id = 0; id < plan_.size(); ++id) {
            const auto & plan = plan_[id];
            if (plan.role == VocRole::kConst && plan.has_value) env[id] = VocValue{plan.type, plan.shape, plan.values};
        }
        for (const auto & [name, id] : input_ids_) {
            auto it = resolved.by_name.find(name);
            if (it == resolved.by_name.end()) continue;
            VocValue value = VocValue::make(kVocF32, plan_[static_cast<size_t>(id)].shape);
            const std::vector<float> & src = it->second->data;
            std::copy(src.begin(), src.end(), value.data.begin());
            env[id] = std::move(value);
        }
        for (int node_index : prefix_nodes_) {
            const auto & node = program_->nodes[static_cast<size_t>(node_index)];
            try {
                env[node.output] = eval_node(node, env);
            } catch (const std::exception & error) {
                throw std::runtime_error(std::string("prefix node ") + std::to_string(node_index) + " op " +
                                         std::to_string((int)node.op) + " ins" + node_error_context(node, env) +
                                         ": " + error.what());
            }
        }

        for (const auto & [name, id] : input_ids_) {
            auto it = resolved.by_name.find(name);
            if (it == resolved.by_name.end()) continue;
            auto * tensor = input_tensors_[static_cast<size_t>(id)];
            if (tensor == nullptr) continue;  // prefix-only boundary input
            ggml_backend_tensor_set(tensor, it->second->data.data(), 0, ggml_nbytes(tensor));
        }
        // The staged constants and gather indices must be refreshed on every
        // run, not just when the graph is built: ggml frees a tensor's buffer
        // for reuse after its last use, so a previous compute of a reused
        // graph (same frame count) may have overwritten these inputs.
        stage_pending_sets();
        for (const auto & item : prefix_outputs_) {
            const auto & value = env[item.first];
            std::vector<float> staged(static_cast<size_t>(value.count()));
            for (size_t i = 0; i < staged.size(); ++i) staged[i] = static_cast<float>(value.data[i]);
            ggml_backend_tensor_set(item.second, staged.data(), 0, ggml_nbytes(item.second));
        }




        graph_.compute();



        VocoderResult result;
        result.frames = frames;
        result.waveform.resize(ggml_nelements(out_tensor_));
        ggml_backend_tensor_get(out_tensor_, result.waveform.data(), 0, ggml_nbytes(out_tensor_));
        return result;
    }

  private:
    struct ResolvedInput {
        int64_t frames = 0;
        std::unordered_map<std::string, const VocoderTensor *> by_name;
    };

    ResolvedInput resolve_input(const VocoderInput & input) {
        ResolvedInput resolved;
        for (const auto & tensor : input.tensors) resolved.by_name[tensor.name] = &tensor;
        const bool is_v2 = input_ids_.count("f0") != 0;
        int64_t frames = input.frames;
        if (frames == 0) {
            auto it = resolved.by_name.find(is_v2 ? "f0" : "energy");
            if (it == resolved.by_name.end() || it->second->data.empty() || it->second->data.size() % 2 != 0)
                throw std::invalid_argument("mesm-tts vocoder: cannot derive the frame count");
            frames = static_cast<int64_t>(it->second->data.size()) / 2;
        }
        if (frames < 1) throw std::invalid_argument("mesm-tts vocoder: invalid frame count");
        resolved.frames = frames;
        return resolved;
    }

    // ---- fold + classify + emit -------------------------------------------------

    void build(int64_t frames) {
        graph_.reset();
        plan_.assign(static_cast<size_t>(program_->tensor_count), VocNodePlan{});

        // Boundary layouts, exactly as the reference semantics bind them.
        const int64_t stft_frames = 4 * frames + 1;
        const bool is_v2 = input_ids_.count("f0") != 0;
        auto set_input_shape = [&](const char * name, std::vector<int64_t> shape) {
            auto it = input_ids_.find(name);
            if (it == input_ids_.end()) return;
            auto & plan = plan_[static_cast<size_t>(it->second)];
            plan.role = VocRole::kInput;
            plan.shape = std::move(shape);
            plan.type = kVocF32;
        };
        if (is_v2) {
            set_input_shape("head", {1, 4 * frames, 321});
            set_input_shape("f0", {1, 2 * frames});
            set_input_shape("noise", {2 * 75 * stft_frames});
        } else {
            set_input_shape("head", {1, 2 * frames, 962});
            set_input_shape("head_scalar", {1, 2 * frames, 96});
            set_input_shape("energy", {1, 2 * frames});
            set_input_shape("trunk", {1, 128, 2 * frames});
            set_input_shape("noise_content", {2, 2, 38, 8 * frames + 1});
            set_input_shape("noise_sample", {600 * frames});
            set_input_shape("noise_band76", {2, 76, stft_frames});
            set_input_shape("noise_band75", {2, 75, stft_frames});
        }
        if (input_ids_.count("len") != 0) {  // v2f/v2g synthesize the output length
            auto & plan = plan_[static_cast<size_t>(input_ids_["len"])];
            plan.role = VocRole::kConst;
            plan.shape = {1};
            plan.type = kVocI64;
            plan.has_value = true;
            plan.values = {static_cast<double>(600 * frames + 150)};
        }


        fold();
        classify();
        emit();
        // Only mark this frame count as prepared once the graph is fully
        // built and allocated: a failed build must leave the cache saying
        // "nothing prepared", so the next request rebuilds instead of
        // computing a graph that was never allocated.
        frames_ = frames;
    }

    // Resolves every node's shape/type and folds constant-only chains to
    // values. Data-dependent nodes are inferred in shape-only mode: no
    // numerical execution happens here beyond the constant cones, so graph
    // construction never runs the program's matrix multiplies on the host.
    // Shape-only placeholders are zero-filled, which is safe because no shape
    // in these exports depends on a data value, and the value consumers
    // (constant folding, the ggml emitter, the gather index tables) only read
    // tensors whose role is kConst.
    void fold() {
        std::vector<VocValue> env(static_cast<size_t>(program_->tensor_count));
        producer_.assign(static_cast<size_t>(program_->tensor_count), -1);
        for (const auto & [id, value] : constants_) {
            env[id] = value;
            auto & plan = plan_[id];
            if (plan.role != VocRole::kConst) {  // synthesized constants (len) win
                plan.role = VocRole::kConst;
                plan.shape = value.shape;
                plan.type = value.type;
                plan.has_value = true;
                plan.values = value.data;
            } else {
                env[id] = plan.values.empty() ? value : VocValue{plan.type, plan.shape, plan.values};
            }
        }
        for (size_t id = 0; id < plan_.size(); ++id) {
            auto & plan = plan_[id];
            if (plan.role == VocRole::kInput) env[id] = VocValue::make(kVocF32, plan.shape);
            if (plan.role == VocRole::kConst && plan.has_value && env[id].data.empty()) {
                // Synthesized constants (the len boundary) live only in plan_.
                env[id] = VocValue{plan.type, plan.shape, plan.values};
            }
        }
        for (int node_index = 0; node_index < program_->node_count; ++node_index) {
            const auto & node = program_->nodes[static_cast<size_t>(node_index)];

            producer_[node.output] = node_index;
            bool all_const = true;
            for (uint16_t i = 0; i < node.n_in; ++i) {
                if (node.inputs[i] == 65535) continue;
                if (plan_[node.inputs[i]].role != VocRole::kConst) all_const = false;
            }
            if (node.op == VocOp::Shape) all_const = true;  // shapes are always known
            VocValue out;
            try {
                out = eval_node(node, env, all_const);
            } catch (const std::exception & error) {
                throw std::runtime_error(std::string("fold node ") + std::to_string(node_index) + " op " +
                                         std::to_string((int)node.op) + " ins" + node_error_context(node, env) +
                                         ": " + error.what());
            }
            auto & plan = plan_[node.output];
            plan.shape = out.shape;
            plan.type = out.type;
            if (all_const) {
                plan.role = VocRole::kConst;
                plan.has_value = true;
                plan.values = out.data;
            }
            env[node.output] = std::move(out);
        }
    }

    // Whether one node can be represented in ggml given operand/output types.
    // The ggml CPU kernels here are f32-only for elementwise/unary work; the
    // export-specific f64/integer cones fall back to the host prefix.
    static bool emit_ok(const VocNode & node, const std::vector<VocNodePlan> & plan) {
        auto type_of = [&](uint16_t i) {
            return node.inputs[i] == 65535 ? VocDType::kVocF32 : plan[static_cast<size_t>(node.inputs[i])].type;
        };
        const auto out_type = plan[static_cast<size_t>(node.output)].type;
        auto all_numeric = [&]() {
            for (uint16_t i = 0; i < node.n_in; ++i)
                if (!is_numeric(type_of(i))) return false;
            return true;
        };
        switch (node.op) {
            case VocOp::Add:
            case VocOp::Sub:
            case VocOp::Mul:
            case VocOp::Div:
            case VocOp::Min:
            case VocOp::Sin:
            case VocOp::Cos:
            case VocOp::Exp:
            case VocOp::Sqrt:
            case VocOp::Floor:
            case VocOp::Round:
            case VocOp::Tanh:
            case VocOp::Equal:
            case VocOp::Less:
            case VocOp::Greater:
            case VocOp::Clip:
            case VocOp::Where:
            case VocOp::Concat:
            case VocOp::MatMul:
                return all_numeric() && is_numeric(out_type);
            case VocOp::Cast: {
                // f64 casts stay in the prefix; the rest map to identity or
                // ggml_cast (f32 <-> i32).
                return is_numeric(type_of(0)) && is_numeric(out_type);
            }
            case VocOp::Transpose:
                return is_numeric(type_of(0));
            case VocOp::Reshape:
            case VocOp::Unsqueeze:
            case VocOp::Expand:
                // The trailing operands are build-time shape/index vectors;
                // only the data operand reaches ggml.
                return is_numeric(type_of(0));
            case VocOp::Gather: {
                // Only constant-index gathers lower to ggml; data-dependent
                // indices (the f0 table lookups) stay in the host prefix.
                if (node.n_in < 2 || node.inputs[1] == 65535) return false;
                if (!plan[static_cast<size_t>(node.inputs[1])].has_value) return false;
                return is_numeric(type_of(0));
            }
            case VocOp::Slice:
            case VocOp::Pad:
                return is_numeric(type_of(0));
            case VocOp::ReduceSum:
                // f32 sums lower to sum_rows over a permuted reduction axis;
                // the axes operand is a build-time constant.
                return is_numeric(type_of(0));
            default:
                return false;  // CumSum/Reduce*/Shape/Range/ConstantOfShape fold or stay in the prefix
        }
    }

    // Marks the nodes ggml cannot represent as host-prefix nodes, then checks
    // the prefix stays over boundary inputs and constants only, and that its
    // non-f32 outputs never feed the ggml body.
    void classify() {
        std::vector<bool> is_prefix(static_cast<size_t>(program_->node_count), false);
        for (int node_index = 0; node_index < program_->node_count; ++node_index) {
            const auto & node = program_->nodes[static_cast<size_t>(node_index)];
            if (plan_[node.output].role == VocRole::kConst) continue;
            const bool ok = emit_ok(node, plan_);
            if (!ok) {

                is_prefix[static_cast<size_t>(node_index)] = true;
                plan_[node.output].role = VocRole::kPrefix;
            }
        }
        // Closure, two rules:
        //  - a ggml node consuming a non-f32 prefix output cannot run in ggml
        //    either (no f64 tensors there), so it joins the prefix;
        //  - a node feeding a prefix node must be host-visible too (the prefix
        //    runs mid-graph, where ggml values are not readable), so the whole
        //    producer cone of a prefix's data inputs joins as well.
        std::vector<std::vector<int>> consumers(static_cast<size_t>(program_->tensor_count));
        for (int node_index = 0; node_index < program_->node_count; ++node_index) {
            const auto & node = program_->nodes[static_cast<size_t>(node_index)];
            for (uint16_t i = 0; i < node.n_in; ++i) {
                if (node.inputs[i] == 65535) continue;
                consumers[static_cast<size_t>(node.inputs[i])].push_back(node_index);
            }
        }
        bool changed = true;
        while (changed) {
            changed = false;
            for (int node_index = 0; node_index < program_->node_count; ++node_index) {
                if (is_prefix[static_cast<size_t>(node_index)]) continue;
                const auto & node = program_->nodes[static_cast<size_t>(node_index)];
                if (plan_[node.output].role == VocRole::kConst) continue;
                bool bad = false;
                for (int consumer : consumers[static_cast<size_t>(node.output)]) {
                    if (is_prefix[static_cast<size_t>(consumer)]) {
                        bad = true;
                        break;
                    }
                    const auto & consumer_node = program_->nodes[static_cast<size_t>(consumer)];
                    for (uint16_t i = 0; i < consumer_node.n_in && !bad; ++i) {
                        if (consumer_node.inputs[i] == 65535) continue;
                        const auto & in = plan_[static_cast<size_t>(consumer_node.inputs[i])];
                        if (in.role == VocRole::kPrefix && in.type == kVocF64) bad = true;
                    }
                }
                if (bad) {
                    is_prefix[static_cast<size_t>(node_index)] = true;
                    plan_[node.output].role = VocRole::kPrefix;
                    changed = true;
                }
            }
        }
        prefix_nodes_.clear();
        for (int node_index = 0; node_index < program_->node_count; ++node_index) {
            if (!is_prefix[static_cast<size_t>(node_index)]) continue;
            const auto & node = program_->nodes[static_cast<size_t>(node_index)];
            for (uint16_t i = 0; i < node.n_in; ++i) {
                if (node.inputs[i] == 65535) continue;
                if (plan_[static_cast<size_t>(node.inputs[i])].role == VocRole::kGGML)
                    throw std::runtime_error("mesm-tts vocoder ggml: prefix node " + std::to_string(node_index) +
                                             " consumes a ggml tensor (t" + std::to_string(node.inputs[i]) + ")");
            }
            prefix_nodes_.push_back(node_index);
        }
    }

    void emit() {
        auto context = graph_.build_context();
        ctx_ = context.ggml;
        emitted_.assign(static_cast<size_t>(program_->tensor_count), nullptr);
        input_tensors_.assign(static_cast<size_t>(program_->tensor_count), nullptr);
        const_tensors_.assign(static_cast<size_t>(program_->tensor_count), nullptr);
        matmul_weights_.clear();
        scalar_cache_.clear();
        pending_sets_.clear();
        prefix_outputs_.clear();

        // Prefix outputs only need a ggml tensor when the ggml body consumes
        // them; prefix-internal tensors stay host-side.
        // Boundary inputs and prefix outputs only need a ggml tensor when the
        // ggml body consumes them; host-only values stay out of the graph.
        std::vector<bool> prefix_fed(static_cast<size_t>(program_->tensor_count), false);
        for (int node_index = 0; node_index < program_->node_count; ++node_index) {
            if (std::binary_search(prefix_nodes_.begin(), prefix_nodes_.end(), node_index)) continue;
            const auto & node = program_->nodes[static_cast<size_t>(node_index)];
            if (plan_[node.output].role == VocRole::kConst) continue;  // folded; consumes nothing at runtime
            for (uint16_t i = 0; i < node.n_in; ++i) {
                if (node.inputs[i] == 65535) continue;
                const auto role = plan_[static_cast<size_t>(node.inputs[i])].role;
                if (role == VocRole::kPrefix || role == VocRole::kInput)
                    prefix_fed[static_cast<size_t>(node.inputs[i])] = true;
            }
        }
        for (size_t id = 0; id < plan_.size(); ++id) {
            auto & plan = plan_[id];
            if (plan.role == VocRole::kInput) {
                if (!prefix_fed[id]) continue;  // prefix-only boundary input
                const auto ne = to_ne(plan.shape);
                auto * tensor = ggml_new_tensor_4d(ctx_, GGML_TYPE_F32, ne[0], ne[1], ne[2], ne[3]);
                ggml_set_input(tensor);
                input_tensors_[id] = tensor;
                continue;
            }
            if (plan.role != VocRole::kPrefix || !prefix_fed[id]) continue;
            if (!is_numeric(plan.type))
                throw std::runtime_error("mesm-tts vocoder ggml: prefix output t" + std::to_string(id) +
                                         " feeds ggml with a non-numeric type");
            const auto ne = to_ne(plan.shape);
            auto * tensor = ggml_new_tensor_4d(ctx_, GGML_TYPE_F32, ne[0], ne[1], ne[2], ne[3]);
            ggml_set_input(tensor);
            input_tensors_[id] = tensor;
            prefix_outputs_.emplace_back(id, tensor);
        }

        std::vector<bool> in_prefix(static_cast<size_t>(program_->node_count), false);
        for (int node_index : prefix_nodes_) in_prefix[static_cast<size_t>(node_index)] = true;
        for (int node_index = 0; node_index < program_->node_count; ++node_index) {
            if (in_prefix[static_cast<size_t>(node_index)]) continue;
            const auto & node = program_->nodes[static_cast<size_t>(node_index)];
            if (plan_[node.output].role == VocRole::kConst) continue;
            debug_node_index = node_index;
            emitted_[node.output] = emit_node(node);
            if (emitted_[node.output] != nullptr && !same_ne(emitted_[node.output], plan_[node.output].shape))
                throw std::runtime_error("mesm-tts vocoder ggml: internal shape mismatch for t" +
                                         std::to_string(node.output) + " at node " + std::to_string(node_index));
        }

        out_tensor_ = emitted_[static_cast<size_t>(program_->out_waveform)];
        if (out_tensor_ == nullptr)
            throw std::runtime_error("mesm-tts vocoder ggml: waveform output folded away");
        ggml_set_output(out_tensor_);
        ggml_build_forward_expand(graph_.graph(), out_tensor_);
        graph_.allocate();
        stage_pending_sets();
    }

    // (Re)write every staged constant and index tensor from its folded
    // values. Called once after the graph is built and again before every
    // compute, because ggml buffer reuse can clobber these inputs between
    // runs of a reused graph.
    void stage_pending_sets() {
        for (const auto & item : pending_sets_) {
            if (item.integer) {
                std::vector<int32_t> staged(item.values.size());
                for (size_t i = 0; i < staged.size(); ++i)
                    staged[i] = static_cast<int32_t>(std::llround(item.values[i]));
                ggml_backend_tensor_set(item.tensor, staged.data(), 0, ggml_nbytes(item.tensor));
            } else {
                std::vector<float> staged(item.values.size());
                for (size_t i = 0; i < staged.size(); ++i) staged[i] = static_cast<float>(item.values[i]);
                ggml_backend_tensor_set(item.tensor, staged.data(), 0, ggml_nbytes(item.tensor));
            }
        }
    }

    // ---- operand materialization -------------------------------------------------

    // A folded constant as a ggml f32 (or i32, for gather indices) tensor.
    // Program constants are already bound in the weight store; only values
    // that exist solely after folding (the length scalar, folded data) are
    // materialized per build and restaged per run.
    ggml_tensor * const_tensor(size_t id) {
        auto bound = weight_tensors_.find(id);
        if (bound != weight_tensors_.end()) return bound->second;
        auto & cached = const_tensors_[id];
        if (cached != nullptr) return cached;
        const auto & plan = plan_[id];
        if (!plan.has_value)
            throw std::runtime_error("mesm-tts vocoder ggml: constant t" + std::to_string(id) + " has no value");
        const bool as_i32 = plan.type == kVocI32;
        const auto ne = to_ne(plan.shape);
        auto * tensor = ggml_new_tensor_4d(ctx_, as_i32 ? GGML_TYPE_I32 : GGML_TYPE_F32, ne[0], ne[1], ne[2], ne[3]);
        pending_sets_.push_back(PendingSet{tensor, plan.values, as_i32});
        cached = tensor;
        return tensor;
    }

    ggml_tensor * operand(int64_t id) {
        switch (plan_[static_cast<size_t>(id)].role) {
            case VocRole::kConst: return const_tensor(static_cast<size_t>(id));
            case VocRole::kInput:
            case VocRole::kPrefix: return input_tensors_[static_cast<size_t>(id)];
            default: return emitted_[static_cast<size_t>(id)];
        }
    }

    ggml_tensor * reshaped_to(ggml_tensor * tensor, const std::vector<int64_t> & shape) {
        if (same_ne(tensor, shape)) return tensor;
        if (!ggml_is_contiguous(tensor)) tensor = ggml_cont(ctx_, tensor);  // reshape requires contiguity
        const auto ne = to_ne(shape);
        switch (shape.size()) {
            case 1: return ggml_reshape_1d(ctx_, tensor, ne[0]);
            case 2: return ggml_reshape_2d(ctx_, tensor, ne[0], ne[1]);
            case 3: return ggml_reshape_3d(ctx_, tensor, ne[0], ne[1], ne[2]);
            default: return ggml_reshape_4d(ctx_, tensor, ne[0], ne[1], ne[2], ne[3]);
        }
    }

    // Materializes `tensor` at the logical output shape when ggml would not
    // derive it from src0 (binary ops take the output shape from src0).
    ggml_tensor * fit(ggml_tensor * tensor, const std::vector<int64_t> & shape) {
        if (same_ne(tensor, shape)) return tensor;
        // ggml tensors are always 4-D; extent-1 dims repeat straight up.
        const auto ne = to_ne(shape);
        return ggml_repeat_4d(ctx_, tensor, ne[0], ne[1], ne[2], ne[3]);
    }

    // Unary kernels require contiguous rows; strided views (slices, gathered
    // slabs) are materialized first.
    ggml_tensor * contig(ggml_tensor * tensor) {
        if (tensor == nullptr || ggml_is_contiguous_rows(tensor)) return tensor;
        return ggml_cont(ctx_, tensor);
    }

    ggml_tensor * scalar_tensor(double value) {
        for (const auto & item : scalar_cache_)
            if (item.first == value) return item.second;
        auto * tensor = ggml_new_tensor_4d(ctx_, GGML_TYPE_F32, 1, 1, 1, 1);
        pending_sets_.push_back(PendingSet{tensor, std::vector<double>{value}, false});
        scalar_cache_.emplace_back(value, tensor);
        return tensor;
    }

    ggml_tensor * binary(int kind, ggml_tensor * a, ggml_tensor * b, const std::vector<int64_t> & shape) {
        // ggml takes the output shape from src0 and only broadcasts operands
        // that are smaller in every dim; a true outer broadcast (e.g. [1, 76]
        // x [689]) materializes both sides at the output shape instead.
        auto all_ones = [](const ggml_tensor * t) {
            return t->ne[0] == 1 && t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1;
        };
        if (!same_ne(a, shape)) a = fit(a, shape);
        if (b != nullptr && !all_ones(b) && !same_ne(b, shape)) b = fit(b, shape);
        // Strided views (transposed slices, gathered slabs) are not safe to
        // feed into elementwise kernels directly; materialize when needed.
        a = contig(a);
        if (b != nullptr && !all_ones(b)) b = contig(b);
        switch (kind) {
            case 0: return ggml_add(ctx_, a, b);
            case 1: return ggml_sub(ctx_, a, b);
            case 2: return ggml_mul(ctx_, a, b);
            default: return ggml_div(ctx_, a, b);
        }
    }

    // The compare node's f32 0/1 mask, exactly matching the reference
    // predicate: f32 subtraction of distinct f32 values never rounds to zero,
    // and step(0) == 0 keeps the comparisons strict.
    ggml_tensor * mask_of(const VocNode & node) {
        ggml_tensor * a = contig(reshaped_to(operand(static_cast<int64_t>(node.inputs[0])),
                                              plan_[static_cast<size_t>(node.inputs[0])].shape));
        ggml_tensor * b = nullptr;
        if (node.n_in > 1 && node.inputs[1] != 65535)
            b = contig(reshaped_to(operand(static_cast<int64_t>(node.inputs[1])),
                                    plan_[static_cast<size_t>(node.inputs[1])].shape));
        const auto & out_shape = plan_[static_cast<size_t>(node.output)].shape;
        switch (node.op) {
            case VocOp::Greater:
                return ggml_step(ctx_, binary(1, a, b, out_shape));
            case VocOp::Less: {
                if (!b) throw std::runtime_error("mesm-tts vocoder ggml: Less without a second operand");
                return ggml_step(ctx_, binary(1, b, a, out_shape));
            }
            default: {
                // equal(a, b): |a - b| is exactly 0 iff a == b. Clamp the
                // magnitude at 1 so any nonzero difference enters step's
                // positive region, then invert.
                if (!b) throw std::runtime_error("mesm-tts vocoder ggml: Equal without a second operand");
                ggml_tensor * magnitude = ggml_abs(ctx_, binary(1, a, b, out_shape));
                ggml_tensor * clamped =
                    ggml_sub(ctx_, magnitude, ggml_relu(ctx_, ggml_sub(ctx_, magnitude, scalar_tensor(1.0))));
                // 1 - step(x) == -1 * (step(x) - 1); ggml broadcasts only the
                // smaller operand (src1), so keep the big tensor as src0.
                return ggml_scale(ctx_, ggml_sub(ctx_, ggml_step(ctx_, clamped), scalar_tensor(1.0)), -1.0F);
            }
        }
    }

    ggml_tensor * emit_node(const VocNode & node) {

        const auto & out_plan = plan_[static_cast<size_t>(node.output)];
        auto input = [&](uint16_t i) -> ggml_tensor * {
            return node.inputs[i] == 65535 ? nullptr : operand(static_cast<int64_t>(node.inputs[i]));
        };
        auto shape_of_in = [&](uint16_t i) { return plan_[static_cast<size_t>(node.inputs[i])].shape; };

        switch (node.op) {
            case VocOp::Add: return binary(0, input(0), input(1), out_plan.shape);
            case VocOp::Sub: return binary(1, input(0), input(1), out_plan.shape);
            case VocOp::Mul: return binary(2, input(0), input(1), out_plan.shape);
            case VocOp::Div: return binary(3, input(0), input(1), out_plan.shape);
            case VocOp::Min: {
                // min(a, b) = 0.5 * ((a + b) - |a - b|) over the broadcast shape.
                ggml_tensor * a = reshaped_to(input(0), shape_of_in(0));
                ggml_tensor * b = reshaped_to(input(1), shape_of_in(1));
                ggml_tensor * sum = binary(0, a, b, out_plan.shape);
                ggml_tensor * diff = binary(1, a, b, out_plan.shape);
                return ggml_scale(ctx_, ggml_sub(ctx_, sum, ggml_abs(ctx_, diff)), 0.5F);
            }
            case VocOp::Sin: return ggml_sin(ctx_, contig(input(0)));
            case VocOp::Cos: return ggml_cos(ctx_, contig(input(0)));
            case VocOp::Exp: return ggml_exp(ctx_, contig(input(0)));
            case VocOp::Sqrt: return ggml_sqrt(ctx_, contig(input(0)));
            case VocOp::Floor: return ggml_floor(ctx_, contig(input(0)));
            case VocOp::Round: return ggml_round(ctx_, contig(input(0)));
            case VocOp::Tanh: return ggml_tanh(ctx_, contig(input(0)));
            case VocOp::Equal:
            case VocOp::Less:
            case VocOp::Greater:
                return mask_of(node);
            case VocOp::Cast: {
                ggml_tensor * a = input(0);
                const VocDType src = plan_[static_cast<size_t>(node.inputs[0])].type;
                // i64 containers pass their f32 values through untouched; the
                // only real conversion ggml performs is f32 <-> i32.
                if (src == kVocI64 || out_plan.type == kVocI64) return a;
                if (out_plan.type == kVocI32 && src != kVocI32) return ggml_cast(ctx_, a, GGML_TYPE_I32);
                if (out_plan.type == kVocF32 && src == kVocI32) return ggml_cast(ctx_, a, GGML_TYPE_F32);
                return a;
            }
            case VocOp::Clip: {
                // ONNX Clip bounds are scalar constants in these exports; the
                // the reference semantics treat a missing bound as +/- infinity.
                float lo = -std::numeric_limits<float>::infinity();
                float hi = std::numeric_limits<float>::infinity();
                if (node.n_in > 1 && node.inputs[1] != 65535) {
                    const auto & plan = plan_[static_cast<size_t>(node.inputs[1])];
                    if (!plan.has_value || plan.values.empty())
                        throw std::runtime_error("mesm-tts vocoder ggml: Clip bound without a value");
                    lo = static_cast<float>(plan.values[0]);
                }
                if (node.n_in > 2 && node.inputs[2] != 65535) {
                    const auto & plan = plan_[static_cast<size_t>(node.inputs[2])];
                    if (!plan.has_value || plan.values.empty())
                        throw std::runtime_error("mesm-tts vocoder ggml: Clip bound without a value");
                    hi = static_cast<float>(plan.values[0]);
                }
                return ggml_clamp(ctx_, input(0), lo, hi);
            }
            case VocOp::Where: {
                // where(cond, x, y) = x*m + y*(1 - m) with the 0/1 mask m; for
                // m exactly 0 or 1 the arithmetic is an exact select.
                ggml_tensor * m = nullptr;
                const size_t cond_id = static_cast<size_t>(node.inputs[0]);
                if (plan_[cond_id].role == VocRole::kConst) {
                    m = const_tensor(cond_id);
                } else if (plan_[cond_id].role != VocRole::kGGML) {
                    m = operand(static_cast<int64_t>(node.inputs[0]));  // prefix mask, already f32 0/1
                } else {
                    const int producer = producer_[cond_id];
                    if (producer < 0)
                        throw std::runtime_error("mesm-tts vocoder ggml: Where without a mask producer");
                    m = mask_of(program_->nodes[static_cast<size_t>(producer)]);
                }
                ggml_tensor * x = reshaped_to(input(1), shape_of_in(1));
                ggml_tensor * y = reshaped_to(input(2), shape_of_in(2));
                ggml_tensor * xm = binary(2, x, m, out_plan.shape);
                ggml_tensor * ym = binary(2, y, binary(1, scalar_tensor(1.0), m, out_plan.shape), out_plan.shape);
                return binary(0, xm, ym, out_plan.shape);
            }
            case VocOp::MatMul:
                return emit_matmul(node);
            case VocOp::Concat: {
                int axis = node.attrs.v[0];
                if (axis < 0) axis += static_cast<int>(shape_of_in(0).size());
                // ggml numbers dims fastest-first: numpy axis a of a rank-r
                // operand is ggml dim r - 1 - a.
                axis = static_cast<int>(shape_of_in(0).size()) - 1 - axis;
                ggml_tensor * acc = contig(reshaped_to(input(0), shape_of_in(0)));

                for (uint16_t i = 1; i < node.n_in; ++i) {
                    ggml_tensor * part = contig(reshaped_to(input(i), shape_of_in(i)));

                    acc = ggml_concat(ctx_, acc, part, axis);
                }
                return reshaped_to(acc, out_plan.shape);
            }
            case VocOp::Transpose: {
                std::vector<int64_t> perm;
                const auto & in_shape = shape_of_in(0);
                if (node.attrs.kind == 1) {
                    perm.assign(node.attrs.v, node.attrs.v + in_shape.size());
                } else {
                    perm.resize(in_shape.size());
                    for (size_t d = 0; d < perm.size(); ++d) perm[d] = static_cast<int64_t>(perm.size() - 1 - d);
                }
                // ONNX perm is in numpy axes (out axis d takes in axis
                // perm[d]). ggml_permute wants scatter args in its own
                // fastest-first dims: input ggml dim i feeds output dim
                // r-1-perm_inv[r-1-i].
                std::array<int, 4> axes{0, 1, 2, 3};
                const int rank = static_cast<int>(perm.size());
                std::vector<int> perm_inv(static_cast<size_t>(rank), 0);
                for (int d = 0; d < rank; ++d) perm_inv[static_cast<size_t>(perm[static_cast<size_t>(d)])] = d;
                for (int k = 0; k < rank && k < 4; ++k)
                    axes[k] = rank - 1 - perm_inv[static_cast<size_t>(rank - 1 - k)];

                return ggml_permute(ctx_, contig(input(0)), axes[0], axes[1], axes[2], axes[3]);
            }
            case VocOp::Reshape:
            case VocOp::Unsqueeze:
                return reshaped_to(input(0), out_plan.shape);
            case VocOp::Gather:
                return emit_gather(node);
            case VocOp::Slice:
                return emit_slice(node);
            case VocOp::Expand: {
                ggml_tensor * a = input(0);
                if (same_ne(a, out_plan.shape)) return a;
                const auto ne = to_ne(out_plan.shape);
                return ggml_repeat_4d(ctx_, a, ne[0], ne[1], ne[2], ne[3]);
            }
            case VocOp::Pad:
                return emit_pad(node);
            case VocOp::ReduceSum:
                return emit_reduce_sum(node);
            default:
                throw std::runtime_error("mesm-tts vocoder ggml: node cannot be emitted (op " +
                                         std::to_string((int)node.op) + ")");
        }
    }

    static int64_t k_shape_last2(const std::vector<int64_t> & shape) {
        return shape.empty() ? 0 : shape[shape.size() - 2];
    }

    ggml_tensor * emit_matmul(const VocNode & node) {
        const auto & a_shape = plan_[static_cast<size_t>(node.inputs[0])].shape;
        const auto & b_shape = plan_[static_cast<size_t>(node.inputs[1])].shape;
        const auto & out_shape = plan_[static_cast<size_t>(node.output)].shape;
        if (a_shape.size() < 2 || b_shape.size() < 2)
            throw std::runtime_error("mesm-tts vocoder ggml: MatMul rank below 2");
        // A leading singleton batch dim on the weight is an ONNX broadcast
        // artifact; the weight itself is a plain [K, N] matrix.
        std::vector<int64_t> weight_shape = b_shape;
        while (weight_shape.size() > 2 && weight_shape[0] == 1) weight_shape.erase(weight_shape.begin());
        // True batched weight ([B, K, N] against activation [B, M, K]): run one
        // plain mul_mat per batch and stack the results. The exports use this
        // for the parallel noise streams (B == 2).
        if (weight_shape.size() == 3 && weight_shape[0] > 1) {
            const size_t weight_id = static_cast<size_t>(node.inputs[1]);
            const int64_t batch = weight_shape[0];
            const int64_t bk = weight_shape[1];
            const int64_t bn = weight_shape[2];
            const bool activation_batched = a_shape.size() == 3 && a_shape[0] == batch && a_shape[2] == bk;
            const bool activation_shared = a_shape.size() == 2 && a_shape[1] == bk;
            if (!activation_batched && !activation_shared) {
                std::string shapes = "a=[";
                for (auto d : a_shape) shapes += std::to_string(d) + ",";
                shapes += "] b=[";
                for (auto d : b_shape) shapes += std::to_string(d) + ",";
                throw std::runtime_error("mesm-tts vocoder ggml: batched MatMul activation shape mismatch at node " +
                                         std::to_string(debug_node_index) + " " + shapes);
            }
            const int64_t m = activation_batched ? a_shape[1] : a_shape[0];
            // The weight may be a raw constant or a folded build-time value.
            const bool weight_const = plan_[weight_id].has_value;
            ggml_tensor * activation = operand(static_cast<int64_t>(node.inputs[0]));
            // A rank-2 activation broadcasts across the batch (ONNX matmul
            // semantics); a rank-3 one carries the batch dimension.
            activation = contig(reshaped_to(activation, activation_batched ? std::vector<int64_t>{batch, m, bk}
                                                                           : std::vector<int64_t>{m, bk}));
            ggml_tensor * acc = nullptr;
            for (int64_t b = 0; b < batch; ++b) {
                ggml_tensor * act_b = ggml_view_2d(
                    ctx_, activation, bk, m, static_cast<size_t>(bk) * ggml_type_size(GGML_TYPE_F32),
                    static_cast<size_t>(activation_batched ? b * m * bk : 0) * ggml_type_size(GGML_TYPE_F32));
                ggml_tensor * w_b = nullptr;
                auto bound = matmul_batch_tensors_.find(weight_id);
                if (bound != matmul_batch_tensors_.end() && static_cast<size_t>(b) < bound->second.size()) {
                    // Program-constant batched weight: the per-slab [N, K]
                    // transposes were bound once in the weight store.
                    w_b = bound->second[static_cast<size_t>(b)];
                } else if (weight_const) {
                    const auto & values = plan_[weight_id].values;
                    if (values.size() != static_cast<size_t>(batch) * bk * bn)
                        throw std::runtime_error("mesm_tts vocoder ggml: batched MatMul weight size mismatch");
                    std::vector<double> transposed(static_cast<size_t>(bk) * bn);
                    for (int64_t i = 0; i < bk; ++i)
                        for (int64_t j = 0; j < bn; ++j)
                            transposed[static_cast<size_t>(j) * bk + i] =
                                values[static_cast<size_t>(b) * bk * bn + i * bn + j];
                    auto * tensor = ggml_new_tensor_4d(ctx_, GGML_TYPE_F32, bk, bn, 1, 1);
                    pending_sets_.push_back(PendingSet{tensor, std::move(transposed), false});
                    w_b = tensor;
                } else {
                    // The slab is a contiguous [bk, bn] numpy block: ggml dims
                    // (bn, bk); transpose to the (K, N) layout mul_mat wants.
                    ggml_tensor * full = contig(operand(static_cast<int64_t>(node.inputs[1])));
                    ggml_tensor * slab = ggml_view_2d(
                        ctx_, full, bn, bk, static_cast<size_t>(bn) * ggml_type_size(GGML_TYPE_F32),
                        static_cast<size_t>(b) * bk * bn * ggml_type_size(GGML_TYPE_F32));
                    w_b = ggml_cont(ctx_, ggml_transpose(ctx_, slab));
                }
                ggml_tensor * out_b =
                    ggml_reshape_3d(ctx_, ggml_mul_mat(ctx_, w_b, act_b), bn, m, 1);
                acc = (acc == nullptr) ? out_b : ggml_concat(ctx_, acc, out_b, 2);
            }
            return reshaped_to(acc, out_shape);
        }
        if (weight_shape.size() != 2) {
            std::string shapes = "a=[";
            for (auto d : a_shape) shapes += std::to_string(d) + ",";
            shapes += "] b=[";
            for (auto d : b_shape) shapes += std::to_string(d) + ",";
            shapes += "] out=[";
            for (auto d : out_shape) shapes += std::to_string(d) + ",";
            throw std::runtime_error("mesm-tts vocoder ggml: batched MatMul weights are not supported at node " +
                                     std::to_string(debug_node_index) + " " + shapes);
        }
        const int64_t k = weight_shape[weight_shape.size() - 2];
        const int64_t n = weight_shape[weight_shape.size() - 1];
        // ggml_mul_mat(a, b) computes b * a^T: the [K, N] weight goes in as an
        // [N, K] tensor, the [.., M, K] activation as rows.
        ggml_tensor * weight = nullptr;
        const size_t weight_id = static_cast<size_t>(node.inputs[1]);
        if (plan_[weight_id].role == VocRole::kConst) {
            auto bound = matmul_weight_tensors_.find(weight_id);
            if (bound != matmul_weight_tensors_.end()) {
                // The [N, K] transpose is a program-constant weight, bound
                // once in the weight store at construction.
                weight = bound->second;
            } else {
                auto it = matmul_weights_.find(weight_id);
                if (it == matmul_weights_.end()) {
                    const auto & values = plan_[weight_id].values;
                    if (values.size() != static_cast<size_t>(k) * n)
                        throw std::runtime_error("mesm-tts vocoder ggml: MatMul weight size mismatch");
                    std::vector<double> transposed(static_cast<size_t>(k) * n);
                    for (int64_t i = 0; i < k; ++i)
                        for (int64_t j = 0; j < n; ++j)
                            transposed[static_cast<size_t>(j) * k + i] = values[static_cast<size_t>(i) * n + j];
                    auto * tensor = ggml_new_tensor_4d(ctx_, GGML_TYPE_F32, k, n, 1, 1);
                    pending_sets_.push_back(PendingSet{tensor, std::move(transposed), false});
                    it = matmul_weights_.emplace(weight_id, tensor).first;
                }
                weight = it->second;
            }
        } else {
            weight = ggml_cont(ctx_, ggml_transpose(ctx_, operand(static_cast<int64_t>(node.inputs[1]))));
        }
        ggml_tensor * activation = operand(static_cast<int64_t>(node.inputs[0]));
        const int64_t m = a_shape[a_shape.size() - 2];
        int64_t rows = m;
        for (size_t d = 0; d + 2 < a_shape.size(); ++d) rows *= a_shape[d];
        activation = reshaped_to(activation, {rows, k});
        ggml_tensor * out = ggml_mul_mat(ctx_, weight, activation);
        return reshaped_to(out, out_shape);
    }

    ggml_tensor * emit_gather(const VocNode & node) {
        // Every Gather in these exports indexes with build-time-constant
        // tensors, so the selection lowers to a static set of strided views
        // concatenated in output order. That covers any axis/rank combination
        // (including the scalar-index selects that drop the axis) without
        // fighting ggml's row-oriented get_rows layout.
        const auto & data_shape = plan_[static_cast<size_t>(node.inputs[0])].shape;
        const auto & out_shape = plan_[static_cast<size_t>(node.output)].shape;
        int axis = node.attrs.v[0];
        if (axis < 0) axis += static_cast<int>(data_shape.size());
        const auto & index_plan = plan_[static_cast<size_t>(node.inputs[1])];
        if (!index_plan.has_value)
            throw std::runtime_error("mesm-tts vocoder ggml: Gather with data-dependent indices at node " + std::to_string(debug_node_index));
        const int64_t rank = static_cast<int64_t>(data_shape.size());
        const int64_t extent = data_shape[static_cast<size_t>(axis)];
        std::vector<int64_t> indices(index_plan.values.size());
        for (size_t i = 0; i < index_plan.values.size(); ++i) {
            int64_t idx = static_cast<int64_t>(std::llround(index_plan.values[i]));
            if (idx < 0) idx += extent;
            if (idx < 0 || idx >= extent)
                throw std::runtime_error("mesm-tts vocoder ggml: Gather index out of range");
            indices[i] = idx;
        }
        // Row-major strides of the data tensor.
        std::vector<int64_t> strides(static_cast<size_t>(rank), 1);
        for (int64_t d = rank - 1; d >= 0; --d)
            if (d + 1 < rank) strides[static_cast<size_t>(d)] = strides[static_cast<size_t>(d + 1)] * data_shape[static_cast<size_t>(d + 1)];
        const int64_t tail = strides[static_cast<size_t>(axis)];  // elements per selected slab
        const int64_t outer = stdaccumulate_prefix(data_shape, axis);
        ggml_tensor * data = operand(static_cast<int64_t>(node.inputs[0]));
        // Slab views assume row-major-contiguous memory (views pack dim 0).
        data = contig(data);
        const size_t offset_size = ggml_type_size(GGML_TYPE_F32);
        auto slab = [&](int64_t flat) {
            // Decompose into (outer coord, index): the outer loop runs over
            // the dims BEFORE the axis in row-major order.
            int64_t remaining = flat;
            const int64_t idx = remaining % static_cast<int64_t>(indices.size());
            int64_t o = remaining / static_cast<int64_t>(indices.size());
            int64_t offset = indices[static_cast<size_t>(idx)] * strides[static_cast<size_t>(axis)];
            for (int64_t d = axis - 1; d >= 0; --d) {
                int64_t stride = 1;
                for (int64_t e = d + 1; e < axis; ++e) stride *= data_shape[static_cast<size_t>(e)];
                offset += (o % data_shape[static_cast<size_t>(d)]) * strides[static_cast<size_t>(d)];
                o /= data_shape[static_cast<size_t>(d)];
            }
            return ggml_view_1d(ctx_, data, static_cast<int64_t>(tail),
                                static_cast<size_t>(offset) * offset_size);
        };
        // The per-sample interpolation lookups (selection axis is the fastest
        // numpy dim, one slab per index, no outer loop) lower to get_rows:
        // rotate the selection dim to ggml ne1 so rows are length-1 slices.
        if (axis == rank - 1 && outer == 1) {
            std::vector<double> normalized(index_plan.values.size());
            for (size_t i = 0; i < index_plan.values.size(); ++i) normalized[i] = static_cast<double>(indices[i]);
            auto * idx = ggml_new_tensor_4d(ctx_, GGML_TYPE_I32, static_cast<int64_t>(indices.size()), 1, 1, 1);
            pending_sets_.push_back(PendingSet{idx, std::move(normalized), true});
            ggml_tensor * data = operand(static_cast<int64_t>(node.inputs[0]));
            // get_rows selects along ne1 with contiguous ne0 rows; outer==1
            // means the table is a flat [1, S], so reinterpret it as 1 x S.
            data = ggml_reshape_2d(ctx_, contig(data), 1, data->ne[0]);
            ggml_tensor * out = ggml_get_rows(ctx_, data, idx);
            return reshaped_to(out, out_shape);
        }
        const int64_t slabs = outer * static_cast<int64_t>(indices.size());
        if (slabs > 8192)
            throw std::runtime_error("mesm-tts vocoder ggml: Gather selection too large for the view lowering at node " +
                                     std::to_string(debug_node_index) + " outer=" + std::to_string(outer) +
                                     " idx=" + std::to_string(indices.size()) + " tail=" + std::to_string(tail));
        ggml_tensor * acc = slab(0);
        for (int64_t s = 1; s < slabs; ++s) acc = ggml_concat(ctx_, acc, slab(s), 0);
        if (slabs == 1 && out_shape == data_shape) return data;
        return reshaped_to(acc, out_shape);
    }

    ggml_tensor * emit_slice(const VocNode & node) {
        const auto & data_shape = plan_[static_cast<size_t>(node.inputs[0])].shape;
        const auto & out_shape = plan_[static_cast<size_t>(node.output)].shape;
        auto const_values = [&](uint16_t i) -> std::vector<double> {
            if (node.n_in <= i || node.inputs[i] == 65535) return {};
            const auto & plan = plan_[static_cast<size_t>(node.inputs[i])];
            if (!plan.has_value)
                throw std::runtime_error("mesm-tts vocoder ggml: Slice with data-dependent bounds");
            return plan.values;
        };
        const auto starts = const_values(1);
        const auto ends = const_values(2);
        const auto axes = const_values(3);
        const auto steps = const_values(4);
        if (starts.empty() || ends.empty())
            throw std::runtime_error("mesm-tts vocoder ggml: Slice without constant bounds");
        std::vector<int64_t> axis_list;
        if (!axes.empty())
            for (double a : axes) axis_list.push_back(static_cast<int64_t>(a));
        else
            for (size_t d = 0; d < starts.size(); ++d) axis_list.push_back(static_cast<int64_t>(d));
        std::vector<int64_t> step_list;
        if (!steps.empty())
            for (double s : steps) step_list.push_back(static_cast<int64_t>(s));
        else
            step_list.assign(starts.size(), 1);
        for (int64_t step : step_list)
            if (step != 1) throw std::runtime_error("mesm-tts vocoder ggml: Slice with a non-unit step");
        // Resolve each lower bound exactly as the reference semantics clamp it.
        std::vector<int64_t> lo(data_shape.size(), 0);
        for (size_t i = 0; i < axis_list.size(); ++i) {
            const int64_t axis =
                axis_list[i] < 0 ? axis_list[i] + static_cast<int64_t>(data_shape.size()) : axis_list[i];
            const int64_t dim = data_shape[static_cast<size_t>(axis)];
            int64_t s = static_cast<int64_t>(std::llround(starts[i]));
            if (s < 0) s += dim;
            lo[static_cast<size_t>(axis)] = std::min(std::max(s, int64_t{0}), dim);
        }
        // Byte offset over the operand's ACTUAL layout: slices feed off
        // transposed and gathered views whose numpy axes map to reversed ggml
        // dims with non-row-major strides.
        ggml_tensor * data = operand(static_cast<int64_t>(node.inputs[0]));
        // nb[] is already in bytes.
        // ggml views always pack their fastest dim, so slicing a transposed or
        // otherwise permuted operand needs a contiguous copy first. These
        // slices are small (band signals), so the copy is cheap. The byte
        // offset must be computed on the CONTIGUOUS layout (row-major strides).
        data = contig(data);
        int64_t offset = 0;
        for (size_t d = 0; d < data_shape.size(); ++d)
            offset += lo[d] * static_cast<int64_t>(data->nb[data_shape.size() - 1 - d]);
        const auto out_ne = to_ne(out_shape);
        switch (out_shape.size()) {
            case 1: return ggml_view_1d(ctx_, data, out_ne[0], offset);
            case 2: return ggml_view_2d(ctx_, data, out_ne[0], out_ne[1], data->nb[1], offset);
            case 3: return ggml_view_3d(ctx_, data, out_ne[0], out_ne[1], out_ne[2], data->nb[1], data->nb[2], offset);
            default:
                return ggml_view_4d(ctx_, data, out_ne[0], out_ne[1], out_ne[2], out_ne[3], data->nb[1], data->nb[2],
                                    data->nb[3], offset);
        }
    }

    ggml_tensor * emit_reduce_sum(const VocNode & node) {
        ggml_tensor * data = reshaped_to(operand(static_cast<int64_t>(node.inputs[0])),
                                         plan_[static_cast<size_t>(node.inputs[0])].shape);
        const auto & out_shape = plan_[static_cast<size_t>(node.output)].shape;
        // The axes operand is a build-time constant; empty/absent axes reduce
        // every dimension to a scalar.
        std::vector<int64_t> axes;
        if (node.n_in > 1 && node.inputs[1] != 65535) {
            const auto & axes_plan = plan_[static_cast<size_t>(node.inputs[1])];
            if (!axes_plan.has_value)
                throw std::runtime_error("mesm-tts vocoder ggml: ReduceSum with data-dependent axes");
            const int64_t rank = static_cast<int64_t>(plan_[static_cast<size_t>(node.inputs[0])].shape.size());
            for (double axis : axes_plan.values)
                axes.push_back(axis < 0 ? axis + rank : static_cast<int64_t>(axis));
        } else {
            const int64_t rank = static_cast<int64_t>(plan_[static_cast<size_t>(node.inputs[0])].shape.size());
            for (int64_t d = 0; d < rank; ++d) axes.push_back(d);
        }
        std::sort(axes.begin(), axes.end());
        // Reduce one axis at a time: rotate it to dim 0, sum the rows, drop it.
        for (size_t i = 0; i < axes.size(); ++i) {
            const int64_t axis = axes[i] - static_cast<int64_t>(i);  // later removals shift indices
            std::vector<int64_t> current = plan_[static_cast<size_t>(node.inputs[0])].shape;
            for (size_t j = 0; j < i; ++j) current.erase(current.begin() + static_cast<long>(axes[j]) - j);
            if (axis < 0 || axis >= static_cast<int64_t>(current.size()))
                throw std::runtime_error("mesm-tts vocoder ggml: ReduceSum axis out of range");
            std::array<int, 4> perm{0, 1, 2, 3};
            std::array<int, 4> inv{0, 1, 2, 3};
            rotate_to_front(static_cast<int>(current.size()),
                            ggml_dim_of(static_cast<int>(current.size()), static_cast<int>(axis)), perm, inv);
            // ggml_permute takes scatter args (out[axis_i] = in[i]); inv maps
            // each input dim to its output position.
            data = ggml_permute(ctx_, data, inv[0], inv[1], inv[2], inv[3]);
            data = ggml_cont(ctx_, data);  // sum_rows requires contiguous rows
            data = ggml_sum_rows(ctx_, data);
            std::vector<int64_t> reduced(current.begin(), current.end());
            reduced.erase(reduced.begin() + static_cast<long>(axis));
            data = reshaped_to(data, reduced.empty() ? std::vector<int64_t>{1} : reduced);
        }
        return reshaped_to(data, out_shape);
    }

    ggml_tensor * emit_pad(const VocNode & node) {
        const auto & data_shape = plan_[static_cast<size_t>(node.inputs[0])].shape;
        const auto & pads_plan = plan_[static_cast<size_t>(node.inputs[1])];
        if (!pads_plan.has_value)
            throw std::runtime_error("mesm-tts vocoder ggml: Pad with data-dependent pads");
        const size_t rank = data_shape.size();
        std::vector<int64_t> lp(rank), rp(rank);
        for (size_t d = 0; d < rank; ++d)
            lp[d] = static_cast<int64_t>(std::llround(pads_plan.values[d]));
        for (size_t d = 0; d < rank; ++d)
            rp[d] = static_cast<int64_t>(std::llround(pads_plan.values[rank + d]));

        ggml_tensor * data = operand(static_cast<int64_t>(node.inputs[0]));
        if (node.attrs.v[0] == 0) {  // constant zero pad
            // pad_ext numbers dims fastest-first: ggml dim k takes numpy axis
            // rank - 1 - k.
            auto pad_of = [&](const std::vector<int64_t> & pads, int numpy_axis) {
                return numpy_axis >= 0 && numpy_axis < static_cast<int>(rank)
                           ? static_cast<int>(pads[static_cast<size_t>(numpy_axis)])
                           : 0;
            };
            return ggml_pad_ext(ctx_, data, pad_of(lp, static_cast<int>(rank) - 1),
                                pad_of(rp, static_cast<int>(rank) - 1), pad_of(lp, static_cast<int>(rank) - 2),
                                pad_of(rp, static_cast<int>(rank) - 2), pad_of(lp, static_cast<int>(rank) - 3),
                                pad_of(rp, static_cast<int>(rank) - 3), pad_of(lp, static_cast<int>(rank) - 4),
                                pad_of(rp, static_cast<int>(rank) - 4));
        }
        if (node.attrs.v[0] != 1)
            throw std::runtime_error("mesm-tts vocoder ggml: unsupported Pad mode");
        // Reflect pad: ggml reflects along dim 0 only; rotate the padded axis
        // there when exactly one axis is padded.
        int padded = -1;
        int count = 0;
        for (size_t d = 0; d < rank; ++d)
            if (lp[d] != 0 || rp[d] != 0) {
                padded = static_cast<int>(d);
                ++count;
            }
        if (count != 1)
            throw std::runtime_error("mesm-tts vocoder ggml: reflect Pad spans multiple axes");
        // The padded numpy axis maps to ggml dim rank-1-padded; rotate it to
        // dim 0, which pad_reflect_1d reflects along.
        std::array<int, 4> perm{0, 1, 2, 3};
        std::array<int, 4> inv{0, 1, 2, 3};
        rotate_to_front(static_cast<int>(rank), ggml_dim_of(static_cast<int>(rank), padded), perm, inv);
        data = ggml_permute(ctx_, data, inv[0], inv[1], inv[2], inv[3]);
        data = ggml_pad_reflect_1d(ctx_, data, static_cast<int>(lp[static_cast<size_t>(padded)]),
                                   static_cast<int>(rp[static_cast<size_t>(padded)]));
        data = ggml_permute(ctx_, data, perm[0], perm[1], perm[2], perm[3]);
        return reshaped_to(data, plan_[static_cast<size_t>(node.output)].shape);
    }

    core::BackendWeightStore weights_;
    core::PreparedGraph graph_;
    const VocProgram * program_ = nullptr;
    std::unordered_map<size_t, VocValue> constants_;
    std::vector<VocNodePlan> plan_;
    std::vector<int> producer_;
    std::unordered_map<std::string, int> input_ids_;
    std::vector<int> prefix_nodes_;
    std::vector<ggml_tensor *> emitted_;
    std::vector<ggml_tensor *> input_tensors_;
    std::vector<ggml_tensor *> const_tensors_;
    std::unordered_map<size_t, ggml_tensor *> matmul_weights_;
    // Weight-store tensors bound once at construction: every program constant,
    // plus the pre-transposed matmul weights the runtime graph references.
    std::unordered_map<size_t, ggml_tensor *> weight_tensors_;
    std::unordered_map<size_t, ggml_tensor *> matmul_weight_tensors_;
    std::unordered_map<size_t, std::vector<ggml_tensor *>> matmul_batch_tensors_;
    std::vector<std::pair<double, ggml_tensor *>> scalar_cache_;
    struct PendingSet {
        ggml_tensor * tensor;
        std::vector<double> values;
        bool integer;
    };
    std::vector<PendingSet> pending_sets_;
    std::vector<std::pair<size_t, ggml_tensor *>> prefix_outputs_;
    ggml_context * ctx_ = nullptr;
    int debug_node_index = -1;
    ggml_tensor * out_tensor_ = nullptr;
    int64_t frames_ = 0;
};

Vocoder::Vocoder(const assets::TensorSource & source, const core::ExecutionContext & execution)
    : impl_(std::make_unique<Impl>(source, execution)) {}
Vocoder::~Vocoder() = default;

VocoderResult Vocoder::run(const VocoderInput & input) { return impl_->run(input); }

}  // namespace engine::community_models::mesm_tts