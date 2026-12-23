#include "engine/community_models/mesm_tts/vocoder.h"

#include "vocoder_program.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace engine::community_models::mesm_tts {
namespace {

// One dataflow value. Every quantity in the export is exactly representable as
// a double (f32 values, f64 math, and integer dims/indices well below 2^53), so
// a single numeric storage avoids per-dtype vector mismatches.
struct VocValue {
    VocDType type = kVocF32;
    std::vector<int64_t> shape;
    std::vector<double> data;

    static VocValue make(VocDType type, std::vector<int64_t> shape) {
        VocValue value;
        value.type = type;
        value.shape = std::move(shape);
        int64_t count = 1;
        for (auto dim : value.shape) count *= dim;
        value.data.assign(static_cast<size_t>(count), 0.0);
        return value;
    }

    int64_t count() const { return static_cast<int64_t>(data.size()); }
    double at(int64_t index) const { return data[static_cast<size_t>(index)]; }
    void store(int64_t index, double value) { data[static_cast<size_t>(index)] = value; }
    int64_t ival(int64_t index) const { return static_cast<int64_t>(std::llround(data[static_cast<size_t>(index)])); }
};

// INT64_MIN/MAX sentinels (ONNX Slice bounds) are not exactly representable as
// doubles; clamp them to a magnitude far beyond any real extent so Slice
// clamping still selects the full range.
double i64_to_double(int64_t value) {
    constexpr int64_t kLimit = int64_t{1} << 62;
    if (value > kLimit) return static_cast<double>(kLimit);
    if (value < -kLimit) return static_cast<double>(-kLimit);
    return static_cast<double>(value);
}

VocDType promote(VocDType a, VocDType b) {
    const int order[] = {kVocBool, kVocI32, kVocI64, kVocF32, kVocF64};
    auto level = [](VocDType t, const int (*values)[5]) {
        for (int i = 0; i < 5; ++i)
            if ((*values)[i] == t) return i;
        return 0;
    };
    return level(a, &order) >= level(b, &order) ? a : b;
}

int64_t broadcast_index(const std::vector<int64_t> & out_shape, const std::vector<int64_t> & operand_shape,
                        int64_t flat) {
    // Maps a flat index into the broadcast output to the operand's flat index,
    // treating missing leading dims and extent-1 dims as stride 0.
    int64_t remaining = flat;
    int64_t index = 0;
    int64_t stride = 1;
    for (size_t d = out_shape.size(); d-- > 0;) {
        const int64_t coord = remaining % out_shape[d];
        remaining /= out_shape[d];
        const size_t od = d - (out_shape.size() - operand_shape.size());
        const int64_t extent = od < operand_shape.size() ? operand_shape[od] : 1;
        index += (extent == 1 ? 0 : coord) * stride;
        stride *= extent == 1 && od >= operand_shape.size() ? 1 : extent;
    }
    return index;
}

double fn_sin(double x) { return std::sin(x); }
double fn_cos(double x) { return std::cos(x); }
double fn_exp(double x) { return std::exp(x); }
double fn_sqrt(double x) { return std::sqrt(x); }
double fn_floor(double x) { return std::floor(x); }
double fn_tanh(double x) { return std::tanh(x); }
// ONNX Round is half-to-even; nearbyint follows the default FE_TONEAREST mode.
double fn_round(double x) { return std::nearbyint(x); }

VocValue unary(const VocValue & a, double (*fn)(double)) {
    VocValue out = VocValue::make(a.type, a.shape);
    for (int64_t i = 0; i < a.count(); ++i) out.store(i, fn(a.at(i)));
    return out;
}

VocValue matmul(const VocValue & a, const VocValue & b) {
    const VocDType type = promote(a.type, b.type);
    // numpy semantics: broadcast the leading dims, multiply the last two.
    if (a.shape.size() < 2 || b.shape.size() < 2)
        throw std::runtime_error("mesm-tts vocoder: unexpected MatMul rank");
    const int64_t m = a.shape[a.shape.size() - 2];
    const int64_t k = a.shape[a.shape.size() - 1];
    const int64_t k2 = b.shape[b.shape.size() - 2];
    const int64_t n = b.shape[b.shape.size() - 1];
    if (k != k2) throw std::runtime_error("mesm-tts vocoder: MatMul inner dimension mismatch");
    std::vector<int64_t> a_batch(a.shape.begin(), a.shape.end() - 2);
    std::vector<int64_t> b_batch(b.shape.begin(), b.shape.end() - 2);
    std::vector<int64_t> batch;
    {
        const size_t rank = std::max(a_batch.size(), b_batch.size());
        batch.assign(rank, 1);
        for (size_t d = 0; d < a_batch.size(); ++d)
            batch[rank - a_batch.size() + d] = a_batch[d];
        for (size_t d = 0; d < b_batch.size(); ++d) {
            const size_t slot = rank - b_batch.size() + d;
            if (batch[slot] != 1 && batch[slot] != b_batch[d] && b_batch[d] != 1)
                throw std::runtime_error("mesm-tts vocoder: MatMul batch mismatch");
            if (b_batch[d] != 1) batch[slot] = b_batch[d];
        }
    }
    std::vector<int64_t> out_shape = batch;
    out_shape.push_back(m);
    out_shape.push_back(n);
    VocValue out = VocValue::make(type, out_shape);
    const int64_t batch_count = out.count() / (m * n);
    for (int64_t bi = 0; bi < batch_count; ++bi) {
        const int64_t a_base = broadcast_index(batch, a_batch, bi) * m * k;
        const int64_t b_base = broadcast_index(batch, b_batch, bi) * k * n;
        const int64_t out_base = bi * m * n;
        for (int64_t i = 0; i < m; ++i)
            for (int64_t t = 0; t < k; ++t) {
                const double x = a.at(a_base + i * k + t);
                if (x == 0.0) continue;
                for (int64_t j = 0; j < n; ++j)
                    out.store(out_base + i * n + j, out.at(out_base + i * n + j) + x * b.at(b_base + t * n + j));
            }
    }
    return out;
}

}  // namespace

class Vocoder::Impl {
  public:
    explicit Impl(const assets::TensorSource & source) {
        // Phonon carries the content-noise modulation matrices; v2g is the
        // variant whose GGUF carries the gup front projection. Each is a
        // separate carved program over differently-named boundary tensors.
        const VocProgram * program;
        if (source.has_tensor("dec.content.mod.weight"))
            program = &prog_phonon::kProgram;
        else if (source.has_tensor("dec.gfront.weight"))
            program = &prog_v2g::kProgram;
        else
            program = &prog_v2f::kProgram;
        for (int entry_index = 0; entry_index < program->const_count; ++entry_index) {
            const auto & entry = program->consts[entry_index];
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
                // The export's one-element constants are sometimes scalars and
                // sometimes rank-1 vectors; the generator records the true rank.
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
            constants_[entry.id] = std::move(value);
        }
        program_ = program;
    }

    VocoderResult run(const VocoderInput & input) const {
        std::unordered_map<std::string, const VocoderTensor *> by_name;
        for (const auto & tensor : input.tensors) by_name[tensor.name] = &tensor;
        std::unordered_map<std::string, int> id_of;
        for (int i = 0; i < program_->input_count; ++i)
            id_of[program_->input_names[i]] = program_->input_ids[i];

        // v2f/v2g take an f0 curve; Phonon takes energy + head_scalar instead.
        const bool is_v2 = id_of.count("f0") != 0;

        int64_t frames = input.frames;
        if (frames == 0) {
            auto it = by_name.find(is_v2 ? "f0" : "energy");
            if (it == by_name.end() || it->second->data.empty() || it->second->data.size() % 2 != 0)
                throw std::invalid_argument("mesm-tts vocoder: cannot derive the frame count");
            frames = static_cast<int64_t>(it->second->data.size()) / 2;
        }
        if (frames < 1) throw std::invalid_argument("mesm-tts vocoder: invalid frame count");

        std::vector<VocValue> env(static_cast<size_t>(program_->tensor_count));
        for (const auto & [id, value] : constants_) env[static_cast<size_t>(id)] = value;

        auto bind = [&](const char * name, std::vector<int64_t> shape) {
            auto it = by_name.find(name);
            if (it == by_name.end())
                throw std::invalid_argument(std::string("mesm-tts vocoder: missing boundary input '") + name + "'");
            int64_t count = 1;
            for (int64_t d : shape) count *= d;
            if (static_cast<int64_t>(it->second->data.size()) != count)
                throw std::invalid_argument(std::string("mesm-tts vocoder: input '") + name + "' size mismatch");
            VocValue value = VocValue::make(kVocF32, std::move(shape));
            const std::vector<float> & src = it->second->data;
            for (size_t i = 0; i < src.size(); ++i) value.data[i] = src[i];
            env[static_cast<size_t>(id_of.at(name))] = std::move(value);
        };

        const int64_t stft_frames = 4 * frames + 1;
        if (is_v2) {
            bind("head", {1, 4 * frames, 321});
            bind("f0", {1, 2 * frames});
            bind("noise", {2 * 75 * stft_frames});
        } else {
            bind("head", {1, 2 * frames, 962});
            bind("head_scalar", {1, 2 * frames, 96});
            bind("energy", {1, 2 * frames});
            bind("trunk", {1, 128, 2 * frames});
            bind("noise_content", {2, 2, 38, 8 * frames + 1});
            bind("noise_sample", {600 * frames});
            bind("noise_band76", {2, 76, stft_frames});
            bind("noise_band75", {2, 75, stft_frames});
        }
        if (id_of.count("len") != 0) {  // v2f/v2g synthesize the output length
            VocValue len = VocValue::make(kVocI64, {1});
            len.store(0, static_cast<double>(600 * frames + 150));
            env[static_cast<size_t>(id_of["len"])] = std::move(len);
        }

        for (size_t node_index = 0; node_index < static_cast<size_t>(program_->node_count); ++node_index) {
            const auto & node = program_->nodes[node_index];
            const auto & attrs = node.attrs;
            try {
                auto input_of = [&](uint16_t i) -> const VocValue * {
                    return node.inputs[i] == 65535 ? nullptr : &env[node.inputs[i]];
                };
                const auto & in0 = env[node.inputs[0]];
                VocValue out;
                switch (node.op) {
                    case VocOp::Add: out = elementwise(in0, env[node.inputs[1]], [](double x, double y) { return x + y; }); break;
                    case VocOp::Sub: out = elementwise(in0, env[node.inputs[1]], [](double x, double y) { return x - y; }); break;
                    case VocOp::Mul: out = elementwise(in0, env[node.inputs[1]], [](double x, double y) { return x * y; }); break;
                    case VocOp::Div: out = elementwise(in0, env[node.inputs[1]], [](double x, double y) { return x / y; }); break;
                    case VocOp::Min: out = elementwise(in0, env[node.inputs[1]], [](double x, double y) { return std::min(x, y); }); break;
                    case VocOp::Sin: out = unary(in0, fn_sin); break;
                    case VocOp::Cos: out = unary(in0, fn_cos); break;
                    case VocOp::Exp: out = unary(in0, fn_exp); break;
                    case VocOp::Sqrt: out = unary(in0, fn_sqrt); break;
                    case VocOp::Floor: out = unary(in0, fn_floor); break;
                    case VocOp::Round: out = unary(in0, fn_round); break;
                    case VocOp::Tanh: out = unary(in0, fn_tanh); break;
                    case VocOp::Equal: out = compare(in0, env[node.inputs[1]], 0); break;
                    case VocOp::Less: out = compare(in0, env[node.inputs[1]], 1); break;
                    case VocOp::Greater: out = compare(in0, env[node.inputs[1]], 2); break;
                    case VocOp::Cast: out = cast(in0, attrs.v[0]); break;
                    case VocOp::Clip: out = clip(in0, input_of(1), input_of(2)); break;
                    case VocOp::Where: out = where(in0, env[node.inputs[1]], env[node.inputs[2]]); break;
                    case VocOp::MatMul: out = matmul(in0, env[node.inputs[1]]); break;
                    case VocOp::Concat: out = concat(node, env); break;
                    case VocOp::Transpose: out = transpose(in0, attrs); break;
                    case VocOp::Reshape: out = reshape(in0, env[node.inputs[1]]); break;
                    case VocOp::Unsqueeze: out = unsqueeze_squeeze(in0, env[node.inputs[1]], true); break;
                    case VocOp::Gather: out = gather(in0, env[node.inputs[1]], attrs.v[0]); break;
                    case VocOp::Slice: out = slice(in0, env, node, attrs); break;
                    case VocOp::Expand: out = expand(in0, env[node.inputs[1]]); break;
                    case VocOp::Pad: out = pad(in0, env[node.inputs[1]], attrs.v[0]); break;
                    case VocOp::Range:
                        out = range({env[node.inputs[0]], env[node.inputs[1]], env[node.inputs[2]]});
                        break;
                    case VocOp::CumSum: out = cumsum(in0, input_of(1), attrs.v[0]); break;
                    case VocOp::ReduceProd:
                        out = reduce(in0, input_of(1), true, attrs.kind == 7 ? attrs.v[0] != 0 : true);
                        break;
                    case VocOp::ReduceSum:
                        out = reduce(in0, input_of(1), false, attrs.kind == 7 ? attrs.v[0] != 0 : true);
                        break;
                    case VocOp::Shape: out = shape_of(in0); break;
                    case VocOp::ConstantOfShape: out = constant_of_shape(env[node.inputs[0]], attrs); break;
                    default: throw std::runtime_error("mesm-tts vocoder: unimplemented op");
                }
                // The export is an f32 graph: ORT rounds every f32 node output
                // to float32. Emulate that boundary so the native run tracks the
                // reference instead of drifting through f64 intermediates.
                // Genuine f64 tensors keep full precision.
                if (out.type == kVocF32)
                    for (auto & x : out.data) x = static_cast<double>(static_cast<float>(x));
                env[node.output] = std::move(out);
            } catch (const std::exception & error) {
                std::string info;
                for (uint16_t i = 0; i < node.n_in; ++i) {
                    if (node.inputs[i] == 65535) { info += " <>"; continue; }
                    const auto & v = env[node.inputs[i]];
                    info += " (";
                    for (auto d : v.shape) info += std::to_string(d) + ",";
                    info += ")";
                }
                throw std::runtime_error(std::string("node ") + std::to_string(node_index) + " op " +
                                         std::to_string((int)node.op) + " ins" + info + ": " + error.what());
            }
        }

        const auto & waveform = env[static_cast<size_t>(program_->out_waveform)];
        VocoderResult result;
        result.frames = frames;
        result.waveform.assign(static_cast<size_t>(waveform.count()), 0.0F);
        for (int64_t i = 0; i < waveform.count(); ++i)
            result.waveform[static_cast<size_t>(i)] = static_cast<float>(waveform.at(i));
        return result;
    }

  private:
    static VocValue cast(const VocValue & in, int to) {
        VocDType type = kVocF32;
        if (to == 1) type = kVocF32;
        else if (to == 6) type = kVocI32;
        else if (to == 7) type = kVocI64;
        else if (to == 11) type = kVocF64;
        else throw std::runtime_error("mesm-tts vocoder: unsupported Cast target");
        VocValue out = VocValue::make(type, in.shape);
        for (int64_t i = 0; i < in.count(); ++i) out.store(i, in.at(i));
        return out;
    }

    static VocValue clip(const VocValue & in, const VocValue * lo, const VocValue * hi) {
        const double lo_value = lo ? lo->at(0) : -std::numeric_limits<double>::infinity();
        const double hi_value = hi ? hi->at(0) : std::numeric_limits<double>::infinity();
        VocValue out = VocValue::make(in.type, in.shape);
        for (int64_t i = 0; i < in.count(); ++i)
            out.store(i, std::min(std::max(in.at(i), lo_value), hi_value));
        return out;
    }

    static VocValue where(const VocValue & cond, const VocValue & x, const VocValue & y) {
        const VocDType type = promote(x.type, y.type);
        std::vector<int64_t> shape = broadcast_shape(cond.shape, broadcast_shape(x.shape, y.shape));
        VocValue out = VocValue::make(type, shape);
        for (int64_t i = 0; i < out.count(); ++i) {
            const double c = cond.at(broadcast_index(shape, cond.shape, i));
            out.store(i, c != 0.0 ? x.at(broadcast_index(shape, x.shape, i))
                                  : y.at(broadcast_index(shape, y.shape, i)));
        }
        return out;
    }

    static VocValue compare(const VocValue & a, const VocValue & b, int kind) {
        std::vector<int64_t> shape = broadcast_shape(a.shape, b.shape);
        VocValue out = VocValue::make(kVocBool, shape);
        for (int64_t i = 0; i < out.count(); ++i) {
            const double x = a.at(broadcast_index(shape, a.shape, i));
            const double y = b.at(broadcast_index(shape, b.shape, i));
            const bool result = kind == 0 ? x == y : kind == 1 ? x < y : x > y;
            out.store(i, result ? 1.0 : 0.0);
        }
        return out;
    }

    static VocValue elementwise(const VocValue & a, const VocValue & b, double (*fn)(double, double)) {
        const VocDType type = promote(a.type, b.type);
        std::vector<int64_t> shape = broadcast_shape(a.shape, b.shape);
        VocValue out = VocValue::make(type, shape);
        for (int64_t i = 0; i < out.count(); ++i) {
            const double x = a.at(broadcast_index(shape, a.shape, i));
            const double y = b.at(broadcast_index(shape, b.shape, i));
            out.store(i, fn(x, y));
        }
        return out;
    }

    static std::vector<int64_t> broadcast_shape(const std::vector<int64_t> & a, const std::vector<int64_t> & b) {
        const size_t rank = std::max(a.size(), b.size());
        std::vector<int64_t> shape(rank, 1);
        for (size_t d = 0; d < a.size(); ++d) shape[rank - a.size() + d] = a[d];
        for (size_t d = 0; d < b.size(); ++d) {
            const size_t slot = rank - b.size() + d;
            if (shape[slot] != 1 && shape[slot] != b[d] && b[d] != 1)
                throw std::runtime_error("mesm-tts vocoder: incompatible broadcast shapes");
            if (b[d] != 1) shape[slot] = b[d];
        }
        return shape;
    }

    static VocValue concat(const VocNode & node, const std::vector<VocValue> & env) {
        const auto & first = env[node.inputs[0]];
        int axis = node.attrs.v[0];
        if (axis < 0) axis += static_cast<int>(first.shape.size());
        std::vector<int64_t> shape = first.shape;
        int64_t total = 0;
        for (uint16_t i = 0; i < node.n_in; ++i) {
            const auto & part = env[node.inputs[i]];
            if (static_cast<int>(part.shape.size()) != static_cast<int>(shape.size()))
                throw std::runtime_error("mesm-tts vocoder: concat rank mismatch");
            total += part.shape[static_cast<size_t>(axis)];
        }
        shape[static_cast<size_t>(axis)] = total;
        VocValue out = VocValue::make(promote(first.type, env[node.inputs[node.n_in - 1]].type), shape);
        int64_t offset = 0;
        for (uint16_t i = 0; i < node.n_in; ++i) {
            const auto & part = env[node.inputs[i]];
            const int64_t extent = part.shape[static_cast<size_t>(axis)];
            copy_span(out, part, offset, extent, axis);
            offset += extent;
        }
        return out;
    }

    // Copies `extent` slices along `axis` from part into out starting at offset.
    static void copy_span(VocValue & out, const VocValue & part, int64_t offset, int64_t extent, int axis) {
        const size_t rank = part.shape.size();
        std::vector<int64_t> out_strides(rank, 1);
        for (size_t d = rank; d-- > 0;)
            if (d + 1 < rank) out_strides[d] = out_strides[d + 1] * out.shape[d + 1];
        std::vector<int64_t> coord(rank, 0);
        for (int64_t i = 0; i < part.count(); ++i) {
            int64_t remaining = i;
            for (size_t d = rank; d-- > 0;) {
                coord[d] = remaining % part.shape[d];
                remaining /= part.shape[d];
            }
            int64_t dest = 0;
            for (size_t d = 0; d < rank; ++d) {
                const int64_t c = static_cast<size_t>(d) == static_cast<size_t>(axis) ? coord[d] + offset : coord[d];
                dest += c * out_strides[d];
            }
            out.store(dest, part.at(i));
        }
    }

    static VocValue transpose(const VocValue & in, const VocNodeAttrs & attrs) {
        std::vector<int64_t> perm;
        if (attrs.kind == 1) {
            perm.assign(attrs.v, attrs.v + in.shape.size());
        } else {
            perm.resize(in.shape.size());
            std::iota(perm.begin(), perm.end(), 0);
            std::reverse(perm.begin(), perm.end());
        }
        std::vector<int64_t> shape(in.shape.size());
        for (size_t d = 0; d < perm.size(); ++d) shape[d] = in.shape[static_cast<size_t>(perm[d])];
        VocValue out = VocValue::make(in.type, shape);
        std::vector<int64_t> in_strides(in.shape.size(), 1);
        for (size_t d = in.shape.size(); d-- > 0;)
            if (d + 1 < in.shape.size()) in_strides[d] = in_strides[d + 1] * in.shape[d + 1];
        std::vector<int64_t> coord(in.shape.size(), 0);
        for (int64_t i = 0; i < out.count(); ++i) {
            int64_t remaining = i;
            for (size_t d = shape.size(); d-- > 0;) {
                coord[d] = remaining % shape[d];
                remaining /= shape[d];
            }
            int64_t source = 0;
            for (size_t d = 0; d < perm.size(); ++d) source += coord[d] * in_strides[static_cast<size_t>(perm[d])];
            out.store(i, in.at(source));
        }
        return out;
    }

    static VocValue reshape(const VocValue & in, const VocValue & shape_tensor) {
        std::vector<int64_t> shape(shape_tensor.data.size(), 0);
        int64_t inferred = -1;
        int64_t known = 1;
        for (size_t d = 0; d < shape_tensor.data.size(); ++d) {
            int64_t dim = shape_tensor.ival(static_cast<int64_t>(d));
            // onnxruntime's allow_zero: a 0 shape dim copies the input's dim at
            // the same (left-aligned) position. The Phonon export leans on this
            // (e.g. [0, -1] keeps the input's batch dim and flattens the rest).
            if (dim == 0 && d < in.shape.size()) dim = in.shape[d];
            shape[d] = dim;
            if (dim == -1) inferred = static_cast<int64_t>(d);
            else known *= dim;
        }
        if (inferred >= 0) {
            if (known == 0)
                throw std::runtime_error("mesm-tts vocoder: reshape cannot infer through a zero extent");
            shape[static_cast<size_t>(inferred)] = in.count() / known;
        }
        int64_t product = 1;
        for (auto dim : shape) product *= dim;
        if (product != in.count())
            throw std::runtime_error("mesm-tts vocoder: reshape size mismatch");
        VocValue out = VocValue::make(in.type, shape);
        std::copy(in.data.begin(), in.data.end(), out.data.begin());
        return out;
    }

    static VocValue unsqueeze_squeeze(const VocValue & in, const VocValue & axes_tensor, bool unsqueeze) {
        std::vector<bool> marked(static_cast<size_t>(in.shape.size()) + 8, false);
        for (int64_t i = 0; i < axes_tensor.count(); ++i) {
            int64_t axis = axes_tensor.ival(i);
            const int64_t rank = static_cast<int64_t>(in.shape.size()) + (unsqueeze ? 1 : -1);
            if (axis < 0) axis += rank;
            marked[static_cast<size_t>(axis)] = true;
        }
        std::vector<int64_t> shape;
        if (unsqueeze) {
            for (int64_t d = -1; d < static_cast<int64_t>(in.shape.size()) + 1; ++d) {
                if (d >= 0 && marked[static_cast<size_t>(d)]) shape.push_back(1);
                if (d >= 0 && d < static_cast<int64_t>(in.shape.size()))
                    shape.push_back(in.shape[static_cast<size_t>(d)]);
            }
        } else {
            for (size_t d = 0; d < in.shape.size(); ++d)
                if (!marked[d]) shape.push_back(in.shape[d]);
        }
        VocValue out = VocValue::make(in.type, shape);
        std::copy(in.data.begin(), in.data.end(), out.data.begin());
        return out;
    }

    static VocValue gather(const VocValue & data, const VocValue & indices, int axis) {
        const int64_t norm_axis = axis < 0 ? axis + static_cast<int64_t>(data.shape.size()) : axis;
        std::vector<int64_t> shape;
        for (int64_t d = 0; d < norm_axis; ++d) shape.push_back(data.shape[static_cast<size_t>(d)]);
        for (auto dim : indices.shape) shape.push_back(dim);
        for (size_t d = static_cast<size_t>(norm_axis) + 1; d < data.shape.size(); ++d)
            shape.push_back(data.shape[d]);
        VocValue out = VocValue::make(data.type, shape);
        const int64_t outer = std::accumulate(shape.begin(), shape.begin() + norm_axis, int64_t{1},
                                              [](int64_t a, int64_t b) { return a * b; });
        const int64_t index_count = indices.count();
        const int64_t tail = std::accumulate(data.shape.begin() + norm_axis + 1, data.shape.end(), int64_t{1},
                                             [](int64_t a, int64_t b) { return a * b; });
        for (int64_t o = 0; o < outer; ++o)
            for (int64_t t = 0; t < tail; ++t)
                for (int64_t c = 0; c < index_count; ++c) {
                    int64_t idx = indices.ival(c);
                    if (idx < 0) idx += data.shape[static_cast<size_t>(norm_axis)];
                    out.store((o * index_count + c) * tail + t,
                              data.at((o * data.shape[static_cast<size_t>(norm_axis)] + idx) * tail + t));
                }
        return out;
    }

    static VocValue slice(const VocValue & data, const std::vector<VocValue> & env, const VocNode & node,
                          const VocNodeAttrs & attrs) {
        (void)attrs;
        const auto & starts = env[node.inputs[1]];
        const auto & ends = env[node.inputs[2]];
        const int64_t rank = static_cast<int64_t>(data.shape.size());
        std::vector<int64_t> axes, steps;
        const auto axes_value = node.n_in > 3 && node.inputs[3] != 65535 ? &env[node.inputs[3]] : nullptr;
        const auto steps_value = node.n_in > 4 && node.inputs[4] != 65535 ? &env[node.inputs[4]] : nullptr;
        if (axes_value != nullptr)
            for (int64_t i = 0; i < axes_value->count(); ++i) axes.push_back(axes_value->ival(i));
        else
            for (int64_t d = 0; d < starts.count(); ++d) axes.push_back(d);
        if (steps_value != nullptr)
            for (int64_t i = 0; i < steps_value->count(); ++i) steps.push_back(steps_value->ival(i));
        else
            steps.assign(starts.count(), 1);

        std::vector<int64_t> lo(starts.count()), hi(starts.count());
        for (int64_t i = 0; i < starts.count(); ++i) {
            const int64_t extent = data.shape[static_cast<size_t>(axes[static_cast<size_t>(i)])];
            int64_t s = starts.ival(i);
            if (s < 0) s += extent;
            s = steps[static_cast<size_t>(i)] > 0 ? std::min(std::max(s, int64_t{0}), extent)
                                                  : std::min(std::max(s, int64_t{-1}), extent - 1);
            int64_t e = ends.ival(i);
            if (e < 0) e += extent;
            e = steps[static_cast<size_t>(i)] > 0 ? std::min(std::max(e, int64_t{0}), extent)
                                                  : std::min(std::max(e, int64_t{-1}), extent - 1);
            lo[static_cast<size_t>(i)] = s;
            hi[static_cast<size_t>(i)] = e;
        }
        // Walk the dims in order; sliced dims take their stepped extent, the
        // rest pass through.
        std::vector<int64_t> shape;
        std::vector<std::pair<int64_t, int64_t>> ranges;
        const int64_t n_axes = static_cast<int64_t>(axes.size());
        for (int64_t d = 0; d < rank; ++d) {
            bool sliced = false;
            for (int64_t i = 0; i < n_axes; ++i)
                if (axes[static_cast<size_t>(i)] == d) {
                    const int64_t step = steps[static_cast<size_t>(i)];
                    const int64_t count = step > 0
                                              ? (hi[static_cast<size_t>(i)] - lo[static_cast<size_t>(i)] + step - 1) / step
                                              : (lo[static_cast<size_t>(i)] - hi[static_cast<size_t>(i)] - step - 1) / -step;
                    shape.push_back(std::max(count, int64_t{0}));
                    ranges.emplace_back(lo[static_cast<size_t>(i)], step);
                    sliced = true;
                    break;
                }
            if (!sliced) {
                shape.push_back(data.shape[static_cast<size_t>(d)]);
                ranges.emplace_back(0, 1);
            }
        }
        VocValue out = VocValue::make(data.type, shape);
        std::vector<int64_t> in_strides(static_cast<size_t>(rank), 1);
        for (int64_t d = rank; d-- > 0;)
            if (d + 1 < rank) in_strides[static_cast<size_t>(d)] = in_strides[static_cast<size_t>(d + 1)] * data.shape[static_cast<size_t>(d + 1)];
        std::vector<int64_t> coord(static_cast<size_t>(rank), 0);
        for (int64_t i = 0; i < out.count(); ++i) {
            int64_t remaining = i;
            int64_t source = 0;
            for (int64_t d = rank - 1; d >= 0; --d) {
                coord[static_cast<size_t>(d)] = remaining % shape[static_cast<size_t>(d)];
                remaining /= shape[static_cast<size_t>(d)];
                source += (ranges[static_cast<size_t>(d)].first + coord[static_cast<size_t>(d)] * ranges[static_cast<size_t>(d)].second) *
                          in_strides[static_cast<size_t>(d)];
            }
            out.store(i, data.at(source));
        }
        return out;
    }

    static VocValue expand(const VocValue & in, const VocValue & target) {
        // The Expand shape operand is a 1-D vector whose VALUES are the target
        // dims. ORT is lenient here: extents where the source is larger than the
        // target keep the source extent (max-broadcast), which the export relies on.
        const size_t rank = std::max(in.shape.size(), static_cast<size_t>(target.count()));
        std::vector<int64_t> src(rank, 1), tgt(rank, 1);
        for (size_t d = 0; d < in.shape.size(); ++d) src[rank - in.shape.size() + d] = in.shape[d];
        for (size_t d = 0; d < target.count(); ++d) tgt[rank - target.count() + d] = target.ival(static_cast<int64_t>(d));
        std::vector<int64_t> shape(rank);
        std::vector<int64_t> src_strides(rank, 1);
        for (size_t d = rank; d-- > 0;) {
            if (src[d] != 1 && tgt[d] != 1 && src[d] != tgt[d])
                throw std::runtime_error("mesm-tts vocoder: incompatible Expand shapes");
            shape[d] = std::max(src[d], tgt[d]);
            if (d + 1 < rank) src_strides[d] = src_strides[d + 1] * src[d + 1];
        }
        VocValue out = VocValue::make(in.type, shape);
        std::vector<int64_t> coord(rank, 0);
        for (int64_t i = 0; i < out.count(); ++i) {
            int64_t remaining = i;
            int64_t source_index = 0;
            for (size_t d = rank; d-- > 0;) {
                coord[d] = remaining % shape[d];
                remaining /= shape[d];
                source_index += (src[d] == 1 ? 0 : coord[d]) * src_strides[d];
            }
            out.store(i, in.at(source_index));
        }
        return out;
    }

    static VocValue pad(const VocValue & in, const VocValue & pads_tensor, int mode) {
        const size_t rank = in.shape.size();
        if (pads_tensor.count() < 2 * static_cast<int64_t>(rank))
            throw std::runtime_error("mesm-tts vocoder: pad operand shorter than 2*rank");
        std::vector<int64_t> lp(rank), rp(rank);
        for (size_t d = 0; d < rank; ++d) lp[d] = pads_tensor.ival(static_cast<int64_t>(d));
        for (size_t d = 0; d < rank; ++d) rp[d] = pads_tensor.ival(static_cast<int64_t>(rank + d));
        std::vector<int64_t> shape(rank);
        for (size_t d = 0; d < rank; ++d) shape[d] = in.shape[d] + lp[d] + rp[d];
        VocValue out = VocValue::make(in.type, shape);
        std::vector<int64_t> strides(rank, 1);
        for (size_t d = rank; d-- > 0;)
            if (d + 1 < rank) strides[d] = strides[d + 1] * in.shape[d + 1];
        std::vector<int64_t> coord(rank, 0);
        for (int64_t i = 0; i < out.count(); ++i) {
            int64_t remaining = i;
            int64_t source_index = 0;
            bool constant_zero = false;
            for (size_t d = rank; d-- > 0;) {
                coord[d] = remaining % shape[d];
                remaining /= shape[d];
            }
            for (size_t d = 0; d < rank; ++d) {
                {
                int64_t s = coord[d] - lp[d];
                if (s < 0 || s >= in.shape[d]) {
                    if (mode == 1) {  // reflect
                        const int64_t extent = in.shape[d];
                        if (extent == 1) s = 0;
                        else {
                            s = std::abs(s);
                            while (s >= extent) s = std::abs(2 * (extent - 1) - s);
                            while (s < 0) s = std::abs(s);
                        }
                    } else if (mode == 2) {  // edge
                        s = std::min(std::max(s, int64_t{0}), in.shape[d] - 1);
                    } else {
                        constant_zero = true;
                        break;
                    }
                }
                source_index += s * strides[d];
                }
            }
            if (!constant_zero) out.store(i, in.at(source_index));
        }
        return out;
    }

    static VocValue range(const std::vector<VocValue> & env) {
        const VocValue & start = env[0];
        const double lo = start.at(0), hi = env[1].at(0), delta = env[2].at(0);
        const int64_t n = static_cast<int64_t>(std::ceil((hi - lo) / delta));
        VocValue out = VocValue::make(start.type, {n});
        for (int64_t i = 0; i < n; ++i) out.store(i, lo + delta * static_cast<double>(i));
        return out;
    }

    static VocValue cumsum(const VocValue & in, const VocValue * axis_tensor, int axis_attr) {
        const int64_t axis = axis_tensor ? axis_tensor->ival(0) : axis_attr;
        const int64_t rank = static_cast<int64_t>(in.shape.size());
        const int64_t norm = axis < 0 ? axis + rank : axis;
        VocValue out = VocValue::make(in.type, in.shape);
        const int64_t outer = std::accumulate(in.shape.begin(), in.shape.begin() + norm, int64_t{1},
                                              [](int64_t a, int64_t b) { return a * b; });
        const int64_t extent = in.shape[static_cast<size_t>(norm)];
        const int64_t inner = std::accumulate(in.shape.begin() + norm + 1, in.shape.end(), int64_t{1},
                                              [](int64_t a, int64_t b) { return a * b; });
        // ORT/numpy accumulate f32 cumsums with a float32 rounding per step;
        // a f64 running sum drifts from the reference over long axes. Genuine
        // f64 tensors (the export keeps some constants in double) stay exact.
        const bool round_f32 = in.type == kVocF32;
        for (int64_t o = 0; o < outer; ++o)
            for (int64_t t = 0; t < inner; ++t) {
                double running = 0.0;
                for (int64_t e = 0; e < extent; ++e) {
                    running += in.at((o * extent + e) * inner + t);
                    if (round_f32) running = static_cast<double>(static_cast<float>(running));
                    out.store((o * extent + e) * inner + t, running);
                }
            }
        return out;
    }

    static VocValue reduce(const VocValue & in, const VocValue * axes_value, bool product, bool keepdims) {
        const int64_t rank = static_cast<int64_t>(in.shape.size());
        std::vector<bool> reduced(static_cast<size_t>(rank), false);
        if (axes_value != nullptr && axes_value->count() > 0) {
            for (int64_t i = 0; i < axes_value->count(); ++i) {
                int64_t axis = axes_value->ival(i);
                reduced[static_cast<size_t>(axis < 0 ? axis + rank : axis)] = true;
            }
        } else {
            reduced.assign(static_cast<size_t>(rank), true);
        }
        std::vector<int64_t> shape;
        for (int64_t d = 0; d < rank; ++d) {
            if (!reduced[static_cast<size_t>(d)]) shape.push_back(in.shape[static_cast<size_t>(d)]);
            else if (keepdims) shape.push_back(1);
        }
        VocValue out = VocValue::make(in.type, shape);
        for (int64_t i = 0; i < out.count(); ++i) out.store(i, product ? 1.0 : 0.0);
        // Stride of each kept dim in the output (row-major over kept dims).
        std::vector<int64_t> out_stride(static_cast<size_t>(rank), 1);
        {
            int64_t prod = 1;
            for (int64_t d = rank - 1; d >= 0; --d) {
                out_stride[static_cast<size_t>(d)] = prod;
                if (!reduced[static_cast<size_t>(d)]) prod *= in.shape[static_cast<size_t>(d)];
            }
        }
        std::vector<int64_t> coord(static_cast<size_t>(rank), 0);
        for (int64_t i = 0; i < in.count(); ++i) {
            int64_t remaining = i;
            int64_t out_index = 0;
            for (int64_t d = rank - 1; d >= 0; --d) {
                coord[static_cast<size_t>(d)] = remaining % in.shape[static_cast<size_t>(d)];
                remaining /= in.shape[static_cast<size_t>(d)];
                out_index += (reduced[static_cast<size_t>(d)] ? 0 : coord[static_cast<size_t>(d)]) *
                             out_stride[static_cast<size_t>(d)];
            }
            const double value = in.at(i);
            out.store(out_index, product ? out.at(out_index) * value : out.at(out_index) + value);
        }
        return out;
    }

    static VocValue shape_of(const VocValue & in) {
        VocValue out = VocValue::make(kVocI64, {static_cast<int64_t>(in.shape.size())});
        for (size_t d = 0; d < in.shape.size(); ++d) out.store(static_cast<int64_t>(d), static_cast<double>(in.shape[d]));
        return out;
    }

    static VocValue constant_of_shape(const VocValue & shape_tensor, const VocNodeAttrs & attrs) {
        std::vector<int64_t> shape;
        for (int64_t i = 0; i < shape_tensor.count(); ++i) shape.push_back(shape_tensor.ival(i));
        if (attrs.kind == 6) {
            VocValue out = VocValue::make(kVocI64, shape);
            std::fill(out.data.begin(), out.data.end(), attrs.v[0]);
            return out;
        }
        VocValue out = VocValue::make(kVocF32, shape);
        std::fill(out.data.begin(), out.data.end(), attrs.f[0]);
        return out;
    }

    std::unordered_map<int, VocValue> constants_;
    const VocProgram * program_ = nullptr;
};

Vocoder::Vocoder(const assets::TensorSource & source) : impl_(std::make_unique<Impl>(source)) {}
Vocoder::~Vocoder() = default;

VocoderResult Vocoder::run(const VocoderInput & input) const { return impl_->run(input); }

}  // namespace engine::community_models::mesm_tts