#include "engine/community_models/mesm_tts/vocoder.h"
#include "engine/community_models/mesm_tts/decoder.h"

#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/activation_modules.h"
#include "vocoder_program.h"
#include <functional>
#include <optional>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>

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
    for (auto dim : value.shape)
      count *= dim;
    value.data.assign(static_cast<size_t>(count), 0.0);
    return value;
  }

  int64_t count() const { return static_cast<int64_t>(data.size()); }
  double at(int64_t index) const { return data[static_cast<size_t>(index)]; }
  void store(int64_t index, double value) {
    data[static_cast<size_t>(index)] = value;
  }
  int64_t ival(int64_t index) const {
    return static_cast<int64_t>(std::llround(data[static_cast<size_t>(index)]));
  }
};

// INT64_MIN/MAX sentinels (ONNX Slice bounds) are not exactly representable as
// doubles; clamp them to a magnitude far beyond any real extent so Slice
// clamping still selects the full range.
double i64_to_double(int64_t value) {
  constexpr int64_t kLimit = int64_t{1} << 62;
  if (value > kLimit)
    return static_cast<double>(kLimit);
  if (value < -kLimit)
    return static_cast<double>(-kLimit);
  return static_cast<double>(value);
}

VocDType promote(VocDType a, VocDType b) {
  const int order[] = {kVocBool, kVocI32, kVocI64, kVocF32, kVocF64};
  auto level = [](VocDType t, const int(*values)[5]) {
    for (int i = 0; i < 5; ++i)
      if ((*values)[i] == t)
        return i;
    return 0;
  };
  return level(a, &order) >= level(b, &order) ? a : b;
}

int64_t broadcast_index(const std::vector<int64_t> &out_shape,
                        const std::vector<int64_t> &operand_shape,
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

VocValue unary(const VocValue &a, double (*fn)(double)) {
  VocValue out = VocValue::make(a.type, a.shape);
  for (int64_t i = 0; i < a.count(); ++i)
    out.store(i, fn(a.at(i)));
  return out;
}

} // namespace

class Vocoder::Impl {
public:
  Impl(const ModelAssets & model,
       const core::ExecutionContext &execution)
      : execution_(execution), architecture_(model.architecture) {
    const auto &source = *model.weights;
    const VocProgram *program = nullptr;
    switch (model.architecture) {
    case Architecture::HeartV2F: program = &prog_v2f::kProgram; break;
    case Architecture::HeartV2G: program = &prog_v2g::kProgram; break;
    case Architecture::Phonon: program = &prog_phonon::kProgram; break;
    }
    for (int entry_index = 0; entry_index < program->const_count;
         ++entry_index) {
      const auto &entry = program->consts[entry_index];
      VocValue value;
      if (entry.gguf != nullptr) {
        auto tensor = source.require_f32_tensor(entry.gguf);
        value.type = kVocF32;
        value.data.assign(tensor.values.size(), 0.0);
        for (size_t i = 0; i < tensor.values.size(); ++i)
          value.data[i] = tensor.values[i];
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
          const auto *src = static_cast<const float *>(entry.inline_data);
          for (int64_t i = 0; i < entry.count; ++i)
            value.data[i] = static_cast<double>(src[i]);
          break;
        }
        case kVocF64: {
          const auto *src = static_cast<const double *>(entry.inline_data);
          for (int64_t i = 0; i < entry.count; ++i)
            value.data[i] = src[i];
          break;
        }
        case kVocI64: {
          const auto *src = static_cast<const int64_t *>(entry.inline_data);
          for (int64_t i = 0; i < entry.count; ++i)
            value.data[i] = i64_to_double(src[i]);
          break;
        }
        default: {
          const auto *src = static_cast<const int32_t *>(entry.inline_data);
          for (int64_t i = 0; i < entry.count; ++i)
            value.data[i] = static_cast<double>(src[i]);
          break;
        }
        }
      }
      constants_[entry.id] = std::move(value);
    }
    program_ = program;
  }

  VocoderResult run(DecoderResult &&decoded, std::mt19937 &rng) const {
    VocoderInput input;
    input.frames = decoded.frames;
    input.head = std::move(decoded.head);
    const auto f = input.frames;
    const auto st = 4 * f + 1;
    if (architecture_ == Architecture::Phonon) {
      input.head_scalar = std::move(decoded.head_scalar);
      input.energy = std::move(decoded.energy);
      input.trunk = std::move(decoded.trunk);
      std::normal_distribution<float> gaussian;
      const auto draw = [&](size_t count) {
        std::vector<float> values(count);
        for (auto &value : values) value = gaussian(rng);
        return values;
      };
      input.noise_content = draw(2 * 2 * 38 * (8 * f + 1));
      input.noise_sample = draw(600 * f);
      input.noise_band76 = draw(2 * 76 * st);
      input.noise_band75 = draw(2 * 75 * st);
    } else {
      input.f0 = std::move(decoded.f0);
      std::uniform_real_distribution<float> uniform;
      input.noise.resize(2 * 75 * st);
      for (auto &value : input.noise) value = uniform(rng);
    }
    return run(input);
  }

  VocoderResult run(const VocoderInput &input) const {
    const int64_t frames = input.frames;
    if (frames < 1)
      throw std::invalid_argument("mesm-tts vocoder: invalid frame count");
    if (!graph_ || graph_->frames() != frames) {
      // Release the previous geometry before allocating a long sentence.
      graph_.reset();
      graph_ = std::make_unique<FullGraph>(execution_, *program_, architecture_, constants_, frames);
    }
    return graph_->run(input);
  }

private:
  static VocValue cast(const VocValue &in, int to) {
    VocDType type = kVocF32;
    if (to == 1)
      type = kVocF32;
    else if (to == 6)
      type = kVocI32;
    else if (to == 7)
      type = kVocI64;
    else if (to == 11)
      type = kVocF64;
    else
      throw std::runtime_error("mesm-tts vocoder: unsupported Cast target");
    VocValue out = VocValue::make(type, in.shape);
    for (int64_t i = 0; i < in.count(); ++i)
      out.store(i, in.at(i));
    return out;
  }

  static VocValue clip(const VocValue &in, const VocValue *lo,
                       const VocValue *hi) {
    const double lo_value =
        lo ? lo->at(0) : -std::numeric_limits<double>::infinity();
    const double hi_value =
        hi ? hi->at(0) : std::numeric_limits<double>::infinity();
    VocValue out = VocValue::make(in.type, in.shape);
    for (int64_t i = 0; i < in.count(); ++i)
      out.store(i, std::min(std::max(in.at(i), lo_value), hi_value));
    return out;
  }

  static VocValue where(const VocValue &cond, const VocValue &x,
                        const VocValue &y) {
    const VocDType type = promote(x.type, y.type);
    std::vector<int64_t> shape =
        broadcast_shape(cond.shape, broadcast_shape(x.shape, y.shape));
    VocValue out = VocValue::make(type, shape);
    for (int64_t i = 0; i < out.count(); ++i) {
      const double c = cond.at(broadcast_index(shape, cond.shape, i));
      out.store(i, c != 0.0 ? x.at(broadcast_index(shape, x.shape, i))
                            : y.at(broadcast_index(shape, y.shape, i)));
    }
    return out;
  }

  static VocValue compare(const VocValue &a, const VocValue &b, int kind) {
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

  static VocValue elementwise(const VocValue &a, const VocValue &b,
                              double (*fn)(double, double)) {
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

  static std::vector<int64_t> broadcast_shape(const std::vector<int64_t> &a,
                                              const std::vector<int64_t> &b) {
    const size_t rank = std::max(a.size(), b.size());
    std::vector<int64_t> shape(rank, 1);
    for (size_t d = 0; d < a.size(); ++d)
      shape[rank - a.size() + d] = a[d];
    for (size_t d = 0; d < b.size(); ++d) {
      const size_t slot = rank - b.size() + d;
      if (shape[slot] != 1 && shape[slot] != b[d] && b[d] != 1)
        throw std::runtime_error(
            "mesm-tts vocoder: incompatible broadcast shapes");
      if (b[d] != 1)
        shape[slot] = b[d];
    }
    return shape;
  }

  static VocValue concat(const VocNode &node,
                         const std::vector<VocValue> &env) {
    const auto &first = env[node.inputs[0]];
    int axis = node.attrs.v[0];
    if (axis < 0)
      axis += static_cast<int>(first.shape.size());
    std::vector<int64_t> shape = first.shape;
    int64_t total = 0;
    for (uint16_t i = 0; i < node.n_in; ++i) {
      const auto &part = env[node.inputs[i]];
      if (static_cast<int>(part.shape.size()) != static_cast<int>(shape.size()))
        throw std::runtime_error("mesm-tts vocoder: concat rank mismatch");
      total += part.shape[static_cast<size_t>(axis)];
    }
    shape[static_cast<size_t>(axis)] = total;
    VocValue out = VocValue::make(
        promote(first.type, env[node.inputs[node.n_in - 1]].type), shape);
    int64_t offset = 0;
    for (uint16_t i = 0; i < node.n_in; ++i) {
      const auto &part = env[node.inputs[i]];
      const int64_t extent = part.shape[static_cast<size_t>(axis)];
      copy_span(out, part, offset, axis);
      offset += extent;
    }
    return out;
  }

  // Copy the entire part along the concatenation axis.
  static void copy_span(VocValue &out, const VocValue &part, int64_t offset, int axis) {
    const size_t rank = part.shape.size();
    std::vector<int64_t> out_strides(rank, 1);
    for (size_t d = rank; d-- > 0;)
      if (d + 1 < rank)
        out_strides[d] = out_strides[d + 1] * out.shape[d + 1];
    std::vector<int64_t> coord(rank, 0);
    for (int64_t i = 0; i < part.count(); ++i) {
      int64_t remaining = i;
      for (size_t d = rank; d-- > 0;) {
        coord[d] = remaining % part.shape[d];
        remaining /= part.shape[d];
      }
      int64_t dest = 0;
      for (size_t d = 0; d < rank; ++d) {
        const int64_t c = static_cast<size_t>(d) == static_cast<size_t>(axis)
                              ? coord[d] + offset
                              : coord[d];
        dest += c * out_strides[d];
      }
      out.store(dest, part.at(i));
    }
  }

  static VocValue reshape(const VocValue &in, const VocValue &shape_tensor) {
    std::vector<int64_t> shape(shape_tensor.data.size(), 0);
    int64_t inferred = -1;
    int64_t known = 1;
    for (size_t d = 0; d < shape_tensor.data.size(); ++d) {
      int64_t dim = shape_tensor.ival(static_cast<int64_t>(d));
      // onnxruntime's allow_zero: a 0 shape dim copies the input's dim at
      // the same (left-aligned) position. The Phonon export leans on this
      // (e.g. [0, -1] keeps the input's batch dim and flattens the rest).
      if (dim == 0 && d < in.shape.size())
        dim = in.shape[d];
      shape[d] = dim;
      if (dim == -1)
        inferred = static_cast<int64_t>(d);
      else
        known *= dim;
    }
    if (inferred >= 0) {
      if (known == 0)
        throw std::runtime_error(
            "mesm-tts vocoder: reshape cannot infer through a zero extent");
      shape[static_cast<size_t>(inferred)] = in.count() / known;
    }
    int64_t product = 1;
    for (auto dim : shape)
      product *= dim;
    if (product != in.count())
      throw std::runtime_error("mesm-tts vocoder: reshape size mismatch");
    VocValue out = VocValue::make(in.type, shape);
    std::copy(in.data.begin(), in.data.end(), out.data.begin());
    return out;
  }

  static VocValue unsqueeze_squeeze(const VocValue &in,
                                    const VocValue &axes_tensor,
                                    bool unsqueeze) {
    std::vector<bool> marked(static_cast<size_t>(in.shape.size()) + 8, false);
    for (int64_t i = 0; i < axes_tensor.count(); ++i) {
      int64_t axis = axes_tensor.ival(i);
      const int64_t rank =
          static_cast<int64_t>(in.shape.size()) + (unsqueeze ? 1 : -1);
      if (axis < 0)
        axis += rank;
      marked[static_cast<size_t>(axis)] = true;
    }
    std::vector<int64_t> shape;
    if (unsqueeze) {
      for (int64_t d = -1; d < static_cast<int64_t>(in.shape.size()) + 1; ++d) {
        if (d >= 0 && marked[static_cast<size_t>(d)])
          shape.push_back(1);
        if (d >= 0 && d < static_cast<int64_t>(in.shape.size()))
          shape.push_back(in.shape[static_cast<size_t>(d)]);
      }
    } else {
      for (size_t d = 0; d < in.shape.size(); ++d)
        if (!marked[d])
          shape.push_back(in.shape[d]);
    }
    VocValue out = VocValue::make(in.type, shape);
    std::copy(in.data.begin(), in.data.end(), out.data.begin());
    return out;
  }

  static VocValue gather(const VocValue &data, const VocValue &indices,
                         int axis) {
    const int64_t norm_axis =
        axis < 0 ? axis + static_cast<int64_t>(data.shape.size()) : axis;
    std::vector<int64_t> shape;
    for (int64_t d = 0; d < norm_axis; ++d)
      shape.push_back(data.shape[static_cast<size_t>(d)]);
    for (auto dim : indices.shape)
      shape.push_back(dim);
    for (size_t d = static_cast<size_t>(norm_axis) + 1; d < data.shape.size();
         ++d)
      shape.push_back(data.shape[d]);
    VocValue out = VocValue::make(data.type, shape);
    const int64_t outer =
        std::accumulate(shape.begin(), shape.begin() + norm_axis, int64_t{1},
                        [](int64_t a, int64_t b) { return a * b; });
    const int64_t index_count = indices.count();
    const int64_t tail =
        std::accumulate(data.shape.begin() + norm_axis + 1, data.shape.end(),
                        int64_t{1}, [](int64_t a, int64_t b) { return a * b; });
    for (int64_t o = 0; o < outer; ++o)
      for (int64_t t = 0; t < tail; ++t)
        for (int64_t c = 0; c < index_count; ++c) {
          int64_t idx = indices.ival(c);
          if (idx < 0)
            idx += data.shape[static_cast<size_t>(norm_axis)];
          out.store(
              (o * index_count + c) * tail + t,
              data.at((o * data.shape[static_cast<size_t>(norm_axis)] + idx) *
                          tail +
                      t));
        }
    return out;
  }

  static VocValue expand(const VocValue &in, const VocValue &target) {
    // The Expand shape operand is a 1-D vector whose VALUES are the target
    // dims. ORT is lenient here: extents where the source is larger than the
    // target keep the source extent (max-broadcast), which the export relies
    // on.
    const size_t rank =
        std::max(in.shape.size(), static_cast<size_t>(target.count()));
    std::vector<int64_t> src(rank, 1), tgt(rank, 1);
    for (size_t d = 0; d < in.shape.size(); ++d)
      src[rank - in.shape.size() + d] = in.shape[d];
    for (size_t d = 0; d < static_cast<size_t>(target.count()); ++d)
      tgt[rank - target.count() + d] = target.ival(static_cast<int64_t>(d));
    std::vector<int64_t> shape(rank);
    std::vector<int64_t> src_strides(rank, 1);
    for (size_t d = rank; d-- > 0;) {
      if (src[d] != 1 && tgt[d] != 1 && src[d] != tgt[d])
        throw std::runtime_error(
            "mesm-tts vocoder: incompatible Expand shapes");
      shape[d] = std::max(src[d], tgt[d]);
      if (d + 1 < rank)
        src_strides[d] = src_strides[d + 1] * src[d + 1];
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

  static VocValue pad(const VocValue &in, const VocValue &pads_tensor,
                      int mode) {
    const size_t rank = in.shape.size();
    if (pads_tensor.count() < 2 * static_cast<int64_t>(rank))
      throw std::runtime_error(
          "mesm-tts vocoder: pad operand shorter than 2*rank");
    std::vector<int64_t> lp(rank), rp(rank);
    for (size_t d = 0; d < rank; ++d)
      lp[d] = pads_tensor.ival(static_cast<int64_t>(d));
    for (size_t d = 0; d < rank; ++d)
      rp[d] = pads_tensor.ival(static_cast<int64_t>(rank + d));
    std::vector<int64_t> shape(rank);
    for (size_t d = 0; d < rank; ++d)
      shape[d] = in.shape[d] + lp[d] + rp[d];
    VocValue out = VocValue::make(in.type, shape);
    for (int64_t i = 0; i < out.count(); ++i) {
      int64_t remaining = i, source_index = 0, stride = 1;
      bool zero = false;
      for (size_t d = rank; d-- > 0;) {
        auto c = remaining % shape[d] - lp[d];
        remaining /= shape[d];
        const auto extent = in.shape[d];
        if (c < 0 || c >= extent) {
          if (mode == 1 && extent > 1) {
            const auto period = 2 * (extent - 1);
            c = std::abs(c) % period;
            c = std::min(c, period - c);
          } else if (mode == 2 || mode == 1) {
            c = std::clamp(c, int64_t{0}, extent - 1);
          } else {
            zero = true;
            break;
          }
        }
        source_index += c * stride;
        stride *= extent;
      }
      if (!zero) out.store(i, in.at(source_index));
    }
    return out;
  }

  static VocValue range(const std::vector<VocValue> &env) {
    const VocValue &start = env[0];
    const double lo = start.at(0), hi = env[1].at(0), delta = env[2].at(0);
    const int64_t n = static_cast<int64_t>(std::ceil((hi - lo) / delta));
    VocValue out = VocValue::make(start.type, {n});
    for (int64_t i = 0; i < n; ++i)
      out.store(i, lo + delta * static_cast<double>(i));
    return out;
  }

  static VocValue reduce(const VocValue &in, const VocValue *axes_value,
                         bool product, bool keepdims) {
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
      if (!reduced[static_cast<size_t>(d)])
        shape.push_back(in.shape[static_cast<size_t>(d)]);
      else if (keepdims)
        shape.push_back(1);
    }
    VocValue out = VocValue::make(in.type, shape);
    for (int64_t i = 0; i < out.count(); ++i)
      out.store(i, product ? 1.0 : 0.0);
    // Stride of each kept dim in the output (row-major over kept dims).
    std::vector<int64_t> out_stride(static_cast<size_t>(rank), 1);
    {
      int64_t prod = 1;
      for (int64_t d = rank - 1; d >= 0; --d) {
        out_stride[static_cast<size_t>(d)] = prod;
        if (!reduced[static_cast<size_t>(d)])
          prod *= in.shape[static_cast<size_t>(d)];
      }
    }
    std::vector<int64_t> coord(static_cast<size_t>(rank), 0);
    for (int64_t i = 0; i < in.count(); ++i) {
      int64_t remaining = i;
      int64_t out_index = 0;
      for (int64_t d = rank - 1; d >= 0; --d) {
        coord[static_cast<size_t>(d)] =
            remaining % in.shape[static_cast<size_t>(d)];
        remaining /= in.shape[static_cast<size_t>(d)];
        out_index +=
            (reduced[static_cast<size_t>(d)] ? 0
                                             : coord[static_cast<size_t>(d)]) *
            out_stride[static_cast<size_t>(d)];
      }
      const double value = in.at(i);
      out.store(out_index, product ? out.at(out_index) * value
                                   : out.at(out_index) + value);
    }
    return out;
  }

  static VocValue constant_of_shape(const VocValue &shape_tensor,
                                    const VocNodeAttrs &attrs) {
    std::vector<int64_t> shape;
    for (int64_t i = 0; i < shape_tensor.count(); ++i)
      shape.push_back(shape_tensor.ival(i));
    if (attrs.kind == 6) {
      VocValue out = VocValue::make(kVocI64, shape);
      std::fill(out.data.begin(), out.data.end(), attrs.v[0]);
      return out;
    }
    VocValue out = VocValue::make(kVocF32, shape);
    std::fill(out.data.begin(), out.data.end(), attrs.f[0]);
    return out;
  }

  // Compile the fixed export once per geometry. Only graph inputs and the final
  // waveform cross the host boundary during execution.
  class FullGraph {
    struct Value {
      VocDType type = kVocF32;
      std::vector<int64_t> shape;
      ggml_tensor *tensor = nullptr;
      std::optional<VocValue> constant;
    };
    struct Upload {
      core::TensorValue tensor;
      std::vector<std::byte> bytes;
    };
    struct DoubleOp {
      double (*unary)(double) = nullptr;
      double (*binary)(double, double) = nullptr;
      int axis = -1;
      static double read(const ggml_tensor *t, int64_t i) {
        GGML_ASSERT(ggml_is_contiguous(t));
        if (t->type == GGML_TYPE_F64)
          return static_cast<const double *>(t->data)[i];
        if (t->type == GGML_TYPE_F32)
          return static_cast<const float *>(t->data)[i];
        if (t->type == GGML_TYPE_I32)
          return static_cast<const int32_t *>(t->data)[i];
        GGML_ABORT("Unexpected high-precision operand type");
      }
      static void compute(ggml_tensor *dst, int ith, int nth, void *userdata) {
        const auto &op = *static_cast<DoubleOp *>(userdata);
        const auto *a = dst->src[0];
        if (op.axis >= 0) {
          const int64_t inner = ggml_nelements(a) / (a->ne[op.axis]);
          // Phase is a vector along physical axis zero. This explicit
          // contract preserves the source's sequential double sum.
          GGML_ASSERT(op.axis == 0 && ggml_is_contiguous(a));
          for (int64_t row = ith; row < inner; row += nth) {
            double sum = 0;
            for (int64_t j = 0; j < a->ne[0]; ++j) {
              sum += read(a, row * a->ne[0] + j);
              static_cast<double *>(dst->data)[row * a->ne[0] + j] = sum;
            }
          }
          return;
        }
        for (int64_t i = ith; i < ggml_nelements(dst); i += nth) {
          const double x = read(a, ggml_nelements(a) == 1 ? 0 : i);
          const double y =
              dst->src[1]
                  ? read(dst->src[1], ggml_nelements(dst->src[1]) == 1 ? 0 : i)
                  : 0;
          const double z = op.unary ? op.unary(x) : op.binary(x, y);
          if (dst->type == GGML_TYPE_F64)
            static_cast<double *>(dst->data)[i] = z;
          else
            static_cast<float *>(dst->data)[i] = static_cast<float>(z);
        }
      }
    };
    const core::ExecutionContext &execution_;
    std::unique_ptr<core::ExecutionContext> cpu_;
    std::vector<std::unique_ptr<DoubleOp>> double_ops_;
    core::PreparedGraph graph_;
    ggml_backend_sched_t scheduler_ = nullptr;
    std::vector<Value> env_;
    std::vector<Upload> uploads_;
    struct InputBinding {
      core::TensorValue tensor;
      std::vector<float> VocoderInput::* field;
    };
    std::vector<InputBinding> inputs_;
    ggml_tensor *output_ = nullptr;
    int64_t frames_ = 0;
    static int64_t count(const std::vector<int64_t> &shape) {
      return std::accumulate(shape.begin(), shape.end(), int64_t{1},
                             std::multiplies<int64_t>());
    }
    static core::TensorShape logical(const std::vector<int64_t> &shape) {
      auto s = shape;
      if (s.empty())
        s = {1};
      core::TensorShape result;
      result.rank = s.size();
      for (size_t i = 0; i < s.size(); ++i)
        result.dims[i] = s[i];
      return result;
    }
    static std::array<int64_t, 4> physical(const std::vector<int64_t> &shape) {
      if (shape.size() > 4)
        throw std::runtime_error("Vocoder tensor rank exceeds GGML rank");
      std::array<int64_t, 4> n{1, 1, 1, 1};
      for (size_t i = 0; i < shape.size(); ++i)
        n[i] = shape[shape.size() - 1 - i];
      return n;
    }
    ggml_context *ctx() { return graph_.build_context().ggml; }
    ggml_tensor *reshape(ggml_tensor *t, const std::vector<int64_t> &shape) {
      auto n = physical(shape);
      return ggml_reshape_4d(ctx(), ggml_cont(ctx(), t), n[0], n[1], n[2],
                             n[3]);
    }
    ggml_tensor *tensor(Value &v) {
      if (v.tensor)
        return v.tensor;
      if (!v.constant)
        throw std::logic_error("No constant data for vocoder operand");
      if (count(v.shape) == 0)
        throw std::runtime_error("Cannot materialize empty vocoder operand");
      auto &pc = graph_.persistent_build_context();
      const bool integer =
          v.type == kVocI32 || v.type == kVocI64 || v.type == kVocBool;
      const auto type = integer             ? GGML_TYPE_I32
                        : v.type == kVocF64 ? GGML_TYPE_F64
                                            : GGML_TYPE_F32;
      Upload up{core::make_tensor(pc, type, logical(v.shape)), {}};
      v.tensor = up.tensor.tensor;
      up.bytes.resize(ggml_nbytes(v.tensor));
      for (int64_t i = 0; i < count(v.shape); ++i) {
        auto x = v.constant->data.at(i);
        if (type == GGML_TYPE_F64)
          reinterpret_cast<double *>(up.bytes.data())[i] = x;
        else if (type == GGML_TYPE_I32) {
          if (x < INT32_MIN || x > INT32_MAX)
            throw std::runtime_error("Runtime index does not fit int32");
          reinterpret_cast<int32_t *>(up.bytes.data())[i] =
              static_cast<int32_t>(x);
        } else
          reinterpret_cast<float *>(up.bytes.data())[i] = static_cast<float>(x);
      }
      uploads_.push_back(std::move(up));
      return v.tensor;
    }
    ggml_tensor *floating(Value &v) {
      auto *t = tensor(v);
      return t->type == GGML_TYPE_F32 ? t : ggml_cast(ctx(), t, GGML_TYPE_F32);
    }
    Value constant(VocValue value) {
      Value out;
      out.type = value.type;
      out.shape = value.shape;
      out.constant = std::move(value);
      return out;
    }
    Value runtime(ggml_tensor *t, std::vector<int64_t> shape,
                  VocDType type = kVocF32) {
      return {type, std::move(shape), t, std::nullopt};
    }
    ggml_tensor *repeat(ggml_tensor *t, const std::vector<int64_t> &shape) {
      auto n = physical(shape);
      if (t->ne[0] == n[0] && t->ne[1] == n[1] && t->ne[2] == n[2] &&
          t->ne[3] == n[3])
        return t;
      return ggml_repeat_4d(ctx(), t, n[0], n[1], n[2], n[3]);
    }
    Value double_op(Value &a, Value *b, VocDType type, double (*unary)(double),
                    double (*binary)(double, double), int axis = -1) {
      auto op = std::make_unique<DoubleOp>();
      op->unary = unary;
      op->binary = binary;
      op->axis = axis;
      auto shape = b ? Impl::broadcast_shape(a.shape, b->shape) : a.shape;
      auto n = physical(shape);
      ggml_tensor *args[] = {tensor(a), b ? tensor(*b) : nullptr};
      auto *t =
          ggml_custom_4d(ctx(), type == kVocF64 ? GGML_TYPE_F64 : GGML_TYPE_F32,
                         n[0], n[1], n[2], n[3], args, b ? 2 : 1,
                         DoubleOp::compute, GGML_N_TASKS_MAX, op.get());
      if (scheduler_)
        ggml_backend_sched_set_tensor_backend(scheduler_, t, cpu_->backend());
      double_ops_.push_back(std::move(op));
      return runtime(t, shape, type);
    }
    Value binary(VocOp op, Value &a, Value &b) {
      auto shape = Impl::broadcast_shape(a.shape, b.shape);
      if (a.type == kVocF64 || b.type == kVocF64) {
        double (*f)(double, double) = nullptr;
        if (op == VocOp::Add)
          f = [](double x, double y) { return x + y; };
        else if (op == VocOp::Sub)
          f = [](double x, double y) { return x - y; };
        else if (op == VocOp::Mul)
          f = [](double x, double y) { return x * y; };
        else if (op == VocOp::Div)
          f = [](double x, double y) { return x / y; };
        else
          throw std::runtime_error(
              "Unsupported double-precision binary operation");
        return double_op(a, &b, kVocF64, nullptr, f);
      }
      auto *x = repeat(floating(a), shape), *y = repeat(floating(b), shape);
      auto &build = graph_.build_context();
      auto xv = core::wrap_tensor(x, logical(shape)),
           yv = core::wrap_tensor(y, logical(shape));
      ggml_tensor *t = nullptr;
      switch (op) {
      case VocOp::Add:
        t = modules::AddModule().build(build, xv, yv).tensor;
        break;
      case VocOp::Sub:
        t = ggml_sub(ctx(), x, y);
        break;
      case VocOp::Mul:
        t = modules::MulModule().build(build, xv, yv).tensor;
        break;
      case VocOp::Div:
        t = ggml_div(ctx(), x, y);
        break;
      case VocOp::Min:
        t = ggml_sub(ctx(), x, ggml_relu(ctx(), ggml_sub(ctx(), x, y)));
        break;
      // Vulkan's step includes zero. Strict comparisons are essential for
      // the harmonic source's zero-denominator mask.
      case VocOp::Greater:
        t = ggml_relu(ctx(), ggml_sgn(ctx(), ggml_sub(ctx(), x, y)));
        break;
      case VocOp::Less:
        t = ggml_relu(ctx(), ggml_sgn(ctx(), ggml_sub(ctx(), y, x)));
        break;
      case VocOp::Equal:
        t = ggml_scale_bias(
            ctx(), ggml_sgn(ctx(), ggml_abs(ctx(), ggml_sub(ctx(), x, y))), -1,
            1);
        break;
      default:
        throw std::runtime_error("Unknown vocoder binary operation");
      }
      return runtime(t, shape);
    }
    static VocValue fold(const VocNode &node, const std::vector<VocValue> &e) {
      auto &a = e[node.inputs[0]];
      const auto &at = node.attrs;
      const auto operand = [&](int i) -> const VocValue * {
        return node.n_in > i && node.inputs[i] != 65535 ? &e[node.inputs[i]]
                                                        : nullptr;
      };
      switch (node.op) {
      case VocOp::Add:
        return Impl::elementwise(a, *operand(1),
                                 [](double x, double y) { return x + y; });
      case VocOp::Sub:
        return Impl::elementwise(a, *operand(1),
                                 [](double x, double y) { return x - y; });
      case VocOp::Mul:
        return Impl::elementwise(a, *operand(1),
                                 [](double x, double y) { return x * y; });
      case VocOp::Div:
        return Impl::elementwise(a, *operand(1),
                                 [](double x, double y) { return x / y; });
      case VocOp::Min:
        return Impl::elementwise(
            a, *operand(1), [](double x, double y) { return std::min(x, y); });
      case VocOp::Equal:
        return Impl::compare(a, *operand(1), 0);
      case VocOp::Less:
        return Impl::compare(a, *operand(1), 1);
      case VocOp::Where:
        return Impl::where(a, *operand(1), *operand(2));
      case VocOp::Cast:
        return Impl::cast(a, at.v[0]);
      case VocOp::Clip:
        return Impl::clip(a, operand(1), operand(2));
      case VocOp::Reshape:
        return Impl::reshape(a, *operand(1));
      case VocOp::Unsqueeze:
        return Impl::unsqueeze_squeeze(a, *operand(1), true);
      case VocOp::Concat:
        return Impl::concat(node, e);
      case VocOp::Gather:
        return Impl::gather(a, *operand(1), at.v[0]);
      case VocOp::Expand:
        return Impl::expand(a, *operand(1));
      case VocOp::Pad:
        return Impl::pad(a, *operand(1), at.v[0]);
      case VocOp::Range:
        return Impl::range({a, *operand(1), *operand(2)});
      case VocOp::ReduceProd:
        return Impl::reduce(a, operand(1), true,
                            at.kind == 7 ? at.v[0] != 0 : true);
      case VocOp::ConstantOfShape:
        return Impl::constant_of_shape(a, at);
      case VocOp::Floor:
        return unary(a, fn_floor);
      default:
        throw std::runtime_error("Unknown constant operation");
      }
    }
    const VocValue &metadata(const Value &v) {
      if (!v.constant)
        throw std::runtime_error("Vocoder geometry depends on dynamic data");
      return *v.constant;
    }
    Value reindex(Value &a, const std::vector<int64_t> &shape,
                  std::vector<int32_t> indices) {
      if (a.type == kVocF64)
        throw std::runtime_error("High-precision reindex must use a view");
      VocValue ids =
          VocValue::make(kVocI32, {static_cast<int64_t>(indices.size())});
      for (size_t i = 0; i < indices.size(); ++i)
        ids.data[i] = indices[i];
      auto idx = constant(std::move(ids));
      auto *flat = ggml_reshape_2d(ctx(), ggml_cont(ctx(), floating(a)), 1,
                                   count(a.shape));
      auto *picked = ggml_get_rows(ctx(), flat, tensor(idx));
      return runtime(reshape(picked, shape), shape);
    }
    Value lower(const VocNode &node) {
      auto &a = env_.at(node.inputs[0]);
      auto &at = node.attrs;
      auto arg = [&](int i) -> Value & { return env_.at(node.inputs[i]); };
      if (node.op == VocOp::Shape) {
        auto v =
            VocValue::make(kVocI64, {static_cast<int64_t>(a.shape.size())});
        for (size_t i = 0; i < a.shape.size(); ++i)
          v.data[i] = a.shape[i];
        return constant(std::move(v));
      }
      bool all_constant = true;
      for (int i = 0; i < node.n_in; ++i)
        if (node.inputs[i] != 65535 && !arg(i).constant)
          all_constant = false;
      if (all_constant) {
        // Fold only the node's immediate operands, without copying weights
        // into a program-sized environment for every emitted operation.
        auto local = node;
        std::vector<VocValue> operands(node.n_in);
        for (int i = 0; i < node.n_in; ++i) {
          if (node.inputs[i] == 65535) continue;
          operands[i] = *arg(i).constant;
          local.inputs[i] = i;
        }
        auto v = fold(local, operands);
        if (v.type == kVocF32)
          for (auto &x : v.data)
            x = static_cast<float>(x);
        return constant(std::move(v));
      }
      switch (node.op) {
      case VocOp::Add:
      case VocOp::Sub:
      case VocOp::Mul:
      case VocOp::Div:
      case VocOp::Min:
      case VocOp::Equal:
      case VocOp::Greater:
      case VocOp::Less:
        return binary(node.op, a, arg(1));
      case VocOp::Cast: {
        if (a.type == kVocF64 && at.v[0] == 1)
          return double_op(
              a, nullptr, kVocF32, [](double x) { return x; }, nullptr);
        if (at.v[0] == 11)
          return double_op(
              a, nullptr, kVocF64, [](double x) { return x; }, nullptr);
        return runtime(floating(a), a.shape);
      }
      case VocOp::Floor:
      case VocOp::Round:
      case VocOp::Sin:
      case VocOp::Cos:
      case VocOp::Exp:
      case VocOp::Sqrt:
      case VocOp::Tanh: {
        if (a.type == kVocF64) {
          double (*f)(double) = node.op == VocOp::Floor   ? fn_floor
                                : node.op == VocOp::Round ? fn_round
                                : node.op == VocOp::Sin   ? fn_sin
                                : node.op == VocOp::Cos   ? fn_cos
                                : node.op == VocOp::Exp   ? fn_exp
                                : node.op == VocOp::Sqrt  ? fn_sqrt
                                                          : fn_tanh;
          return double_op(a, nullptr, kVocF64, f, nullptr);
        }
        auto *x = floating(a);
        ggml_tensor *t = nullptr;
        if (node.op == VocOp::Floor)
          t = ggml_floor(ctx(), x);
        if (node.op == VocOp::Round)
          t = ggml_round(ctx(), x);
        if (node.op == VocOp::Sin)
          t = ggml_sin(ctx(), x);
        if (node.op == VocOp::Cos)
          t = ggml_cos(ctx(), x);
        if (node.op == VocOp::Exp)
          t = ggml_exp(ctx(), x);
        if (node.op == VocOp::Sqrt)
          t = modules::SqrtModule().build(graph_.build_context(), core::wrap_tensor(x, logical(a.shape))).tensor;
        if (node.op == VocOp::Tanh) t = modules::TanhModule().build(graph_.build_context(), core::wrap_tensor(x, logical(a.shape))).tensor;
        return runtime(t, a.shape);
      }
      case VocOp::Clip: {
        float lo = -INFINITY, hi = INFINITY;
        if (node.inputs[1] != 65535)
          lo = metadata(arg(1)).at(0);
        if (node.n_in > 2 && node.inputs[2] != 65535)
          hi = metadata(arg(2)).at(0);
        return runtime(ggml_clamp(ctx(), floating(a), lo, hi), a.shape);
      }
      case VocOp::Where: {
        auto shape = Impl::broadcast_shape(
            a.shape, Impl::broadcast_shape(arg(1).shape, arg(2).shape));
        auto *condition = repeat(floating(a), shape);
        auto *x = repeat(floating(arg(1)), shape),
             *y = repeat(floating(arg(2)), shape);
        return runtime(
            ggml_add(ctx(), y,
                     ggml_mul(ctx(), condition, ggml_sub(ctx(), x, y))),
            shape);
      }
      case VocOp::Reshape:
      case VocOp::Unsqueeze: {
        auto shape = a.shape;
        if (node.op == VocOp::Reshape) {
          const auto &spec = metadata(arg(1));
          shape.resize(spec.count());
          int64_t known = 1;
          int infer = -1;
          for (size_t i = 0; i < shape.size(); ++i) {
            shape[i] = spec.ival(i);
            if (shape[i] == 0)
              shape[i] = a.shape.at(i);
            if (shape[i] == -1)
              infer = i;
            else
              known *= shape[i];
          }
          if (infer >= 0)
            shape[infer] = count(a.shape) / known;
        } else {
          auto axis = metadata(arg(1)).ival(0);
          if (axis < 0)
            axis += shape.size() + 1;
          shape.insert(shape.begin() + axis, 1);
        }
        return runtime(reshape(tensor(a), shape), shape, a.type);
      }
      case VocOp::Expand: {
        auto spec = metadata(arg(1));
        auto shape = a.shape;
        shape.insert(shape.begin(), spec.count() - shape.size(), 1);
        for (size_t i = 0; i < shape.size(); ++i) {
          auto n = spec.ival(i);
          if (n >= 0)
            shape[i] = std::max(shape[i], n);
        }
        return runtime(repeat(floating(a), shape), shape);
      }
      case VocOp::Transpose: {
        const auto rank = a.shape.size();
        auto shape = a.shape;
        std::array<int, 4> perm{0, 1, 2, 3};
        for (size_t i = 0; i < rank; ++i) {
          auto j = at.kind == 1 ? at.v[i] : rank - 1 - i;
          shape[i] = a.shape[j];
          perm[rank - 1 - j] = rank - 1 - i;
        }
        return runtime(
            ggml_cont(ctx(), ggml_permute(ctx(), tensor(a), perm[0], perm[1],
                                          perm[2], perm[3])),
            shape, a.type);
      }
      case VocOp::Concat: {
        auto shape = a.shape;
        int axis = at.v[0];
        if (axis < 0)
          axis += shape.size();
        shape[axis] = 0;
        ggml_tensor *t = nullptr;
        auto type = a.type;
        for (int i = 0; i < node.n_in; ++i)
          type = promote(type, arg(i).type);
        for (int i = 0; i < node.n_in; ++i) {
          auto v = arg(i);
          shape[axis] += v.shape[axis];
          if (count(v.shape) == 0)
            continue;
          if (type == kVocF64 && v.type != kVocF64) {
            if (v.constant) {
              v.constant->type = kVocF64;
              v.type = kVocF64;
              v.tensor = nullptr;
            } else
              v = double_op(
                  v, nullptr, kVocF64, [](double x) { return x; }, nullptr);
          }
          t = t ? ggml_concat(ctx(), t, tensor(v), a.shape.size() - 1 - axis)
                : tensor(v);
        }
        return runtime(t, shape, type);
      }
      case VocOp::MatMul: {
        auto &b = arg(1);
        auto batch =
            Impl::broadcast_shape({a.shape.begin(), a.shape.end() - 2},
                                  {b.shape.begin(), b.shape.end() - 2});
        auto as = batch, bs = batch;
        as.insert(as.end(), a.shape.end() - 2, a.shape.end());
        bs.insert(bs.end(), b.shape.end() - 2, b.shape.end());
        auto *x = repeat(floating(a), as), *y = repeat(floating(b), bs);
        auto z = modules::MatMulModule().build(
            graph_.build_context(), core::wrap_tensor(x, logical(as)),
            core::wrap_tensor(y, logical(bs)));
        ggml_mul_mat_set_prec(z.tensor, GGML_PREC_F32);
        if (execution_.backend_type() == core::BackendType::Vulkan)
          ggml_mul_mat_set_lowering(z.tensor, GGML_MUL_MAT_LOWERING_VULKAN_F32_INPUTS);
        auto shape = batch;
        shape.push_back(a.shape[a.shape.size() - 2]);
        shape.push_back(b.shape.back());
        return runtime(z.tensor, shape);
      }
      case VocOp::Slice: {
        std::vector<int64_t> starts(a.shape.size(), 0), step(a.shape.size(), 1),
            shape = a.shape;
        auto &ss = metadata(arg(1));
        auto &es = metadata(arg(2));
        for (int64_t i = 0; i < ss.count(); ++i) {
          int axis = node.n_in > 3 && node.inputs[3] != 65535
                         ? metadata(arg(3)).ival(i)
                         : i;
          if (axis < 0)
            axis += shape.size();
          auto stride = node.n_in > 4 && node.inputs[4] != 65535
                            ? metadata(arg(4)).ival(i)
                            : 1;
          auto extent = a.shape[axis];
          auto first = ss.ival(i), last = es.ival(i);
          if (first < 0)
            first += extent;
          if (last < 0)
            last += extent;
          first = std::clamp(first, stride > 0 ? int64_t{0} : int64_t{-1},
                             stride > 0 ? extent : extent - 1);
          last = std::clamp(last, stride > 0 ? int64_t{0} : int64_t{-1},
                            stride > 0 ? extent : extent - 1);
          starts[axis] = first;
          step[axis] = stride;
          shape[axis] = std::max<int64_t>(
              0,
              (last - first + (stride > 0 ? stride - 1 : stride + 1)) / stride);
        }
        if (count(shape) == 0)
          return constant(VocValue::make(a.type, shape));
        bool positive = true;
        for (auto x : step)
          positive &= x > 0;
        if (positive) {
          auto *t = tensor(a);
          auto ns = physical(shape);
          size_t offset = 0;
          std::array<size_t, 4> nb{t->nb[0], t->nb[1], t->nb[2], t->nb[3]};
          for (size_t i = 0; i < shape.size(); ++i) {
            auto j = shape.size() - 1 - i;
            offset += starts[i] * t->nb[j];
            nb[j] *= step[i];
          }
          // ggml views cannot change nb0; gather stepped innermost slices.
          if (step.back() == 1)
            return runtime(ggml_cont(ctx(), ggml_view_4d(ctx(), t, ns[0], ns[1],
                                                         ns[2], ns[3], nb[1],
                                                         nb[2], nb[3], offset)),
                           shape, a.type);
        }
        std::vector<int32_t> ids(count(shape));
        for (int64_t i = 0; i < count(shape); ++i) {
          auto rem = i, src = int64_t{0}, stride = int64_t{1};
          for (size_t j = shape.size(); j-- > 0;) {
            src += (starts[j] + rem % shape[j] * step[j]) * stride;
            rem /= shape[j];
            stride *= a.shape[j];
          }
          ids[i] = src;
        }
        return reindex(a, shape, std::move(ids));
      }
      case VocOp::Gather: {
        auto &idx = arg(1);
        int axis = at.v[0];
        if (axis < 0)
          axis += a.shape.size();
        auto shape = a.shape;
        shape.erase(shape.begin() + axis);
        shape.insert(shape.begin() + axis, idx.shape.begin(), idx.shape.end());
        const auto outer =
            std::accumulate(a.shape.begin(), a.shape.begin() + axis, int64_t{1},
                            std::multiplies<int64_t>());
        const auto tail =
            std::accumulate(a.shape.begin() + axis + 1, a.shape.end(),
                            int64_t{1}, std::multiplies<int64_t>());
        if (idx.constant && idx.constant->count() == 1) {
          auto index = idx.constant->ival(0);
          if (index < 0)
            index += a.shape[axis];
          auto *t = reshape(tensor(a), {outer, a.shape[axis], tail});
          auto *v = ggml_view_3d(ctx(), t, tail, 1, outer, t->nb[1], t->nb[2],
                                 index * t->nb[1]);
          return runtime(reshape(ggml_cont(ctx(), v), shape), shape, a.type);
        }
        if (outer != 1)
          throw std::runtime_error("Runtime Gather outer dimension is not one");
        auto *t = reshape(floating(a), {a.shape[axis], tail});
        auto *ii = ggml_cast(ctx(), reshape(floating(idx), {count(idx.shape)}),
                             GGML_TYPE_I32);
        return runtime(reshape(ggml_get_rows(ctx(), t, ii), shape), shape);
      }
      case VocOp::Pad: {
        auto pads = metadata(arg(1));
        const size_t rank = a.shape.size();
        auto shape = a.shape;
        std::vector<int64_t> lp(rank);
        for (size_t i = 0; i < rank; ++i) {
          lp[i] = pads.ival(i);
          shape[i] += lp[i] + pads.ival(i + rank);
        }
        if (at.v[0] == 0) {
          auto *t = tensor(a);
          std::array<int, 4> left{}, right{};
          for (size_t i = 0; i < rank; ++i) {
            left[rank - 1 - i] = lp[i];
            right[rank - 1 - i] = pads.ival(i + rank);
          }
          return runtime(ggml_pad_ext(ctx(), t, left[0], right[0], left[1],
                                      right[1], left[2], right[2], left[3],
                                      right[3]),
                         shape, a.type);
        }
        std::vector<int32_t> ids(count(shape));
        for (int64_t i = 0; i < count(shape); ++i) {
          auto rem = i, src = int64_t{0}, stride = int64_t{1};
          for (size_t j = rank; j-- > 0;) {
            int64_t c = rem % shape[j] - lp[j];
            rem /= shape[j];
            auto extent = a.shape[j];
            if (at.v[0] == 2)
              c = std::clamp(c, int64_t{0}, extent - 1);
            else {
              if (extent == 1)
                c = 0;
              else {
                c = std::abs(c);
                while (c >= extent)
                  c = std::abs(2 * (extent - 1) - c);
              }
            }
            src += c * stride;
            stride *= extent;
          }
          ids[i] = src;
        }
        return reindex(a, shape, std::move(ids));
      }
      case VocOp::CumSum: {
        int axis = node.n_in > 1 ? metadata(arg(1)).ival(0) : at.v[0];
        if (axis < 0)
          axis += a.shape.size();
        const int physical_axis = a.shape.size() - 1 - axis;
        if (a.type == kVocF64)
          return double_op(a, nullptr, kVocF64, nullptr, nullptr,
                           physical_axis);
        if (physical_axis != 0)
          throw std::runtime_error("F32 CumSum axis is not contiguous");
        return runtime(ggml_cumsum(ctx(), floating(a)), a.shape);
      }
      case VocOp::ReduceSum: {
        auto axes = metadata(arg(1));
        auto shape = a.shape;
        auto *t = floating(a);
        for (int64_t i = 0; i < axes.count(); ++i) {
          int axis = axes.ival(i);
          if (axis < 0)
            axis += shape.size();
          int pa = shape.size() - 1 - axis;
          std::array<int, 4> perm{0, 1, 2, 3};
          std::swap(perm[0], perm[pa]);
          t = ggml_cont(ctx(), ggml_permute(ctx(), t, perm[0], perm[1], perm[2],
                                            perm[3]));
          t = ggml_sum_rows(ctx(), t);
          t = ggml_cont(ctx(), ggml_permute(ctx(), t, perm[0], perm[1], perm[2],
                                            perm[3]));
          shape[axis] = 1;
        }
        if (!(at.kind == 7 ? at.v[0] != 0 : true))
          for (int64_t i = axes.count(); i-- > 0;) {
            int axis = axes.ival(i);
            if (axis < 0)
              axis += shape.size();
            shape.erase(shape.begin() + axis);
          }
        return runtime(reshape(t, shape), shape);
      }
      default:
        throw std::runtime_error("Unlowered runtime vocoder operation " +
                                 std::to_string(int(node.op)));
      }
    }

  public:
    FullGraph(const core::ExecutionContext &execution,
              const VocProgram &program, Architecture architecture,
              const std::unordered_map<int, VocValue> &constants,
              int64_t frames)
        : execution_(execution),
          graph_(execution, {"mesm.vocoder.full", 32 << 20, 8192, 32 << 20}),
          env_(program.tensor_count) {
      if (execution.backend_type() != core::BackendType::Cpu) {
        cpu_ = std::make_unique<core::ExecutionContext>(core::BackendConfig{
            core::BackendType::Cpu, 0, execution.config().threads});
        scheduler_ =
            graph_.create_scheduler({execution.backend(), cpu_->backend()});
      }
      for (auto &[id, c] : constants)
        env_[id] = constant(c);
      const auto &ids = program.inputs;
      const auto f = frames, st = 4 * f + 1;
      frames_ = frames;
      const auto bind = [&](int id, std::vector<float> VocoderInput::* field,
                            const std::vector<int64_t> &shape) {
        auto value = core::make_tensor(graph_.build_context(), GGML_TYPE_F32, logical(shape));
        ggml_set_input(value.tensor);
        inputs_.push_back({value, field});
        env_[id] = runtime(value.tensor, shape);
      };
      if (architecture == Architecture::Phonon) {
        bind(ids.head, &VocoderInput::head, {1, 2 * f, 962});
        bind(ids.head_scalar, &VocoderInput::head_scalar, {1, 2 * f, 96});
        bind(ids.energy, &VocoderInput::energy, {1, 2 * f});
        bind(ids.trunk, &VocoderInput::trunk, {1, 128, 2 * f});
        bind(ids.noise_content, &VocoderInput::noise_content, {2, 2, 38, 8 * f + 1});
        bind(ids.noise_sample, &VocoderInput::noise_sample, {600 * f});
        bind(ids.noise_band76, &VocoderInput::noise_band76, {2, 76, st});
        bind(ids.noise_band75, &VocoderInput::noise_band75, {2, 75, st});
      } else {
        bind(ids.head, &VocoderInput::head, {1, 4 * f, 321});
        bind(ids.f0, &VocoderInput::f0, {1, 2 * f});
        bind(ids.noise, &VocoderInput::noise, {2 * 75 * st});
        auto v = VocValue::make(kVocI64, {1});
        v.data[0] = 600 * f + 150;
        env_[ids.len] = constant(std::move(v));
      }
      for (int i = 0; i < program.node_count; ++i) {
        auto &n = program.nodes[i];
        try {
          env_[n.output] = lower(n);
          if (env_[n.output].tensor)
            ggml_format_name(env_[n.output].tensor, "mesm.voc.%d", i);
        } catch (const std::exception &e) {
          throw std::runtime_error("Compile vocoder node " + std::to_string(i) +
                                   ": " + e.what());
        }
      }
      output_ = tensor(env_.at(program.out_waveform));
      ggml_set_output(output_);
      ggml_build_forward_expand(graph_.graph(), output_);
      std::unordered_set<ggml_tensor *> reachable;
      std::function<void(ggml_tensor *)> visit = [&](auto *t) {
        if (!t || !reachable.insert(t).second)
          return;
        for (auto *src : t->src)
          visit(src);
      };
      visit(output_);
      for (auto it = inputs_.begin(); it != inputs_.end();) {
        if (!reachable.count(it->tensor.tensor))
          it = inputs_.erase(it);
        else
          ++it;
      }
      graph_.allocate_persistent();
      for (auto &up : uploads_)
        core::write_tensor_bytes(up.tensor, up.bytes);
      uploads_.clear();
      if (scheduler_) {
        for (int i = 0; i < ggml_graph_n_nodes(graph_.graph()); ++i) {
          auto *t = ggml_graph_node(graph_.graph(), i);
          bool high = t->type == GGML_TYPE_F64 || t->op == GGML_OP_CUSTOM;

          for (auto *src : t->src)
            if (src && src->type == GGML_TYPE_F64)
              high = true;
          if (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE ||
              t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE)
            continue;
          auto *backend = high ? cpu_->backend() : execution_.backend();
          if (!ggml_backend_supports_op(backend, t))
            throw std::runtime_error(
                std::string("Explicit vocoder placement unsupported: ") +
                ggml_op_name(t->op));
          ggml_backend_sched_set_tensor_backend(scheduler_, t, backend);
        }
      }
      graph_.allocate();
      env_.clear();
    }
    int64_t frames() const { return frames_; }

    VocoderResult run(const VocoderInput &input) {
      for (const auto &binding : inputs_)
        core::write_tensor_f32(binding.tensor, input.*binding.field);
      graph_.compute();
      return {core::read_tensor_f32(output_), frames_};
    }
  };

  const core::ExecutionContext &execution_;
  Architecture architecture_;
  mutable std::unique_ptr<FullGraph> graph_;
  std::unordered_map<int, VocValue> constants_;
  const VocProgram *program_ = nullptr;
};

Vocoder::Vocoder(const ModelAssets & model,
                 const core::ExecutionContext &execution)
    : impl_(std::make_unique<Impl>(model, execution)) {}
Vocoder::~Vocoder() = default;

VocoderResult Vocoder::run(DecoderResult &&decoded, std::mt19937 &rng) const {
  return impl_->run(std::move(decoded), rng);
}

VocoderResult Vocoder::run(const VocoderInput &input) const {
  return impl_->run(input);
}

} // namespace engine::community_models::mesm_tts