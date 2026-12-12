#include "decoder.h"
#include "engine/framework/ane/engine.h"
#include "engine/framework/debug/profiler.h"
#include <ggml.h>
#include <array>
#include <chrono>
#include <cstring>
#include <map>
#include <sstream>
#include <stdexcept>

namespace engine::models::ace_music {
namespace {
using Shape = std::vector<int64_t>;
std::string list(const Shape & shape) {
    std::string result = "[";
    for (size_t i = 0; i < shape.size(); ++i)
        result += (i ? "," : "") + std::to_string(shape[i]);
    return result + "]";
}
size_t elements(const Shape & shape) {
    size_t n = 1;
    for (auto v : shape)
        n *= v;
    return n;
}
struct Value {
    std::string name;
    Shape shape;
};
struct Bank {
    const assets::TensorSource & source;
    bool has(const std::string & name) const { return source.has_tensor(name); }
    std::pair<Shape, std::vector<ggml_fp16_t>> load(const std::string & name) const {
        const auto metadata = source.require_metadata(name);
        auto values = source.require_f32(name);
        std::vector<ggml_fp16_t> result(values.size());
        ggml_fp32_to_fp16_row(values.data(), result.data(), values.size());
        return {metadata.shape, std::move(result)};
    }
};

// Fixed-shape neural waveform decoder, with NCHW intermediate tensors.
class DecoderGraph {
    Bank & bank;
  public:
    std::ostringstream body;
    int sequence = 0;
    uint32_t weight_count = 0;
    std::map<std::string, Value> constants;
    std::string fresh() { return "v" + std::to_string(sequence++); }
    Value operation(const std::string & op, const std::string & args, Shape shape) {
        Value v{fresh(), std::move(shape)};
        body << "tensor<fp16, " << list(v.shape) << "> " << v.name << " = " << op << "(" << args << ")[name=string(\""
             << v.name << "\")];\n";
        return v;
    }
    std::string scalar(const std::string & type, const std::string & value) {
        auto key = type + ":" + value;
        auto it = constants.find(key);
        if (it != constants.end())
            return it->second.name;
        auto name = fresh();
        body << type << " " << name << " = const()[name=string(\"" << name << "\"),val=" << type << "(" << value
             << ")];\n";
        constants.emplace(key, Value{name, {}});
        return name;
    }
    std::string ints(Shape values) {
        const auto key = "ints:" + list(values);
        auto it = constants.find(key);
        if (it != constants.end())
            return it->second.name;
        const auto name = fresh();
        body << "tensor<int32, [" << values.size() << "]> " << name << " = const()[name=string(\"" << name
             << "\"),val=tensor<int32, [" << values.size() << "]>(" << list(values) << ")];\n";
        constants.emplace(key, Value{name, {}});
        return name;
    }
    Value parameter(const std::string & name, Shape declared = {}) {
        auto it = constants.find(name);
        if (it != constants.end())
            return it->second;
        auto [shape, data] = bank.load(name);
        if (!declared.empty()) shape = std::move(declared);
        if (elements(shape) != data.size()) throw std::runtime_error("ACE Music ANE parameter shape mismatch: " + name);
        Value v{fresh(), std::move(shape)};
        const auto path = weights.front().name;
        auto & blob = weights.front().bytes;
        // Version-2 weight records and their F16 payloads are 64-byte aligned.
        const uint64_t metadata = (blob.size() + 63) / 64 * 64, payload = metadata + 64, bytes = data.size() * 2;
        blob.resize(payload + bytes, 0);
        const uint32_t magic = 0xdeadbeef, dtype = 1;
        ++weight_count;
        std::memcpy(blob.data(), &weight_count, 4);
        std::memcpy(blob.data() + metadata, &magic, 4);
        std::memcpy(blob.data() + metadata + 4, &dtype, 4);
        std::memcpy(blob.data() + metadata + 8, &bytes, 8);
        std::memcpy(blob.data() + metadata + 16, &payload, 8);
        std::memcpy(blob.data() + payload, data.data(), bytes);
        body << "tensor<fp16, " << list(v.shape) << "> " << v.name << " = const()[name=string(\"" << v.name
             << "\"),val=tensor<fp16, " << list(v.shape) << ">(BLOBFILE(path=string(\"" << path << "\"),offset=uint64("
             << metadata << ")))];\n";
        constants.emplace(name, v);
        return v;
    }

    std::vector<ane::Weight> weights;

    explicit DecoderGraph(Bank & source) : bank(source) {
        weights.push_back({"@model_path/weights/decoder.bin", std::vector<uint8_t>(64, 0)});
        const uint32_t version = 2;
        std::memcpy(weights.front().bytes.data() + 4, &version, 4);
    }
    std::string serialize(const std::vector<Value> & inputs, const std::vector<Value> & outputs) const {
        std::string arguments, results;
        for (const auto & value : inputs) {
            if (!arguments.empty())
                arguments += ",";
            arguments += "tensor<fp16," + list(value.shape) + "> " + value.name;
        }
        for (const auto & value : outputs) {
            if (!results.empty())
                results += ",";
            results += value.name;
        }
        return "program(1.3)\n[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, "
               "{\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, "
               "{\"coremltools-version\", \"9.0\"}})]\n{\nfunc main<ios18>(" +
               arguments + ") {\n" + body.str() + "} -> (" + results + ");\n}\n";
    }
    Value reshape(Value x, Shape shape) {
        return operation("reshape", "x=" + x.name + ",shape=" + ints(shape), shape);
    }
    Value transpose(Value x, Shape axes) {
        Shape shape;
        for (auto axis : axes) shape.push_back(x.shape[axis]);
        return operation("transpose", "x=" + x.name + ",perm=" + ints(axes), shape);
    }
    Value unary(const std::string & op, Value x) { return operation(op, "x=" + x.name, x.shape); }
    Value binary(const std::string & op, Value x, Value y) {
        return operation(op, "x=" + x.name + ",y=" + y.name, x.shape);
    }
    std::string false_mask(size_t count) {
        const auto name = fresh();
        body << "tensor<bool, [" << count << "]> " << name << " = const()[name=string(\"" << name
             << "\"),val=tensor<bool, [" << count << "]>([";
        for (size_t i = 0; i < count; ++i) body << (i ? ",false" : "false");
        body << "])];\n";
        return name;
    }
    Value slice(Value x, int axis, int64_t begin, int64_t size) {
        Shape starts(x.shape.size(), 0), ends = x.shape;
        starts[axis] = begin; ends[axis] = begin + size;
        auto shape = x.shape; shape[axis] = size;
        const auto mask = false_mask(shape.size());
        return operation("slice_by_index", "x=" + x.name + ",begin=" + ints(starts) + ",end=" + ints(ends) + ",stride=" + ints(Shape(shape.size(), 1)) +
            ",begin_mask=" + mask + ",end_mask=" + mask + ",squeeze_mask=" + mask, shape);
    }
    Value conv(Value x, const std::string & prefix, int padding, const std::string & bias = {}) {
        auto w = parameter(prefix + ".weight");
        if (w.shape.size() != 4 || x.shape[1] != w.shape[1])
            throw std::runtime_error("ACE Music ANE convolution shape mismatch: " + prefix);
        Shape shape{1, w.shape[0], x.shape[2] + 2 * padding - w.shape[2] + 1,
                    x.shape[3] + 2 * padding - w.shape[3] + 1};
        auto args = "x=" + x.name + ",weight=" + w.name + ",strides=" + ints({1, 1}) +
            ",dilations=" + ints({1, 1}) + ",groups=" + scalar("int32", "1") +
            ",pad_type=" + scalar("string", "\"custom\"") + ",pad=" + ints(Shape(4, padding));
        if (!bias.empty()) args += ",bias=" + parameter(bias).name;
        else if (bank.has(prefix + ".bias")) args += ",bias=" + parameter(prefix + ".bias").name;
        return operation("conv", args, shape);
    }

    Value linear(Value x, const std::string & prefix) {
        auto w = parameter(prefix + ".weight");
        auto shape = x.shape;
        shape.back() = w.shape[0];
        return operation("linear", "x=" + x.name + ",weight=" + w.name +
            ",bias=" + parameter(prefix + ".bias").name, shape);
    }

    Value snake(Value x, const std::string & alpha, const std::string & inverse_beta) {
        // Spatial blocks share one Snake parameter per frequency bin.
        Shape shape = x.shape.size() == 4 ? Shape{1, 1, 1, x.shape.back()} : Shape{x.shape.back()};
        auto wave = unary("sin", binary("mul", x, parameter(alpha, shape)));
        return binary("add", x, binary("mul", binary("mul", wave, wave), parameter(inverse_beta, shape)));
    }

    Value block(Value x, size_t index) {
        constexpr std::array<std::array<int, 2>, 8> strides{{
            {1, 1}, {2, 2}, {2, 2}, {1, 2}, {1, 2}, {1, 4}, {1, 2}, {1, 2}}};
        const auto [ts, fs] = strides[index];
        const auto prefix = "block." + std::to_string(index);
        const auto t = x.shape[2] * ts, f = x.shape[3] * fs;
        // Nearest-neighbor expansion preserves a channel bias, so the projection
        // can add it before upsampling instead of writing another full-size tensor.
        auto shortcut = conv(x, prefix + ".shortcut", 0, prefix + ".bias");
        if (ts > 1 || fs > 1) {
            auto shape = shortcut.shape;
            shape[2] = t;
            shape[3] = f;
            shortcut = operation("upsample_nearest_neighbor", "x=" + shortcut.name +
                ",scale_factor_height=" + scalar("fp32", std::to_string(ts) + ".0") +
                ",scale_factor_width=" + scalar("fp32", std::to_string(fs) + ".0"), shape);
        }
        const auto act = [&](Value value) {
            return snake(value, prefix + ".alpha", prefix + ".inverse_beta");
        };
        x = conv(act(x), prefix + ".conv1", 1);
        x = conv(act(x), prefix + ".upsample", 1);
        // Unpack the phase channels in frequency-first order, as in GGML.
        if (fs > 1) {
            const auto c = x.shape[1] / fs, h = x.shape[2], w = x.shape[3];
            x = reshape(x, {c, fs, h, w});
            x = transpose(x, {0, 2, 3, 1});
            x = reshape(x, {1, c, h, w * fs});
        }
        if (ts > 1) {
            const auto c = x.shape[1] / ts, h = x.shape[2], w = x.shape[3];
            x = reshape(x, {c, ts, h, w});
            x = transpose(x, {0, 2, 1, 3});
            x = reshape(x, {1, c, h * ts, w});
        }
        if (ts > 1 || fs > 1) {
            x = slice(x, 2, ts > 1 ? ts / 2 : 0, t);
            x = slice(x, 3, fs > 1 ? fs / 2 : 0, f);
        }
        return binary("add", x, shortcut);
    }

    Value stem(Value input) {
        auto x = snake(input, "bottleneck.act.alpha", "bottleneck.act.inverse_beta");
        x = linear(x, "bottleneck.conv1");
        x = snake(x, "bottleneck.act2.alpha", "bottleneck.act2.inverse_beta");
        x = binary("add", linear(x, "bottleneck.conv2"), linear(input, "bottleneck.shortcut"));
        return transpose(reshape(x, {1, x.shape[1], x.shape[2] / 8, 8}), {0, 2, 1, 3});
    }

};
} // namespace

class AneDecoder::Impl {
public:
    explicit Impl(const Assets & assets) : assets(assets) {
        if (!ane::available()) throw std::runtime_error("ACE Music private ANE is unavailable");
    }
    const Assets & assets;
    int64_t frames = 0;
    struct Stage {
        std::unique_ptr<ane::Program> program;
        std::vector<ggml_fp16_t> output;
        const std::vector<ggml_fp16_t> & run(const ggml_fp16_t * data, size_t size) {
            ane::Timings timings;
            program->run({{const_cast<ggml_fp16_t *>(data), size * sizeof(ggml_fp16_t)}},
                         {{output.data(), output.size() * sizeof(ggml_fp16_t)}}, &timings);
            debug::timing_log_scalar("ace_music.ane.evaluate_ms", timings.evaluate_us / 1000);
            return output;
        }
    };
    std::vector<Stage> stages;
    std::vector<ggml_fp16_t> input;

    void prepare(int64_t count) {
        if (!stages.empty() && frames == count) return;
        stages.clear();
        const auto start = std::chrono::steady_clock::now();
        Bank bank{*assets.decoder};
        Shape shape{1, count, assets.latent_channels};
        input.resize(elements(shape));
        // A single stereo graph exceeds the ANE compiler's intermediate allocation limit.
        // Compile the shared stem and reuse one complete post-split graph for both channels.
        std::vector<Stage> built;
        constexpr std::array<std::array<int, 2>, 2> groups{{{-1, 0}, {1, 8}}};
        for (const auto [stage, end] : groups) {
            if (stage == 1) shape[1] /= 2;
            DecoderGraph graph(bank);
            Value in{"input", shape};
            auto out = in;
            for (int op = stage; op <= end; ++op)
                out = op < 0 ? graph.stem(out) :
                    op == 8 ? graph.conv(out, "output", 3) : graph.block(out, op);
            Stage next;
            next.output.resize(elements(out.shape));
            try {
                next.program = std::make_unique<ane::Program>(graph.serialize({in}, {out}), graph.weights,
                    std::vector<ane::Tensor>{{in.name, elements(shape) * sizeof(ggml_fp16_t)}},
                    std::vector<ane::Tensor>{{out.name, next.output.size() * sizeof(ggml_fp16_t)}});
            } catch (const std::runtime_error & error) {
                throw std::runtime_error("ACE Music ANE decoder stage " + std::to_string(stage) + ": " + error.what());
            }
            shape = out.shape;
            built.push_back(std::move(next));
        }
        stages = std::move(built);
        frames = count;
        debug::timing_log_scalar("ace_music.ane.compile_ms", debug::elapsed_ms(start));
    }

};

AneDecoder::AneDecoder(const Assets & assets) : impl_(std::make_unique<Impl>(assets)) {}
AneDecoder::~AneDecoder() = default;

std::array<std::vector<float>, 2> AneDecoder::spectrum(const float * latent, int64_t frames) {
    auto & impl = *impl_;
    impl.prepare(frames);
    ggml_fp32_to_fp16_row(latent, impl.input.data(), impl.input.size());
    const auto & shared = impl.stages[0].run(impl.input.data(), impl.input.size());
    const auto half = shared.size() / 2;
    std::array<std::vector<float>, 2> result;
    for (size_t side = 0; side < result.size(); ++side) {
        auto * data = shared.data() + side * half;
        auto size = half;
        for (size_t i = 1; i < impl.stages.size(); ++i) {
            const auto & out = impl.stages[i].run(data, size);
            data = out.data();
            size = out.size();
        }
        result[side].resize(size);
        ggml_fp16_to_fp32_row(data, result[side].data(), size);
    }
    return result;
}

} // namespace engine::models::ace_music
