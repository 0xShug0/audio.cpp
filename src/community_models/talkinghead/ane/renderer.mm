#include "renderer.h"
#include "talkinghead-warp-source.h"
#include "engine/framework/ane/engine.h"
#include "engine/framework/debug/profiler.h"
#import <Metal/Metal.h>
#include <vecLib/cblas.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <ggml.h>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>

namespace engine::community_models::talkinghead {
namespace {

class AppearanceSource final : public assets::TensorSource {
    const assets::TensorSource & source_;
public:
    explicit AppearanceSource(const assets::TensorSource & source) : source_(source) {}
    const std::filesystem::path & source_path() const noexcept override { return source_.source_path(); }
    bool has_tensor(std::string_view name) const noexcept override { return source_.has_tensor(name); }
    assets::TensorMetadata require_metadata(std::string_view name) const override { return source_.require_metadata(name); }
    std::vector<assets::TensorMetadata> tensors() const override {
        auto values = source_.tensors();
        values.erase(std::remove_if(values.begin(), values.end(), [](const auto & value) {
            return value.name.rfind("appearance.", 0) != 0;
        }), values.end());
        return values;
    }
    assets::RawTensorData require_tensor_data(std::string_view name) const override {
        return source_.require_tensor_data(name);
    }
    std::vector<float> require_f32(std::string_view name,
        const std::optional<std::vector<int64_t>> & shape = std::nullopt) const override {
        return source_.require_f32(name, shape);
    }
    std::optional<std::vector<float>> optional_f32(std::string_view name,
        const std::optional<std::vector<int64_t>> & shape = std::nullopt) const override {
        return source_.optional_f32(name, shape);
    }
    int64_t require_i64_scalar(std::string_view name) const override { return source_.require_i64_scalar(name); }
};

struct MetalWarpWeights {
    std::vector<float> compress, compress_bias, scale, shift;
    std::vector<float> occlusion;
    float occlusion_bias = 0;
    int prediction_channels = 0;
};

std::runtime_error failure(const char * operation, NSError * error) {
    return std::runtime_error(std::string("TalkingHead Metal ") + operation + ": " +
                              (error ? error.description.UTF8String : "unavailable"));
}
struct Params {
    uint32_t size, channels;
};

class MetalWarp {
  public:
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> compress, heatmap, motion, deform, occlusion, sample_pipeline, upsample;
    id<MTLBuffer> appearance, source, compressed, heat, weights, bias, scale, shift, occ_weights;
    struct Frame {
        id<MTLBuffer> driving, motion_input, logits, prediction, grid, sampled, occ_small, occ_full;
        bool prepared = false;
    };
    Frame frame;
    Params params;
    float occ_bias;
    bool ready = false;
    id<MTLBuffer> buffer(size_t count) {
        auto value = [device newBufferWithLength:count * sizeof(float) options:MTLResourceStorageModeShared];
        if (!value)
            throw failure("buffer allocation", nil);
        return value;
    }
    id<MTLBuffer> upload(const std::vector<float> & values) {
        auto value = buffer(values.size());
        std::memcpy(value.contents, values.data(), values.size() * sizeof(float));
        return value;
    }
    void dispatch(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> pipeline, size_t count) {
        [encoder setComputePipelineState:pipeline];
        [encoder dispatchThreads:MTLSizeMake(count, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(256, pipeline.maxTotalThreadsPerThreadgroup), 1, 1)];
    }
    void complete(id<MTLCommandBuffer> command) {
        [command commit];
        [command waitUntilCompleted];
        if (command.status != MTLCommandBufferStatusCompleted)
            throw failure("execution", command.error);
    }
    MetalWarp(MetalWarpWeights w, int size, int index)
        : params{uint32_t(size), uint32_t(w.prediction_channels)}, occ_bias(w.occlusion_bias) {
        if (size < 2 || 64 % size || index < 0 || w.prediction_channels <= 0 || w.compress.size() != 128 ||
            w.compress_bias.size() != 4 || w.scale.size() != 4 || w.shift.size() != 4 ||
            w.occlusion.size() != size_t(w.prediction_channels) * 49)
            throw std::invalid_argument("TalkingHead Metal warp configuration mismatch");
        @autoreleasepool {
            NSArray<id<MTLDevice>> * devices = MTLCopyAllDevices();
            if (size_t(index) >= devices.count)
                throw failure("device selection", nil);
            device = devices[index];
            queue = [device newCommandQueue];
            if (!queue)
                throw failure("command queue", nil);
            MTLCompileOptions * options = [MTLCompileOptions new];
            if (@available(macOS 15.0, *))
                options.mathMode = MTLMathModeSafe;
            else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                options.fastMathEnabled = NO;
#pragma clang diagnostic pop
            }
            NSError * error = nil;
            NSString * shader_source = [[NSString alloc] initWithBytes:talkinghead_warp_source
                                                               length:sizeof(talkinghead_warp_source)
                                                             encoding:NSUTF8StringEncoding];
            auto library = [device newLibraryWithSource:shader_source options:options error:&error];
            if (!library)
                throw failure("shader compilation", error);
            const auto pipeline = [&](NSString * name) {
                auto value = [device newComputePipelineStateWithFunction:[library newFunctionWithName:name]
                                                                   error:&error];
                if (!value)
                    throw failure("pipeline creation", error);
                return value;
            };
            compress = pipeline(@"compress_source");
            heatmap = pipeline(@"source_heat");
            motion = pipeline(@"motion_input");
            deform = pipeline(@"deformation");
            occlusion = pipeline(@"occlusion");
            sample_pipeline = pipeline(@"sample_source");
            upsample = pipeline(@"upsample_occlusion");
            if (occlusion.threadExecutionWidth != 32 || occlusion.maxTotalThreadsPerThreadgroup < 128)
                throw failure("occlusion threadgroup geometry", nil);
            appearance = buffer(32 * 65536);
            source = buffer(63);
            const size_t voxels = 16 * size * size;
            compressed = buffer(4 * voxels);
            heat = buffer(21 * voxels);
            weights = upload(w.compress);
            bias = upload(w.compress_bias);
            scale = upload(w.scale);
            shift = upload(w.shift);
            occ_weights = upload(w.occlusion);
            {
                auto & f = frame;
                f.driving = buffer(63);
                f.motion_input = buffer(110 * voxels);
                f.logits = buffer(22 * voxels);
                f.prediction = buffer(size_t(params.channels) * size * size);
                f.grid = buffer(voxels * 3);
                f.sampled = buffer(32 * 65536);
                f.occ_small = buffer(size * size);
                f.occ_full = buffer(4096);
            }
        }
    }
    void set_source(const std::vector<float> & appearance, const std::vector<float> & points);
    std::vector<float> motion_input(const std::vector<float> & driving);
    std::array<std::vector<float>, 2> sample(const std::array<std::vector<float>, 2> & prediction);
};
void MetalWarp::set_source(const std::vector<float> & appearance, const std::vector<float> & points) {
    auto & p = *this;
    if (appearance.size() != 32 * 65536 || points.size() != 63)
        throw std::invalid_argument("TalkingHead Metal source shape mismatch");
    p.ready = false;
    p.frame.prepared = false;
    @autoreleasepool {
        std::memcpy(p.appearance.contents, appearance.data(), appearance.size() * sizeof(float));
        std::memcpy(p.source.contents, points.data(), points.size() * sizeof(float));
        auto command = [p.queue commandBuffer];
        auto encoder = [command computeCommandEncoder];
        [encoder setBuffer:p.appearance offset:0 atIndex:0];
        [encoder setBuffer:p.weights offset:0 atIndex:1];
        [encoder setBuffer:p.bias offset:0 atIndex:2];
        [encoder setBuffer:p.scale offset:0 atIndex:3];
        [encoder setBuffer:p.shift offset:0 atIndex:4];
        [encoder setBuffer:p.compressed offset:0 atIndex:5];
        [encoder setBytes:&p.params length:sizeof(Params) atIndex:6];
        p.dispatch(encoder, p.compress, 4 * 16 * p.params.size * p.params.size);
        [encoder setBuffer:p.source offset:0 atIndex:0];
        [encoder setBuffer:p.heat offset:0 atIndex:1];
        [encoder setBytes:&p.params length:sizeof(Params) atIndex:2];
        p.dispatch(encoder, p.heatmap, 21 * 16 * p.params.size * p.params.size);
        [encoder endEncoding];
        p.complete(command);
        p.ready = true;
    }
}
std::vector<float> MetalWarp::motion_input(const std::vector<float> & driving) {
    auto & p = *this;
    if (!p.ready || driving.size() != 63)
        throw std::invalid_argument("TalkingHead Metal motion input is not ready");
    auto & f = p.frame;
    f.prepared = false;
    @autoreleasepool {
        std::memcpy(f.driving.contents, driving.data(), driving.size() * sizeof(float));
        auto command = [p.queue commandBuffer];
        auto encoder = [command computeCommandEncoder];
        [encoder setBuffer:p.compressed offset:0 atIndex:0];
        [encoder setBuffer:p.source offset:0 atIndex:1];
        [encoder setBuffer:f.driving offset:0 atIndex:2];
        [encoder setBuffer:p.heat offset:0 atIndex:3];
        [encoder setBuffer:f.motion_input offset:0 atIndex:4];
        [encoder setBytes:&p.params length:sizeof(Params) atIndex:5];
        const auto count = size_t(110) * 16 * p.params.size * p.params.size;
        p.dispatch(encoder, p.motion, count);
        [encoder endEncoding];
        p.complete(command);
        f.prepared = true;
        auto * data = static_cast<const float *>(f.motion_input.contents);
        return {data, data + count};
    }
}
std::array<std::vector<float>, 2> MetalWarp::sample(const std::array<std::vector<float>, 2> & prediction) {
    auto & p = *this;
    const size_t voxels = 16 * p.params.size * p.params.size;
    if (!p.ready || prediction[0].size() != 22 * voxels ||
        prediction[1].size() != size_t(p.params.channels) * p.params.size * p.params.size)
        throw std::invalid_argument("TalkingHead Metal prediction shape mismatch");
    auto & f = p.frame;
    if (!f.prepared)
        throw std::logic_error("TalkingHead Metal frame has no driving keypoints");
    @autoreleasepool {
        std::memcpy(f.logits.contents, prediction[0].data(), prediction[0].size() * sizeof(float));
        std::memcpy(f.prediction.contents, prediction[1].data(), prediction[1].size() * sizeof(float));
        auto command = [p.queue commandBuffer];
        auto encoder = [command computeCommandEncoder];
        [encoder setBuffer:f.logits offset:0 atIndex:0];
        [encoder setBuffer:p.source offset:0 atIndex:1];
        [encoder setBuffer:f.driving offset:0 atIndex:2];
        [encoder setBuffer:f.grid offset:0 atIndex:3];
        [encoder setBytes:&p.params length:sizeof(Params) atIndex:4];
        p.dispatch(encoder, p.deform, voxels);
        [encoder setBuffer:f.prediction offset:0 atIndex:0];
        [encoder setBuffer:p.occ_weights offset:0 atIndex:1];
        [encoder setBuffer:f.occ_small offset:0 atIndex:2];
        [encoder setBytes:&p.params length:sizeof(Params) atIndex:3];
        [encoder setBytes:&p.occ_bias length:sizeof(float) atIndex:4];
        [encoder setComputePipelineState:p.occlusion];
        [encoder dispatchThreadgroups:MTLSizeMake(p.params.size * p.params.size, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [encoder setBuffer:p.appearance offset:0 atIndex:0];
        [encoder setBuffer:f.grid offset:0 atIndex:1];
        [encoder setBuffer:f.sampled offset:0 atIndex:2];
        [encoder setBytes:&p.params length:sizeof(Params) atIndex:3];
        p.dispatch(encoder, p.sample_pipeline, 32 * 65536);
        [encoder setBuffer:f.occ_small offset:0 atIndex:0];
        [encoder setBuffer:f.occ_full offset:0 atIndex:1];
        [encoder setBytes:&p.params length:sizeof(Params) atIndex:2];
        p.dispatch(encoder, p.upsample, 4096);
        [encoder endEncoding];
        p.complete(command);
        auto * volume = static_cast<const float *>(f.sampled.contents);
        auto * occlusion = static_cast<const float *>(f.occ_full.contents);
        return {std::vector<float>(volume, volume + 32 * 65536), std::vector<float>(occlusion, occlusion + 4096)};
    }
}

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
    std::pair<Shape, std::vector<ggml_fp16_t>> load(const std::string & name,
                                                    const std::string & normalization = {}) const {
        const auto metadata = source.require_metadata(name);
        auto values = source.require_f32(name);
        if (!normalization.empty()) {
            const auto scale = source.require_f32(normalization + ".scale");
            const auto shift = source.require_f32(normalization + ".shift");
            const bool bias = name.size() >= 5 && name.compare(name.size() - 5, 5, ".bias") == 0;
            if (scale.empty() || shift.size() != scale.size() || values.size() % scale.size() ||
                (bias && values.size() != scale.size()))
                throw std::runtime_error("TalkingHead ANE BatchNorm shape mismatch: " + normalization);
            const size_t stride = values.size() / scale.size();
            for (size_t i = 0; i < values.size(); ++i)
                values[i] = values[i] * scale[i / stride] + (bias ? shift[i / stride] : 0.f);
        }
        std::vector<ggml_fp16_t> result(values.size());
        ggml_fp32_to_fp16_row(values.data(), result.data(), values.size());
        return {metadata.shape, std::move(result)};
    }
};

// Explicit ANE graphs owned by the model-local Metal renderer.
class RendererGraph {
    Bank & bank;
    std::ostringstream body;
    int sequence = 0;
    uint32_t weight_count = 0;
    std::map<std::string, Value> constants;
    std::map<std::string, Value> normalizations;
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
    Value parameter(const std::string & name, Shape declared_shape = {}, const std::string & normalization = {}) {
        auto it = constants.find(name);
        if (it != constants.end())
            return it->second;
        auto [shape, data] = bank.load(name, normalization);
        if (!declared_shape.empty())
            shape = std::move(declared_shape);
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

  public:
    std::vector<ane::Weight> weights;
    Value input{"features", {1, 256, 64, 64}}, output;
    explicit RendererGraph(Bank & source) : bank(source) {
        weights.push_back({"@model_path/weights/renderer.bin", std::vector<uint8_t>(64, 0)});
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
    Value conv(Value x, const std::string & name, const std::string & normalization = {}) {
        auto shape = bank.source.require_metadata(name + ".weight").shape;
        if (x.shape.size() == 5 && shape.size() == 4 && shape[0] % x.shape[1] == 0)
            shape = {shape[0] / x.shape[1], x.shape[1], shape[1], shape[2], shape[3]};
        auto w = parameter(name + ".weight", std::move(shape), normalization);
        if (w.shape.size() != x.shape.size() || w.shape[1] != x.shape[1])
            throw std::runtime_error("convolution shape mismatch: " + name);
        auto args = "x=" + x.name + ",weight=" + w.name;
        Shape strides(w.shape.size() - 2, 1), padding;
        for (size_t i = 2; i < w.shape.size(); ++i) {
            padding.push_back(w.shape[i] / 2);
            padding.push_back(w.shape[i] / 2);
        }
        args += ",pad_type=" + scalar("string", "\"custom\"") + ",strides=" + ints(strides) +
                ",dilations=" + ints(strides) + ",groups=" + scalar("int32", "1") + ",pad=" + ints(padding);
        if (bank.has(name + ".bias"))
            args += ",bias=" + parameter(name + ".bias", {}, normalization).name;
        x.shape[1] = w.shape[0];
        return operation("conv", args, x.shape);
    }
    Value unary(const std::string & op, Value x) { return operation(op, "x=" + x.name, x.shape); }
    Value binary(const std::string & op, Value x, Value y) {
        return operation(op, "x=" + x.name + ",y=" + y.name, x.shape);
    }
    Value leaky(Value x) { return operation("leaky_relu", "x=" + x.name + ",alpha=" + scalar("fp16", "0.2"), x.shape); }
    Value norm(Value x) {
        // Shared SPADE inputs share the same normalization and compiler reduction.
        auto cached = normalizations.find(x.name);
        if (cached != normalizations.end())
            return cached->second;
        const auto axes = ints({2, 3}), keep = scalar("bool", "true");
        auto reduced = x.shape;
        reduced[2] = reduced[3] = 1;
        auto mean = operation("reduce_mean", "x=" + x.name + ",axes=" + axes + ",keep_dims=" + keep, reduced);
        auto centered = binary("sub", x, mean);
        auto square = binary("mul", centered, centered);
        auto variance = operation("reduce_mean", "x=" + square.name + ",axes=" + axes + ",keep_dims=" + keep, reduced);
        auto regularized =
            operation("add", "x=" + variance.name + ",y=" + scalar("fp16", "0.000010013580322265625"), reduced);
        auto deviation = unary("sqrt", regularized);
        auto result = binary("real_div", centered, deviation);
        normalizations.emplace(x.name, result);
        return result;
    }
    Value upsample(Value x) {
        auto shape = x.shape;
        shape[2] *= 2;
        shape[3] *= 2;
        auto scale = scalar("fp32", "2.0");
        return operation("upsample_nearest_neighbor",
                         "x=" + x.name + ",scale_factor_height=" + scale + ",scale_factor_width=" + scale, shape);
    }
    Value spade(Value x, Value segmentation, const std::string & name) {
        auto normalized = norm(x);
        auto hidden = unary("relu", conv(segmentation, name + ".mlp_shared.0"));
        auto gamma = conv(hidden, name + ".mlp_gamma");
        auto scale = operation("add", "x=" + gamma.name + ",y=" + scalar("fp16", "1.0"), gamma.shape);
        auto modulated = binary("mul", normalized, scale);
        return binary("add", modulated, conv(hidden, name + ".mlp_beta"));
    }
    Value block(Value x, Value segmentation, const std::string & name) {
        auto shortcut = x;
        if (bank.has(name + ".conv_s.weight"))
            shortcut = conv(spade(x, segmentation, name + ".norm_s"), name + ".conv_s");
        auto a = conv(leaky(spade(x, segmentation, name + ".norm_0")), name + ".conv_0");
        auto b = conv(leaky(spade(a, segmentation, name + ".norm_1")), name + ".conv_1");
        return binary("add", shortcut, b);
    }
    std::string build_decoder() {
        input.shape = {1, 512, 64, 64};
        auto features = conv(input, "warp.third.conv", "warp.third.norm");
        features = operation("leaky_relu", "x=" + features.name + ",alpha=" + scalar("fp16", "0.01"), features.shape);
        features = conv(features, "warp.fourth");
        features = binary("mul", features, {"occlusion", {1, 1, 64, 64}});
        auto x = conv(features, "decoder.fc");
        for (int i = 0; bank.has("decoder.G_middle_" + std::to_string(i) + ".conv_0.weight"); ++i)
            x = block(x, features, "decoder.G_middle_" + std::to_string(i));
        auto seg = upsample(features);
        x = block(upsample(x), seg, "decoder.up_0");
        x = block(upsample(x), upsample(seg), "decoder.up_1");
        x = conv(leaky(x), "decoder.conv_img.0");
        auto shape = x.shape;
        shape[1] /= 4;
        shape[2] *= 2;
        shape[3] *= 2;
        x = operation("pixel_shuffle", "x=" + x.name + ",upscale_factor=" + scalar("int32", "2"), shape);
        output = unary("sigmoid", x);

        return serialize({input, {"occlusion", {1, 1, 64, 64}}}, {output});
    }
    Value reshape(Value x, Shape shape) { return operation("reshape", "x=" + x.name + ",shape=" + ints(shape), shape); }
    Value normalized_conv(Value x, const std::string & name) {
        // Match the reference export: fold inference BatchNorm before F16 conversion.
        return unary("relu", conv(x, name + ".conv", name + ".norm"));
    }
    Value volume_upsample(Value x) {
        const auto shape = x.shape;
        x = upsample(reshape(x, {1, shape[1] * shape[2], shape[3], shape[4]}));
        return reshape(x, {1, shape[1], shape[2], shape[3] * 2, shape[4] * 2});
    }
    std::string build_motion(int size, int levels, Value & prediction) {
        input.shape = {1, 110 * 16, size, size};
        auto x = reshape(input, {1, 110, 16, size, size});
        std::vector<Value> skips{x};
        const std::string root = "warp.dense_motion_network.";
        for (int i = 0; i < levels; ++i) {
            x = normalized_conv(x, root + "hourglass.encoder.down_blocks." + std::to_string(i));
            auto shape = x.shape;
            shape[3] /= 2;
            shape[4] /= 2;
            x = operation("avg_pool",
                          "x=" + x.name + ",kernel_sizes=" + ints({1, 2, 2}) + ",strides=" + ints({1, 2, 2}) +
                              ",pad_type=" + scalar("string", "\"valid\"") +
                              ",exclude_padding_from_average=" + scalar("bool", "true") +
                              ",ceil_mode=" + scalar("bool", "false") + ",pad=" + ints({0, 0, 0, 0, 0, 0}),
                          shape);
            skips.push_back(x);
        }
        skips.pop_back();
        for (int i = 0; i < levels; ++i) {
            x = normalized_conv(volume_upsample(x), root + "hourglass.decoder.up_blocks." + std::to_string(i));
            auto skip = skips.back();
            skips.pop_back();
            auto shape = x.shape;
            shape[1] += skip.shape[1];
            x = reshape(x, {1, x.shape[1] * 16, x.shape[3], x.shape[4]});
            skip = reshape(skip, {1, skip.shape[1] * 16, skip.shape[3], skip.shape[4]});
            x = operation("concat",
                          "values=(" + x.name + "," + skip.name + "),axis=" + scalar("int32", "1") +
                              ",interleave=" + scalar("bool", "false"),
                          {1, shape[1] * 16, shape[3], shape[4]});
            x = reshape(x, shape);
        }
        x = normalized_conv(x, root + "hourglass.decoder");
        auto mask = conv(x, root + "mask");
        output = reshape(mask, {1, 22 * 16, size, size});
        prediction = reshape(x, {1, x.shape[1] * 16, size, size});
        return serialize({input}, {output, prediction});
    }
};

// This adapter owns F32/F16 conversion; the standalone engine only handles bytes.
class CompiledStage {
    std::mutex mutex_;
    std::unique_ptr<ane::Program> program_;
    std::vector<std::vector<ggml_fp16_t>> packed_inputs_, packed_outputs_;
    std::vector<ane::Binding> input_bindings_, output_bindings_;

  public:
    CompiledStage(RendererGraph & graph, const std::string & mil, const std::vector<Value> & inputs,
                  const std::vector<Value> & outputs) {
        std::vector<ane::Tensor> input_tensors, output_tensors;
        packed_inputs_.reserve(inputs.size());
        packed_outputs_.reserve(outputs.size());
        for (const auto & value : inputs) {
            packed_inputs_.emplace_back(elements(value.shape));
            input_tensors.push_back({value.name, elements(value.shape) * sizeof(ggml_fp16_t)});
            input_bindings_.push_back({packed_inputs_.back().data(), input_tensors.back().bytes});
        }
        for (const auto & value : outputs) {
            packed_outputs_.emplace_back(elements(value.shape));
            output_tensors.push_back({value.name, elements(value.shape) * sizeof(ggml_fp16_t)});
            output_bindings_.push_back({packed_outputs_.back().data(), output_tensors.back().bytes});
        }
        program_ = std::make_unique<ane::Program>(mil, graph.weights, input_tensors, output_tensors);
    }
    std::vector<std::vector<float>> run(std::initializer_list<const std::vector<float> *> inputs) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (inputs.size() != packed_inputs_.size())
            throw std::invalid_argument("TalkingHead ANE input count mismatch");
        size_t i = 0;
        for (const auto * value : inputs) {
            auto & packed = packed_inputs_[i++];
            if (value->size() != packed.size())
                throw std::invalid_argument("TalkingHead ANE input size mismatch");
            ggml_fp32_to_fp16_row(value->data(), packed.data(), value->size());
        }
        program_->run(input_bindings_, output_bindings_);
        std::vector<std::vector<float>> result;
        for (const auto & packed : packed_outputs_) {
            result.emplace_back(packed.size());
            ggml_fp16_to_fp32_row(packed.data(), result.back().data(), packed.size());
            for (const auto value : result.back())
                if (!std::isfinite(value))
                    throw std::runtime_error("TalkingHead ANE returned a nonfinite value");
        }
        return result;
    }
};


class AneStages {
  public:
    std::unique_ptr<CompiledStage> motion_, decoder_;
    AneStages(const assets::TensorSource & source, int size, int levels) {
        Bank bank{source};
        RendererGraph motion_graph(bank);
        Value prediction;
        const auto motion_mil = motion_graph.build_motion(size, levels, prediction);
        motion_ = std::make_unique<CompiledStage>(motion_graph, motion_mil, std::vector<Value>{motion_graph.input},
                                                 std::vector<Value>{motion_graph.output, prediction});
        RendererGraph decoder_graph(bank);
        const auto decoder_mil = decoder_graph.build_decoder();
        decoder_ = std::make_unique<CompiledStage>(
            decoder_graph, decoder_mil, std::vector<Value>{decoder_graph.input, {"occlusion", {1, 1, 64, 64}}},
            std::vector<Value>{decoder_graph.output});
    }
    std::array<std::vector<float>, 2> motion(const std::vector<float> & features);
    std::vector<float> decode(const std::vector<float> & volume, const std::vector<float> & occlusion);
};
std::array<std::vector<float>, 2> AneStages::motion(const std::vector<float> & features) {
    auto result = motion_->run({&features});
    return {std::move(result[0]), std::move(result[1])};
}
std::vector<float> AneStages::decode(const std::vector<float> & volume, const std::vector<float> & occlusion) {
    auto result = decoder_->run({&volume, &occlusion});
    return std::move(result.front());
}

MetalWarpWeights warp_weights(const assets::TensorSource & source) {
    MetalWarpWeights w;
    const std::string root = "warp.dense_motion_network.";
    w.compress = source.require_f32(root + "compress.weight");
    w.compress_bias = source.require_f32(root + "compress.bias");
    w.scale = source.require_f32(root + "norm.scale");
    w.shift = source.require_f32(root + "norm.shift");
    w.occlusion = source.require_f32(root + "occlusion.weight");
    const auto bias = source.require_f32(root + "occlusion.bias");
    const auto shape = source.require_metadata(root + "occlusion.weight").shape;
    if (shape.size() != 4 || shape[0] != 1 || shape[2] != 7 || shape[3] != 7 || bias.size() != 1)
        throw std::runtime_error("TalkingHead Metal occlusion weights mismatch");
    w.prediction_channels = static_cast<int>(shape[1]);
    w.occlusion_bias = bias[0];
    return w;
}
struct Linear {
    int input, output;
    std::vector<float> weight, bias;
    Linear(const assets::TensorSource & source, const std::string & name) {
        const auto shape = source.require_metadata(name + ".weight").shape;
        if (shape.size() != 2)
            throw std::runtime_error("TalkingHead stitching weight rank mismatch");
        output = static_cast<int>(shape[0]);
        input = static_cast<int>(shape[1]);
        weight = source.require_f32(name + ".weight");
        bias = source.require_f32(name + ".bias");
        if (weight.size() != size_t(input) * output || bias.size() != size_t(output))
            throw std::runtime_error("TalkingHead stitching weight size mismatch");
    }
    std::vector<float> run(const std::vector<float> & x, bool relu) const {
        if (x.size() != size_t(input))
            throw std::invalid_argument("TalkingHead stitching input size mismatch");
        auto y = bias;
        // Retain the existing BLAS ABI and deployment compatibility.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        cblas_sgemv(CblasRowMajor, CblasNoTrans, output, input, 1, weight.data(), input, x.data(), 1, 1, y.data(), 1);
#pragma clang diagnostic pop
        if (relu)
            for (auto & value : y)
                value = std::max(value, 0.f);
        return y;
    }
};
class AneRenderer final : public PortraitRenderer {
  public:
    modules::LivePortraitRuntime appearance_;
    MetalWarp warp;
    AneStages ane;
    std::vector<Linear> stitch;
    std::vector<float> source;
    bool ready = false;
    AneRenderer(const assets::TensorSource & weights, core::ExecutionContext & execution,
                modules::LivePortraitRuntimeConfig config)
        : appearance_(AppearanceSource(weights), execution, config),
          warp(warp_weights(weights), 64 / config.motion_down, execution.config().device),
          ane(weights, 64 / config.motion_down, config.hourglass_blocks) {
        for (int i = 0; i <= 6; i += 2)
            stitch.emplace_back(weights, "stitch.mlp." + std::to_string(i));
    }
    std::vector<float> stitch_keypoints(const std::vector<float> & points) const {
        if (points.size() != 63)
            throw std::invalid_argument("TalkingHead driving keypoint size mismatch");
        auto x = source;
        x.insert(x.end(), points.begin(), points.end());
        for (size_t i = 0; i < stitch.size(); ++i)
            x = stitch[i].run(x, i + 1 < stitch.size());
        if (x.size() != 65)
            throw std::runtime_error("TalkingHead stitching output size mismatch");
        auto result = points;
        for (size_t i = 0; i < result.size(); ++i)
            result[i] += x[i] + (i % 3 < 2 ? x[63 + i % 3] : 0.f);
        return result;
    }
    std::vector<float> extract_appearance(const std::vector<float> & rgb) override {
        return appearance_.extract_appearance(rgb);
    }
    void set_source(const std::vector<float> & appearance, const std::vector<float> & points) override;
    std::vector<float> render_frame(const std::vector<float> & driving) override;
};
void AneRenderer::set_source(const std::vector<float> & appearance, const std::vector<float> & points) {
    ready = false;
    warp.set_source(appearance, points);
    source = points;
    ready = true;
}
std::vector<float> AneRenderer::render_frame(const std::vector<float> & driving) {
    if (!ready)
        throw std::logic_error("TalkingHead ANE source is not prepared");
    auto features = warp.motion_input(stitch_keypoints(driving));
    auto prediction = ane.motion(features);
    auto sampled = warp.sample(prediction);
    return ane.decode(sampled[0], sampled[1]);
}

} // namespace

std::unique_ptr<PortraitRenderer> make_ane_renderer(
    const assets::TensorSource & source, core::ExecutionContext & execution,
    modules::LivePortraitRuntimeConfig config) {
    const auto start = std::chrono::steady_clock::now();
    if (config.motion_down < 1 || 64 % config.motion_down || 64 / config.motion_down < 2 ||
        config.hourglass_blocks < 1 || config.hourglass_blocks > 6 ||
        (64 / config.motion_down) % (1 << config.hourglass_blocks))
        throw std::invalid_argument("TalkingHead ANE motion dimensions mismatch");
    auto renderer = std::make_unique<AneRenderer>(source, execution, config);
    debug::timing_log_scalar("talkinghead.ane.prepare_ms", debug::elapsed_ms(start));
    return renderer;
}

} // namespace engine::community_models::talkinghead
