#include "engine/community_models/ditto/portrait.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/vision/modules/face_modules.h"
#include "engine/framework/vision/runtimes/liveportrait_runtime.h"
#include "engine/framework/modules/weight_binding.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#endif
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include "../../../external/ggml/examples/stb_image.h"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

namespace engine::community_models::ditto {
namespace {
using Affine = std::array<float, 6>;

std::vector<float> resize(const std::vector<float> & image, int height, int width, int out_height, int out_width,
                          bool uint8_output) {
    std::vector<float> result(3ull * out_height * out_width);
    for (int y = 0; y < out_height; ++y)
        for (int x = 0; x < out_width; ++x) {
            const auto px = std::max(0.f, (x + .5f) * width / out_width - .5f);
            const auto py = std::max(0.f, (y + .5f) * height / out_height - .5f);
            const auto x0 = std::min(static_cast<int>(px), width - 1), x1 = std::min(x0 + 1, width - 1);
            const auto y0 = std::min(static_cast<int>(py), height - 1), y1 = std::min(y0 + 1, height - 1);
            const auto dx = px - x0, dy = py - y0;
            for (int c = 0; c < 3; ++c) {
                const auto top =
                    image[(c * height + y0) * width + x0] * (1 - dx) + image[(c * height + y0) * width + x1] * dx;
                const auto bottom =
                    image[(c * height + y1) * width + x0] * (1 - dx) + image[(c * height + y1) * width + x1] * dx;
                const auto value = top * (1 - dy) + bottom * dy;
                result[(c * out_height + y) * out_width + x] = uint8_output ? std::floor(value + .5f) : value;
            }
        }
    return result;
}

std::array<double, 6> inverse(const Affine & m) {
    const auto determinant = double(m[0]) * m[4] - double(m[1]) * m[3];
    if (!std::isfinite(determinant) || determinant == 0)
        throw std::invalid_argument("DITTO singular portrait transform");
    const double a = m[4] / determinant, b = -m[1] / determinant;
    const double c = -m[3] / determinant, d = m[0] / determinant;
    return {a, b, -a * m[2] - b * m[5], c, d, -c * m[2] - d * m[5]};
}

// The upstream crops are uint8 OpenCV INTER_LINEAR images, not continuous
// floating-point affine samples. Retain its 10-bit coordinate and 5-bit
// interpolation tables here, before normalization for the neural networks.
std::vector<float> crop_image(const std::vector<float> & image, int height, int width, const Affine & matrix,
                              int out_height, int out_width = 0, bool uint8_output = true) {
    if (!out_width)
        out_width = out_height;
    const auto m = inverse(matrix);
    std::vector<float> output(3ull * out_height * out_width);
    for (int y = 0; y < out_height; ++y)
        for (int x = 0; x < out_width; ++x) {
            const auto xx = static_cast<int64_t>(
                std::floor((std::nearbyint((m[1] * y + m[2]) * 1024) + std::nearbyint(m[0] * x * 1024) + 16) / 32));
            const auto yy = static_cast<int64_t>(
                std::floor((std::nearbyint((m[4] * y + m[5]) * 1024) + std::nearbyint(m[3] * x * 1024) + 16) / 32));
            const int x0 = static_cast<int>(std::floor(double(xx) / 32)),
                      y0 = static_cast<int>(std::floor(double(yy) / 32));
            const float wx = float(xx - int64_t(x0) * 32) / 32, wy = float(yy - int64_t(y0) * 32) / 32;
            for (int c = 0; c < 3; ++c) {
                float value = 0;
                for (int dy = 0; dy < 2; ++dy)
                    for (int dx = 0; dx < 2; ++dx) {
                        const int ix = x0 + dx, iy = y0 + dy;
                        if (ix >= 0 && ix < width && iy >= 0 && iy < height)
                            value += image[(c * height + iy) * width + ix] * (dx ? wx : 1 - wx) * (dy ? wy : 1 - wy);
                    }
                output[(c * out_height + y) * out_width + x] = uint8_output ? std::floor(value + .5f) : value;
            }
        }
    return output;
}

void prepare_composition(SourceComposition & source, const std::vector<float> & background, int height, int width,
                         const Affine & source_to_crop) {
    source.height = height;
    source.width = width;
    const auto transform = inverse(source_to_crop);
    std::transform(transform.begin(), transform.end(), source.crop_to_source.begin(),
                   [](double value) { return static_cast<float>(value); });
    source.background.resize(3ull * height * width);
    for (size_t i = 0; i < static_cast<size_t>(height) * width; ++i)
        for (size_t c = 0; c < 3; ++c)
            source.background[i * 3 + c] = static_cast<uint8_t>(background[c * height * width + i]);
    // DITTO's default 90% mask: linear edges and radial corner fades.
    std::vector<float> mask(3ull * 512 * 512);
    for (int y = 0; y < 512; ++y)
        for (int x = 0; x < 512; ++x) {
            const float dx = x < 26 ? (25 - x) / 25.f : x >= 486 ? (x - 486) / 25.f : 0.f;
            const float dy = y < 26 ? (25 - y) / 25.f : y >= 486 ? (y - 486) / 25.f : 0.f;
            const float value = 1.f - std::min(1.f, std::hypot(dx, dy));
            for (int c = 0; c < 3; ++c)
                mask[(c * 512 + y) * 512 + x] = value;
        }
    const auto warped = crop_image(mask, 512, 512, source.crop_to_source, height, width, false);
    source.mask.assign(warped.begin(), warped.begin() + static_cast<size_t>(height) * width);
}

void map_points(std::vector<float> & points, const Affine & matrix) {
    const auto m = inverse(matrix);
    for (size_t i = 0; i < points.size(); i += 2) {
        const auto x = points[i], y = points[i + 1];
        points[i] = static_cast<float>(m[0] * x + m[1] * y + m[2]);
        points[i + 1] = static_cast<float>(m[3] * x + m[4] * y + m[5]);
    }
}

Affine face_crop(const std::vector<float> & points, int size, float scale, float vertical_offset) {
    const bool dense = points.size() == 406;
    const int eye_indices[2][4] = {{33, 35, 40, 39}, {87, 89, 94, 93}};
    const int dense_eye_indices[2][4] = {{0, 6, 12, 18}, {24, 30, 36, 42}};
    const int lip_indices[2] = {dense ? 48 : 52, dense ? 66 : 61};
    std::array<float, 2> eyes{}, lips{};
    for (int axis = 0; axis < 2; ++axis) {
        for (int eye = 0; eye < 2; ++eye)
            for (int i = 0; i < 4; ++i)
                eyes[axis] += points[(dense ? dense_eye_indices[eye][i] : eye_indices[eye][i]) * 2 + axis] / 8;
        lips[axis] = (points[lip_indices[0] * 2 + axis] + points[lip_indices[1] * 2 + axis]) / 2;
    }
    float uy_x = lips[0] - eyes[0], uy_y = lips[1] - eyes[1];
    const auto length = std::hypot(uy_x, uy_y);
    if (length <= 1e-3f)
        throw std::runtime_error("DITTO cannot determine portrait orientation from landmarks");
    uy_x /= length;
    uy_y /= length;
    const float ux_x = uy_y, ux_y = -uy_x;
    std::array<float, 2> center{};
    for (size_t i = 0; i < points.size(); i += 2) {
        center[0] += points[i];
        center[1] += points[i + 1];
    }
    center[0] /= points.size() / 2;
    center[1] /= points.size() / 2;
    float min_x = std::numeric_limits<float>::infinity(), min_y = min_x;
    float max_x = -min_x, max_y = max_x;
    for (size_t i = 0; i < points.size(); i += 2) {
        const auto x = points[i] - center[0], y = points[i + 1] - center[1];
        const auto px = ux_x * x + ux_y * y, py = uy_x * x + uy_y * y;
        min_x = std::min(min_x, px);
        max_x = std::max(max_x, px);
        min_y = std::min(min_y, py);
        max_y = std::max(max_y, py);
    }
    const auto extent = std::max(max_x - min_x, max_y - min_y) * scale;
    if (!(extent > 0))
        throw std::runtime_error("DITTO portrait landmarks have no spatial extent");
    const auto cx = (min_x + max_x) / 2, cy = (min_y + max_y) / 2 + vertical_offset * extent;
    center[0] += ux_x * cx + uy_x * cy;
    center[1] += ux_y * cx + uy_y * cy;
    const auto s = size / extent;
    return {s * ux_x,  s * ux_y, size / 2.f - s * (ux_x * center[0] + ux_y * center[1]),
            -s * ux_y, s * ux_x, size / 2.f - s * (-ux_y * center[0] + ux_x * center[1])};
}
} // namespace

std::vector<std::byte> composite_frame(std::vector<float> rendered, const SourceComposition & source,
                                       [[maybe_unused]] int threads) {
    // Python warps floating-point decoder pixels; quantization happens only
    // after blending with the source background.
    for (auto & value : rendered)
        value = std::clamp(value, 0.f, 1.f) * 255.f;
    const int64_t count = int64_t(source.height) * source.width;
    std::vector<std::byte> result(static_cast<size_t>(count) * 3);
    const auto m = inverse(source.crop_to_source);
    // Reuse column terms across rows. Integer coordinates retain OpenCV's
    // 10-bit affine and 5-bit interpolation precision, including negative pixels.
    std::vector<int64_t> delta_x(source.width), delta_y(source.width);
    for (int x = 0; x < source.width; ++x) {
        delta_x[x] = static_cast<int64_t>(std::nearbyint(m[0] * x * 1024));
        delta_y[x] = static_cast<int64_t>(std::nearbyint(m[3] * x * 1024));
    }
#if defined(_OPENMP)
#pragma omp parallel for num_threads(threads) if (threads > 1) schedule(static)
#endif
    for (int y = 0; y < source.height; ++y) {
        const auto row_x = static_cast<int64_t>(std::nearbyint((m[1] * y + m[2]) * 1024)) + 16;
        const auto row_y = static_cast<int64_t>(std::nearbyint((m[4] * y + m[5]) * 1024)) + 16;
        for (int x = 0; x < source.width; ++x) {
            const size_t i = static_cast<size_t>(y) * source.width + x;
            const float alpha = source.mask[i];
            if (alpha == 0.f) {
                for (size_t c = 0; c < 3; ++c)
                    result[i * 3 + c] = static_cast<std::byte>(source.background[i * 3 + c]);
                continue;
            }
            const auto xx = row_x + delta_x[x], yy = row_y + delta_y[x];
            const auto x0 = static_cast<int>(xx >= 0 ? xx / 1024 : -((1023 - xx) / 1024));
            const auto y0 = static_cast<int>(yy >= 0 ? yy / 1024 : -((1023 - yy) / 1024));
            const float wx = static_cast<float>((xx - int64_t(x0) * 1024) / 32) / 32.f;
            const float wy = static_cast<float>((yy - int64_t(y0) * 1024) / 32) / 32.f;
            for (size_t c = 0; c < 3; ++c) {
                float value = 0;
                for (int dy = 0; dy < 2; ++dy)
                    for (int dx = 0; dx < 2; ++dx) {
                        const int ix = x0 + dx, iy = y0 + dy;
                        if (ix >= 0 && ix < 512 && iy >= 0 && iy < 512)
                            value += rendered[(c * 512 + iy) * 512 + ix] * (dx ? wx : 1 - wx) * (dy ? wy : 1 - wy);
                    }
                const float blended = alpha * value + (1.f - alpha) * source.background[i * 3 + c];
                result[i * 3 + c] = static_cast<std::byte>(static_cast<uint8_t>(std::clamp(blended, 0.f, 255.f)));
            }
        }
    }
    return result;
}

std::array<float, 8> eye_attributes(const std::vector<float> & landmarks) {
    if (landmarks.size() != 478 * 3)
        throw std::invalid_argument("Eye conditioning requires 478 three-dimensional landmarks");
    std::array<float, 8> result{};
    const int pairs[2][8] = {{33, 133, 145, 159, 144, 160, 153, 158}, {263, 362, 374, 386, 373, 387, 380, 385}};
    const auto distance = [&](int a, int b) {
        float sum = 0;
        for (int axis = 0; axis < 3; ++axis) {
            const auto delta = landmarks[a * 3 + axis] - landmarks[b * 3 + axis];
            sum += delta * delta;
        }
        return std::sqrt(sum);
    };
    for (int eye = 0; eye < 2; ++eye) {
        const auto * indices = pairs[eye];
        const auto width = distance(indices[0], indices[1]);
        result[eye] =
            (distance(indices[2], indices[3]) + distance(indices[4], indices[5]) + distance(indices[6], indices[7])) /
            (width + 1e-8f);
        std::array<float, 3> offset{};
        float squared = 0;
        for (int axis = 0; axis < 3; ++axis) {
            offset[axis] = landmarks[(eye ? 473 : 468) * 3 + axis] -
                           (landmarks[indices[0] * 3 + axis] + landmarks[indices[1] * 3 + axis]) * .5f;
            squared += offset[axis] * offset[axis];
        }
        const auto length = std::sqrt(squared);
        for (int axis = 0; axis < 3; ++axis) {
            const auto direction =
                (landmarks[indices[0] * 3 + axis] - landmarks[indices[1] * 3 + axis]) / (width + 1e-8f);
            result[2 + axis * 2 + eye] = (offset[axis] / (length + 1e-8f) - direction) * length;
        }
    }
    return result;
}

class EyeLandmarkRuntime::Impl {
    public:
    core::BackendWeightStore weights;
    core::PreparedGraph graph;
    std::array<core::TensorValue, 2> inputs;
    std::array<std::vector<core::TensorValue>, 2> outputs;

    std::vector<float> infer(const std::vector<float> & image, size_t network);

    Impl(const assets::TensorSource & source, const io::json::Value & config, core::ExecutionContext & execution)
        : weights(execution.backend(), execution.backend_type(), "ditto.eye.weights", 4ull << 20),
          graph(execution, {"ditto.eye", 32ull << 20, 16384}) {
        using Value = core::TensorValue;
        using Shape = core::TensorShape;
        std::map<std::string, Value> tensors;
        for (const auto & tensor : source.tensors())
            tensors.emplace(tensor.name, modules::binding::tensor_from_named_source(weights, source, tensor.name,
                                                                                    assets::TensorStorageType::F32));
        weights.upload();
        for (size_t network = 0; network < inputs.size(); ++network) {
            const std::string name = network ? "mesh" : "detector";
            const auto id = network ? graph.add_graph(name) : 0;
            const auto & description = config.require(name);
            const auto & dimensions = description.require("shape").as_array();
            auto & ctx = graph.build_context();
            inputs[network] = core::make_tensor(
                ctx, GGML_TYPE_F32,
                Shape::from_dims({1, dimensions[1].as_i64(), dimensions[2].as_i64(), dimensions[3].as_i64()}));
            ggml_set_input(inputs[network].tensor);
            std::map<int64_t, Value> values{{description.require("input").as_i64(), inputs[network]}};
            for (const auto & node : description.require("nodes").as_array()) {
                const auto & op = node.require("op").as_string();
                const auto & operands = node.require("inputs").as_array();
                const auto output_id = node.require("output").as_i64();
                const auto prefix = "eye." + name + "." + std::to_string(output_id);
                Shape shape;
                const auto & dimensions = node.require("shape").as_array();
                shape.rank = dimensions.size();
                if (!shape.rank || shape.rank > core::kMaxTensorRank)
                    throw std::runtime_error("Invalid eye-network tensor rank");
                for (size_t axis = 0; axis < shape.rank; ++axis)
                    shape.dims[axis] = dimensions[axis].as_i64();
                auto x = values.at(operands[0].as_i64());
                if (op == "CONV_2D" || op == "DEPTHWISE_CONV_2D" || op == "MAX_POOL_2D" || op == "PAD") {
                    const auto & padding = node.require("padding").as_array();
                    std::array<int, 8> pads{};
                    if (op == "PAD") {
                        for (size_t axis = 0; axis < 4; ++axis)
                            for (size_t side = 0; side < 2; ++side)
                                pads[(3 - axis) * 2 + side] = static_cast<int>(padding[axis].as_array()[side].as_i64());
                    } else {
                        for (size_t axis = 0; axis < 2; ++axis)
                            for (size_t side = 0; side < 2; ++side)
                                pads[(2 - axis) * 2 + side] = static_cast<int>(padding[axis].as_array()[side].as_i64());
                    }
                    if (std::any_of(pads.begin(), pads.end(), [](int value) { return value != 0; })) {
                        auto padded_shape = x.shape;
                        for (size_t axis = 0; axis < 4; ++axis)
                            padded_shape.dims[axis] += pads[(3 - axis) * 2] + pads[(3 - axis) * 2 + 1];
                        x = core::ensure_backend_addressable_layout(ctx, x);
                        x = core::wrap_tensor(ggml_pad_ext(ctx.ggml, x.tensor, pads[0], pads[1], pads[2], pads[3],
                                                           pads[4], pads[5], pads[6], pads[7]),
                                              padded_shape);
                    }
                    if (op == "CONV_2D" || op == "DEPTHWISE_CONV_2D") {
                        const auto & kernel = node.require("kernel").as_array();
                        const auto & stride = node.require("stride").as_array();
                        const auto & dilation = node.require("dilation").as_array();
                        const modules::Conv2dWeights w{tensors.at(prefix + ".weight"), tensors.at(prefix + ".bias")};
                        if (op == "CONV_2D") {
                            modules::Conv2dConfig c;
                            c.in_channels = x.shape.dims[3];
                            c.out_channels = shape.dims[3];
                            c.kernel_height = kernel[0].as_i64();
                            c.kernel_width = kernel[1].as_i64();
                            c.stride_height = static_cast<int>(stride[0].as_i64());
                            c.stride_width = static_cast<int>(stride[1].as_i64());
                            c.dilation_height = static_cast<int>(dilation[0].as_i64());
                            c.dilation_width = static_cast<int>(dilation[1].as_i64());
                            x = modules::Conv2dModule(c).build(ctx, x, w, modules::Conv2dLayout::ChannelsLast);
                        } else {
                            modules::DepthwiseConv2dConfig c;
                            c.channels = x.shape.dims[3];
                            c.kernel_height = kernel[0].as_i64();
                            c.kernel_width = kernel[1].as_i64();
                            c.stride_height = static_cast<int>(stride[0].as_i64());
                            c.stride_width = static_cast<int>(stride[1].as_i64());
                            c.dilation_height = static_cast<int>(dilation[0].as_i64());
                            c.dilation_width = static_cast<int>(dilation[1].as_i64());
                            x = modules::DepthwiseConv2dModule(c).build(ctx, x, w, modules::Conv2dLayout::ChannelsLast);
                        }
                    } else if (op == "MAX_POOL_2D") {
                        const auto & kernel = node.require("kernel").as_array();
                        const auto & stride = node.require("stride").as_array();
                        x = modules::TransposeModule({{0, 3, 1, 2}, 4}).build(ctx, x);
                        x = core::ensure_backend_addressable_layout(ctx, x);
                        x = core::wrap_tensor(
                            ggml_pool_2d(ctx.ggml, x.tensor, GGML_OP_POOL_MAX, static_cast<int>(kernel[1].as_i64()),
                                         static_cast<int>(kernel[0].as_i64()), static_cast<int>(stride[1].as_i64()),
                                         static_cast<int>(stride[0].as_i64()), 0, 0),
                            Shape::from_dims({shape.dims[0], shape.dims[3], shape.dims[1], shape.dims[2]}));
                        x = modules::TransposeModule({{0, 2, 3, 1}, 4}).build(ctx, x);
                    }
                    if (op != "PAD" && node.require("activation").as_i64() == 1)
                        x = modules::ReluModule().build(ctx, x);
                } else if (op == "PRELU") {
                    x = modules::PReluModule({3}).build(ctx, x, tensors.at(prefix + ".slope"));
                } else if (op == "ADD") {
                    x = modules::AddModule().build(ctx, x, values.at(operands[1].as_i64()));
                } else if (op == "RELU") {
                    x = modules::ReluModule().build(ctx, x);
                } else if (op == "LOGISTIC") {
                    x = modules::SigmoidModule().build(ctx, x);
                } else if (op == "RESHAPE") {
                    x = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, x), shape);
                } else if (op == "CONCATENATION") {
                    for (size_t i = 1; i < operands.size(); ++i)
                        x = modules::ConcatModule({static_cast<int>(node.require("axis").as_i64())})
                                .build(ctx, x, values.at(operands[i].as_i64()));
                } else {
                    throw std::runtime_error("Unsupported eye-network operation: " + op);
                }
                core::validate_shape(x, shape, "eye-network output");
                values.emplace(output_id, x);
            }
            for (const auto & output : description.require("outputs").as_array()) {
                auto value = core::ensure_backend_addressable_layout(ctx, values.at(output.as_i64()));
                ggml_set_output(value.tensor);
                ggml_build_forward_expand(graph.graph(id), value.tensor);
                outputs[network].push_back(value);
            }
        }
        graph.allocate();
    }
};
EyeLandmarkRuntime::EyeLandmarkRuntime(const assets::TensorSource & source, const io::json::Value & config,
                                       core::ExecutionContext & execution)
    : impl_(std::make_unique<Impl>(source, config, execution)) {}
EyeLandmarkRuntime::~EyeLandmarkRuntime() = default;
std::vector<float> EyeLandmarkRuntime::Impl::infer(const std::vector<float> & image, size_t network) {
    core::write_tensor_f32(inputs[network], image);
    graph.compute(network);
    std::vector<float> result;
    for (const auto & output : outputs[network]) {
        const auto values = core::read_tensor_f32(output.tensor);
        result.insert(result.end(), values.begin(), values.end());
    }
    return result;
}
std::vector<float> EyeLandmarkRuntime::extract(const std::vector<float> & rgb, int size) {
    if (size <= 0 || rgb.size() != 3ull * size * size)
        throw std::invalid_argument("Eye landmark input must be a square RGB image");
    const auto detector_scale = 128.f / size;
    const auto resized = crop_image(rgb, size, size, {detector_scale, 0, 0, 0, detector_scale, 0}, 128);
    std::vector<float> detector_input(resized.size());
    for (size_t i = 0; i < 128 * 128; ++i)
        for (size_t c = 0; c < 3; ++c)
            detector_input[i * 3 + c] = resized[c * 128 * 128 + i] / 127.5f - 1.f;
    const auto detection = impl_->infer(detector_input, 0);
    struct Face {
        std::array<float, 16> coordinates;
        float score;
    };
    std::vector<Face> faces;
    for (size_t i = 0; i < 896; ++i) {
        const auto score = 1.f / (1.f + std::exp(-std::clamp(detection[896 * 16 + i], -100.f, 100.f)));
        if (score < .5f)
            continue;
        const size_t grid = i < 512 ? 16 : 8, repetitions = i < 512 ? 2 : 6;
        const auto cell = (i < 512 ? i : i - 512) / repetitions;
        const float anchor_x = (cell % grid + .5f) / grid, anchor_y = (cell / grid + .5f) / grid;
        Face face;
        face.score = score;
        const auto * raw = detection.data() + i * 16;
        face.coordinates[0] = raw[0] / 128 + anchor_x - raw[2] / 256;
        face.coordinates[1] = raw[1] / 128 + anchor_y - raw[3] / 256;
        face.coordinates[2] = face.coordinates[0] + raw[2] / 128;
        face.coordinates[3] = face.coordinates[1] + raw[3] / 128;
        for (size_t point = 0; point < 6; ++point) {
            face.coordinates[4 + point * 2] = raw[4 + point * 2] / 128 + anchor_x;
            face.coordinates[5 + point * 2] = raw[5 + point * 2] / 128 + anchor_y;
        }
        faces.push_back(face);
    }
    if (faces.empty())
        throw std::runtime_error("DITTO eye detector found no face");
    const auto best =
        std::max_element(faces.begin(), faces.end(), [](const Face & a, const Face & b) { return a.score < b.score; });
    const auto & box = best->coordinates;
    std::array<float, 16> averaged{};
    float total = 0;
    for (const auto & face : faces) {
        const auto & candidate = face.coordinates;
        const auto overlap = std::max(0.f, std::min(box[2], candidate[2]) - std::max(box[0], candidate[0])) *
                             std::max(0.f, std::min(box[3], candidate[3]) - std::max(box[1], candidate[1]));
        const auto area = (box[2] - box[0]) * (box[3] - box[1]) +
                          (candidate[2] - candidate[0]) * (candidate[3] - candidate[1]) - overlap;
        if (overlap / area <= .3f)
            continue;
        total += face.score;
        for (size_t j = 0; j < averaged.size(); ++j)
            averaged[j] += candidate[j] * face.score;
    }
    for (auto & value : averaged)
        value /= total;
    const auto cx = (averaged[0] + averaged[2]) * size * .5f, cy = (averaged[1] + averaged[3]) * size * .5f;
    const auto extent = std::max(averaged[2] - averaged[0], averaged[3] - averaged[1]) * size * 1.5f;
    const auto angle = std::atan2(averaged[7] - averaged[5], averaged[6] - averaged[4]);
    const auto cosine = std::cos(angle), sine = std::sin(angle), scale = 256.f / extent;
    const Affine matrix{scale * cosine, scale * sine,   128 - scale * (cosine * cx + sine * cy),
                        -scale * sine,  scale * cosine, 128 - scale * (-sine * cx + cosine * cy)};
    const auto crop = crop_image(rgb, size, size, matrix, 256);
    std::vector<float> mesh_input(crop.size());
    for (size_t i = 0; i < 256 * 256; ++i)
        for (size_t c = 0; c < 3; ++c)
            mesh_input[i * 3 + c] = crop[c * 256 * 256 + i] / 255;
    const auto prediction = impl_->infer(mesh_input, 1);
    std::vector<float> landmarks(478 * 3);
    for (size_t i = 0; i < 478; ++i) {
        const auto x = prediction[i * 3] / 256 - .5f, y = prediction[i * 3 + 1] / 256 - .5f;
        landmarks[i * 3] = (cx + extent * (cosine * x - sine * y)) / size;
        landmarks[i * 3 + 1] = (cy + extent * (sine * x + cosine * y)) / size;
        landmarks[i * 3 + 2] = prediction[i * 3 + 2] / 256 * extent / size;
    }
    return landmarks;
}

class PortraitPreparationRuntime::Impl {
    public:
    core::ExecutionContext & execution;
    std::shared_ptr<const ModelAssets> assets;
    modules::LivePortraitRuntime & portrait;
    std::unique_ptr<EyeLandmarkRuntime> eye;
    std::unique_ptr<core::BackendWeightStore> weights;
    std::unique_ptr<core::PreparedGraph> graph;
    core::PreparedGraph::GraphId landmark_graph = 0;
    core::TensorValue detector_input, landmark_input, landmark_output;
    std::vector<core::TensorValue> detector_outputs;

    std::vector<float> prepare_pixels(const uint8_t * pixels, int height, int width, int64_t stride, bool crop,
                                      std::array<float, 8> * eyes, std::vector<float> * tracking_landmarks,
                                      SourceComposition * composition);
    Impl(core::ExecutionContext & e, std::shared_ptr<const ModelAssets> a, modules::LivePortraitRuntime & p)
        : execution(e), assets(std::move(a)), portrait(p) {}

    void prepare_graphs() {
        if (graph)
            return;
        auto next_weights = std::make_unique<core::BackendWeightStore>(execution.backend(), execution.backend_type(),
                                                                       "ditto.source.weights", 4ull << 20);
        const auto detector = modules::load_scrfd_weights(*next_weights, *assets->face,
                                                          assets->resources.require_file("face_detector_config"),
                                                          assets::TensorStorageType::F32);
        const auto landmarks = modules::load_landmark106_weights(*next_weights, *assets->face,
                                                                 assets->resources.require_file("face_landmark_config"),
                                                                 assets::TensorStorageType::F32);
        next_weights->upload();
        auto next_graph = std::make_unique<core::PreparedGraph>(
            execution, core::PreparedGraphConfig{"ditto.source", 16ull << 20, 8192});
        auto & ctx = next_graph->build_context();
        auto next_detector_input =
            core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({1, 3, 512, 512}));
        ggml_set_input(next_detector_input.tensor);
        auto next_detector_outputs = modules::ScrfdDetectorModule().build(ctx, next_detector_input, detector);
        for (const auto & output : next_detector_outputs) {
            ggml_set_output(output.tensor);
            ggml_build_forward_expand(next_graph->graph(), output.tensor);
        }
        const auto next_landmark_graph = next_graph->add_graph("landmarks106");
        auto next_landmark_input =
            core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({1, 3, 192, 192}));
        ggml_set_input(next_landmark_input.tensor);
        auto next_landmark_output = modules::Landmark106Module().build(ctx, next_landmark_input, landmarks);
        ggml_set_output(next_landmark_output.tensor);
        ggml_build_forward_expand(next_graph->graph(next_landmark_graph), next_landmark_output.tensor);
        next_graph->allocate();
        detector_input = next_detector_input;
        detector_outputs = std::move(next_detector_outputs);
        landmark_input = next_landmark_input;
        landmark_output = next_landmark_output;
        landmark_graph = next_landmark_graph;
        weights = std::move(next_weights);
        graph = std::move(next_graph);
    }
};

PortraitPreparationRuntime::PortraitPreparationRuntime(core::ExecutionContext & execution, std::shared_ptr<const ModelAssets> assets,
                             modules::LivePortraitRuntime & portrait)
    : impl_(std::make_unique<Impl>(execution, std::move(assets), portrait)) {}
PortraitPreparationRuntime::~PortraitPreparationRuntime() = default;

std::vector<float> PortraitPreparationRuntime::prepare(const std::filesystem::path & path, bool crop, std::array<float, 8> * eyes,
                                          SourceComposition * composition) {
    const auto started = std::chrono::steady_clock::now();
    int width = 0, height = 0, channels = 0;
    std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> pixels(
        stbi_load(path.string().c_str(), &width, &height, &channels, 3), stbi_image_free);
    if (!pixels)
        throw std::runtime_error("Cannot read DITTO reference image: " + path.string());
    auto result = impl_->prepare_pixels(pixels.get(), height, width, static_cast<int64_t>(width) * 3, crop, eyes, nullptr, composition);
    debug::timing_log_scalar("ditto.source_registration_ms", debug::elapsed_ms(started));
    return result;
}
std::vector<float> PortraitPreparationRuntime::prepare_rgb(const uint8_t * pixels, int height, int width, int64_t stride, bool crop,
                                              std::array<float, 8> * eyes, std::vector<float> * tracking_landmarks,
                                              SourceComposition * composition) {
    const auto started = std::chrono::steady_clock::now();
    if (height <= 0 || width <= 0 || !pixels || stride < static_cast<int64_t>(width) * 3)
        throw std::invalid_argument("DITTO requires interleaved RGB24 source frames");
    auto result = impl_->prepare_pixels(pixels, height, width, stride, crop, eyes, tracking_landmarks, composition);
    debug::timing_log_scalar("ditto.source_registration_ms", debug::elapsed_ms(started));
    return result;
}
std::vector<float> PortraitPreparationRuntime::Impl::prepare_pixels(const uint8_t * pixels, int height, int width, int64_t stride, bool crop,
                                                       std::array<float, 8> * eyes,
                                                       std::vector<float> * tracking_landmarks,
                                                       SourceComposition * composition) {
    std::vector<float> image(3ull * height * width);
    for (int c = 0; c < 3; ++c)
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x)
                image[(c * height + y) * width + x] = pixels[static_cast<int64_t>(y) * stride + x * 3 + c];
    // Match DITTO's source loader: cap the longest side and use even dimensions
    // before detection, tracking and paste-back transforms are established.
    const double factor = std::min(1.0, 1920.0 / std::max(height, width));
    int resized_height = static_cast<int>(std::nearbyint(height * factor));
    int resized_width = static_cast<int>(std::nearbyint(width * factor));
    resized_height -= resized_height % 2;
    resized_width -= resized_width % 2;
    if (!resized_height || !resized_width)
        throw std::invalid_argument("DITTO source dimensions must be at least two pixels");
    if (resized_height != height || resized_width != width) {
        image = resize(image, height, width, resized_height, resized_width, true);
        height = resized_height;
        width = resized_width;
    }
    if (eyes && !eye)
        eye = std::make_unique<EyeLandmarkRuntime>(*assets->eye, assets->resources.parse_json("eye_config"), execution);
    if (!crop) {
        if (composition)
            prepare_composition(*composition, image, height, width, {512.f / width, 0, 0, 0, 512.f / height, 0});
        if (eyes)
            *eyes = eye_attributes(eye->extract(resize(image, height, width, 512, 512, true), 512));
        auto result = resize(image, height, width, 256, 256, false);
        for (auto & value : result)
            value /= 255;
        return result;
    }
    prepare_graphs();
    std::vector<float> points;
    if (tracking_landmarks && !tracking_landmarks->empty())
        points = *tracking_landmarks;
    else {
        const int resized_height = height > width ? 512 : static_cast<int>(512.f * height / width);
        const int resized_width = width > height ? 512 : static_cast<int>(512.f * width / height);
        const auto resized = resize(image, height, width, resized_height, resized_width, true);
        std::vector<float> detector_input(3 * 512 * 512, -127.5f / 128);
        for (int c = 0; c < 3; ++c)
            for (int y = 0; y < resized_height; ++y)
                for (int x = 0; x < resized_width; ++x)
                    detector_input[(c * 512 + y) * 512 + x] =
                        (resized[((2 - c) * resized_height + y) * resized_width + x] - 127.5f) / 128;
        core::write_tensor_f32(this->detector_input, detector_input);
        graph->compute();
        std::array<std::vector<float>, 9> heads;
        for (size_t i = 0; i < heads.size(); ++i)
            heads[i] = core::read_tensor_f32(detector_outputs[i].tensor);
        const auto faces = modules::decode_scrfd_faces(heads, float(resized_height) / height);
        if (faces.empty())
            throw std::runtime_error("DITTO found no face in reference image");
        const auto face = std::max_element(faces.begin(), faces.end(), [](const auto & a, const auto & b) {
            return (a.box[2] - a.box[0]) * (a.box[3] - a.box[1]) < (b.box[2] - b.box[0]) * (b.box[3] - b.box[1]);
        });
        const auto & box = face->box;
        debug::trace_log_f32("ditto.source.face_box", {4}, {box[0], box[1], box[2], box[3]});
        const float scale = 192 / (std::max(box[2] - box[0], box[3] - box[1]) * 1.5f);
        const Affine landmark_transform{scale, 0,     96 - scale * (box[2] + box[0]) / 2,
                                        0,     scale, 96 - scale * (box[3] + box[1]) / 2};
        auto landmark_input = crop_image(image, height, width, landmark_transform, 192);
        for (int i = 0; i < 192 * 192; ++i)
            std::swap(landmark_input[i], landmark_input[2 * 192 * 192 + i]);
        core::write_tensor_f32(this->landmark_input, landmark_input);
        graph->compute(landmark_graph);
        points = core::read_tensor_f32(landmark_output.tensor);
        for (auto & value : points)
            value = (value + 1) * 96;
        map_points(points, landmark_transform);
    }
    const auto crop_transform = face_crop(points, 224, 1.5f, -.1f);
    auto landmark_crop = crop_image(image, height, width, crop_transform, 224);
    for (auto & value : landmark_crop)
        value /= 255;
    points = portrait.extract_landmarks203(landmark_crop);
    for (auto & value : points)
        value *= 224;
    map_points(points, crop_transform);
    debug::trace_log_f32("ditto.source.landmarks203", {203, 2}, points);
    if (tracking_landmarks)
        *tracking_landmarks = points;

    const auto portrait_transform = face_crop(points, 512, 2.3f, -.125f);
    debug::trace_log_f32("ditto.source.crop_transform", {2, 3},
                         std::vector<float>(portrait_transform.begin(), portrait_transform.end()));
    const auto aligned = crop_image(image, height, width, portrait_transform, 512);
    if (composition)
        prepare_composition(*composition, image, height, width, portrait_transform);
    if (eyes)
        *eyes = eye_attributes(eye->extract(aligned, 512));
    auto result = resize(aligned, 512, 512, 256, 256, true);
    for (auto & value : result)
        value /= 255;
    return result;
}
} // namespace engine::community_models::ditto
