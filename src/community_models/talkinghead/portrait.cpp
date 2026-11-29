#include "engine/community_models/talkinghead/portrait.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/vision/media/image.h"
#include "engine/framework/modules/weight_binding.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <optional>

namespace engine::community_models::talkinghead {
namespace {
using Affine = std::array<float, 6>;

std::array<double, 6> inverse(const Affine & m) {
    const auto determinant = double(m[0]) * m[4] - double(m[1]) * m[3];
    if (!std::isfinite(determinant) || determinant == 0)
        throw std::invalid_argument("TalkingHead singular portrait transform");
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
    // TalkingHead's default 90% mask: linear edges and radial corner fades.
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

Affine face_crop(const std::vector<float> & points, int size, float scale, float vertical_offset, bool rotate) {
    if (points.size() != 406)
        throw std::invalid_argument("TalkingHead crop requires 203 pixel landmarks");
    const int dense_eye_indices[2][4] = {{0, 6, 12, 18}, {24, 30, 36, 42}};
    const int lip_indices[2] = {48, 66};
    std::array<float, 2> eyes{}, lips{};
    for (int axis = 0; axis < 2; ++axis) {
        std::array<float, 2> centers{};
        for (int eye = 0; eye < 2; ++eye) {
            for (int i = 0; i < 4; ++i)
                centers[eye] += points[dense_eye_indices[eye][i] * 2 + axis];
            centers[eye] /= 4;
        }
        eyes[axis] = (centers[0] + centers[1]) / 2;
        lips[axis] = (points[lip_indices[0] * 2 + axis] + points[lip_indices[1] * 2 + axis]) / 2;
    }
    float uy_x = lips[0] - eyes[0], uy_y = lips[1] - eyes[1];
    const auto length = std::hypot(uy_x, uy_y);
    // crop.py explicitly defines this orientation for coincident eye/lip centers.
    if (length <= 1e-3f) { uy_x = 0; uy_y = 1; }
    else { uy_x /= length; uy_y /= length; }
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
        throw std::runtime_error("TalkingHead portrait landmarks have no spatial extent");
    const auto cx = (min_x + max_x) / 2, cy = (min_y + max_y) / 2 + vertical_offset * extent;
    center[0] += ux_x * cx + uy_x * cy;
    center[1] += ux_y * cx + uy_y * cy;
    const auto s = size / extent;
    if (!rotate)
        return {s, 0, size / 2.f - s * center[0], 0, s, size / 2.f - s * center[1]};
    double angle = std::acos(double(ux_x));
    if (ux_y < 0) angle = -angle;
    const double cosine = std::cos(angle), sine = std::sin(angle);
    return {static_cast<float>(s * cosine), static_cast<float>(s * sine),
            static_cast<float>(size / 2. - s * (cosine * center[0] + sine * center[1])),
            static_cast<float>(-s * sine), static_cast<float>(s * cosine),
            static_cast<float>(size / 2. - s * (-sine * center[0] + cosine * center[1]))};
}
// MediaPipe v0.10.21 image_to_tensor_converter_opencv.cc and OpenCV's
// RotatedRect::points/getPerspectiveTransform/warpPerspective CPU math.
// The corner products are float32, the homography solve/inverse are float64,
// and sampling uses the 5-bit interpolation table before uint8 normalization.
std::vector<float> mediapipe_tensor_image(const std::vector<float> & image, int height, int width,
                                         float cx, float cy, float roi_width, float roi_height,
                                         float angle, int size, bool zero_border) {
    constexpr double pi = 3.14159265358979323846;
    const float degrees = static_cast<float>(angle * 180.f / pi);
    const double radians = degrees * pi / 180.;
    const float a = static_cast<float>(std::sin(radians)) * .5f;
    const float b = static_cast<float>(std::cos(radians)) * .5f;
    const std::array<std::array<float, 2>, 4> corners{{
        {cx - a * roi_height - b * roi_width, cy + b * roi_height - a * roi_width},
        {cx + a * roi_height - b * roi_width, cy - b * roi_height - a * roi_width},
        {}, {}}};
    auto src = corners;
    src[2] = {2 * cx - src[0][0], 2 * cy - src[0][1]};
    src[3] = {2 * cx - src[1][0], 2 * cy - src[1][1]};
    const float side = static_cast<float>(size);
    const std::array<std::array<float, 2>, 4> dst{{{0, side}, {0, 0}, {side, 0}, {side, side}}};
    double system[8][8]{}, coefficients[9]{};
    for (int i = 0; i < 4; ++i) {
        system[i][0] = system[i + 4][3] = src[i][0];
        system[i][1] = system[i + 4][4] = src[i][1];
        system[i][2] = system[i + 4][5] = 1;
        // OpenCV multiplies Point2f components before storing into CV_64F.
        system[i][6] = -src[i][0] * dst[i][0];
        system[i][7] = -src[i][1] * dst[i][0];
        system[i + 4][6] = -src[i][0] * dst[i][1];
        system[i + 4][7] = -src[i][1] * dst[i][1];
        coefficients[i] = dst[i][0];
        coefficients[i + 4] = dst[i][1];
    }
    // OpenCV's scalar LU64f elimination order. No alternate solver or singular
    // transform substitution: an unusable ROI is an error.
    for (int i = 0; i < 8; ++i) {
        int pivot = i;
        for (int row = i + 1; row < 8; ++row)
            if (std::abs(system[row][i]) > std::abs(system[pivot][i])) pivot = row;
        if (std::abs(system[pivot][i]) < std::numeric_limits<double>::epsilon() * 100)
            throw std::runtime_error("TalkingHead singular MediaPipe ROI homography");
        if (pivot != i) {
            for (int col = i; col < 8; ++col) std::swap(system[i][col], system[pivot][col]);
            std::swap(coefficients[i], coefficients[pivot]);
        }
        const double reciprocal = -1 / system[i][i];
        for (int row = i + 1; row < 8; ++row) {
            const double multiplier = system[row][i] * reciprocal;
            for (int col = i + 1; col < 8; ++col)
                system[row][col] += multiplier * system[i][col];
            coefficients[row] += multiplier * coefficients[i];
        }
    }
    for (int i = 7; i >= 0; --i) {
        double value = coefficients[i];
        for (int col = i + 1; col < 8; ++col) value -= system[i][col] * coefficients[col];
        coefficients[i] = value / system[i][i];
    }
    coefficients[8] = 1;
    const auto & m = coefficients;
    const double determinant = m[0] * (m[4] * m[8] - m[5] * m[7]) -
                               m[1] * (m[3] * m[8] - m[5] * m[6]) +
                               m[2] * (m[3] * m[7] - m[4] * m[6]);
    if (determinant == 0)
        throw std::runtime_error("TalkingHead singular MediaPipe ROI homography inverse");
    const double reciprocal = 1 / determinant;
    const std::array<double, 9> inverse_matrix{
        (m[4] * m[8] - m[5] * m[7]) * reciprocal,
        (m[2] * m[7] - m[1] * m[8]) * reciprocal,
        (m[1] * m[5] - m[2] * m[4]) * reciprocal,
        (m[5] * m[6] - m[3] * m[8]) * reciprocal,
        (m[0] * m[8] - m[2] * m[6]) * reciprocal,
        (m[2] * m[3] - m[0] * m[5]) * reciprocal,
        (m[3] * m[7] - m[4] * m[6]) * reciprocal,
        (m[1] * m[6] - m[0] * m[7]) * reciprocal,
        (m[0] * m[4] - m[1] * m[3]) * reciprocal};
    std::vector<float> output(3ull * size * size);
    for (int y = 0; y < size; ++y)
        for (int x = 0; x < size; ++x) {
            const auto & projection = inverse_matrix;
            const double w = projection[6] * x + (projection[7] * y + projection[8]);
            const double table_scale = w != 0 ? 32 / w : 0;
            const auto xx = static_cast<int64_t>(std::nearbyint(
                (projection[0] * x + (projection[1] * y + projection[2])) * table_scale));
            const auto yy = static_cast<int64_t>(std::nearbyint(
                (projection[3] * x + (projection[4] * y + projection[5])) * table_scale));
            const int x0 = static_cast<int>(std::floor(double(xx) / 32));
            const int y0 = static_cast<int>(std::floor(double(yy) / 32));
            const float dx = float(xx - int64_t(x0) * 32) / 32;
            const float dy = float(yy - int64_t(y0) * 32) / 32;
            for (int c = 0; c < 3; ++c) {
                float value = 0;
                for (int iy = 0; iy < 2; ++iy)
                    for (int ix = 0; ix < 2; ++ix) {
                        int sx = x0 + ix, sy = y0 + iy;
                        if (zero_border && (sx < 0 || sx >= width || sy < 0 || sy >= height)) continue;
                        sx = std::clamp(sx, 0, width - 1);
                        sy = std::clamp(sy, 0, height - 1);
                        value += image[(c * height + sy) * width + sx] *
                                 (ix ? dx : 1 - dx) * (iy ? dy : 1 - dy);
                    }
                output[(c * size + y) * size + x] = std::floor(value + .5f);
            }
        }
    return output;
}

// cv2.resize(..., fx=.5, fy=.5, INTER_AREA) samples two-pixel cells even
// for odd source sizes; OpenCV rounds the output dimensions to nearest even.
std::vector<float> half_area(const std::vector<float> & image, int height, int width,
                              int & out_height, int & out_width) {
    out_height = static_cast<int>(std::nearbyint(height * .5));
    out_width = static_cast<int>(std::nearbyint(width * .5));
    if (out_height <= 0 || out_width <= 0)
        throw std::invalid_argument("TalkingHead half-scale retry has zero image extent");
    std::vector<float> output(3ull * out_height * out_width);
    for (int c = 0; c < 3; ++c)
        for (int y = 0; y < out_height; ++y)
            for (int x = 0; x < out_width; ++x) {
                float sum = 0;
                int count = 0;
                for (int dy = 0; dy < 2 && y * 2 + dy < height; ++dy)
                    for (int dx = 0; dx < 2 && x * 2 + dx < width; ++dx) {
                        sum += image[(c * height + y * 2 + dy) * width + x * 2 + dx];
                        ++count;
                    }
                output[(c * out_height + y) * out_width + x] = std::floor(sum / count + .5f);
            }
    return output;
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
    std::array<core::PreparedGraph::GraphId, 2> graph_ids{};
    std::array<core::TensorValue, 2> inputs;
    std::array<std::array<float, 2>, 896> anchors;
    std::array<std::vector<core::TensorValue>, 2> outputs;

    std::vector<float> infer(const std::vector<float> & image, size_t network);

    Impl(const assets::TensorSource & source, const io::json::Value & config, core::ExecutionContext & execution)
        : weights(execution.backend(), execution.backend_type(), "talkinghead.eye.weights", 4ull << 20),
          graph(execution, {"talkinghead.eye", 32ull << 20, 16384}) {
        for (size_t i = 0; i < anchors.size(); ++i) {
            const size_t grid = i < 512 ? 16 : 8, repetitions = i < 512 ? 2 : 6;
            const auto cell = (i < 512 ? i : i - 512) / repetitions;
            anchors[i] = {(cell % grid + .5f) / grid, (cell / grid + .5f) / grid};
        }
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
            graph_ids[network] = id;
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
            const auto & network_outputs = description.require("outputs").as_array();
            // MediaPipe's ConfigureSplitTensorVectorCalculator selects mesh
            // outputs [0,1) as landmarks and [1,2) as presence. The task also
            // exports a third, auxiliary sigmoid scalar which is not selected.
            const size_t output_count = network ? 2 : network_outputs.size();
            for (size_t output_index = 0; output_index < output_count; ++output_index) {
                const auto & output = network_outputs.at(output_index);
                auto value = core::ensure_backend_addressable_layout(ctx, values.at(output.as_i64()));
                if (network) {
                    const auto expected = output_index == 0
                        ? Shape::from_dims({1, 1, 1, 1434})
                        : Shape::from_dims({1, 1, 1, 1});
                    core::validate_shape(value, expected, output_index == 0
                        ? "TalkingHead MediaPipe mesh landmarks output[0]"
                        : "TalkingHead MediaPipe mesh presence logit output[1]");
                }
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
    graph.compute(graph_ids[network]);
    std::vector<float> result;
    for (const auto & output : outputs[network]) {
        const auto values = core::read_tensor_f32(output.tensor);
        result.insert(result.end(), values.begin(), values.end());
    }
    return result;
}
std::vector<float> EyeLandmarkRuntime::extract(const std::vector<float> & rgb, int size) {
    return extract(rgb, size, size);
}
std::vector<float> EyeLandmarkRuntime::extract(const std::vector<float> & rgb, int height, int width) {
    if (height <= 0 || width <= 0 || rgb.size() != 3ull * height * width)
        throw std::invalid_argument("TalkingHead MediaPipe input must be planar RGB in [0,255]");
    const float side = static_cast<float>(std::max(height, width));
    const auto resized = mediapipe_tensor_image(rgb, height, width, width * .5f, height * .5f,
                                               side, side, 0, 128, true);
    std::vector<float> detector_input(resized.size());
    for (size_t i = 0; i < 128 * 128; ++i)
        for (size_t c = 0; c < 3; ++c)
            detector_input[i * 3 + c] = resized[c * 128 * 128 + i] * (2.f / 255.f) - 1.f;
    const auto detection = impl_->infer(detector_input, 0);
    if (detection.size() != 896 * 17)
        throw std::runtime_error("TalkingHead MediaPipe detector must output 896x16 boxes and 896 logits");
    struct Face {
        std::array<float, 16> coordinates;
        float score;
    };
    std::vector<Face> faces;
    for (size_t i = 0; i < 896; ++i) {
        const auto score = 1.f / (1.f + std::exp(-std::clamp(detection[896 * 16 + i], -100.f, 100.f)));
        // The calculator's per-class max reduction never selects NaN scores.
        if (!(score >= .5f))
            continue;
        const auto anchor_x = impl_->anchors[i][0], anchor_y = impl_->anchors[i][1];
        Face face;
        face.score = score;
        const auto * raw = detection.data() + i * 16;
        face.coordinates[0] = raw[0] / 128 + anchor_x - raw[2] / 256;
        face.coordinates[1] = raw[1] / 128 + anchor_y - raw[3] / 256;
        face.coordinates[2] = raw[0] / 128 + anchor_x + raw[2] / 256;
        face.coordinates[3] = raw[1] / 128 + anchor_y + raw[3] / 256;
        const float box_width = face.coordinates[2] - face.coordinates[0];
        const float box_height = face.coordinates[3] - face.coordinates[1];
        // TensorsToDetections filters these before weighted suppression.
        if (box_width < 0 || box_height < 0 || std::isnan(box_width) || std::isnan(box_height)) continue;
        face.coordinates[2] = face.coordinates[0] + box_width;
        face.coordinates[3] = face.coordinates[1] + box_height;
        for (size_t point = 0; point < 6; ++point) {
            face.coordinates[4 + point * 2] = raw[4 + point * 2] / 128 + anchor_x;
            face.coordinates[5 + point * 2] = raw[5 + point * 2] / 128 + anchor_y;
        }
        faces.push_back(face);
    }
    if (faces.empty())
        return {};
    // NonMaxSuppressionCalculator sorts IndexedScores with std::sort, including
    // its tie behavior; accumulation must follow that order, not anchor order.
    std::vector<std::pair<size_t, float>> scores;
    for (size_t i = 0; i < faces.size(); ++i) scores.emplace_back(i, faces[i].score);
    std::sort(scores.begin(), scores.end(), [](const auto & a, const auto & b) { return a.second > b.second; });
    const auto * best = &faces[scores.front().first];
    const auto & box = best->coordinates;
    std::array<float, 16> averaged{};
    float total = 0;
    for (const auto & indexed_score : scores) {
        const auto & face = faces[indexed_score.first];
        const auto & candidate = face.coordinates;
        const auto overlap = std::max(0.f, std::min(box[2], candidate[2]) - std::max(box[0], candidate[0])) *
                             std::max(0.f, std::min(box[3], candidate[3]) - std::max(box[1], candidate[1]));
        const auto area = (box[2] - box[0]) * (box[3] - box[1]) +
                          (candidate[2] - candidate[0]) * (candidate[3] - candidate[1]) - overlap;
        const float similarity = area > 0 ? overlap / area : 0.f;
        // FaceDetectorGraphOptions defaults to .5 (the legacy graph uses .3).
        if (!(similarity > .5f))
            continue;
        total += face.score;
        for (size_t j = 0; j < averaged.size(); ++j)
            averaged[j] += candidate[j] * face.score;
    }
    if (!(total > 0))
        throw std::runtime_error("TalkingHead MediaPipe detector returned a zero-area face rect");
    for (auto & value : averaged) value /= total;
    // DetectionProjectionCalculator's float32 matrix from the padded ROI.
    const float gx = 1.f / width, gy = 1.f / height;
    const float projection_x = side * gx, projection_y = side * gy;
    const float offset_x = (-.5f * side + width * .5f) * gx;
    const float offset_y = (-.5f * side + height * .5f) * gy;
    // Weighted boxes are stored as xmin/ymin/width/height before projection.
    const float weighted_width = averaged[2] - averaged[0];
    const float weighted_height = averaged[3] - averaged[1];
    const float left = averaged[0] * projection_x + offset_x;
    const float top = averaged[1] * projection_y + offset_y;
    const float right = (averaged[0] + weighted_width) * projection_x + offset_x;
    const float bottom = (averaged[1] + weighted_height) * projection_y + offset_y;
    const float rect_width = right - left, rect_height = bottom - top;
    const float center_x = left + rect_width * .5f, center_y = top + rect_height * .5f;
    // DetectionsToRects rotation is computed from projected keypoints in pixels.
    const float x0 = (averaged[4] * projection_x + offset_x) * width;
    const float y0 = (averaged[5] * projection_y + offset_y) * height;
    const float x1 = (averaged[6] * projection_x + offset_x) * width;
    const float y1 = (averaged[7] * projection_y + offset_y) * height;
    constexpr double pi = 3.14159265358979323846;
    const float unwrapped = 0.f - std::atan2(-(y1 - y0), x1 - x0);
    const float angle = static_cast<float>(unwrapped - 2 * pi * std::floor((unwrapped + pi) / (2 * pi)));
    // RectTransformation scales normalized width/height separately by 1.5;
    // GetRoi then converts those float32 fields back to pixel dimensions.
    const float cx = center_x * width, cy = center_y * height;
    const float extent_x = (rect_width * 1.5f) * width;
    const float extent_y = (rect_height * 1.5f) * height;
    if (!(extent_x > 0 && extent_y > 0))
        throw std::runtime_error("TalkingHead MediaPipe detector returned an invalid face rect");
    const auto crop = mediapipe_tensor_image(rgb, height, width, cx, cy, extent_x, extent_y, angle, 256, false);
    std::vector<float> mesh_input(crop.size());
    for (size_t i = 0; i < 256 * 256; ++i)
        for (size_t c = 0; c < 3; ++c)
            mesh_input[i * 3 + c] = crop[c * 256 * 256 + i] * (1.f / 255.f);
    const auto prediction = impl_->infer(mesh_input, 1);
    if (prediction.size() != 478 * 3 + 1)
        throw std::runtime_error("TalkingHead MediaPipe mesh must output 478x3 landmarks and one presence logit");
    // TensorsToFloats applies float32 sigmoid before ThresholdingCalculator's
    // strict > .5 test; comparing the raw logit changes behavior near zero.
    const float presence = 1.f / (1.f + std::exp(-prediction[478 * 3]));
    if (!(presence > .5f)) return {};
    const float cosine = std::cos(angle), sine = std::sin(angle);
    const std::array<float, 6> projection{
        extent_x * cosine * gx, -extent_y * sine * gx,
        (-.5f * extent_x * cosine + .5f * extent_y * sine + cx) * gx,
        extent_x * sine * gy, extent_y * cosine * gy,
        (-.5f * extent_y * cosine - .5f * extent_x * sine + cy) * gy};
    // LandmarkProjectionCalculator obtains Z scale from a projected unit-X
    // segment, so rotation and the original image aspect ratio both matter.
    const float z_dx = (projection[0] + projection[2]) - projection[2];
    const float z_dy = (projection[3] + projection[5]) - projection[5];
    const float z_scale = std::sqrt(std::pow(z_dx, 2) + std::pow(z_dy, 2));
    std::vector<float> landmarks(478 * 3);
    for (size_t i = 0; i < 478; ++i) {
        const float x = prediction[i * 3] / 256, y = prediction[i * 3 + 1] / 256;
        landmarks[i * 3] = x * projection[0] + y * projection[1] + projection[2];
        landmarks[i * 3 + 1] = x * projection[3] + y * projection[4] + projection[5];
        landmarks[i * 3 + 2] = z_scale * (prediction[i * 3 + 2] / 256);
    }
    return landmarks;
}

class PortraitPreparationRuntime::Impl {
public:
    std::shared_ptr<const ModelAssets> assets;
    // Upstream MediaPipe uses CPU inference independently of the renderer.
    // Retain that frontend boundary and its crop/eye-state numerics.
    core::ExecutionContext landmark_execution;
    EyeLandmarkRuntime eye;
    std::array<int, 203> indices;
    std::optional<std::array<float, 8>> previous_eyes;

    Impl(core::ExecutionContext & e, std::shared_ptr<const ModelAssets> a)
        : assets(std::move(a)),
          landmark_execution({core::BackendType::Cpu, 0, e.config().threads}),
          eye(*assets->eye, assets->resources.parse_json("eye_config"), landmark_execution) {
        const auto & values = assets->config.require("landmark_indices").as_array();
        if (values.size() != indices.size())
            throw std::runtime_error("TalkingHead landmark_indices must contain 203 mesh indices");
        for (size_t i = 0; i < indices.size(); ++i) {
            const auto index = values[i].as_i64();
            if (index < 0 || index >= 478)
                throw std::runtime_error("TalkingHead landmark_indices contains an invalid MediaPipe index");
            indices[i] = static_cast<int>(index);
        }
    }

    std::vector<float> crop_landmarks(const std::vector<float> & image, int height, int width) {
        std::vector<std::array<int, 4>> windows{{0, 0, width, height}};
        for (double fraction : {.75, .5}) {
            const int w = static_cast<int>(width * fraction), h = static_cast<int>(height * fraction);
            for (int row = 0; row < 3; ++row)
                for (int col = 0; col < 3; ++col)
                    windows.push_back({col * (width - w) / 2, row * (height - h) / 2, w, h});
        }
        for (const auto & window : windows) {
            const auto x = window[0], y = window[1], w = window[2], h = window[3];
            std::vector<float> sub(3ull * h * w);
            for (int c = 0; c < 3; ++c)
                for (int row = 0; row < h; ++row)
                    std::copy_n(image.begin() + (c * height + y + row) * width + x, w,
                                sub.begin() + (c * h + row) * w);
            for (int half = 0; half < 2; ++half) {
                int ih = h, iw = w;
                const auto scaled = half ? half_area(sub, h, w, ih, iw) : sub;
                const auto mesh = eye.extract(scaled, ih, iw);
                if (mesh.empty()) continue;
                std::vector<float> points(406);
                const float inverse_scale = half ? 2.f : 1.f;
                for (size_t i = 0; i < indices.size(); ++i) {
                    // detector.py multiplies by an int64 NumPy size array,
                    // promoting to float64 until the final astype(float32).
                    points[i * 2] = static_cast<float>(double(mesh[indices[i] * 3]) * iw * inverse_scale + x);
                    points[i * 2 + 1] = static_cast<float>(double(mesh[indices[i] * 3 + 1]) * ih * inverse_scale + y);
                }
                return points;
            }
        }
        return {};
    }
};

PortraitPreparationRuntime::PortraitPreparationRuntime(core::ExecutionContext & execution,
    std::shared_ptr<const ModelAssets> assets)
    : impl_(std::make_unique<Impl>(execution, std::move(assets))) {}
PortraitPreparationRuntime::~PortraitPreparationRuntime() = default;

std::vector<float> PortraitPreparationRuntime::prepare(const std::filesystem::path & path, bool crop,
    std::array<float, 8> * eyes, SourceComposition * composition) {
    const auto image = video::load_rgb_image(path);
    return prepare_rgb(image.pixels.data(), static_cast<int>(image.height), static_cast<int>(image.width),
                       image.width * 3, crop, eyes, nullptr, composition);
}

std::vector<float> PortraitPreparationRuntime::prepare_rgb(const uint8_t * pixels, int height, int width,
    int64_t stride, bool crop, std::array<float, 8> * eyes, std::vector<float> * tracking_landmarks,
    SourceComposition * composition) {
    const auto started = std::chrono::steady_clock::now();
    if (!pixels || height < 2 || width < 2 || stride < int64_t(width) * 3)
        throw std::invalid_argument("TalkingHead requires RGB24 frames at least two pixels per axis");
    if (!tracking_landmarks || tracking_landmarks->empty()) impl_->previous_eyes.reset();
    const auto & config = impl_->assets->config;
    // Released common/defaults.json: kw.max_size=1920, crop_flag_do_rot=true.
    constexpr int max_size = 1920;
    const double factor = std::min(1., double(max_size) / std::max(height, width));
    int nh = static_cast<int>(std::nearbyint(height * factor));
    int nw = static_cast<int>(std::nearbyint(width * factor));
    nh -= nh % 2;
    nw -= nw % 2;
    if (nh == 0 || nw == 0) throw std::invalid_argument("TalkingHead normalized source has zero extent");
    const auto image = video::BilinearRgbResizePlan(width, height, {0, 0, width, height}, nw, nh)
        .planar_rgb({pixels, width, height, stride}, [](double value) { return std::floor(value + .5); });
    height = nh;
    width = nw;
    Affine transform{512.f / width, 0, 0, 0, 512.f / height, 0};
    if (crop) {
        auto points = impl_->crop_landmarks(image, height, width);
        if (points.empty()) {
            if (!tracking_landmarks || tracking_landmarks->empty())
                throw std::runtime_error("TalkingHead MediaPipe found no usable face after all crop retries");
            // Avatar._register explicitly carries the previous crop across a miss.
            debug::log_message(debug::LogLevel::Warning, "talkinghead",
                               "MediaPipe missed this frame; reusing the previous frame crop landmarks");
            points = *tracking_landmarks;
        }
        if (tracking_landmarks) *tracking_landmarks = points;
        // crop.py accepts vx_ratio but does not forward it to its estimator.
        transform = face_crop(points, 512, config.require("crop_scale").as_f32(),
                              config.require("crop_vy_ratio").as_f32(),
                              true);
    }
    const auto aligned = crop_image(image, height, width, transform, 512);
    if (composition) prepare_composition(*composition, image, height, width, transform);
    if (eyes) {
        const auto landmarks = impl_->eye.extract(aligned, 512);
        if (!landmarks.empty()) {
            *eyes = eye_attributes(landmarks);
            impl_->previous_eyes = *eyes;
        } else if (tracking_landmarks && impl_->previous_eyes) {
            debug::log_message(debug::LogLevel::Warning, "talkinghead",
                               "MediaPipe missed the aligned crop; reusing the previous frame eye state");
            *eyes = *impl_->previous_eyes;
        } else {
            throw std::runtime_error("TalkingHead MediaPipe found no face in aligned crop for eye conditioning");
        }
    }
    // Avatar uses INTER_AREA: exact 2x2 uint8 averaging before normalization.
    int out_height = 0, out_width = 0;
    auto result = half_area(aligned, 512, 512, out_height, out_width);
    for (auto & value : result) value /= 255.f;
    debug::timing_log_scalar("talkinghead.source_registration_ms", debug::elapsed_ms(started));
    return result;
}
} // namespace engine::community_models::talkinghead
