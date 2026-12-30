#include "engine/community_models/gigaedge_enhance/rknn_quality48.h"

#include "engine/framework/rknn/engine.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(ENGINE_HAVE_RKNN)
#include "rknn_api.h"
#endif

namespace engine::community_models::gigaedge_enhance {

namespace {

#if defined(ENGINE_HAVE_RKNN)
constexpr const char * kLabel = "GigaEdge Enhance quality48 RKNN";
constexpr size_t kHostWidth = 160;
constexpr size_t kHiddenSize = 512;
constexpr size_t kConvBufferSize = 640;
constexpr size_t kMaskSize = 1538;
constexpr size_t kInputCount = 7;
constexpr size_t kOutputCount = 4;

constexpr const char * kInputNames[kInputCount] = {
    "gee_mel_fb_in",
    "gee_mel_mod",
    "gee_sb_scale",
    "gee_sb_bias",
    "gee_prev_hidden",
    "gee_prev_conv1",
    "gee_prev_conv3",
};
constexpr size_t kInputSizes[kInputCount] = {
    kHostWidth, kHostWidth, kHostWidth, kHostWidth,
    kHiddenSize, kConvBufferSize, kConvBufferSize,
};

constexpr const char * kOutputNames[kOutputCount] = {
    "gee_hidden_out",
    "gee_conv1_out",
    "gee_conv3_out",
    "gee_mask_out",
};
constexpr size_t kOutputSizes[kOutputCount] = {
    kHiddenSize, kConvBufferSize, kConvBufferSize, kMaskSize,
};
constexpr uint32_t kInputRanks[kInputCount] = {3, 3, 3, 3, 3, 3, 3};
constexpr uint32_t kInputDims[kInputCount][4] = {
    {1, 160, 1, 0},
    {1, 160, 1, 0},
    {1, 160, 1, 0},
    {1, 160, 1, 0},
    {2, 1, 256, 0},
    {1, 320, 2, 0},
    {1, 320, 2, 0},
};
constexpr rknn_tensor_format kInputFormats[kInputCount] = {
    RKNN_TENSOR_UNDEFINED, RKNN_TENSOR_UNDEFINED, RKNN_TENSOR_UNDEFINED, RKNN_TENSOR_UNDEFINED,
    RKNN_TENSOR_UNDEFINED, RKNN_TENSOR_UNDEFINED, RKNN_TENSOR_UNDEFINED,
};
constexpr uint32_t kOutputRanks[kOutputCount] = {3, 3, 3, 4};
constexpr uint32_t kOutputDims[kOutputCount][4] = {
    {2, 1, 256, 0},
    {1, 320, 2, 0},
    {1, 320, 2, 0},
    {1, 769, 1, 2},
};
constexpr rknn_tensor_format kOutputFormats[kOutputCount] = {
    RKNN_TENSOR_UNDEFINED, RKNN_TENSOR_UNDEFINED, RKNN_TENSOR_UNDEFINED, RKNN_TENSOR_NCHW,
};
#endif

}  // namespace

struct RknnQuality48Network::Impl {
#if defined(ENGINE_HAVE_RKNN)
    engine::rknn::Engine engine;
    std::vector<float> hidden = std::vector<float>(kHiddenSize, 0.0f);
    std::vector<float> conv1 = std::vector<float>(kConvBufferSize, 0.0f);
    std::vector<float> conv3 = std::vector<float>(kConvBufferSize, 0.0f);

    void load(const std::string & path) {
        engine.load(path, kLabel);
        if (engine.input_count() != kInputCount || engine.output_count() != kOutputCount) {
            throw std::runtime_error(
                std::string(kLabel) + ": expected 7 inputs / 4 outputs, got " +
                std::to_string(engine.input_count()) + "/" +
                std::to_string(engine.output_count()) +
                "; compile it with tools/rknn/prepare_gigaedge_enhance_rknn.py");
        }
        const auto is_float_type = [](rknn_tensor_type type) {
            return type == RKNN_TENSOR_FLOAT16 || type == RKNN_TENSOR_FLOAT32;
        };
        const auto matches_dims = [](const rknn_tensor_attr & attr, const uint32_t * dims, uint32_t rank) {
            if (attr.n_dims != rank) return false;
            for (uint32_t axis = 0; axis < rank; ++axis) {
                if (attr.dims[axis] != dims[axis]) return false;
            }
            return true;
        };
        for (uint32_t index = 0; index < kInputCount; ++index) {
            const auto & attr = engine.input_attr(index);
            if (std::string(attr.name) != kInputNames[index] ||
                static_cast<size_t>(attr.n_elems) != kInputSizes[index] ||
                !is_float_type(attr.type) ||
                attr.fmt != kInputFormats[index] ||
                !matches_dims(attr, kInputDims[index], kInputRanks[index])) {
                throw std::runtime_error(
                    std::string(kLabel) + ": input " + std::to_string(index) + " ('" +
                    std::string(attr.name) + "', " + std::to_string(attr.n_elems) +
                    " elements, rank " + std::to_string(attr.n_dims) +
                    ", type " + std::to_string(attr.type) + ", fmt " +
                    std::to_string(attr.fmt) + ") does not match the quality48 contract '" +
                    kInputNames[index] + "' with " + std::to_string(kInputSizes[index]) +
                    " elements; compile it with tools/rknn/prepare_gigaedge_enhance_rknn.py");
            }
        }
        for (uint32_t index = 0; index < kOutputCount; ++index) {
            const auto & attr = engine.output_attr(index);
            if (std::string(attr.name) != kOutputNames[index] ||
                static_cast<size_t>(attr.n_elems) != kOutputSizes[index] ||
                !is_float_type(attr.type) ||
                attr.fmt != kOutputFormats[index] ||
                !matches_dims(attr, kOutputDims[index], kOutputRanks[index])) {
                throw std::runtime_error(
                    std::string(kLabel) + ": output " + std::to_string(index) + " ('" +
                    std::string(attr.name) + "', " + std::to_string(attr.n_elems) +
                    " elements, rank " + std::to_string(attr.n_dims) +
                    ", type " + std::to_string(attr.type) + ", fmt " +
                    std::to_string(attr.fmt) + ") does not match the quality48 contract '" +
                    kOutputNames[index] + "' with " + std::to_string(kOutputSizes[index]) +
                    " elements; compile it with tools/rknn/prepare_gigaedge_enhance_rknn.py");
            }
        }
    }

    std::vector<float> run(
        const std::vector<float> & mel_fb_in,
        const std::vector<float> & mel_mod,
        const std::vector<float> & sb_scale,
        const std::vector<float> & sb_bias) {
        if (mel_fb_in.size() != kHostWidth || mel_mod.size() != kHostWidth ||
            sb_scale.size() != kHostWidth || sb_bias.size() != kHostWidth) {
            throw std::runtime_error(std::string(kLabel) + ": host feature size mismatch");
        }
        std::array<const void *, kInputCount> buffers = {
            mel_fb_in.data(), mel_mod.data(), sb_scale.data(), sb_bias.data(),
            hidden.data(), conv1.data(), conv3.data(),
        };
        std::vector<engine::rknn::Input> inputs(kInputCount);
        for (uint32_t index = 0; index < kInputCount; ++index) {
            inputs[index].index = index;
            inputs[index].buf = buffers[index];
            inputs[index].size = static_cast<uint32_t>(kInputSizes[index] * sizeof(float));
            inputs[index].type = RKNN_TENSOR_FLOAT32;
            inputs[index].fmt = engine.input_attr(index).fmt;
            inputs[index].pass_through = 0;
        }
        std::vector<std::vector<float>> outputs;
        engine.run(inputs, outputs);
        if (outputs.size() != kOutputCount ||
            outputs[0].size() != kHiddenSize ||
            outputs[1].size() != kConvBufferSize ||
            outputs[2].size() != kConvBufferSize ||
            outputs[3].size() != kMaskSize) {
            throw std::runtime_error(std::string(kLabel) + ": unexpected output sizes");
        }
        hidden = std::move(outputs[0]);
        conv1 = std::move(outputs[1]);
        conv3 = std::move(outputs[2]);
        return std::move(outputs[3]);
    }

    void reset() {
        std::fill(hidden.begin(), hidden.end(), 0.0f);
        std::fill(conv1.begin(), conv1.end(), 0.0f);
        std::fill(conv3.begin(), conv3.end(), 0.0f);
    }
#endif
};

RknnQuality48Network::RknnQuality48Network(const std::string & model_path)
    : impl_(std::make_unique<Impl>()) {
#if defined(ENGINE_HAVE_RKNN)
    impl_->load(model_path);
#else
    (void)model_path;
    throw std::runtime_error("GigaEdge Enhance RKNN: built without ENGINE_ENABLE_RKNN");
#endif
}

RknnQuality48Network::~RknnQuality48Network() = default;

void RknnQuality48Network::reset() {
#if defined(ENGINE_HAVE_RKNN)
    impl_->reset();
#else
    throw std::runtime_error("GigaEdge Enhance RKNN: built without ENGINE_ENABLE_RKNN");
#endif
}

std::vector<float> RknnQuality48Network::run(
    const std::vector<float> & mel_fb_in,
    const std::vector<float> & mel_mod,
    const std::vector<float> & sb_scale,
    const std::vector<float> & sb_bias) {
#if defined(ENGINE_HAVE_RKNN)
    return impl_->run(mel_fb_in, mel_mod, sb_scale, sb_bias);
#else
    (void)mel_fb_in;
    (void)mel_mod;
    (void)sb_scale;
    (void)sb_bias;
    throw std::runtime_error("GigaEdge Enhance RKNN: built without ENGINE_ENABLE_RKNN");
#endif
}

}  // namespace engine::community_models::gigaedge_enhance
