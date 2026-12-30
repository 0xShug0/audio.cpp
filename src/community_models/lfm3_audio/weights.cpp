#include "engine/community_models/lfm3_audio/weights.h"

#include "engine/framework/core/backend.h"

#include <utility>

namespace engine::community_models::lfm3_audio {

namespace {

// ggml's CPU BF16 dot product has SIMD paths for x86, RISC-V and POWER only (ggml-cpu/vec.cpp), so on an arm64
// CPU BF16 matmuls are scalar: about 20x slower than F16 on an M3 Ultra.
bool cpu_bf16_is_scalar(ggml_backend_t backend) {
#if defined(__aarch64__) || defined(_M_ARM64)
    return ggml_backend_dev_type(ggml_backend_get_device(backend)) == GGML_BACKEND_DEVICE_TYPE_CPU;
#else
    (void)backend;
    return false;
#endif
}

}  // namespace

Lfm3Weights::Lfm3Weights(core::ExecutionContext & execution, std::string name, size_t context_bytes, Lfm3WeightOptions options)
    : placement(execution, std::move(name), context_bytes, options.cpu_repack
          ? core::MatmulWeightStore::Repack::Supported : core::MatmulWeightStore::Repack::Disabled),
      options_(options), backend_(execution.backend()) {}

core::TensorValue Lfm3Weights::load_f32_tensor(const assets::TensorSource & source, const std::string & name,
                                             const std::vector<int64_t> & shape) {
    return placement.plain().load_f32_tensor(source, name, shape);
}

core::TensorValue Lfm3Weights::load_tensor(const assets::TensorSource & source, const std::string & name,
                                         assets::TensorStorageType requested, const std::vector<int64_t> & shape) {
    const auto metadata = source.require_metadata(name);
    const auto type = assets::ggml_type_for_tensor_dtype(metadata.dtype);
    const auto storage = requested == assets::TensorStorageType::Native
        ? lfm3_storage_type(backend_, type, options_) : requested;
    auto stored_shape = metadata.shape;
    while (stored_shape.size() > shape.size() && stored_shape.back() == 1) stored_shape.pop_back();
    if (shape.size() == 2 && stored_shape != metadata.shape && stored_shape == shape) {
        return placement.plain().load_tensor_as_shape(source, name, storage, metadata.shape, core::TensorShape::from_dims({shape.at(0), shape.at(1)}));
    }
    if (storage == assets::TensorStorageType::Native) return placement.load_matmul(source, name, shape);
    return placement.plain().load_tensor(source, name, storage, shape);
}

assets::TensorStorageType lfm3_storage_type(ggml_backend_t backend, ggml_type stored, const Lfm3WeightOptions & options) {
    switch (options.type) {
        case Lfm3WeightType::F32:
            return assets::TensorStorageType::F32;
        case Lfm3WeightType::F16:
            return assets::TensorStorageType::F16;
        case Lfm3WeightType::Native:
            break;
    }

    // Check BF16 kernel support with the same representative tied table for all weights.
    if (stored == GGML_TYPE_BF16 && (cpu_bf16_is_scalar(backend) ||
        !core::supports_embedding(backend, stored, {256, 32, 4, core::EmbeddingUsage::TiedOutput}))) {
        return assets::TensorStorageType::F16;
    }
    return assets::TensorStorageType::Native;
}

bool lfm3_reference_precision(const Lfm3WeightOptions & options) {
    return options.type == Lfm3WeightType::F32;
}

modules::LfmDecoderConfig lfm3_decoder_config(modules::LfmDecoderConfig config, const Lfm3WeightOptions & options) {
    config.projection_precision = kLfm3MatmulPrecision;
    config.attention_precision = GGML_PREC_F32;
    config.conv_lowering = modules::LfmDecoderConvLowering::OrderedTaps;
    config.preserve_mul_input_layout = true;
    const auto hd = config.head_dim;
    config.attention_lowering = !lfm3_reference_precision(options) && (hd == 64 || hd == 96 || hd == 128)
        ? modules::GroupedQueryAttentionLowering::FlashGroupedViewKV : modules::GroupedQueryAttentionLowering::ManualRepeat;
    return config;
}

}  // namespace engine::community_models::lfm3_audio
