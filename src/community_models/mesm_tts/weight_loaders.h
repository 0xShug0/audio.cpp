// Shared weight loading for the mesm-tts text side and decoder. The ONNX
// exports store several weight families in layouts the ggml kernels do not
// consume directly; these loaders perform the one-time layout conversion and
// bind the result through the backend weight store exactly once, so both
// loaders speak the same dialect. The transposed-Linear case delegates to the
// framework helper; the depthwise and packed-conv layouts are export-specific
// (they feed the hand-rolled tap/ im2col kernels, not the framework conv
// modules), so they stay model-local.
#pragma once

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/modules/weight_binding.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace engine::community_models::mesm_tts {

// MatMul-derived Linear weights arrive in ONNX [in, out] order; the framework
// helper transposes to [out, in] and binds the bias (always present here).
inline modules::LinearWeights load_transposed_linear(core::BackendWeightStore & store,
                                                     const assets::TensorSource & source,
                                                     const std::string & name, int64_t in, int64_t out) {
    return modules::binding::linear_from_transposed_named_source(
        store, source, name + ".weight", std::optional<std::string>{name + ".bias"},
        assets::TensorStorageType::F32, in, out);
}

// Depthwise kernels stored as [channels, 1, kernel]; transpose to
// [kernel, channels] so one tap is contiguous.
inline core::TensorValue load_depthwise(core::BackendWeightStore & store, const assets::TensorSource & source,
                                        const std::string & name, int64_t kernel, int64_t channels) {
    const auto onnx = source.require_f32(name + ".weight", {channels, 1, kernel});
    std::vector<float> cols(static_cast<size_t>(kernel) * static_cast<size_t>(channels));
    for (int64_t c = 0; c < channels; ++c)
        for (int64_t k = 0; k < kernel; ++k)
            cols[static_cast<size_t>(k) * static_cast<size_t>(channels) + static_cast<size_t>(c)] =
                onnx[static_cast<size_t>(c) * static_cast<size_t>(kernel) + static_cast<size_t>(k)];
    return store.make_f32(core::TensorShape::from_dims({kernel, channels}), std::move(cols));
}

// k-tap convolutions stored as [out, in, taps]; pack as [out, tap*in + channel]
// for one im2col matmul (the 3x3 trunk convolutions and the 7-wide head input
// projection share the layout, only the tap count differs).
inline core::TensorValue load_packed_conv(core::BackendWeightStore & store, const assets::TensorSource & source,
                                          const std::string & name, int64_t in, int64_t out, int64_t taps) {
    const auto onnx = source.require_f32(name + ".weight", {out, in, taps});
    std::vector<float> packed(static_cast<size_t>(out) * static_cast<size_t>(taps) * static_cast<size_t>(in));
    for (int64_t o = 0; o < out; ++o)
        for (int64_t k = 0; k < taps; ++k)
            for (int64_t c = 0; c < in; ++c)
                packed[static_cast<size_t>(o) * static_cast<size_t>(taps) * static_cast<size_t>(in) +
                       static_cast<size_t>(k) * static_cast<size_t>(in) + static_cast<size_t>(c)] =
                    onnx[static_cast<size_t>(o) * static_cast<size_t>(in) * static_cast<size_t>(taps) +
                         static_cast<size_t>(c) * static_cast<size_t>(taps) + static_cast<size_t>(k)];
    return store.make_f32(core::TensorShape::from_dims({out, taps * in}), std::move(packed));
}

}  // namespace engine::community_models::mesm_tts