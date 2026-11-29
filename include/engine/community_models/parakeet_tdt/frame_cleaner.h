#pragma once

#include "engine/community_models/parakeet_tdt/encoder_input_block.h"
#include "engine/framework/io/json.h"

#include <cstdint>
#include <memory>

namespace engine::community_models::parakeet_tdt {

// Fluid Speech's FrameCleaner (upstream encoder.fv_insert):
// x + up(gelu(depthwise_conv(down(layer_norm(x))))).
struct FrameCleanerConfig {
    int64_t dim = 0;
    int64_t kernel = 0;
};

// Reads encoder_config.frame_cleaner_dim and frame_cleaner_kernel.
FrameCleanerConfig parse_frame_cleaner_config(const engine::io::json::Value & config);

std::shared_ptr<const EncoderInputBlock> load_frame_cleaner(
    core::BackendWeightStore & store, const ParakeetTDTAssets & assets, assets::TensorStorageType storage_type);

}  // namespace engine::community_models::parakeet_tdt
