#pragma once

#include "engine/models/ace_music/assets.h"

#include <functional>

namespace engine::models::ace_music {

enum class DecoderImpl { Ggml, Cudnn, Ane };

class Decoder {
public:
    Decoder(core::ExecutionContext & execution, std::shared_ptr<const Assets> assets,
            DecoderImpl implementation = DecoderImpl::Ggml, int64_t tile_frames = 0,
            bool direct_output_conv = false,
            assets::TensorStorageType storage = assets::TensorStorageType::Native,
            bool implicit_gemm = false, bool stage_release = false);
    ~Decoder();
    void release_buffers();
    // Latents are frame-major [frames, 128]. Emit contiguous stereo PCM pieces;
    // previously emitted samples remain owned by their original decoder chunk.
    void decode(const std::vector<float> & latents, int64_t start_sample,
                const std::function<void(const std::vector<float> &)> & emit);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace engine::models::ace_music
