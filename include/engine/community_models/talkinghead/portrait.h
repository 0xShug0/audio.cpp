#pragma once

#include "engine/community_models/talkinghead/assets.h"
#include "engine/framework/core/execution_context.h"
#include <array>
#include <cstddef>

namespace engine::community_models::talkinghead {
std::array<float, 8> eye_attributes(const std::vector<float> & landmarks);

struct SourceComposition {
    int height = 0, width = 0;
    std::array<float, 6> crop_to_source{};
    std::vector<uint8_t> background;
    std::vector<float> mask;
};
std::vector<std::byte> composite_frame(std::vector<float> rendered, const SourceComposition & source, int threads);
class PortraitPreparationRuntime {
    public:
    PortraitPreparationRuntime(core::ExecutionContext & execution, std::shared_ptr<const ModelAssets> assets);
    ~PortraitPreparationRuntime();
    std::vector<float> prepare(const std::filesystem::path & image, bool crop, std::array<float, 8> * eyes = nullptr,
                               SourceComposition * composition = nullptr);
    std::vector<float> prepare_rgb(const uint8_t * image, int height, int width, int64_t stride, bool crop,
                                   std::array<float, 8> * eyes = nullptr,
                                   std::vector<float> * tracking_landmarks = nullptr,
                                   SourceComposition * composition = nullptr);

    private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};
class EyeLandmarkRuntime {
    public:
    EyeLandmarkRuntime(const assets::TensorSource & source, const io::json::Value & config,
                       core::ExecutionContext & execution);
    ~EyeLandmarkRuntime();
    // Planar RGB in [0,255]; returns normalized 478x3 landmarks, or empty on no face.
    std::vector<float> extract(const std::vector<float> & rgb, int size);
    std::vector<float> extract(const std::vector<float> & rgb, int height, int width);

    private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace engine::community_models::talkinghead
