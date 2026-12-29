#pragma once

#include <memory>
#include <string>
#include <vector>

namespace engine::community_models::gigaedge_enhance {

// Model-local RK3588 sidecar for the quality48 fb_model + blender suffix. The host
// computes the FP32 mel/SNR/film prefix and feeds four 160-element tensors per hop;
// this engine owns the hidden and two convolution-history states and returns the
// compressed cIRM prediction.
class RknnQuality48Network {
public:
    explicit RknnQuality48Network(const std::string & model_path);
    ~RknnQuality48Network();

    RknnQuality48Network(const RknnQuality48Network &) = delete;
    RknnQuality48Network & operator=(const RknnQuality48Network &) = delete;

    void reset();
    std::vector<float> run(
        const std::vector<float> & mel_fb_in,
        const std::vector<float> & mel_mod,
        const std::vector<float> & sb_scale,
        const std::vector<float> & sb_bias);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine::community_models::gigaedge_enhance
