#pragma once

#include "engine/community_models/gigaedge_enhance/assets.h"
#include "engine/framework/core/execution_context.h"

#include <memory>
#include <string>
#include <vector>

namespace engine::community_models::gigaedge_enhance {

class Network {
public:
    Network(std::shared_ptr<const Assets> assets, core::ExecutionContext & execution,
            std::string rknn_model_path = {});
    // Compatibility overload for existing callers and the prior constructor symbol.
    // The family supports F32 storage only, so storage is ignored.
    Network(std::shared_ptr<const Assets> assets, core::ExecutionContext & execution,
            assets::TensorStorageType storage, std::string rknn_model_path = {});
    ~Network();

    void reset();
    void initialize_first_frame(const std::vector<float> & magnitude, int num_freqs);
    // quality48: magnitude frame [num_freqs] -> compressed cIRM frame [num_freqs * 2].
    std::vector<float> run_magnitude(const std::vector<float> & magnitude);
    // hybrid48: noisy complex frame [num_freqs * 2] -> predicted complex frame [num_freqs * 2].
    std::vector<float> run_complex(const std::vector<float> & noisy_ri);
    const Config & config() const;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine::community_models::gigaedge_enhance

namespace engine::models::gigaedge_enhance {
using Network = community_models::gigaedge_enhance::Network;
}  // namespace engine::models::gigaedge_enhance
