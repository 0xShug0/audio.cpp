#pragma once

#include "engine/community_models/nemo_conformer_ctc/assets.h"
#include "engine/framework/audio/nemo_mel_frontend.h"
#include "engine/framework/runtime/session.h"

#include <cstdint>
#include <vector>

namespace engine::community_models::nemo_conformer_ctc {

struct NemoConformerCtcFeatures {
    std::vector<float> values;
    int64_t frames = 0;
    int64_t feature_dim = 0;
};

class NemoConformerCtcFrontend {
public:
    explicit NemoConformerCtcFrontend(const NemoConformerCtcConfig & config);

    [[nodiscard]] NemoConformerCtcFeatures extract(
        const engine::runtime::AudioBuffer & audio) const;

private:
    engine::audio::NemoMelFrontend nemo_mel_;
};

}  // namespace engine::community_models::nemo_conformer_ctc
