#pragma once

#include "engine/models/ace_music/assets.h"

#include <array>
#include <memory>
#include <vector>

namespace engine::models::ace_music {

class AneDecoder {
public:
    explicit AneDecoder(const Assets & assets);
    ~AneDecoder();
    std::array<std::vector<float>, 2> spectrum(const float * latent, int64_t frames);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace engine::models::ace_music
