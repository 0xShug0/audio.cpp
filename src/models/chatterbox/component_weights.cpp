#include "components/component_weights.h"

#include <random>

namespace engine::models::chatterbox::components {

uint64_t choose_seed(uint64_t seed) {
    if (seed != 0) {
        return seed;
    }
    std::random_device rd;
    return (static_cast<uint64_t>(rd()) << 32U) ^ static_cast<uint64_t>(rd());
}

}  // namespace engine::models::chatterbox::components
