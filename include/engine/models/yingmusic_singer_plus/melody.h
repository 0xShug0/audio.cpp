#pragma once
#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/execution_context.h"
#include <memory>
#include <vector>

namespace engine::models::yingmusic_singer_plus {
// SOME teacher: concatenated reference/target log-mel rows T,80 -> T,128 logits.
// Keep both recordings in one sequence: its attention is bidirectional.
class MelodyEncoder {
public:
    MelodyEncoder(core::ExecutionContext &, const assets::TensorSource &, assets::TensorStorageType);
    ~MelodyEncoder();
    std::vector<float> encode(const std::vector<float> & features, int64_t frames);
    std::vector<float> encode_audio(const std::vector<float> & reference_mono,
        const std::vector<float> & melody_mono, size_t threads);
private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};
}
