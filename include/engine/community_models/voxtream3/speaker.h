#pragma once

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/runtime/session.h"

#include <memory>
#include <vector>

namespace engine::community_models::voxtream3 {

// ReDimNet2 B3 reference encoder used by the original VoXtream3 checkpoint.
class SpeakerRuntime {
public:
    SpeakerRuntime(core::ExecutionContext & execution,
                   std::shared_ptr<const assets::TensorSource> source);
    ~SpeakerRuntime();
    std::vector<float> encode(const runtime::AudioBuffer & reference);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine::community_models::voxtream3
