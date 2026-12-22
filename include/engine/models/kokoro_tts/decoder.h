#pragma once

#include "engine/models/kokoro_tts/predictor.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace engine::core { class ExecutionContext; }

namespace kokoro_ggml {

class KokoroIstftNetDecoderRuntime {
public:
    // `rknn_generator_path` (optional) routes the generator stage to a pre-compiled
    // RKNN engine; see engine/models/kokoro_tts/rknn_generator.h.
    // `rknn_generator_overlap` / `rknn_generator_gain` come from exec_plan.params on that
    // sidecar's window walk (overlap-blend / per-window loudness correction); both
    // default to the shipping walk.
    KokoroIstftNetDecoderRuntime(
        std::shared_ptr<const KokoroWeights> weights,
        const engine::core::ExecutionContext & execution,
        const std::string & rknn_generator_path = {},
        int64_t rknn_generator_overlap = 0,
        bool rknn_generator_gain = false,
        bool neon_generator = false);
    ~KokoroIstftNetDecoderRuntime();

    KokoroIstftNetDecoderRuntime(const KokoroIstftNetDecoderRuntime &) = delete;
    KokoroIstftNetDecoderRuntime & operator=(const KokoroIstftNetDecoderRuntime &) = delete;

    std::vector<float> decode(
        const PredictorOutputs & predictor,
        const std::vector<float> & ref_s, uint64_t seed);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace kokoro_ggml
