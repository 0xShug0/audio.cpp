#pragma once

#include "engine/community_models/voxtream3/phonemes.h"
#include "engine/framework/assets/resource_bundle.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/runtime/session.h"

#include <memory>
#include <optional>

namespace engine::community_models::voxtream3 {

struct GenerationOptions {
    uint32_t seed = 0;
    float temperature = 0.9F;
    int64_t top_k = 50;
    float top_p = 0.9F;
    float guidance = 2;
    float acoustic_guidance = 2;
    float mog_guidance = 2;
    float speaking_rate = 0;
    double duration_sec = 300;
    bool normalize_reference = true;
};

// One session-owned generator serves full-text and incremental-text callers.
// next() returns no audio while awaiting text, or after completed() becomes true.
class GeneratorRuntime {
public:
    GeneratorRuntime(core::ExecutionContext & execution, std::shared_ptr<const assets::TensorSource> source,
                     const io::json::Value & vocabulary, std::vector<std::string> languages,
                     const assets::ResourceBundle & resources, assets::TensorStorageType storage, size_t voice_cache_slots);
    ~GeneratorRuntime();
    void begin(const runtime::AudioBuffer & reference, std::string language, GenerationOptions options);
    void append_text(const std::string & text, const std::string & language, bool final, const std::string & phonemes);
    void update_speaking_rate(float rate);
    std::optional<std::vector<float>> next();
    bool completed() const;
    void reset();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine::community_models::voxtream3
