#pragma once
#include "engine/models/yingmusic_singer_plus/codec.h"
#include "engine/models/yingmusic_singer_plus/conditioning.h"
#include "engine/models/yingmusic_singer_plus/denoiser.h"
#include "engine/models/yingmusic_singer_plus/frontend.h"
#include "engine/models/yingmusic_singer_plus/melody.h"

namespace engine::models::yingmusic_singer_plus {
struct LyricSegment {
    runtime::TimeSpan span;
    int64_t line = 0;
    std::string text;
};
struct GenerationOptions {
    int64_t steps = 32;
    float guidance_scale = 3;
    float timestep_shift = 0.5f;
    double reference_silence_sec = 0.5;
    uint32_t seed = 666;
    std::string lyric_alignment = "sentence_level";
    // Segment spans use the melody input's sample clock. The application
    // obtains these from song alignment, not from fixed text-size splitting.
    std::vector<LyricSegment> lyric_segments;
    double audio_chunk_duration_sec = 15;
};
class SingerPipeline {
public:
    SingerPipeline(std::shared_ptr<const assets::TensorSource>, const std::filesystem::path & vocabulary,
        core::ExecutionContext &, assets::TensorStorageType,
        std::filesystem::path espeak_library = {}, std::filesystem::path espeak_data = {});
    runtime::AudioBuffer generate(const runtime::AudioBuffer & reference, const runtime::AudioBuffer & melody,
        const std::string & reference_text, const std::string & lyrics, const GenerationOptions & options);
private:
    runtime::AudioBuffer generate_aligned(const runtime::AudioBuffer & reference,
        const runtime::AudioBuffer & melody, const std::string & reference_text,
        const std::string & lyrics, const GenerationOptions & options);
    core::ExecutionContext & execution_;
    TextFrontend frontend_;
    AudioCodec codec_;
    MelodyEncoder melody_;
    ConditioningEncoder conditioning_;
    Denoiser denoiser_;
    sampling::TorchCudaSamplingPolicy sampling_;
};
}
