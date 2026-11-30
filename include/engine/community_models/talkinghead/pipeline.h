#pragma once
#include "engine/community_models/talkinghead/portrait.h"
#include "engine/community_models/talkinghead/gestures.h"
#include "engine/framework/vision/runtimes/liveportrait_runtime.h"
#include <functional>
#include <optional>

namespace engine::community_models::talkinghead {
using PortraitMotion = std::array<std::vector<float>, 7>;
std::vector<float> transform_keypoints(const PortraitMotion & motion);

struct PreparedPortrait {
    std::vector<float> appearance;
    PortraitMotion motion;
    std::optional<std::array<float, 8>> eyes;
    std::optional<SourceComposition> composition;
};
struct PreparedSource {
    std::vector<PreparedPortrait> frames;
    std::vector<float> canonical_shape;
    bool video = false;
};
struct GenerateOptions {
    uint64_t seed = 1;
    std::optional<float> head_motion;
    std::optional<int> emotion_id;
    bool source_conditioning = false;
    bool relative_motion = true;
    std::optional<bool> drive_eyes;
    bool automatic_gestures = false;
    std::vector<Gesture> gestures;
    size_t fade_in_frames = 0, fade_out_frames = 0;
};
struct VideoFrame {
    int width = 0, height = 0;
    std::vector<std::byte> rgb;
};
using FrameSink = std::function<void(VideoFrame)>;

struct RendererConfig {
    RendererConfig(modules::LivePortraitRuntimeConfig config = {}) : ggml(config) {}
    modules::LivePortraitRuntimeConfig ggml;
    bool ane = false;
};

class PortraitRenderer {
  public:
    virtual ~PortraitRenderer() = default;
    virtual std::vector<float> extract_appearance(const std::vector<float> & rgb) = 0;
    virtual void set_source(const std::vector<float> & appearance, const std::vector<float> & keypoints) = 0;
    virtual std::vector<float> render_frame(const std::vector<float> & driving) = 0;
};

class Pipeline {
    public:
    Pipeline(core::ExecutionContext & execution, std::shared_ptr<const ModelAssets> assets,
             RendererConfig renderer_config = {});
    ~Pipeline();
    std::shared_ptr<const PreparedSource> prepare_source(const std::filesystem::path & path, bool video, bool crop,
                                                         bool paste_back, bool source_conditioning);
    void generate(const std::shared_ptr<const PreparedSource> & source, const std::vector<float> & waveform,
                  const GenerateOptions & options, const FrameSink & emit);
    // Complete driving audio, bounded feature/motion workspace and one RGB frame per pull.
    void start_stream(const std::shared_ptr<const PreparedSource> & source, std::vector<float> waveform,
                      const GenerateOptions & options);
    std::optional<VideoFrame> next_frame();
    // Live mono 16-kHz chunks. Frames are emitted as context becomes available;
    // final=true flushes the actual last partial window and the retained tail.
    void start_audio_stream(const std::shared_ptr<const PreparedSource> & source, const GenerateOptions & options);
    void push_audio(const std::vector<float> & samples, bool final, const FrameSink & emit);
    void reset();

    private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace engine::community_models::talkinghead
