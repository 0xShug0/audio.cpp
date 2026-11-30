#include "engine/community_models/talkinghead/pipeline.h"
#include "engine/community_models/talkinghead/lmdm.h"
#include "engine/community_models/talkinghead/motion_extractor.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/vision/media/video.h"
#include "engine/community_models/talkinghead/audio_encoder.h"
#include "engine/framework/sampling/noise.h"
#ifdef ENGINE_TALKINGHEAD_ANE
#include "ane/renderer.h"
#endif
#include <random>
#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <future>
#include <mutex>
#include <thread>
#include <utility>

namespace engine::community_models::talkinghead {
namespace {
constexpr std::array<int, 6> lip_keypoints{6, 12, 14, 17, 19, 20};

class GgmlRenderer final : public PortraitRenderer {
    modules::LivePortraitRuntime runtime_;
  public:
    GgmlRenderer(const assets::TensorSource & source, core::ExecutionContext & execution,
                 modules::LivePortraitRuntimeConfig config) : runtime_(source, execution, config) {}
    std::vector<float> extract_appearance(const std::vector<float> & rgb) override {
        return runtime_.extract_appearance(rgb);
    }
    void set_source(const std::vector<float> & appearance, const std::vector<float> & points) override {
        runtime_.set_source(appearance, points);
    }
    std::vector<float> render_frame(const std::vector<float> & points) override {
        return runtime_.render_frame(points);
    }
};

#ifdef ENGINE_TALKINGHEAD_ANE
class RecoveringRenderer final : public PortraitRenderer {
    const assets::TensorSource & weights_;
    core::ExecutionContext & execution_;
    modules::LivePortraitRuntimeConfig config_;
    std::unique_ptr<PortraitRenderer> ane_, fallback_;
    std::vector<float> appearance_, source_;
    bool source_ready_ = false;

    void disable_ane(const std::exception & error) {
        debug::log_message(debug::LogLevel::Warning, "talkinghead",
                           std::string("ANE renderer failed; switching to GGML: ") + error.what());
        ane_.reset();
    }
    PortraitRenderer & ggml() {
        if (!fallback_) {
            auto renderer = std::make_unique<GgmlRenderer>(weights_, execution_, config_);
            if (source_ready_) renderer->set_source(appearance_, source_);
            fallback_ = std::move(renderer);
        }
        return *fallback_;
    }
    template <typename Function>
    auto invoke(Function function) -> decltype(function(std::declval<PortraitRenderer &>())) {
        if (ane_) {
            try {
                return function(*ane_);
            } catch (const std::exception & error) {
                disable_ane(error);
            }
        }
        // Retry before any frame is delivered, then keep GGML for this session.
        return function(ggml());
    }
  public:
    RecoveringRenderer(const assets::TensorSource & weights, core::ExecutionContext & execution,
                       modules::LivePortraitRuntimeConfig config)
        : weights_(weights), execution_(execution), config_(config) {
        try {
            ane_ = make_ane_renderer(weights_, execution_, config_);
        } catch (const std::exception & error) {
            disable_ane(error);
        }
    }
    std::vector<float> extract_appearance(const std::vector<float> & rgb) override {
        return invoke([&](PortraitRenderer & renderer) { return renderer.extract_appearance(rgb); });
    }
    void set_source(const std::vector<float> & appearance, const std::vector<float> & points) override {
        if (ane_) {
            appearance_ = appearance;
            source_ = points;
            source_ready_ = true;
        }
        invoke([&](PortraitRenderer & renderer) { renderer.set_source(appearance, points); });
    }
    std::vector<float> render_frame(const std::vector<float> & points) override {
        return invoke([&](PortraitRenderer & renderer) { return renderer.render_frame(points); });
    }
};
#endif

std::unique_ptr<PortraitRenderer> make_renderer(
    const assets::TensorSource & source, core::ExecutionContext & execution, const RendererConfig & config) {
    if (config.ane) {
#ifdef ENGINE_TALKINGHEAD_ANE
        return std::make_unique<RecoveringRenderer>(source, execution, config.ggml);
#else
        debug::log_message(debug::LogLevel::Warning, "talkinghead",
                           "TalkingHead ANE renderer unavailable in this build; using GGML");
#endif
    }
    return std::make_unique<GgmlRenderer>(source, execution, config.ggml);
}

float head_pose_degrees(const std::vector<float> & bins) {
    if (bins.size() == 1)
        return bins[0];
    const auto maximum = *std::max_element(bins.begin(), bins.end());
    float total = 0, weighted = 0;
    for (size_t i = 0; i < bins.size(); ++i) {
        const auto value = std::exp(bins[i] - maximum);
        total += value;
        weighted += value * static_cast<float>(i);
    }
    return weighted / total * 3.f - 97.5f;
}
} // namespace

std::vector<float> transform_keypoints(const PortraitMotion & info) {
    float angles[3];
    for (int axis = 0; axis < 3; ++axis)
        angles[axis] = head_pose_degrees(info[axis]) * (3.14159265358979323846f / 180.f);
    const float cx = std::cos(angles[0]), sx = std::sin(angles[0]);
    const float cy = std::cos(angles[1]), sy = std::sin(angles[1]);
    const float cz = std::cos(angles[2]), sz = std::sin(angles[2]);
    // Rz * Ry * Rx, transposed upstream before row-vector multiplication.
    const float rotation[3][3] = {{cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx},
                                  {sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx},
                                  {-sy, cy * sx, cy * cx}};
    std::vector<float> points(63);
    for (int point = 0; point < 21; ++point)
        for (int axis = 0; axis < 3; ++axis) {
            float value = 0;
            for (int k = 0; k < 3; ++k)
                value += info[6][point * 3 + k] * rotation[axis][k];
            points[point * 3 + axis] =
                (value + info[4][point * 3 + axis]) * info[5][0] + (axis < 2 ? info[3][axis] : 0.f);
        }
    return points;
}

class Pipeline::Impl {
    public:
    core::ExecutionContext & execution;
    std::shared_ptr<const ModelAssets> assets;
    std::unique_ptr<PortraitRenderer> renderer;
    ConvNeXtMotionRuntime portrait_motion;
    PortraitPreparationRuntime source_preparation;
    std::shared_ptr<const PreparedSource> prepared_source;
    PortraitMotion source_motion;
    std::optional<PortraitMotion> first_driving, fade_destination;
    std::unique_ptr<HubertStudentRuntime> audio_encoder;
    std::unique_ptr<LmdmRuntime> lmdm;
    GenerateOptions options;
    size_t rendered = 0;
    std::vector<float> conditioning_buffer, motion_buffer, initial_motion;
    std::vector<float> emotion_conditioning, shape_conditioning, eye_open_conditioning, eye_ball_conditioning,
        reference_motion;
    int condition_fix_interval = 0;
    std::array<size_t, 2> condition_fix_range{};
    size_t sampled_windows = 0;
    bool use_first_eye_frame = false;
    std::vector<float> blink_delta, clip_bounds;
    std::vector<size_t> blink_indices;
    std::vector<GestureOffset> gesture_motion;
    size_t window_start_frame = 0;
    std::vector<float> stream_audio, stream_poses;
    std::vector<Gesture> stream_gestures;
    size_t stream_frames = 0, motion_start = 0, pose_index = 0;
    bool streaming = false;
    bool live_audio = false, audio_final = true;
    size_t received_samples = 0, audio_first_frame = 0;
    std::mt19937 noise_random, blink_random;
    std::normal_distribution<float> noise_distribution{0.f, 1.f};
    size_t blink_start = 0, blink_end_open = 0;

    using ComposedFrame = std::pair<VideoFrame, double>;
    std::mutex compositor_mutex;
    std::condition_variable compositor_ready;
    std::optional<std::packaged_task<ComposedFrame()>> compositor_task;
    std::thread compositor;
    bool compositor_stop = false;

    Impl(core::ExecutionContext & e, std::shared_ptr<const ModelAssets> a, RendererConfig c)
        : execution(e), assets(std::move(a)), renderer(make_renderer(*assets->renderer, e, c)),
          portrait_motion(*assets->portrait_motion, e),
          source_preparation(e, assets) {}
    ~Impl() {
        {
            std::lock_guard<std::mutex> lock(compositor_mutex);
            compositor_stop = true;
        }
        compositor_ready.notify_one();
        if (compositor.joinable())
            compositor.join();
    }

    std::future<ComposedFrame> compose_async(std::vector<float> rgb, size_t source_index) {
        if (!compositor.joinable()) {
            compositor = std::thread([this] {
                while (true) {
                    std::unique_lock<std::mutex> lock(compositor_mutex);
                    compositor_ready.wait(lock, [&] { return compositor_stop || compositor_task.has_value(); });
                    if (compositor_stop && !compositor_task)
                        return;
                    auto task = std::move(*compositor_task);
                    compositor_task.reset();
                    lock.unlock();
                    task();
                }
            });
        }
        std::packaged_task<ComposedFrame()> task([rgb = std::move(rgb), source = prepared_source, source_index,
                                                  threads = execution.config().threads]() mutable {
            const auto start = std::chrono::steady_clock::now();
            const auto & portrait = source->frames[source_index];
            VideoFrame output;
            if (portrait.composition) {
                output.rgb = composite_frame(std::move(rgb), *portrait.composition, threads);
                output.width = portrait.composition->width;
                output.height = portrait.composition->height;
            } else {
                output.width = output.height = 512;
                const size_t pixels = 512 * 512;
                output.rgb.resize(pixels * 3);
#if defined(_OPENMP)
#pragma omp parallel for num_threads(threads) if (threads > 1) schedule(static)
#endif
                for (int64_t i = 0; i < static_cast<int64_t>(pixels); ++i)
                    for (size_t c = 0; c < 3; ++c)
                        output.rgb[i * 3 + c] = static_cast<std::byte>(
                            static_cast<uint8_t>(std::clamp(rgb[c * pixels + i] * 255.f, 0.f, 255.f)));
            }
            return ComposedFrame{std::move(output), debug::elapsed_ms(start)};
        });
        auto result = task.get_future();
        {
            // The caller consumes the previous result before submitting another
            // frame, bounding retained work to one host frame plus the GPU frame.
            std::lock_guard<std::mutex> lock(compositor_mutex);
            compositor_task.emplace(std::move(task));
        }
        compositor_ready.notify_one();
        return result;
    }

    void initialize(const std::shared_ptr<const PreparedSource> & input, const GenerateOptions & request) {
        if (!input || input->frames.empty())
            throw std::invalid_argument("TalkingHead requires a prepared portrait");
        prepared_source = input;
        options = request;
        source_motion = input->frames.front().motion;
        if (options.source_conditioning && !input->frames.front().eyes)
            throw std::invalid_argument("TalkingHead source conditioning requires prepared eye landmarks");
        rendered = 0;
        renderer->set_source(input->frames.front().appearance, transform_keypoints(source_motion));
        clip_bounds = assets->lmdm->require_f32("conditioning.clip_bounds");
        prepare_motion();
    }
    void initialize_stream(const std::shared_ptr<const PreparedSource> & source, const GenerateOptions & request) {
        initialize(source, request);
        stream_gestures = request.gestures;
        noise_random.seed(static_cast<uint32_t>(request.seed));
        noise_distribution.reset();
        blink_random.seed(static_cast<uint32_t>(request.seed));
        const size_t blink_frames = blink_delta.size() / 63;
        blink_end_open = std::max(std::uniform_int_distribution<size_t>(60, 100)(blink_random), blink_frames);
        blink_start = std::uniform_int_distribution<size_t>(60, 100)(blink_random);
        motion_start = pose_index = 0;
        streaming = true;
    }
    void prepare_motion() {
        if (!audio_encoder) {
            HubertStudentConfig c;
            c.d = io::json::require_i64(assets->config, "audio_hidden_size");
            c.layers = io::json::require_i64(assets->config, "audio_layers");
            c.ff = io::json::require_i64(assets->config, "audio_feedforward_dim");
            c.heads = io::json::require_i64(assets->config, "audio_heads");
            c.past = io::json::require_i64(assets->config, "audio_past");
            c.future = io::json::require_i64(assets->config, "audio_future");
            audio_encoder = std::make_unique<HubertStudentRuntime>(assets->audio, execution, c);
        }
        if (!lmdm)
            lmdm = std::make_unique<LmdmRuntime>(*assets->lmdm, execution, LmdmConfig::from_json(assets->config));
        emotion_conditioning = assets->lmdm->require_f32("conditioning.emotion");
        if (options.emotion_id) {
            const float denominator = std::exp(8.f) + 7.f;
            emotion_conditioning.resize(8);
            for (int emotion = 0; emotion < 8; ++emotion)
                emotion_conditioning[emotion] = (emotion == *options.emotion_id ? std::exp(8.f) : 1.f) / denominator;
        }
        use_first_eye_frame = assets->config.require("eye_first_frame").as_bool();
        if (!options.source_conditioning) {
            shape_conditioning = assets->lmdm->require_f32("conditioning.shape", {63});
            eye_open_conditioning = assets->lmdm->require_f32("conditioning.eye_open");
            eye_ball_conditioning = assets->lmdm->require_f32("conditioning.eye_ball");
        } else {
            shape_conditioning = prepared_source->canonical_shape;
            const auto & eyes = *prepared_source->frames.front().eyes;
            eye_open_conditioning.assign(eyes.begin(), eyes.begin() + 2);
            eye_ball_conditioning.assign(eyes.begin() + 2, eyes.end());
        }
        condition_fix_interval = static_cast<int>(assets->config.require("fix_condition_interval").as_i64());
        const auto & range = assets->config.require("fix_condition_range").as_array();
        if (range.size() != 2 || range[0].as_i64() < 0 || range[1].as_i64() < range[0].as_i64() ||
            range[1].as_i64() > 265 || emotion_conditioning.empty() || emotion_conditioning.size() % 8 ||
            eye_open_conditioning.empty() || eye_open_conditioning.size() % 2 || eye_ball_conditioning.empty() ||
            eye_ball_conditioning.size() % 6)
            throw std::runtime_error("Invalid TalkingHead conditioning checkpoint layout");
        condition_fix_range = {static_cast<size_t>(range[0].as_i64()), static_cast<size_t>(range[1].as_i64())};
        initial_motion.clear();
        initial_motion.push_back(source_motion[5][0] - 1.f);
        for (size_t axis = 0; axis < 3; ++axis)
            initial_motion.insert(initial_motion.end(), source_motion[axis].begin(), source_motion[axis].end());
        initial_motion.insert(initial_motion.end(), source_motion[3].begin(), source_motion[3].end());
        initial_motion.insert(initial_motion.end(), source_motion[4].begin(), source_motion[4].end());
        if (!options.source_conditioning)
            initial_motion = assets->lmdm->require_f32("conditioning.initial", {265});
        reference_motion = initial_motion;
        const auto blink_frames = assets->config.require("blink_frames").as_i64();
        blink_delta = blink_frames ? assets->lmdm->require_f32("conditioning.eye_delta", {blink_frames, 63})
                                   : std::vector<float>{};
        conditioning_buffer.clear();
        motion_buffer.clear();
        window_start_frame = 0;
        sampled_windows = 0;
    }
    void prepare_blinks(size_t frames) {
        rendered = 0;
        blink_indices.assign(frames, 0);
        if (blink_delta.empty())
            return;
        std::mt19937 random(static_cast<uint32_t>(options.seed));
        std::uniform_int_distribution<size_t> open_frames(60, 100);
        const auto interval = [&](size_t) { return open_frames(random); };
        const auto blink_frames = blink_delta.size() / 63;
        const auto end_open = std::max(interval(1), blink_frames);
        if (frames <= end_open)
            return;
        size_t next = interval(0), index = 2;
        while (next < frames - end_open) {
            for (size_t i = 0; i < blink_frames; ++i)
                blink_indices.at(next + i) = i;
            next += blink_frames + interval(index++);
        }
    }
    void smooth_motion(size_t start, size_t end) {
        const auto original = motion_buffer;
        const auto length = motion_buffer.size() / 265;
        const auto half = static_cast<size_t>(io::json::require_i64(assets->config, "smoothing_window") / 2);
        for (size_t frame = start; frame < end; ++frame) {
            const auto first = frame > half ? frame - half : 0, last = std::min(length, frame + half + 1);
            for (size_t feature = 0; feature < 202; ++feature) {
                float sum = 0;
                for (size_t i = first; i < last; ++i)
                    sum += original[i * 265 + feature];
                motion_buffer[frame * 265 + feature] = sum / static_cast<float>(last - first);
            }
        }
    }
    void build_conditioning(const std::vector<float> & features, size_t first_frame,
                            size_t output_frames, std::vector<float> & destination) const {
        destination.resize(output_frames * 1103);
        for (size_t i = 0; i < output_frames; ++i) {
            const size_t feature = std::min(i, features.size() / 1024 - 1);
            const size_t frame = first_frame + feature;
            auto * output = destination.data() + i * 1103;
            std::copy_n(features.data() + feature * 1024, 1024, output);
            std::copy_n(emotion_conditioning.data() + (frame % (emotion_conditioning.size() / 8)) * 8, 8, output + 1024);
            for (int eye = 0; eye < 2; ++eye) {
                const auto & values = eye ? eye_ball_conditioning : eye_open_conditioning;
                const size_t dimensions = eye ? 6 : 2, count = values.size() / dimensions;
                const size_t phase = frame / count;
                const size_t index = use_first_eye_frame ? 0 : phase % 2 ? count - 1 - frame % count : frame % count;
                std::copy_n(values.data() + index * dimensions, dimensions, output + (eye ? 1034 : 1032));
            }
            std::copy_n(shape_conditioning.data(), 63, output + 1040);
        }
    }
    void process_audio(const std::vector<float> & waveform, size_t target_frames) {
        auto padded_audio = waveform;
        padded_audio.resize((std::max)(padded_audio.size(), target_frames * 640 + 400), 0.f);
        const auto features = audio_encoder->encode(padded_audio, static_cast<int64_t>(target_frames));
        build_conditioning(features, 0, target_frames, conditioning_buffer);
        const size_t windows = (target_frames + 69) / 70;
        const auto noises = sampling::generate_normal_noise(windows * 80 * 265, static_cast<uint32_t>(options.seed));
        std::vector<float> audio_window(80 * 1103);
        while (window_start_frame < target_frames) {
            const auto available = conditioning_buffer.size() / 1103;
            for (size_t i = 0; i < 80; ++i)
                std::copy_n(conditioning_buffer.data() + std::min(i, available - 1) * 1103, 1103,
                            audio_window.data() + i * 1103);
            const std::vector<float> noise(noises.begin() + sampled_windows * 80 * 265,
                                           noises.begin() + (sampled_windows + 1) * 80 * 265);
            const auto prediction = lmdm->predict(noise, initial_motion, audio_window);
            append_motion_window(prediction);
            window_start_frame += 70;
            conditioning_buffer.erase(conditioning_buffer.begin(),
                                      conditioning_buffer.begin() + std::min<size_t>(70, available) * 1103);
        }
    }
    void append_motion_window(const std::vector<float> & prediction) {
        if (motion_buffer.empty()) {
            motion_buffer = prediction;
            smooth_motion(0, 80);
        } else {
            const auto previous_length = motion_buffer.size() / 265;
            for (size_t i = 0; i < 10; ++i)
                for (size_t j = 0; j < 265; ++j) {
                    const auto alpha = static_cast<float>(i) / 10;
                    auto & value = motion_buffer[(previous_length - 10 + i) * 265 + j];
                    value = value * (1.f - alpha) + prediction[i * 265 + j] * alpha;
                }
            motion_buffer.insert(motion_buffer.end(), prediction.begin() + 10 * 265, prediction.end());
            smooth_motion(previous_length - 10, previous_length + 1);
        }
        const auto index = motion_buffer.size() / 265 - 11;
        ++sampled_windows;
        if (condition_fix_interval > 0 && sampled_windows % static_cast<size_t>(condition_fix_interval) == 0) {
            initial_motion = reference_motion;
            std::copy(motion_buffer.begin() + index * 265 + condition_fix_range[0],
                      motion_buffer.begin() + index * 265 + condition_fix_range[1],
                      initial_motion.begin() + condition_fix_range[0]);
        } else
            initial_motion.assign(motion_buffer.begin() + index * 265, motion_buffer.begin() + (index + 1) * 265);
    }
    // Append one capacity-independent motion window. Keep raw overlap until its
    // consumers and the final smoothing kernel no longer need it.
    void advance_stream_motion() {
        const size_t start = window_start_frame;
        const size_t available = audio_final ? std::min<size_t>(80, stream_frames - start) : 80;
        const auto features = audio_encoder->encode_range(stream_audio, start, available, audio_first_frame);
        std::vector<float> audio_window;
        build_conditioning(features, start, 80, audio_window);
        std::vector<float> noise(80 * 265);
        for (auto & value : noise) value = noise_distribution(noise_random);
        const auto prediction = lmdm->predict(noise, initial_motion, audio_window);
        append_motion_window(prediction);
        window_start_frame += 70;
    }
    bool prepare_stream_poses() {
        const size_t half = static_cast<size_t>(io::json::require_i64(assets->config, "smoothing_window") / 2);
        size_t committed = 0;
        while (committed <= rendered) {
            if (!audio_final && received_samples <
                (window_start_frame + 80 + audio_encoder->context_frames().second) * 640 + 400)
                return false;
            advance_stream_motion();
            const bool final = audio_final && window_start_frame >= stream_frames;
            const size_t end = std::min(stream_frames, motion_start + motion_buffer.size() / 265);
            committed = final ? stream_frames : window_start_frame - half;
            if (final) motion_buffer.resize((end - motion_start) * 265);
        }
        const size_t count = committed - rendered;
        stream_poses.resize(count * 265);
        for (size_t frame = rendered; frame < committed; ++frame) {
            auto * destination = stream_poses.data() + (frame - rendered) * 265;
            std::copy_n(motion_buffer.data() + (frame - motion_start) * 265, 265, destination);
            const size_t first = frame > half ? frame - half : 0;
            const size_t known_end = audio_final ? stream_frames : motion_start + motion_buffer.size() / 265;
            const size_t end = std::min(known_end, frame + half + 1);
            for (size_t feature = 0; feature < 202; ++feature) {
                float sum = 0;
                for (size_t i = first; i < end; ++i) sum += motion_buffer[(i - motion_start) * 265 + feature];
                destination[feature] = sum / static_cast<float>(end - first);
            }
        }
        // Both next-window smoothing and final smoothing need preceding rows.
        const size_t keep = committed > half ? committed - half : 0;
        motion_buffer.erase(motion_buffer.begin(), motion_buffer.begin() + (keep - motion_start) * 265);
        motion_start = keep;
        pose_index = 0;
        gesture_motion = gesture_offsets(stream_gestures, count, rendered);
        if (live_audio && !audio_final) {
            const size_t past = audio_encoder->context_frames().first;
            const size_t next_first = window_start_frame > past ? window_start_frame - past : 0;
            stream_audio.erase(stream_audio.begin(), stream_audio.begin() + (next_first - audio_first_frame) * 640);
            audio_first_frame = next_first;
        }
        return true;
    }
    size_t stream_blink() {
        if (blink_delta.empty()) return 0;
        const size_t count = blink_delta.size() / 63;
        while (rendered >= blink_start + count)
            blink_start += count + std::uniform_int_distribution<size_t>(60, 100)(blink_random);
        const bool eligible = !audio_final || (stream_frames > blink_end_open &&
                                               blink_start < stream_frames - blink_end_open);
        return eligible && rendered >= blink_start ? rendered - blink_start : 0;
    }
    void render(const std::vector<float> & poses, const FrameSink & emit, size_t total_frames) {
        const size_t frames = poses.size() / 265;
        double neural_ms = 0, host_ms = 0;
        std::future<ComposedFrame> pending;
        const auto consume = [&] {
            if (!pending.valid())
                return;
            auto result = pending.get();
            host_ms += result.second;
            emit(std::move(result.first));
        };
        try {
            for (size_t frame = 0; frame < frames; ++frame) {
                const size_t count = prepared_source->frames.size();
                const size_t phase = rendered / count;
                const size_t source_index = phase % 2 ? count - 1 - rendered % count : rendered % count;
                const auto & portrait = prepared_source->frames[source_index];
                const auto & current_source = portrait.motion;
                if (prepared_source->video)
                    renderer->set_source(portrait.appearance, transform_keypoints(current_source));
                auto driving = current_source;
                std::array<float, 265> values;
                for (size_t i = 0; i < 265; ++i)
                    values[i] = std::clamp(poses[frame * 265 + i], clip_bounds[i], clip_bounds[265 + i]);
                driving[5][0] = values[0] + 1.f;
                for (size_t axis = 0; axis < 3; ++axis)
                    driving[axis].assign(values.begin() + 1 + axis * 66, values.begin() + 1 + (axis + 1) * 66);
                driving[3].assign(values.begin() + 199, values.begin() + 202);
                driving[4].assign(values.begin() + 202, values.end());
                if (!first_driving)
                    first_driving = driving;
                auto mixed = current_source;
                const float ratio = (reference_motion[0] + 1.f) / source_motion[5][0];
                const bool drive_eyes = options.drive_eyes.value_or(!prepared_source->video);
                const auto mix = [&](size_t field, size_t feature, bool scaled) {
                    return options.relative_motion ? current_source[field][feature] +
                                                         (driving[field][feature] - (*first_driving)[field][feature]) *
                                                             (scaled ? ratio : 1.f)
                                                   : driving[field][feature] * (scaled ? ratio : 1.f);
                };
                if (!prepared_source->video) {
                    for (size_t axis = 0; axis < 3; ++axis)
                        for (size_t i = 0; i < 66; ++i)
                            mixed[axis][i] = mix(axis, i, true);
                    for (size_t i = 0; i < 3; ++i)
                        mixed[3][i] = mix(3, i, false);
                }
                for (size_t point = 0; point < 21; ++point) {
                    const bool lip = std::find(lip_keypoints.begin(), lip_keypoints.end(), static_cast<int>(point)) !=
                                     lip_keypoints.end();
                    const bool eye = point == 11 || point == 13 || point == 15 || point == 16 || point == 18;
                    for (size_t axis = 0; axis < 3; ++axis) {
                        const size_t i = point * 3 + axis;
                        if (lip || (eye && drive_eyes && blink_delta.empty()))
                            mixed[4][i] = mix(4, i, true);
                        else if (eye && drive_eyes) {
                            const size_t blink = streaming ? stream_blink() : blink_indices.at(rendered % blink_indices.size());
                            mixed[4][i] = current_source[4][i] + blink_delta[blink * 63 + i];
                        }
                    }
                }
                if (options.head_motion) {
                    for (size_t axis = 0; axis < 3; ++axis) {
                        const auto source_angle = head_pose_degrees(current_source[axis]);
                        mixed[axis] = {source_angle + *options.head_motion * (head_pose_degrees(mixed[axis]) - source_angle)};
                    }
                } else if (prepared_source->video) {
                    for (size_t axis = 0; axis < 3; ++axis) mixed[axis] = current_source[axis];
                }
                const auto & offset = gesture_motion.empty() ? GestureOffset{} : gesture_motion.at(streaming ? pose_index : rendered);
                mixed[0] = {head_pose_degrees(mixed[0]) +
                    offset[0].value_or(io::json::require_f32(assets->config, "delta_pitch"))};
                for (size_t axis = 1; axis < 3; ++axis)
                    if (offset[axis]) mixed[axis] = {head_pose_degrees(mixed[axis]) + *offset[axis]};
                if (!fade_destination)
                    fade_destination = mixed;
                float alpha = 1.f;
                if (options.fade_in_frames && rendered < options.fade_in_frames)
                    alpha = static_cast<float>(rendered) / static_cast<float>(options.fade_in_frames);
                if (options.fade_out_frames && total_frames && rendered + options.fade_out_frames + 1 >= total_frames)
                    alpha = std::min(alpha, static_cast<float>(total_frames - 1 - rendered) /
                                                static_cast<float>(options.fade_out_frames));
                if (alpha < 1.f)
                    for (size_t i = 0; i < 63; ++i)
                        mixed[4][i] = mixed[4][i] * alpha + (*fade_destination)[4][i] * (1.f - alpha);
                if (drive_eyes) {
                    const float dx = (head_pose_degrees(mixed[1]) - head_pose_degrees(source_motion[1])) * .26f;
                    const float dy = (head_pose_degrees(mixed[0]) - head_pose_degrees(source_motion[0])) * .28f;
                    mixed[4][33] += dx * (dx > 0 ? .0007f : .001f);
                    mixed[4][45] += dx * (dx > 0 ? .001f : .0007f);
                    mixed[4][34] -= dy * .001f;
                    mixed[4][46] -= dy * .001f;
                }
                const auto neural_start = std::chrono::steady_clock::now();
                auto rgb = renderer->render_frame(transform_keypoints(mixed));
                neural_ms += debug::elapsed_ms(neural_start);
                consume();
                pending = compose_async(std::move(rgb), source_index);
                ++rendered;
                // Publish the first frame immediately; overlap subsequent frames.
                if (rendered == 1)
                    consume();
            }
            consume();
        } catch (...) {
            if (pending.valid())
                pending.wait();
            throw;
        }
        debug::timing_log_scalar("talkinghead.render.neural_ms", neural_ms);
        debug::timing_log_scalar("talkinghead.render.host_ms", host_ms);
    }


};

Pipeline::Pipeline(core::ExecutionContext & execution, std::shared_ptr<const ModelAssets> assets,
                   RendererConfig config)
    : impl_(std::make_unique<Impl>(execution, std::move(assets), config)) {}
Pipeline::~Pipeline() = default;
std::shared_ptr<const PreparedSource> Pipeline::prepare_source(const std::filesystem::path & path, bool video,
                                                               bool crop, bool paste_back, bool source_conditioning) {
    auto result = std::make_shared<PreparedSource>();
    result->video = video;
    std::vector<float> tracking;
    const auto prepare = [&](const io::RgbVideoFrame * pixels, int height, int width) {
        PreparedPortrait p;
        if (source_conditioning && result->frames.empty())
            p.eyes.emplace();
        if (paste_back)
            p.composition.emplace();
        const auto prepared_pixels =
            pixels ? impl_->source_preparation.prepare_rgb(pixels->rgb.get(), height, width, pixels->stride, crop, p.eyes ? &*p.eyes : nullptr,
                                                           &tracking, p.composition ? &*p.composition : nullptr)
                   : impl_->source_preparation.prepare(path, crop, p.eyes ? &*p.eyes : nullptr,
                                                       p.composition ? &*p.composition : nullptr);
        p.motion = impl_->portrait_motion.extract(prepared_pixels);
        p.appearance = impl_->renderer->extract_appearance(prepared_pixels);
        // Python captures sc before smoothing the source-video motion records.
        if (result->frames.empty())
            result->canonical_shape = p.motion[6];
        result->frames.push_back(std::move(p));
    };
    if (video) {
        io::read_video_rgb(path, [&](io::RgbVideoFrame frame, int64_t width, int64_t height) {
            prepare(&frame, static_cast<int>(height), static_cast<int>(width));
            return true;
        }, 0.0, 2);
        // TalkingHead smooths every source-motion field, including canonical keypoints,
        // after tracking the source video. Appearance features remain unsmoothed.
        const auto window = io::json::require_i64(impl_->assets->config, "source_smoothing_window");
        if (window > 1 && result->frames.size() > 1) {
            std::vector<PortraitMotion> original;
            original.reserve(result->frames.size());
            for (const auto & frame : result->frames)
                original.push_back(frame.motion);
            const auto half = static_cast<size_t>(window / 2);
            for (size_t i = 0; i < result->frames.size(); ++i) {
                const auto first = i > half ? i - half : 0;
                const auto end = std::min(result->frames.size(), i + half + 1);
                for (size_t field = 0; field < original[i].size(); ++field) {
                    auto & values = result->frames[i].motion[field];
                    std::fill(values.begin(), values.end(), 0.f);
                    for (size_t j = first; j < end; ++j)
                        for (size_t k = 0; k < values.size(); ++k)
                            values[k] += original[j][field][k];
                    for (auto & value : values)
                        value /= static_cast<float>(end - first);
                }
            }
        }
    } else
        prepare(nullptr, 0, 0);
    return result;
}
void Pipeline::generate(const std::shared_ptr<const PreparedSource> & source, const std::vector<float> & waveform,
                        const GenerateOptions & options, const FrameSink & emit) {
    const auto start = std::chrono::steady_clock::now();
    reset();
    impl_->initialize(source, options);
    const size_t frames = (waveform.size() + 639) / 640;
    const auto gestures = options.automatic_gestures ? auto_gestures(waveform, options.seed) : options.gestures;
    if (!gestures.empty()) impl_->gesture_motion = gesture_offsets(gestures, frames);
    impl_->prepare_blinks(frames);
    impl_->process_audio(waveform, frames);
    impl_->motion_buffer.resize(frames * 265);
    impl_->smooth_motion(0, frames);
    const auto poses = std::move(impl_->motion_buffer);
    debug::timing_log_scalar("talkinghead.motion_ms", debug::elapsed_ms(start));
    const auto render_start = std::chrono::steady_clock::now();
    impl_->render(poses, emit, frames);
    debug::timing_log_scalar("talkinghead.render_ms", debug::elapsed_ms(render_start));
    debug::timing_log_scalar("talkinghead.pipeline.wall_ms", debug::elapsed_ms(start));
}

void Pipeline::start_stream(const std::shared_ptr<const PreparedSource> & source, std::vector<float> waveform,
                            const GenerateOptions & options) {
    if (waveform.empty()) throw std::invalid_argument("TalkingHead requires nonempty driving audio");
    reset();
    impl_->initialize_stream(source, options);
    impl_->stream_frames = (waveform.size() + 639) / 640;
    impl_->stream_gestures = options.automatic_gestures ? auto_gestures(waveform, options.seed) : options.gestures;
    impl_->stream_audio = std::move(waveform);
}
std::optional<VideoFrame> Pipeline::next_frame() {
    if (!impl_->streaming) throw std::logic_error("TalkingHead stream has not started");
    try {
        if (impl_->audio_final && impl_->rendered == impl_->stream_frames) return std::nullopt;
        if (!impl_->audio_final) {
            const size_t retained_tail = std::max(impl_->blink_delta.empty() ? size_t{0} : impl_->blink_end_open,
                impl_->options.fade_out_frames ? impl_->options.fade_out_frames + 1 : size_t{0});
            const size_t available = impl_->received_samples / 640;
            if (available <= retained_tail || impl_->rendered >= available - retained_tail) return std::nullopt;
        }
        if (impl_->pose_index == impl_->stream_poses.size() / 265 && !impl_->prepare_stream_poses()) return std::nullopt;
        const auto first = impl_->stream_poses.begin() + impl_->pose_index * 265;
        std::vector<float> pose(first, first + 265);
        std::optional<VideoFrame> output;
        impl_->render(pose, [&](VideoFrame frame) { output = std::move(frame); }, impl_->stream_frames);
        ++impl_->pose_index;
        return output;
    } catch (...) {
        reset();
        throw;
    }
}

void Pipeline::start_audio_stream(const std::shared_ptr<const PreparedSource> & source,
                                  const GenerateOptions & options) {
    if (options.automatic_gestures)
        throw std::invalid_argument("TalkingHead live audio does not support gestures=auto; use scripted gestures or offline mode");
    reset();
    impl_->initialize_stream(source, options);
    impl_->stream_frames = 0;
    impl_->audio_final = false;
    impl_->live_audio = true;
}
void Pipeline::push_audio(const std::vector<float> & samples, bool final, const FrameSink & emit) {
    if (!impl_->streaming || !impl_->live_audio || impl_->audio_final)
        throw std::logic_error("TalkingHead audio input stream is not active");
    try {
        // A large caller chunk must not become a large retained audio queue.
        // Consume/emit in 25-fps steps with synchronous backpressure.
        for (size_t offset = 0; offset < samples.size();) {
            const size_t count = std::min<size_t>(640, samples.size() - offset);
            impl_->stream_audio.insert(impl_->stream_audio.end(), samples.begin() + offset, samples.begin() + offset + count);
            impl_->received_samples += count;
            offset += count;
            while (auto frame = next_frame()) emit(std::move(*frame));
        }
        if (final) {
            if (!impl_->received_samples) throw std::invalid_argument("TalkingHead requires nonempty driving audio");
            impl_->audio_final = true;
            impl_->stream_frames = (impl_->received_samples + 639) / 640;
            while (auto frame = next_frame()) emit(std::move(*frame));
        }
    } catch (...) {
        reset();
        throw;
    }
}

void Pipeline::reset() {
    impl_->streaming = false;
    impl_->live_audio = false;
    impl_->audio_final = true;
    impl_->received_samples = impl_->audio_first_frame = 0;
    impl_->stream_audio = std::vector<float>{};
    impl_->stream_poses.clear();
    impl_->stream_gestures.clear();
    impl_->prepared_source.reset();
    impl_->first_driving.reset();
    impl_->fade_destination.reset();
    impl_->conditioning_buffer.clear();
    impl_->motion_buffer.clear();
    impl_->gesture_motion.clear();
}
} // namespace engine::community_models::talkinghead
