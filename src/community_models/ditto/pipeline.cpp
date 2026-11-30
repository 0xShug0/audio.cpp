#include "engine/community_models/ditto/pipeline.h"
#include "engine/community_models/ditto/lmdm.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/vision/media/video.h"
#include "engine/framework/modules/speech_encoders/wav2vec2_encoder.h"
#include "engine/framework/sampling/torch_random.h"
#ifdef ENGINE_DITTO_ANE
#include "ane/renderer.h"
#endif
#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <future>
#include <mutex>
#include <thread>

namespace engine::community_models::ditto {
namespace {
constexpr std::array<int, 6> lip_keypoints{6, 12, 14, 17, 19, 20};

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
    modules::LivePortraitRuntime renderer;
#ifdef ENGINE_DITTO_ANE
    std::unique_ptr<AneRenderer> ane_renderer;
    size_t ane_frames = 0;
#endif
    PortraitPreparationRuntime source_preparation;
    std::shared_ptr<const PreparedSource> prepared_source;
    PortraitMotion source_motion;
    std::optional<PortraitMotion> first_driving, fade_destination;
    std::unique_ptr<modules::Wav2Vec2EncoderRuntime> hubert;
    std::unique_ptr<LmdmRuntime> lmdm;
    sampling::TorchCudaSamplingPolicy policy;
    GenerateOptions options;
    size_t rendered = 0, received_samples = 0;
    bool active = false;
    uint64_t noise_offset = 0;
    std::vector<float> audio_buffer, conditioning_buffer, motion_buffer, initial_motion, step_noise;
    std::vector<float> emotion_conditioning, shape_conditioning, eye_open_conditioning, eye_ball_conditioning,
        reference_motion;
    int condition_fix_interval = 0;
    std::array<size_t, 2> condition_fix_range{};
    size_t sampled_windows = 0;
    bool use_first_eye_frame = false;
    std::vector<float> blink_delta, clip_bounds;
    std::vector<size_t> blink_indices;
    float audio_mean = 0, audio_standard_deviation = 1;
    size_t window_start_frame = 0, encoded_frames = 0, motion_base_frame = 0, emitted_frames = 0;
    using ComposedFrame = std::pair<VideoFrame, double>;
    std::mutex compositor_mutex;
    std::condition_variable compositor_ready;
    std::optional<std::packaged_task<ComposedFrame()>> compositor_task;
    std::thread compositor;
    bool compositor_stop = false;

    Impl(core::ExecutionContext & e, std::shared_ptr<const ModelAssets> a, RendererConfig c)
        : execution(e), assets(std::move(a)), renderer(*assets->renderer, e, c.ggml),
          source_preparation(e, assets, renderer) {
        if (c.ane) {
#ifdef ENGINE_DITTO_ANE
            try {
                const auto started = std::chrono::steady_clock::now();
                ane_renderer = std::make_unique<AneRenderer>(*assets->renderer, e);
                debug::timing_log_scalar("ditto.ane.prepare_ms", debug::elapsed_ms(started));
                debug::trace_log_scalar("ditto.renderer.impl", std::string_view{"ane"});
            } catch (const std::exception & error) {
                disable_ane(error);
            }
#else
            debug::log_message(debug::LogLevel::Warning, "ditto", "ANE renderer unavailable; using GGML");
#endif
        }
    }
#ifdef ENGINE_DITTO_ANE
    void disable_ane(const std::exception & error) {
        debug::log_message(debug::LogLevel::Warning, "ditto",
                           std::string("ANE renderer failed; using GGML: ") + error.what());
        ane_renderer.reset();
        debug::trace_log_scalar("ditto.renderer.impl", std::string_view{"ggml"});
    }
#endif
    void set_renderer_source(const std::vector<float> & appearance, const std::vector<float> & points) {
#ifdef ENGINE_DITTO_ANE
        if (ane_renderer) {
            try {
                ane_renderer->set_source(appearance, points);
                return;
            } catch (const std::exception & error) {
                disable_ane(error);
            }
        }
#endif
        renderer.set_source(appearance, points);
    }
    std::vector<float> render_frame(const std::vector<float> & points, [[maybe_unused]] size_t source_index) {
#ifdef ENGINE_DITTO_ANE
        if (ane_renderer) {
            try {
                auto result = ane_renderer->render_frame(points);
                ++ane_frames;
                return result;
            } catch (const std::exception & error) {
                disable_ane(error);
                const auto & source = prepared_source->frames.at(source_index);
                // Restore the current image/video source before retrying this undelivered frame.
                renderer.set_source(source.appearance, transform_keypoints(source.motion));
            }
        }
#endif
        return renderer.render_frame(points);
    }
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
            throw std::invalid_argument("DITTO requires a prepared portrait");
        prepared_source = input;
        options = request;
        source_motion = input->frames.front().motion;
        if (options.source_conditioning && !input->frames.front().eyes)
            throw std::invalid_argument("DITTO source conditioning requires prepared eye landmarks");
        rendered = received_samples = 0;
#ifdef ENGINE_DITTO_ANE
        ane_frames = 0;
#endif
        noise_offset = 0;
        policy = sampling::resolve_torch_cuda_sampling_policy(execution.backend_type(), execution.config().device,
                                                              "ditto.random", "DITTO",
                                                              sampling::TorchCudaSamplingPolicyFailureMode::StrictCuda);
        set_renderer_source(input->frames.front().appearance, transform_keypoints(source_motion));
        clip_bounds = assets->lmdm->require_f32("conditioning.clip_bounds");
        prepare_motion();
    }
    void prepare_motion() {
        if (options.steps < 1 || options.steps > 1000 ||
            (options.emotion_id && (*options.emotion_id < 0 || *options.emotion_id > 7)))
            throw std::invalid_argument("Invalid DITTO sampling or emotion configuration");
        if (!hubert) {
            modules::Wav2Vec2EncoderConfig c;
            c.attention_prefix_tokens =
                assets->hubert->require_metadata("encoder.layers.0.attention.prefix_key").shape[2];
            hubert = std::make_unique<modules::Wav2Vec2EncoderRuntime>(
                modules::Wav2Vec2EncoderRuntime::load_from_tensor_source(assets->hubert, execution.config(), c));
        }
        auto configuration = LmdmConfig::from_json(assets->config);
        if (configuration.frames != 80 || configuration.motion_dim != 265 || configuration.audio_dim != 1103)
            throw std::runtime_error("Unsupported DITTO checkpoint dimensions");
        if (!lmdm)
            lmdm = std::make_unique<LmdmRuntime>(*assets->lmdm, execution, configuration);
        audio_mean = assets->hubert->require_f32("input.mean", {1})[0];
        audio_standard_deviation = assets->hubert->require_f32("input.std", {1})[0];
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
            throw std::runtime_error("Invalid DITTO conditioning checkpoint layout");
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
        audio_buffer.assign(2000, 0.f);
        conditioning_buffer.clear();
        motion_buffer.clear();
        step_noise.clear();
        window_start_frame = encoded_frames = motion_base_frame = emitted_frames = 0;
        sampled_windows = 0;
        step_noise.reserve(static_cast<size_t>(options.steps - 1) * 80 * 265);
        for (int step = 0; step < options.steps - 1; ++step) {
            const auto noise =
                sampling::generate_torch_cuda_tensor_iterator_randn(80 * 265, options.seed, noise_offset, policy);
            noise_offset += sampling::torch_cuda_tensor_iterator_offset_blocks(80 * 265, policy);
            step_noise.insert(step_noise.end(), noise.begin(), noise.end());
        }
    }
    void prepare_blinks(size_t frames) {
        rendered = 0;
        blink_indices.assign(frames, 0);
        if (blink_delta.empty())
            return;
        const auto random = sampling::generate_torch_cuda_uniform(frames / 60 + 3, options.seed);
        const auto interval = [&](size_t i) { return 60 + static_cast<size_t>(random[i] * 41); };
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
        for (size_t frame = start; frame < end; ++frame) {
            const auto first = frame ? frame - 1 : 0, last = std::min(length, frame + 2);
            for (size_t feature = 0; feature < 202; ++feature) {
                float sum = 0;
                for (size_t i = first; i < last; ++i)
                    sum += original[i * 265 + feature];
                motion_buffer[frame * 265 + feature] = sum / static_cast<float>(last - first);
            }
        }
    }
    void process_audio(bool final, size_t target_frames = 0) {
        std::vector<float> chunk(6480);
        const auto feature_limit = ((target_frames + 4) / 5) * 5;
        while (final ? encoded_frames < feature_limit : audio_buffer.size() >= chunk.size()) {
            if (final && audio_buffer.size() < chunk.size())
                audio_buffer.resize(chunk.size(), 0.f);
            for (size_t i = 0; i < chunk.size(); ++i)
                chunk[i] = (audio_buffer[i] - audio_mean) / audio_standard_deviation;
            const auto features = hubert->encode(chunk, 1, 6480);
            if (features.tokens != 20)
                throw std::runtime_error("Unexpected DITTO HuBERT window length");
            const auto offset = conditioning_buffer.size();
            conditioning_buffer.resize(offset + 5 * 1103);
            for (size_t i = 0; i < 5; ++i) {
                auto * output = conditioning_buffer.data() + offset + i * 1103;
                for (size_t j = 0; j < 1024; ++j)
                    output[j] = (features.hidden_states[(6 + i * 2) * 1024 + j] +
                                 features.hidden_states[(7 + i * 2) * 1024 + j]) *
                                .5f;
                const auto frame = encoded_frames + i;
                std::copy_n(emotion_conditioning.data() + (frame % (emotion_conditioning.size() / 8)) * 8, 8,
                            output + 1024);
                for (int eye = 0; eye < 2; ++eye) {
                    const auto & values = eye ? eye_ball_conditioning : eye_open_conditioning;
                    const size_t dimensions = eye ? 6 : 2, rows = values.size() / dimensions;
                    const auto index = use_first_eye_frame  ? 0
                                       : (frame / rows) % 2 ? rows - frame % rows - 1
                                                            : frame % rows;
                    std::copy_n(values.data() + index * dimensions, dimensions, output + (eye ? 1034 : 1032));
                }
                std::copy(shape_conditioning.begin(), shape_conditioning.end(), output + 1040);
            }
            encoded_frames += 5;
            audio_buffer.erase(audio_buffer.begin(), audio_buffer.begin() + 3200);
        }
        if (final)
            conditioning_buffer.resize((target_frames - window_start_frame) * 1103);
        std::vector<float> audio_window(80 * 1103);
        while (final ? window_start_frame < target_frames : conditioning_buffer.size() >= audio_window.size()) {
            const auto available = conditioning_buffer.size() / 1103;
            for (size_t i = 0; i < 80; ++i)
                std::copy_n(conditioning_buffer.data() + std::min(i, available - 1) * 1103, 1103,
                            audio_window.data() + i * 1103);
            const auto noise =
                sampling::generate_torch_cuda_tensor_iterator_randn(80 * 265, options.seed, noise_offset, policy);
            noise_offset += sampling::torch_cuda_tensor_iterator_offset_blocks(80 * 265, policy);
            const auto prediction = lmdm->sample_ddim(noise, initial_motion, audio_window, step_noise, options.steps,
                                                      options.guidance_scale);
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
            window_start_frame += 70;
            conditioning_buffer.erase(conditioning_buffer.begin(),
                                      conditioning_buffer.begin() + std::min<size_t>(70, available) * 1103);
        }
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
                    set_renderer_source(portrait.appearance, transform_keypoints(current_source));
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
                            const size_t blink = blink_indices.at(rendered % blink_indices.size());
                            mixed[4][i] = current_source[4][i] + blink_delta[blink * 63 + i];
                        }
                    }
                }
                mixed[0] = {head_pose_degrees(mixed[0]) + io::json::require_f32(assets->config, "delta_pitch")};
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
                auto rgb = render_frame(transform_keypoints(mixed), source_index);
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
        debug::timing_log_scalar("ditto.render.neural_ms", neural_ms);
        debug::timing_log_scalar("ditto.render.host_ms", host_ms);
    }

    void emit_ready(bool final, const FrameSink & emit) {
        if (motion_buffer.empty())
            return;
        const size_t total = (received_samples + 639) / 640;
        // The final smoothing window must stop at real audio frames, exactly
        // like Python's offline truncation before its final smoothing pass.
        if (final)
            motion_buffer.resize((total - motion_base_frame) * 265);
        const size_t length = motion_buffer.size() / 265;
        const size_t hold = std::max<size_t>(11, options.fade_out_frames + 1);
        const size_t stable = final ? total : motion_base_frame + (length > hold ? length - hold : 0);
        if (stable <= emitted_frames)
            return;
        const size_t count = stable - emitted_frames;
        std::vector<float> poses(count * 265);
        for (size_t i = 0; i < count; ++i) {
            const size_t row = emitted_frames - motion_base_frame + i;
            std::copy_n(motion_buffer.data() + row * 265, 265, poses.data() + i * 265);
            const size_t first = row ? row - 1 : 0, last = std::min(length, row + 2);
            for (size_t c = 0; c < 202; ++c) {
                float sum = 0;
                for (size_t j = first; j < last; ++j)
                    sum += motion_buffer[j * 265 + c];
                poses[i * 265 + c] = sum / static_cast<float>(last - first);
            }
        }
        render(poses, emit, final ? total : 0);
        emitted_frames += count;
        const size_t trim = emitted_frames - motion_base_frame > 2 ? emitted_frames - motion_base_frame - 2 : 0;
        motion_buffer.erase(motion_buffer.begin(), motion_buffer.begin() + trim * 265);
        motion_base_frame += trim;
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
        p.motion = impl_->renderer.extract_motion(prepared_pixels);
        p.appearance = impl_->renderer.extract_appearance(prepared_pixels);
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
        // DITTO smooths every source-motion field, including canonical keypoints,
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
    impl_->prepare_blinks(frames);
    impl_->audio_buffer.insert(impl_->audio_buffer.end(), waveform.begin(), waveform.end());
    impl_->process_audio(true, frames);
    impl_->motion_buffer.resize(frames * 265);
    impl_->smooth_motion(0, frames);
    const auto poses = std::move(impl_->motion_buffer);
    debug::timing_log_scalar("ditto.motion_ms", debug::elapsed_ms(start));
    const auto render_start = std::chrono::steady_clock::now();
    impl_->render(poses, emit, frames);
#ifdef ENGINE_DITTO_ANE
    debug::timing_log_scalar("ditto.ane.frames", impl_->ane_frames);
#endif
    debug::timing_log_scalar("ditto.render_ms", debug::elapsed_ms(render_start));
    debug::timing_log_scalar("ditto.pipeline.wall_ms", debug::elapsed_ms(start));
}
void Pipeline::begin_stream(const std::shared_ptr<const PreparedSource> & source, const GenerateOptions & options) {
    reset();
    impl_->initialize(source, options);
    impl_->prepare_blinks(3000);
    impl_->active = true;
}
void Pipeline::push_audio(const std::vector<float> & waveform, bool final, const FrameSink & emit) {
    if (!impl_->active)
        throw std::logic_error("DITTO stream is not active");
    impl_->received_samples += waveform.size();
    impl_->audio_buffer.insert(impl_->audio_buffer.end(), waveform.begin(), waveform.end());
    impl_->process_audio(final, (impl_->received_samples + 639) / 640);
    impl_->emit_ready(final, emit);
    if (final)
        impl_->active = false;
#ifdef ENGINE_DITTO_ANE
    if (final) debug::timing_log_scalar("ditto.ane.frames", impl_->ane_frames);
#endif
}
void Pipeline::reset() {
    impl_->active = false;
    impl_->prepared_source.reset();
    impl_->first_driving.reset();
    impl_->fade_destination.reset();
    impl_->audio_buffer.clear();
    impl_->conditioning_buffer.clear();
    impl_->motion_buffer.clear();
}
} // namespace engine::community_models::ditto
