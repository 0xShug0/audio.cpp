#include "engine/community_models/talkinghead/assets.h"
#include "engine/community_models/talkinghead/audio_encoder.h"
#include "engine/community_models/talkinghead/lmdm.h"
#include "engine/community_models/talkinghead/motion_extractor.h"
#include "engine/community_models/talkinghead/pipeline.h"
#include "engine/framework/debug/profiler.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <map>
#include <string>
#include <utility>
#include <vector>

int main(int argc, char ** argv) {
    const auto started = std::chrono::steady_clock::now();
    try {
        std::map<std::string, std::string> options;
        for (int i = 1; i < argc; ++i) {
            const std::string key = argv[i];
            if (key == "--log") continue;
            if (i + 1 == argc) throw std::invalid_argument("Missing option value");
            options[key] = argv[++i];
        }
        engine::debug::configure_logging({true, options.at("--log-file")});
        namespace th = engine::community_models::talkinghead;
        const auto assets = th::load_assets(options.at("--model"));
        const auto reference = engine::assets::open_tensor_source(options.at("--reference"));
        const auto backend = options.at("--backend");
        engine::core::ExecutionContext execution({backend == "cuda" ? engine::core::BackendType::Cuda :
            backend == "vulkan" ? engine::core::BackendType::Vulkan : engine::core::BackendType::Cpu, 0, 8});
        const auto check = [&](const std::string & name, const std::vector<float> & actual) {
            const auto expected = reference->require_f32(name);
            if (expected.size() != actual.size()) throw std::runtime_error(name + ": shape mismatch");
            double dot = 0, aa = 0, bb = 0, error = 0;
            for (size_t i = 0; i < actual.size(); ++i) {
                if (!std::isfinite(actual[i]) || !std::isfinite(expected[i])) throw std::runtime_error(name + ": nonfinite");
                dot += double(actual[i]) * expected[i]; aa += double(actual[i]) * actual[i]; bb += double(expected[i]) * expected[i];
                error = (std::max)(error, std::abs(double(actual[i]) - expected[i]));
            }
            const auto cosine = dot / std::sqrt(aa * bb);
            engine::debug::timing_log_scalar("talkinghead." + name + ".cosine", cosine);
            engine::debug::timing_log_scalar("talkinghead." + name + ".max_abs", error);
            if (!std::isfinite(cosine) || cosine < .99999) {
                engine::debug::trace_log_f32(name + ".actual", {static_cast<int64_t>(actual.size())}, actual);
                engine::debug::trace_log_f32(name + ".expected", {static_cast<int64_t>(expected.size())}, expected);
                throw std::runtime_error(name + ": parity gate failed");
            }
        };
        const auto mode = options.at("--mode");
        if (mode == "audio") {
            th::HubertStudentConfig config;
            config.d = engine::io::json::require_i64(assets->config, "audio_hidden_size");
            config.layers = engine::io::json::require_i64(assets->config, "audio_layers");
            config.ff = engine::io::json::require_i64(assets->config, "audio_feedforward_dim");
            config.heads = engine::io::json::require_i64(assets->config, "audio_heads");
            config.past = engine::io::json::require_i64(assets->config, "audio_past");
            config.future = engine::io::json::require_i64(assets->config, "audio_future");
            th::HubertStudentRuntime encoder(assets->audio, execution, config);
            const auto input = reference->require_f32("audio/padded_input");
            const auto frames = reference->require_metadata("audio/native_output").shape[1];
            const auto actual = encoder.encode(input, frames);
            check("audio/native_output", actual);
            auto changed = input; for (auto & x : changed) x *= .8f;
            if (encoder.encode(changed, frames) == actual) throw std::runtime_error("Audio encoder ignored input");
            if (encoder.encode(input, frames) != actual) throw std::runtime_error("Audio A/B/A changed output");
            changed.resize(input.size() / 2);
            encoder.encode(changed, frames / 2);
            if (encoder.encode(input, frames) != actual) throw std::runtime_error("Audio shape replacement changed output");
        } else if (mode == "lmdm") {
            th::LmdmRuntime motion(*assets->lmdm, execution, th::LmdmConfig::from_json(assets->config));
            const auto noise = reference->require_f32("window/0000/noise");
            const auto initial = reference->require_f32("window/0000/kp_cond");
            const auto condition = reference->require_f32("window/0000/aud_cond");
            const auto actual = motion.predict(noise, initial, condition);
            check("window/0000/prediction", actual);
            motion.predict(reference->require_f32("window/0001/noise"), reference->require_f32("window/0001/kp_cond"), reference->require_f32("window/0001/aud_cond"));
            if (motion.predict(noise, initial, condition) != actual) throw std::runtime_error("Motion A/B/A changed output");
        } else if (mode == "pipeline") {
            if (!options.count("--portrait")) throw std::invalid_argument("Pipeline mode requires --portrait path");
            engine::modules::LivePortraitRuntimeConfig config;
            config.hourglass_blocks = static_cast<int>(engine::io::json::require_i64(assets->config, "hourglass_blocks"));
            config.motion_down = static_cast<int>(engine::io::json::require_i64(assets->config, "motion_down"));
            th::Pipeline pipeline(execution, assets, config);
            auto source = pipeline.prepare_source(options.at("--portrait"), false, true, false, false);
            if (!source || source->frames.size() != 1) throw std::runtime_error("Pipeline photo preparation failed");
            const auto input = reference->require_f32("audio/input");
            if (input.size() < 2 || !std::all_of(input.begin(), input.end(), [](float x) { return std::isfinite(x); }))
                throw std::runtime_error("Pipeline fixture audio must be finite and contain at least two samples");
            struct FrameRecord {
                int width, height;
                uint64_t hash;
                std::vector<std::byte> selected_rgb;
            };
            const th::GenerateOptions generate_options; // Same seed and options for every call.
            const auto run = [&](const std::vector<float> & audio, const std::vector<FrameRecord> * expected,
                                 bool retain_selected) {
                const size_t frame_count = (audio.size() + 639) / 640;
                std::vector<FrameRecord> records;
                records.reserve(frame_count);
                pipeline.generate(source, audio, generate_options, [&](th::VideoFrame frame) {
                    const size_t index = records.size();
                    if (index >= frame_count) throw std::runtime_error("Pipeline emitted extra frames");
                    if (frame.width <= 0 || frame.height <= 0 ||
                        frame.rgb.size() != static_cast<size_t>(frame.width) * static_cast<size_t>(frame.height) * 3)
                        throw std::runtime_error("Pipeline emitted invalid RGB dimensions or byte count");
                    if (!records.empty() && (frame.width != records.front().width || frame.height != records.front().height))
                        throw std::runtime_error("Pipeline changed dimensions within a sequence");
                    // RGB is byte-valued, so nonfinite pixel values are unrepresentable.
                    // Hash every frame; retain exact bytes only at first/middle/last.
                    uint64_t hash = UINT64_C(14695981039346656037);
                    for (const auto pixel : frame.rgb) {
                        hash ^= std::to_integer<uint8_t>(pixel);
                        hash *= UINT64_C(1099511628211);
                    }
                    if (expected) {
                        if (index >= expected->size()) throw std::runtime_error("Pipeline return A emitted extra frames");
                        const auto & prior = expected->at(index);
                        if (frame.width != prior.width || frame.height != prior.height || hash != prior.hash ||
                            (!prior.selected_rgb.empty() && frame.rgb != prior.selected_rgb))
                            throw std::runtime_error("Pipeline A/B/A changed frame " + std::to_string(index));
                    }
                    const bool selected = index == 0 || index == frame_count / 2 || index + 1 == frame_count;
                    records.push_back({frame.width, frame.height, hash,
                        retain_selected && selected ? std::move(frame.rgb) : std::vector<std::byte>{}});
                });
                if (records.size() != frame_count || (expected && records.size() != expected->size()))
                    throw std::runtime_error("Pipeline frame count does not match ceil(samples/640)");
                return records;
            };
            const auto first = run(input, nullptr, true);
            auto changed = input;
            changed.resize(input.size() / 2);
            for (auto & x : changed) x *= .8f;
            const auto second = run(changed, nullptr, false);
            bool content_changed = false;
            for (size_t i = 0; i < second.size(); ++i) {
                if (first[i].width != second[i].width || first[i].height != second[i].height)
                    throw std::runtime_error("Pipeline B changed RGB dimensions");
                content_changed = content_changed || first[i].hash != second[i].hash;
            }
            if (!content_changed) throw std::runtime_error("Pipeline B did not change any overlapping RGB frame");
            run(input, &first, false);
            if (options.count("--portrait-alt")) {
                source = pipeline.prepare_source(options.at("--portrait-alt"), false, true, false, false);
                const auto alternate = run(changed, nullptr, false);
                bool different = false;
                for (size_t i = 0; i < alternate.size(); ++i)
                    different = different || alternate[i].hash != second[i].hash;
                if (!different) throw std::runtime_error("Pipeline ignored the replacement portrait");
                source = pipeline.prepare_source(options.at("--portrait"), false, true, false, false);
                run(input, &first, false);
                engine::debug::trace_log_scalar("talkinghead.pipeline.lifecycle.source_replacement", true);
            }
            engine::debug::trace_log_scalar("talkinghead.pipeline.lifecycle.a_frames", first.size());
            engine::debug::trace_log_scalar("talkinghead.pipeline.lifecycle.b_frames", second.size());
            engine::debug::trace_log_scalar("talkinghead.pipeline.lifecycle.hash_all_selected_bytes", true);
        } else {
            engine::modules::LivePortraitRuntimeConfig config;
            config.hourglass_blocks = static_cast<int>(engine::io::json::require_i64(assets->config, "hourglass_blocks"));
            config.motion_down = static_cast<int>(engine::io::json::require_i64(assets->config, "motion_down"));
            if (options.count("--precision") && options.at("--precision") == "f16") {
                config.cudnn = true; config.f16_activations = true;
                config.weight_type = engine::assets::TensorStorageType::F16;
            }
            engine::modules::LivePortraitRuntime portrait(*assets->renderer, execution, config);
            if (mode == "source") {
                th::PortraitPreparationRuntime preparation(execution, assets);
                const auto image = reference->require_f32("source/0000/original_rgb");
                const auto shape = reference->require_metadata("source/0000/original_rgb").shape;
                std::vector<uint8_t> pixels(image.size());
                std::transform(image.begin(), image.end(), pixels.begin(), [](float x) { return static_cast<uint8_t>(x); });
                th::SourceComposition composition;
                std::array<float, 8> eyes;
                const auto prepared = preparation.prepare_rgb(pixels.data(), static_cast<int>(shape[0]),
                    static_cast<int>(shape[1]), shape[1] * 3, true, &eyes, nullptr, &composition);
                const auto expected_transform = reference->require_f32("source/0000/crop_to_original");
                const std::vector<float> transform(composition.crop_to_source.begin(), composition.crop_to_source.end());
                engine::debug::trace_log_f32("talkinghead.source.crop_to_original.actual", {2, 3}, transform);
                engine::debug::trace_log_f32("talkinghead.source.crop_to_original.expected",
                    {static_cast<int64_t>(expected_transform.size())}, expected_transform);
                engine::debug::trace_log_f32("talkinghead.source.eyes.actual", {8}, {eyes.begin(), eyes.end()});
                check("source/0000/prepared_rgb", prepared);
            } else if (mode == "appearance") {
                const auto input = reference->require_f32("source/0000/prepared_rgb");
                const auto actual = portrait.extract_appearance(input);
                check("source/0000/appearance", actual);
                if (portrait.extract_appearance(input) != actual) throw std::runtime_error("Appearance reuse changed output");
            } else if (mode == "stitch") {
                check("stitch/output", portrait.stitch_keypoints(reference->require_f32("stitch/source"),
                                                               reference->require_f32("stitch/driving")));
            } else if (mode == "motion") {
                th::ConvNeXtMotionRuntime motion(*assets->portrait_motion, execution);
                const auto image = reference->require_f32("source/0000/prepared_rgb");
                const auto actual = motion.extract(image);
                const char * keys[] = {"pitch", "yaw", "roll", "t", "exp", "scale", "kp"};
                for (size_t i = 0; i < actual.size(); ++i) check(std::string("source/0000/motion_raw/") + keys[i], actual[i]);
                auto changed = image;
                for (auto & value : changed) value *= .8f;
                if (motion.extract(changed) == actual) throw std::runtime_error("Source motion ignored image content");
                if (motion.extract(image) != actual) throw std::runtime_error("Source motion A/B/A changed output");
            } else {
                const auto prefix = options.count("--frame") ? "frame/" + options.at("--frame") + "/" : std::string("frame/0000/");
                const auto appearance = reference->require_f32(prefix + "appearance");
                const auto source = reference->require_f32(prefix + "kp_source");
                const auto driving = reference->require_f32(prefix + "kp_driving");
                if (mode == "warp") {
                    check(prefix + "warped", portrait.warp_features(appearance, source, driving));
                } else if (mode == "decode") {
                    check(prefix + "decoded", portrait.decode_features(reference->require_f32(prefix + "warped")));
                } else throw std::invalid_argument("Unknown component mode");
            }
        }
        engine::debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(started));
        return 0;
    } catch (const std::exception & error) {
        engine::debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(started));
        std::cerr << error.what() << '\n'; return 1;
    }
}
