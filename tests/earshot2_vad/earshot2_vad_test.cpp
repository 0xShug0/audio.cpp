#include "engine/framework/audio/chunking.h"
#include "engine/framework/audio/conversion.h"
#include "engine/framework/debug/trace.h"
#include "engine/framework/io/json.h"
#include "engine/framework/runtime/registry.h"
#include "engine/community_models/earshot_vad/earshot2.h"
#include "engine/community_models/earshot_vad/session.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#ifndef ENGINE_REPO_ROOT
#define ENGINE_REPO_ROOT "."
#endif

namespace {

namespace ev = engine::community_models::earshot_vad::v2;
namespace rt = engine::runtime;

std::filesystem::path repo_path(const std::string & relative) {
    return std::filesystem::path(ENGINE_REPO_ROOT) / relative;
}

std::filesystem::path model_dir() {
    return repo_path("assets/framework/models/earshot2_vad");
}

void require(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <class F>
bool throws(F && f) {
    try {
        f();
    } catch (const std::runtime_error &) {
        return true;
    }
    return false;
}

std::shared_ptr<const ev::EarshotWeights> weights() {
    return ev::load_earshot_weights_cached(ev::resolve_earshot_assets(model_dir()).checkpoint_path);
}

std::vector<ev::EarshotIsa> supported_isas() {
    std::vector<ev::EarshotIsa> out;
    for (const auto isa : {ev::EarshotIsa::Baseline, ev::EarshotIsa::Avx2, ev::EarshotIsa::Avx512}) {
        try {
            out.push_back(ev::resolve_earshot_isa(isa));
        } catch (const std::runtime_error &) {
        }
    }
    return out;
}

std::vector<float> load_wav(const std::string & relative) {
    return engine::audio::read_wav_f32_as_mono_linear_resampled(repo_path(relative), ev::kSampleRate);
}

const std::vector<float> & speech() {
    static const auto audio = load_wav("assets/asr_validation/librispeech/librispeech_test_clean_6930-75918-0001.wav");
    return audio;
}

std::vector<float> score(const std::vector<float> & audio, int threads = 1, ev::EarshotIsa isa = ev::EarshotIsa::Auto) {
    return ev::score_earshot_frames(weights(), audio.data(), static_cast<int64_t>(audio.size()), threads, isa);
}

// One model for the whole run; every session comes from it.
rt::ILoadedVoiceModel & model() {
    static const auto loaded = rt::make_default_registry().load(model_dir());
    return *loaded;
}

std::unique_ptr<rt::IVoiceTaskSession> open_session(rt::RunMode mode, const rt::SessionOptions & options = {}) {
    auto session = model().create_task_session({rt::VoiceTaskKind::Vad, mode}, options);
    session->prepare({});
    return session;
}

std::vector<rt::SpeechSegment> run_offline(const rt::AudioBuffer & audio) {
    const auto session = open_session(rt::RunMode::Offline);
    rt::TaskRequest request;
    request.audio_input = audio;
    return dynamic_cast<rt::IOfflineVoiceTaskSession &>(*session).run(request).speech_segments;
}

struct Streamed {
    std::vector<rt::SpeechSegment> segments;
    size_t starts = 0;
    size_t ends = 0;
};

Streamed run_streaming(const std::vector<float> & audio, size_t chunk) {
    const auto session = open_session(rt::RunMode::Streaming);
    auto & streaming = dynamic_cast<rt::IStreamingVoiceTaskSession &>(*session);
    streaming.start_stream({});
    Streamed out;
    for (size_t offset = 0; offset < audio.size(); offset += chunk) {
        rt::AudioChunk piece;
        piece.sample_rate = ev::kSampleRate;
        piece.channels = 1;
        piece.start_sample = static_cast<int64_t>(offset);
        piece.samples.assign(audio.begin() + offset, audio.begin() + std::min(audio.size(), offset + chunk));
        for (const auto & event : streaming.process_audio_chunk(piece).voice_activity) {
            out.starts += event.kind == rt::VoiceActivityEvent::Kind::SpeechStart;
            if (event.kind == rt::VoiceActivityEvent::Kind::SpeechEnd) {
                require(event.segment.has_value(), "SpeechEnd without segment");
                ++out.ends;
            }
        }
    }
    out.segments = streaming.finish_stream().speech_segments;
    return out;
}

void test_upstream_parity() {
    // upstream_reference.json holds what earshot2_reference (reference_rs, Earshot 2.0.0) prints for each
    // wav: num_samples, scores_q15 and segments. Regenerate it from that binary, never from this port.
    const auto reference = engine::io::json::parse_jsonc_file(repo_path("tests/earshot2_vad/upstream_reference.json"));
    bool upstream_overlaps = false;
    for (const auto & file : reference.find("files")->as_array()) {
        const auto wav = file.find("wav")->as_string();
        const auto audio = load_wav(wav);
        require(static_cast<int64_t>(audio.size()) == file.find("num_samples")->as_i64(), wav + ": sample count");
        const auto & expected = file.find("scores_q15")->as_array();
        const auto scores = score(audio);
        require(scores.size() == expected.size(), wav + ": frame count");
        // The scores are upstream's Q15 integers over 32768, exactly.
        for (size_t i = 0; i < scores.size(); ++i) {
            require(scores[i] == static_cast<float>(expected[i].as_i64()) / 32768.0f,
                    wav + ": score of frame " + std::to_string(i) + " differs from upstream");
        }

        for (const auto isa : supported_isas()) {
            require(score(audio, 1, isa) == scores, wav + ": " + ev::earshot_kernel_name(isa) + " scores differ");
        }

        // Segments equal upstream's, except that upstream lets the preroll of a
        // segment reach back into the one before it; here it starts where that one ended.
        const auto segments = ev::segment_earshot_scores(scores, ev::EarshotSegmenterConfig{});
        const auto & expected_segments = file.find("segments")->as_array();
        require(segments.size() == expected_segments.size(), wav + ": segment count");
        int64_t last_end = 0;
        for (size_t i = 0; i < segments.size(); ++i) {
            const auto & pair = expected_segments[i].as_array();
            upstream_overlaps = upstream_overlaps || pair[0].as_i64() < last_end;
            require(segments[i].start_frame * ev::kFrameSize == std::max(pair[0].as_i64(), last_end) &&
                        segments[i].end_frame * ev::kFrameSize == pair[1].as_i64(),
                    wav + ": segment " + std::to_string(i) + " differs from upstream");
            last_end = pair[1].as_i64();
        }
    }
    require(upstream_overlaps, "the reference no longer has overlapping upstream segments to check");
}

void test_trailing_segment_kept() {
    // This clip ends mid-speech. The open segment is reported, as upstream does,
    // and reaches the last sample; keep_trailing_segment=false drops it.
    const auto audio = load_wav("assets/asr_validation/librispeech/librispeech_test_clean_6930-75918-0000.wav");
    const auto segments = run_offline({ev::kSampleRate, 1, audio});
    require(!segments.empty(), "expected speech segments");
    require(segments.back().span.end_sample == static_cast<int64_t>(audio.size()), "trailing segment must reach the end");
    require(segments.back().confidence > 0.5f, "trailing segment looks wrong");
    ev::EarshotSegmenterConfig drop;
    drop.keep_trailing_segment = false;
    require(ev::segment_earshot_scores(score(audio), drop).size() + 1 == segments.size(),
            "keep_trailing_segment=false must drop only the open segment");
}

void test_streaming_matches_offline() {
    const auto & audio = speech();
    const auto offline = run_offline({ev::kSampleRate, 1, audio});
    require(offline.size() >= 2, "expected several segments");
    for (const size_t chunk : {size_t{1}, size_t{100}, size_t{256}, size_t{4000}}) {
        const auto run = run_streaming(audio, chunk);
        const auto & streamed = run.segments;
        require(streamed.size() == offline.size(), "streaming segment count, chunk " + std::to_string(chunk));
        for (size_t i = 0; i < streamed.size(); ++i) {
            require(streamed[i].span.start_sample == offline[i].span.start_sample &&
                        streamed[i].span.end_sample == offline[i].span.end_sample,
                    "streaming segment differs, chunk " + std::to_string(chunk));
        }
        // A segment closed inside the stream has a SpeechEnd event; one still open at the end has none.
        const size_t open_at_end =
            !streamed.empty() && streamed.back().span.end_sample == static_cast<int64_t>(audio.size()) ? 1 : 0;
        require(run.ends + open_at_end == streamed.size(), "SpeechEnd events do not match the segments, chunk " + std::to_string(chunk));
    }
    // Streaming takes mono only (the driver counts interleaved samples).
    const auto session = open_session(rt::RunMode::Streaming);
    auto & streaming = dynamic_cast<rt::IStreamingVoiceTaskSession &>(*session);
    streaming.start_stream({});
    require(throws([&] { (void)streaming.process_audio_chunk({ev::kSampleRate, 2, 0, std::vector<float>(512, 0.0f)}); }),
            "stereo streaming chunk accepted");
    // Every segment in the final result was announced by a SpeechStart event, including a
    // trailing segment closed by finalize() right at the minimum duration.
    for (int64_t frames = 30; frames <= 50; ++frames) {
        const std::vector<float> cut(audio.begin(), audio.begin() + frames * ev::kFrameSize);
        const auto run = run_streaming(cut, 256);
        require(run.starts == run.segments.size(),
                "segment without SpeechStart event at " + std::to_string(frames) + " frames");
    }
}

void test_silence_and_noise() {
    std::vector<float> silence(ev::kSampleRate * 5, 0.0f);
    require(run_offline({ev::kSampleRate, 1, silence}).empty(), "silence produced segments");
    std::mt19937 rng(7);
    std::normal_distribution<float> noise(0.0f, 0.01f);
    std::vector<float> hiss(ev::kSampleRate * 5);
    for (auto & sample : hiss) {
        sample = noise(rng);
    }
    require(run_offline({ev::kSampleRate, 1, hiss}).empty(), "white noise produced segments");
    require(run_offline({ev::kSampleRate, 1, std::vector<float>(100, 0.0f)}).empty(), "short input produced segments");
}

void test_stereo_resampled_input() {
    const auto & audio = speech();
    const auto reference = run_offline({ev::kSampleRate, 1, audio});
    // 48 kHz interleaved stereo via linear upsampling.
    const auto upsampled = engine::audio::convert_interleaved_audio_to_mono_linear_resampled(audio, 16000, 1, 48000);
    std::vector<float> stereo(upsampled.size() * 2);
    for (size_t i = 0; i < upsampled.size(); ++i) {
        stereo[2 * i] = upsampled[i];
        stereo[2 * i + 1] = upsampled[i];
    }
    const auto segments = run_offline({48000, 2, stereo});
    require(segments.size() == reference.size(), "48 kHz stereo segment count");
    for (size_t i = 0; i < segments.size(); ++i) {
        const auto tolerance = 2 * ev::kFrameSize * 3;
        require(std::abs(segments[i].span.start_sample - reference[i].span.start_sample * 3) <= tolerance &&
                    std::abs(segments[i].span.end_sample - reference[i].span.end_sample * 3) <= tolerance,
                "48 kHz stereo spans are not mapped back to input samples");
    }
}

void test_options() {
    const auto config = ev::earshot_config_from_options({
        {"threshold", "0.7"},
        {"neg_threshold", "0.3"},
        {"speech_pad_ms", "0"},
        {"min_speech_duration_ms", "250"},
        {"min_silence_duration_ms", "100"},
        {"earshot2_vad.keep_trailing_segment", "false"},
    });
    require(config.threshold == 0.7f && config.neg_threshold == 0.3f, "threshold options");
    require(config.preroll_frames == 0 && config.min_duration_frames == 16 && config.end_delay_frames == 7, "ms options");
    require(!config.keep_trailing_segment, "keep_trailing_segment option");
    require(throws([] { (void)ev::earshot_config_from_options({{"threshold", "1.5"}}); }), "out-of-range threshold accepted");
    // Extreme settings must still give well-formed, ordered spans.
    const auto scores = score(speech());
    const auto loose = ev::earshot_config_from_options({{"speech_pad_ms", "0"}, {"min_speech_duration_ms", "0"},
                                                         {"start_delay_ms", "0"}, {"min_silence_duration_ms", "0"}});
    const auto segments = ev::segment_earshot_scores(scores, loose);
    require(!segments.empty(), "loose options produced no segments");
    for (const auto & segment : segments) {
        require(segment.end_frame > segment.start_frame, "empty segment with loose options");
        require(segment.end_frame <= static_cast<int64_t>(scores.size()), "segment past the end");
    }
    // Lowering only the threshold must not leave the decay threshold above it: a steady
    // score between the two would open a segment and close it again every few frames.
    const std::vector<float> steady(60, 0.4f);
    require(ev::segment_earshot_scores(steady, ev::earshot_config_from_options({{"threshold", "0.3"}})).size() == 1,
            "a threshold below the default neg_threshold split one steady segment");
    const auto defaults = ev::earshot_config_from_options({});
    require(defaults.preroll_frames == 5 && defaults.min_duration_frames == 6 && defaults.start_delay_frames == 2 &&
                defaults.end_delay_frames == 4,
            "defaults must match upstream SegmenterOptions");
}

void test_long_input_blocks() {
    // Offline scoring runs in 4096-frame blocks. Two full blocks plus a short
    // tail (scored without threads) must match the frame-by-frame detector,
    // which has no blocks, for every thread count.
    const int64_t frames = 2 * 4096 + 100;
    std::vector<float> audio(static_cast<size_t>(frames * ev::kFrameSize) + 77);
    std::mt19937 rng(3);
    std::normal_distribution<float> noise(0.0f, 0.003f);
    for (size_t i = 0; i < audio.size(); ++i) {
        audio[i] = speech()[i % speech().size()] + noise(rng);
    }
    for (const auto isa : supported_isas()) {
        const std::string name = ev::earshot_kernel_name(isa);
        ev::EarshotDetector detector(weights(), isa);
        std::vector<float> expected(static_cast<size_t>(frames));
        for (int64_t f = 0; f < frames; ++f) {
            expected[static_cast<size_t>(f)] = detector.predict(audio.data() + f * ev::kFrameSize);
        }
        for (const int threads : {1, 3, 4, 8}) {
            require(score(audio, threads, isa) == expected,
                    name + ": long input differs from the detector, threads " + std::to_string(threads));
        }
    }
}

void test_exec_plan_isa() {
    const auto plan = [](const std::string & json) {
        return ev::earshot_isa_from_options({{"earshot2_vad.exec_plan", json}});
    };
    const auto rejects = [&](const std::string & json) { return throws([&] { (void)plan(json); }); };
    const auto best = ev::resolve_earshot_isa(ev::EarshotIsa::Auto);
    require(best != ev::EarshotIsa::Auto, "auto must resolve to a kernel set");
    require(ev::earshot_isa_from_options({}) == best, "default isa must be auto");
    require(plan(R"({"detector":{"impl":"native","backend":"cpu","params":{"isa":"auto"}}})") == best, "isa auto");
    require(plan(R"({"detector":{"params":{"isa":"baseline"}}})") == ev::EarshotIsa::Baseline, "isa baseline");
    for (const auto isa : {ev::EarshotIsa::Avx2, ev::EarshotIsa::Avx512}) {
        const std::string json = std::string(R"({"detector":{"params":{"isa":")") + ev::earshot_isa_name(isa) + "\"}}}";
        const auto supported = supported_isas();
        if (std::find(supported.begin(), supported.end(), isa) != supported.end()) {
            require(plan(json) == isa, std::string("isa ") + ev::earshot_isa_name(isa));
        } else {
            require(rejects(json), std::string("unsupported isa accepted: ") + ev::earshot_isa_name(isa));
        }
    }
    require(rejects(R"({"detector":{"params":{"isa":"sse4"}}})"), "unknown isa accepted");
    require(rejects(R"({"detector":{"params":{"isa":2}}})"), "non-string isa accepted");
    require(rejects(R"({"detector":{"params":{"threads":2}}})"), "unknown param accepted");
    require(rejects(R"({"detector":{"impl":"neon"}})"), "unknown impl accepted");
    require(rejects(R"({"detector":{"backend":"cuda"}})"), "non-cpu backend accepted");
    require(rejects(R"({"vocoder":{}})"), "unknown component accepted");

    // Each session runs the kernel set it asked for. Scores are the same for every
    // set, so check the kernel name the session logs ("earshot2_vad.kernel <name>").
    std::vector<std::string> logged;
    engine::debug::set_log_callback(
        [](engine::debug::LogLevel, const char * text, void * out) {
            const std::string_view line(text), key = "earshot2_vad.kernel ";
            if (const auto at = line.find(key); at != line.npos) {
                const auto value = line.substr(at + key.size());
                static_cast<std::vector<std::string> *>(out)->emplace_back(value.substr(0, value.find_first_of(" \r\n")));
            }
        },
        &logged);
    // Turn logging off even when a check throws.
    struct ResetLog {
        ~ResetLog() { engine::debug::set_log_callback(nullptr, nullptr); }
    } reset_log;
    for (const auto isa : supported_isas()) {
        const std::string name = ev::earshot_isa_name(isa);
        rt::SessionOptions options;
        options.options["earshot2_vad.exec_plan"] = "{\"detector\":{\"params\":{\"isa\":\"" + name + "\"}}}";
        logged.clear();
        rt::TaskRequest request;
        request.audio_input = rt::AudioBuffer{ev::kSampleRate, 1, speech()};
        (void)dynamic_cast<rt::IOfflineVoiceTaskSession &>(*open_session(rt::RunMode::Offline, options)).run(request);
        dynamic_cast<rt::IStreamingVoiceTaskSession &>(*open_session(rt::RunMode::Streaming, options)).start_stream({});
        // One line from offline scoring, one from start_stream.
        require(logged == std::vector<std::string>{name, name}, name + " session did not run the " + name + " kernels");
    }
    rt::SessionOptions bad;
    bad.options["earshot2_vad.exec_plan"] = R"({"detector":{"params":{"isa":"sse4"}}})";
    require(throws([&] { (void)open_session(rt::RunMode::Offline, bad); }), "session accepted an invalid isa");
}

void test_loader_detection() {
    require(model().metadata().family == "earshot2_vad", "registry did not pick earshot2_vad");
    const auto registry = rt::make_default_registry();
    rt::ModelLoadRequest by_alias;
    by_alias.model_path = model_dir();
    by_alias.family_hint = "earshot2";
    require(registry.load(by_alias)->metadata().family == "earshot2_vad", "earshot2 alias");
    // The Earshot 1.2.2 weights belong to the earshot_vad family, linked or not: without
    // a family hint this loader claims only its own weight file.
    const auto loader = engine::community_models::earshot_vad::make_earshot2_vad_loader();
    rt::ModelLoadRequest other;
    other.model_path = repo_path("assets/framework/models/earshot_vad");
    require(std::filesystem::exists(other.model_path / "earshot_vad.safetensors"), "Earshot 1.2.2 weights are missing");
    require(!loader->can_load(other), "earshot2_vad claimed the Earshot 1.2.2 model directory");
    other.model_path /= "earshot_vad.safetensors";
    require(!loader->can_load(other), "earshot2_vad claimed the Earshot 1.2.2 weight file");
}

void test_vad_chunk_planner() {
    // Hosts that load their VAD through the registry (e.g. gigaam_asr) feed it to the chunk planner.
    auto model = rt::make_default_registry().load(model_dir() / ev::kWeightFile);
    require(model->metadata().family == "earshot2_vad", "registry load of the earshot weight file");
    auto session = model->create_task_session({rt::VoiceTaskKind::Vad, rt::RunMode::Offline}, {});
    auto & offline = dynamic_cast<rt::IOfflineVoiceTaskSession &>(*session);
    const auto chunks = engine::audio::plan_vad_audio_chunks(
        {ev::kSampleRate, 1, speech()}, offline, engine::audio::VadAudioChunkOptions{30 * ev::kSampleRate, 8000, 4000});
    require(!chunks.empty(), "VAD chunk planner produced no chunks");
}

}  // namespace

int main() {
    std::cout << "earshot2_vad kernels (auto): " << ev::earshot_isa_name(ev::resolve_earshot_isa(ev::EarshotIsa::Auto))
              << "\n";
    const std::vector<std::pair<const char *, void (*)()>> tests = {
        {"upstream_parity", test_upstream_parity},
        {"trailing_segment_kept", test_trailing_segment_kept},
        {"streaming_matches_offline", test_streaming_matches_offline},
        {"silence_and_noise", test_silence_and_noise},
        {"stereo_resampled_input", test_stereo_resampled_input},
        {"options", test_options},
        {"long_input_blocks", test_long_input_blocks},
        {"exec_plan_isa", test_exec_plan_isa},
        {"loader_detection", test_loader_detection},
        {"vad_chunk_planner", test_vad_chunk_planner},
    };
    int failures = 0;
    for (const auto & [name, test] : tests) {
        try {
            test();
            std::cout << "[PASS] " << name << "\n";
        } catch (const std::exception & error) {
            std::cerr << "[FAIL] " << name << ": " << error.what() << "\n";
            ++failures;
        }
    }
    return failures == 0 ? 0 : 1;
}