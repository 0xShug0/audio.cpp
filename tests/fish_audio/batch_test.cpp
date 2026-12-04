// Fish Audio S2 native batching test (model test: needs a Fish Audio S2 checkpoint). Exits non-zero when a
// check fails.
//
// Four voice-cloned requests of different lengths (public-domain text, the repository's sample voice), each
// with its own seed, through an offline session:
//   - batch_of_one: run_batch({r}) equals run(r) bit for bit (a lone request takes the single-sequence path).
//   - quality, per batch size 2, 3 (padded to 4) and 4: every result is finite audio with a speaking rate and a
//     level in a plausible range. Batched sequences are not token-identical to run() (the batched slow step
//     rounds attention differently), so the audio is checked, not compared; check its words with an ASR model
//     (see README.md).
//   - repeat: the same batch again gives the same audio for every request (each lane keeps its own seeded
//     sampler).
//   - retire: results are reported as each sequence ends; in the batch of 4 the shortest request is reported
//     first and the longest last.
//   - speed: run_batch() of the requests is faster than run() of each in turn.
//   - memory: device memory in use after each batch size, against the single-request runs (reported, with a
//     loose bound of 512 MiB per lane).
//
// Usage (one command):
//   fish_audio_batch_test --model models/Fish-Audio-S2-Pro-GGUF/fish-audio-s2-pro-q8_0.gguf
//     --voice-ref assets/resources/b.wav
//     --reference-text "Some call me nature. Others call me Mother Nature. I have been here for over four and a half billion years."
//     [--backend cuda] [--device 0] [--threads 8]

#include "engine/framework/audio/wav_reader.h"
#include "engine/framework/runtime/registry.h"
#include "engine/framework/runtime/session.h"

#include <ggml-backend.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace rt = engine::runtime;
using Clock = std::chrono::steady_clock;

std::optional<std::string> find_arg(int argc, char ** argv, const std::string & name) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (argv[i] == name) {
            return std::string(argv[i + 1]);
        }
    }
    return std::nullopt;
}

engine::core::BackendType parse_backend(const std::string & value) {
    if (value == "cuda") return engine::core::BackendType::Cuda;
    if (value == "hip") return engine::core::BackendType::Hip;
    throw std::runtime_error("fish_audio_batch_test needs a backend with the device fast-AR sampler (cuda or hip)");
}

// Public-domain text: Carroll, Austen, Melville, Dickens. Different lengths, so the lanes end at different times.
struct Spec {
    const char * text;
    const char * seed;
};
const std::vector<Spec> kSpecs = {
    {"Alice was beginning to get very tired of sitting by her sister on the bank, and of having nothing to do.", "11"},
    {"It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want "
     "of a wife.", "12"},
    {"Call me Ishmael.", "13"},
    {"It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of "
     "foolishness, it was the epoch of belief, it was the epoch of incredulity.", "14"},
};

int failures = 0;

void check(bool ok, const std::string & what) {
    std::cout << (ok ? "PASS " : "FAIL ") << what << "\n";
    if (!ok) ++failures;
}

double seconds_of(const rt::TaskResult & result) {
    const auto & audio = *result.audio_output;
    return static_cast<double>(audio.samples.size()) / audio.channels / audio.sample_rate;
}

// Finite, non-empty audio at a speaking rate and level plausible for the text.
void check_quality(const std::string & label, const rt::TaskResult & result, const std::string & text) {
    if (!result.audio_output.has_value() || result.audio_output->samples.empty()) {
        check(false, label + ": no audio");
        return;
    }
    const auto & samples = result.audio_output->samples;
    double energy = 0.0;
    bool finite = true;
    for (const float sample : samples) {
        finite = finite && std::isfinite(sample);
        energy += static_cast<double>(sample) * sample;
    }
    const double rms = std::sqrt(energy / static_cast<double>(samples.size()));
    const double seconds = seconds_of(result);
    const double per_char = seconds / static_cast<double>(text.size());
    std::cout << "  " << label << ": " << seconds << " s, " << per_char << " s/char, rms " << rms << "\n";
    check(finite && rms > 0.005 && rms < 0.5 && per_char > 0.03 && per_char < 0.2, label + " quality");
}

bool identical(const rt::TaskResult & lhs, const rt::TaskResult & rhs) {
    return lhs.audio_output.has_value() && rhs.audio_output.has_value() &&
        lhs.audio_output->samples == rhs.audio_output->samples;
}

int64_t device_used_mib() {
    ggml_backend_dev_t device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (device == nullptr) return -1;
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    ggml_backend_dev_memory(device, &free_bytes, &total_bytes);
    return static_cast<int64_t>((total_bytes - free_bytes) >> 20);
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        const auto model_path = find_arg(argc, argv, "--model");
        const auto voice_ref = find_arg(argc, argv, "--voice-ref");
        const auto reference_text = find_arg(argc, argv, "--reference-text");
        if (!model_path || !voice_ref || !reference_text) {
            std::cerr << "usage: fish_audio_batch_test --model <gguf|dir> --voice-ref <wav> --reference-text <text>"
                         " [--backend cuda|hip] [--device 0] [--threads 8]\n";
            return 2;
        }
        rt::ModelLoadRequest load_request;
        load_request.model_path = *model_path;
        load_request.family_hint = "fish_audio";
        auto registry = std::make_unique<rt::ModelRegistry>(rt::make_default_registry());
        auto model = registry->load(load_request);
        rt::SessionOptions session_options;
        session_options.backend.type = parse_backend(find_arg(argc, argv, "--backend").value_or("cuda"));
        session_options.backend.device = std::stoi(find_arg(argc, argv, "--device").value_or("0"));
        session_options.backend.threads = std::stoi(find_arg(argc, argv, "--threads").value_or("8"));
        auto session = model->create_task_session(
            rt::TaskSpec{rt::VoiceTaskKind::VoiceCloning, rt::RunMode::Offline}, session_options);
        auto * offline = dynamic_cast<rt::IOfflineVoiceTaskSession *>(session.get());
        auto * batched = dynamic_cast<rt::IBatchedOfflineVoiceTaskSession *>(session.get());
        if (offline == nullptr || batched == nullptr) {
            throw std::runtime_error("Fish Audio session must implement run() and run_batch()");
        }

        const auto wav = engine::audio::read_wav_f32(std::filesystem::path(*voice_ref));
        std::vector<rt::TaskRequest> requests;
        for (const auto & spec : kSpecs) {
            rt::TaskRequest request;
            request.text_input = rt::Transcript{spec.text, ""};
            request.voice = rt::VoiceCondition{};
            request.voice->speaker = rt::VoiceReference{};
            request.voice->speaker->audio = rt::AudioBuffer{wav.sample_rate, wav.channels, wav.samples};
            request.options["reference_text"] = *reference_text;
            request.options["seed"] = spec.seed;
            requests.push_back(std::move(request));
        }
        session->prepare(rt::build_preparation_request(requests.front()));

        // Single-request runs: the reference for batch_of_one and the sequential time for the speed check.
        std::vector<rt::TaskResult> single;
        std::vector<double> single_s;
        for (const auto & request : requests) {
            const auto start = Clock::now();
            single.push_back(offline->run(request));
            single_s.push_back(std::chrono::duration<double>(Clock::now() - start).count());
        }
        const int64_t single_mib = device_used_mib();
        std::cout << "single: device memory in use " << single_mib << " MiB\n";

        const auto lone = batched->run_batch({requests[0]});
        check(lone.size() == 1 && identical(lone[0], single[0]), "batch_of_one: run_batch({r}) equals run(r)");

        for (const size_t count : {size_t{2}, size_t{3}, size_t{4}}) {
            const std::vector<rt::TaskRequest> batch(requests.begin(), requests.begin() + static_cast<std::ptrdiff_t>(count));
            std::vector<rt::TaskResult> results(count);
            std::vector<size_t> order;
            const auto start = Clock::now();
            batched->run_batch(batch, [&](size_t index, rt::TaskResult result) {
                order.push_back(index);
                results.at(index) = std::move(result);
            });
            const double wall = std::chrono::duration<double>(Clock::now() - start).count();
            const std::string label = "batch " + std::to_string(count);
            check(order.size() == count, label + ": one result per request");
            double audio_s = 0.0;
            double sequential_s = 0.0;
            for (size_t i = 0; i < count; ++i) {
                check_quality(label + " request " + std::to_string(i), results[i], kSpecs[i].text);
                audio_s += results[i].audio_output ? seconds_of(results[i]) : 0.0;
                sequential_s += single_s[i];
            }
            const int64_t used_mib = device_used_mib();
            std::cout << "  " << label << ": wall " << wall << " s for " << audio_s << " s of audio (RTF "
                      << wall / audio_s << "), run() in turn " << sequential_s << " s, speed-up "
                      << sequential_s / wall << ", device memory in use " << used_mib << " MiB ("
                      << used_mib - single_mib << " MiB over the single runs)\n";
            check(wall < sequential_s, label + " speed: run_batch() faster than run() in turn");
            const int64_t lanes = count <= 2 ? 2 : 4;
            check(single_mib < 0 || used_mib - single_mib < 512 * lanes, label + " memory within 512 MiB per lane");

            const auto again = batched->run_batch(batch);
            bool same = again.size() == count;
            for (size_t i = 0; same && i < count; ++i) {
                same = identical(again[i], results[i]);
            }
            check(same, label + " repeat: the same batch gives the same audio");
            if (count == 4) {
                // kSpecs: 2 is the shortest text, 3 the longest.
                check(order.front() == 2 && order.back() == 3,
                      label + " retire: the shortest request is reported first and the longest last");
            }
        }
        std::cout << (failures == 0 ? "OK" : "FAILED") << " (" << failures << " failures)\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception & error) {
        std::cerr << "fish_audio_batch_test failed: " << error.what() << "\n";
        return 1;
    }
}
