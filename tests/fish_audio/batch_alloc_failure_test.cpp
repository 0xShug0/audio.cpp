// Fish Audio S2 native batching: a batch graph whose construction fails part-way frees what it had allocated
// (model test: needs a Fish Audio S2 checkpoint and a CUDA device; Linux, linked with --wrap=cudaMalloc and
// --wrap=cudaFree). Exits non-zero when a check fails.
//
// The test wraps cudaMalloc/cudaFree: while armed, the k-th cudaMalloc fails with cudaErrorMemoryAllocation and
// every allocation that succeeds is tracked until it is freed. For k = 1, 2, ... it calls run_batch() until the
// batch graphs build (the next failure is past them), and after each failed construction every byte allocated
// since arming must have been freed again.
//   - step: with the fast graph already built for batch 2 (a warm-up batch with a short max_new_tokens), a batch
//     of 2 at the default max_new_tokens needs a larger slow-step graph, so only BatchStepGraph is rebuilt: its KV
//     state, mask and graph buffer allocations fail in turn.
//   - fast: a batch of 4 rebuilds BatchFastGraph: its KV state, graph buffer, sampler result and embedding table
//     allocations fail in turn (checked when the failure is in the fast graph; once it is built it is kept).
// Afterwards run_batch() returns audio for every request.
//
// Usage (one command):
//   fish_audio_batch_alloc_failure_test --model models/Fish-Audio-S2-Pro-GGUF/fish-audio-s2-pro-q8_0.gguf
//     --voice-ref assets/resources/b.wav
//     --reference-text "Some call me nature. Others call me Mother Nature. I have been here for over four and a half billion years."
//     [--device 0] [--threads 8]

#include "engine/framework/audio/wav_reader.h"
#include "engine/framework/runtime/registry.h"
#include "engine/framework/runtime/session.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" {
int __real_cudaMalloc(void ** ptr, size_t size);
int __real_cudaFree(void * ptr);
int __wrap_cudaMalloc(void ** ptr, size_t size);
int __wrap_cudaFree(void * ptr);
}

namespace {

constexpr int kCudaErrorMemoryAllocation = 2;

struct AllocationInjector {
    std::mutex mutex;
    bool armed = false;
    int64_t calls = 0;
    int64_t fail_at = 0;
    std::map<void *, size_t> live;  // allocated while armed and not freed yet
};

AllocationInjector & injector() {
    static AllocationInjector instance;
    return instance;
}

}  // namespace

extern "C" int __wrap_cudaMalloc(void ** ptr, size_t size) {
    auto & state = injector();
    std::lock_guard<std::mutex> lock(state.mutex);
    if (state.armed && ++state.calls == state.fail_at) {
        *ptr = nullptr;
        return kCudaErrorMemoryAllocation;
    }
    const int status = __real_cudaMalloc(ptr, size);
    if (status == 0 && state.armed) {
        state.live[*ptr] = size;
    }
    return status;
}

extern "C" int __wrap_cudaFree(void * ptr) {
    {
        auto & state = injector();
        std::lock_guard<std::mutex> lock(state.mutex);
        state.live.erase(ptr);
    }
    return __real_cudaFree(ptr);
}

namespace {

namespace rt = engine::runtime;

std::optional<std::string> find_arg(int argc, char ** argv, const std::string & name) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (argv[i] == name) {
            return std::string(argv[i + 1]);
        }
    }
    return std::nullopt;
}

bool contains(const std::string & text, const char * part) { return text.find(part) != std::string::npos; }

bool fast_graph_failure(const std::string & error) {
    return contains(error, "batched fast AR") || contains(error, "Fish sampler") || contains(error, "Fish embedding");
}

bool step_graph_failure(const std::string & error) {
    return contains(error, "batched AR step") || contains(error, "batched AR mask");
}

struct Attempt {
    std::string error;  // empty: run_batch() returned
    size_t leaked = 0;  // bytes allocated while armed and still allocated afterwards
};

int failures = 0;

void check(bool ok, const std::string & what) {
    std::cout << (ok ? "PASS " : "FAIL ") << what << "\n";
    if (!ok) ++failures;
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        const auto model_path = find_arg(argc, argv, "--model");
        const auto voice_ref = find_arg(argc, argv, "--voice-ref");
        const auto reference_text = find_arg(argc, argv, "--reference-text");
        if (!model_path || !voice_ref || !reference_text) {
            std::cerr << "usage: fish_audio_batch_alloc_failure_test --model <gguf|dir> --voice-ref <wav>"
                         " --reference-text <text> [--device 0] [--threads 8]\n";
            return 2;
        }
        rt::ModelLoadRequest load_request;
        load_request.model_path = *model_path;
        load_request.family_hint = "fish_audio";
        auto registry = std::make_unique<rt::ModelRegistry>(rt::make_default_registry());
        auto model = registry->load(load_request);
        rt::SessionOptions session_options;
        session_options.backend.type = engine::core::BackendType::Cuda;
        session_options.backend.device = std::stoi(find_arg(argc, argv, "--device").value_or("0"));
        session_options.backend.threads = std::stoi(find_arg(argc, argv, "--threads").value_or("8"));
        auto session = model->create_task_session(
            rt::TaskSpec{rt::VoiceTaskKind::VoiceCloning, rt::RunMode::Offline}, session_options);
        auto * batched = dynamic_cast<rt::IBatchedOfflineVoiceTaskSession *>(session.get());
        if (batched == nullptr) {
            throw std::runtime_error("Fish Audio session must implement run_batch()");
        }

        const auto wav = engine::audio::read_wav_f32(std::filesystem::path(*voice_ref));
        const auto make_requests = [&](size_t count, const char * max_new_tokens) {
            static const char * kTexts[] = {
                "Alice was beginning to get very tired of sitting by her sister on the bank.",
                "Call me Ishmael.",
                "It is a truth universally acknowledged.",
                "It was the best of times, it was the worst of times.",
            };
            std::vector<rt::TaskRequest> requests;
            for (size_t i = 0; i < count; ++i) {
                rt::TaskRequest request;
                request.text_input = rt::Transcript{kTexts[i], ""};
                request.voice = rt::VoiceCondition{};
                request.voice->speaker = rt::VoiceReference{};
                request.voice->speaker->audio = rt::AudioBuffer{wav.sample_rate, wav.channels, wav.samples};
                request.options["reference_text"] = *reference_text;
                request.options["seed"] = std::to_string(7 + i);
                if (max_new_tokens != nullptr) {
                    request.options["max_new_tokens"] = max_new_tokens;
                }
                requests.push_back(std::move(request));
            }
            return requests;
        };
        const auto short_pair = make_requests(2, "64");
        const auto pair = make_requests(2, nullptr);
        const auto four = make_requests(4, nullptr);
        session->prepare(rt::build_preparation_request(pair.front()));
        // Warm-up: the single path's constants and the batch graphs' constants are uploaded, and the batch-2 graphs
        // are built with a small slow-step capacity.
        batched->run_batch(four);
        batched->run_batch(short_pair);

        const auto attempt = [&](const std::vector<rt::TaskRequest> & requests, int64_t fail_at) {
            auto & state = injector();
            {
                std::lock_guard<std::mutex> lock(state.mutex);
                state.armed = true;
                state.calls = 0;
                state.fail_at = fail_at;
                state.live.clear();
            }
            Attempt out;
            try {
                batched->run_batch(requests);
            } catch (const std::exception & error) {
                out.error = error.what();
                if (out.error.empty()) out.error = "(empty error)";
            }
            std::lock_guard<std::mutex> lock(state.mutex);
            state.armed = false;
            for (const auto & [ptr, size] : state.live) {
                out.leaked += size;
            }
            state.live.clear();
            return out;
        };

        const auto sweep = [&](const std::string & label, const std::vector<rt::TaskRequest> & requests,
                               const std::function<bool(const std::string &)> & checked) {
            int tested = 0;
            for (int64_t fail_at = 1; fail_at <= 32; ++fail_at) {
                const Attempt result = attempt(requests, fail_at);
                const bool in_batch_graphs = fast_graph_failure(result.error) || step_graph_failure(result.error);
                std::cout << "  " << label << " cudaMalloc #" << fail_at << " fails: "
                          << (result.error.empty() ? std::string("run_batch() returned") : result.error)
                          << "; " << result.leaked << " bytes not freed\n";
                if (!in_batch_graphs) {
                    break;  // past the batch graphs' construction
                }
                if (checked(result.error)) {
                    ++tested;
                    check(result.leaked == 0, label + ": allocation #" + std::to_string(fail_at) +
                                                  " failing frees everything allocated before it (" +
                                                  std::to_string(result.leaked >> 20) + " MiB left)");
                }
            }
            check(tested >= 2, label + ": construction failed part-way at least twice (" + std::to_string(tested) +
                                   " failures checked)");
        };
        sweep("step", pair, step_graph_failure);
        sweep("fast", four, fast_graph_failure);

        const auto results = batched->run_batch(pair);
        bool audio = results.size() == pair.size();
        for (const auto & result : results) {
            audio = audio && result.audio_output.has_value() && !result.audio_output->samples.empty();
        }
        check(audio, "run_batch() after the failed constructions returns audio for every request");
        std::cout << (failures == 0 ? "OK" : "FAILED") << " (" << failures << " failures)\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception & error) {
        std::cerr << "fish_audio_batch_alloc_failure_test failed: " << error.what() << "\n";
        return 1;
    }
}
