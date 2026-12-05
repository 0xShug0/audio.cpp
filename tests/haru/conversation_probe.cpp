#include "engine/community_models/haru/conversation.h"
#include "engine/framework/audio/conversion.h"
#include "engine/framework/audio/wav_writer.h"
#include "engine/framework/core/execution_context.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace {

namespace haru = engine::community_models::haru;

void check_frame(const haru::Frame & frame, int64_t expected_index, size_t hop, bool done) {
    if (frame.index != expected_index || frame.done != done || frame.audio.sample_rate != 24000 ||
        frame.audio.channels != 1 || frame.audio.samples.size() != hop ||
        !std::all_of(frame.audio.samples.begin(), frame.audio.samples.end(),
            [](float value) { return std::isfinite(value) && value >= -1.0F && value <= 1.0F; })) {
        throw std::runtime_error("invalid Haru conversation frame");
    }
}

void compare_frames(const haru::Frame & expected, const haru::Frame & actual) {
    if (actual.index != expected.index || actual.token != expected.token || actual.text != expected.text ||
        actual.audio.samples.size() != expected.audio.samples.size()) {
        throw std::runtime_error("Haru conversations differ after interleaving");
    }
    for (size_t i = 0; i < expected.audio.samples.size(); ++i) {
        if (std::abs(expected.audio.samples[i] - actual.audio.samples[i]) > 0.0001F) {
            throw std::runtime_error("Haru interleaved conversation audio differs");
        }
    }
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 6 || argc > 7 || (argc == 7 && std::string_view(argv[6]) != "--cuda")) {
        std::cerr << "Usage: haru_conversation_probe PACKAGE INPUT.wav REFERENCE.wav OUTPUT.wav FRAMES [--cuda]\n";
        return 2;
    }
    try {
        const auto package = haru::load_package(std::filesystem::u8path(argv[1]));
        const auto hop = static_cast<size_t>(package.codec.frame_samples);
        const auto input_audio = engine::audio::read_wav_f32_as_mono_linear_resampled(
            std::filesystem::u8path(argv[2]), 24000);
        haru::ConversationOptions options;
        options.system_prompt = "You are Haru, a friendly person. Speak naturally.";
        options.reference_mono_24k = engine::audio::read_wav_f32_as_mono_linear_resampled(
            std::filesystem::u8path(argv[3]), 24000);
        options.reference_mono_24k.resize(std::min(options.reference_mono_24k.size(), size_t{3} * 24000));
        options.seed = 19;
        options.temperature = 0.0F;
        options.speak_first = true;
        options.max_frames = std::stoll(argv[5]);
        if (options.max_frames < 3 || static_cast<size_t>(options.max_frames - 1) > input_audio.size() / hop ||
            options.reference_mono_24k.empty()) {
            throw std::invalid_argument("Haru probe needs at least three frames and valid input and reference audio");
        }
        engine::core::ExecutionContext execution({argc == 7 ? engine::core::BackendType::Cuda :
            engine::core::BackendType::Cpu, 0, 8});
        const auto f32 = engine::assets::TensorStorageType::F32;
        if (!package.backbone) throw std::invalid_argument("unsupported Haru dialogue package");
        std::cout << "profile " << package.profile << ", backbone " << package.backbone_layout << std::endl;
        const auto backbone_storage = package.backbone->iq_moe ? engine::assets::TensorStorageType::Native : f32;
        const auto before_load = execution.memory_snapshot();
        const auto load_started = std::chrono::steady_clock::now();
        haru::ConversationRuntime model(package, execution, backbone_storage, f32);
        const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - load_started).count();
        const auto loaded = execution.memory_snapshot();
        std::optional<haru::Conversation> first(std::in_place, model, options);
        std::optional<haru::Conversation> second(std::in_place, model, options);
        const auto started = std::chrono::steady_clock::now();
        const auto initial = first->start();
        const double initial_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
        check_frame(initial, 0, hop, false);
        compare_frames(initial, second->start());
        std::vector<float> output = initial.audio.samples;
        std::string transcript = initial.text;
        std::vector<double> frame_ms;
        int64_t peak_sampled_bytes = loaded.used_bytes;
        for (int64_t i = 1; i < options.max_frames; ++i) {
            const auto begin = input_audio.begin() + (i - 1) * hop;
            const std::vector<float> input(begin, begin + hop);
            const auto before = std::chrono::steady_clock::now();
            const auto frame = first->step(input);
            frame_ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - before).count());
            check_frame(frame, i, hop, i + 1 == options.max_frames);
            compare_frames(frame, second->step(input));
            output.insert(output.end(), frame.audio.samples.begin(), frame.audio.samples.end());
            transcript += frame.text;
            if (i % 16 == 0) {
                const auto memory = execution.memory_snapshot();
                if (memory.available) peak_sampled_bytes = std::max(peak_sampled_bytes, memory.used_bytes);
            }
        }
        const auto peak = std::max_element(output.begin(), output.end(), [](float a, float b) {
            return std::abs(a) < std::abs(b);
        });
        if (peak == output.end() || std::abs(*peak) < 1.0e-5F || transcript.empty()) {
            throw std::runtime_error("Haru probe produced no usable audio or text");
        }
        std::sort(frame_ms.begin(), frame_ms.end());
        const size_t p95_index = (95 * (frame_ms.size() - 1) + 99) / 100;
        const double frame_budget_ms = static_cast<double>(hop) * 1000 / 24000;
        const auto warm = execution.memory_snapshot();
        first.reset();
        second.reset();
        const auto released = execution.memory_snapshot();
        {
            haru::Conversation replay(model, options);
            compare_frames(initial, replay.start());
        }
        const auto reused = execution.memory_snapshot();
        engine::audio::write_pcm16_wav(std::filesystem::u8path(argv[4]), 24000, 1, output);
        std::cout << "frames " << options.max_frames << " load_ms " << load_ms << " initial_ms " << initial_ms
                  << " step_p50_ms " << frame_ms[frame_ms.size() / 2] << " step_p95_ms " << frame_ms[p95_index]
                  << " warm_rtf " << std::accumulate(frame_ms.begin(), frame_ms.end(), 0.0) /
                        (frame_budget_ms * frame_ms.size())
                  << " late_frames " << std::count_if(frame_ms.begin(), frame_ms.end(),
                        [frame_budget_ms](double ms) { return ms > frame_budget_ms; })
                  << " sample_peak " << std::abs(*peak) << "\n";
        if (before_load.available && loaded.available && warm.available && released.available && reused.available) {
            constexpr double gib = 1024.0 * 1024 * 1024;
            std::cout << "device_used_gib before_load " << before_load.used_bytes / gib
                      << " loaded " << loaded.used_bytes / gib << " warm " << warm.used_bytes / gib
                      << " peak_sampled " << std::max(peak_sampled_bytes, warm.used_bytes) / gib
                      << " released " << released.used_bytes / gib << " reused " << reused.used_bytes / gib << "\n";
        }
        std::cout << transcript << "\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
