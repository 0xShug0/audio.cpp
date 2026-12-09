#include "engine/community_models/haru/conversation.h"
#include "engine/framework/audio/conversion.h"
#include "engine/framework/core/execution_context.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

namespace haru = engine::community_models::haru;
constexpr int sample_rate = 24000;

haru::Frame read_frame(haru::Conversation & conversation, const std::vector<float> & input,
    int64_t index, size_t hop, int64_t frame_count) {
    haru::Frame frame;
    if (index == 0) {
        frame = conversation.start();
    } else {
        const auto first = input.begin() + (index - 1) * hop;
        frame = conversation.step({first, first + hop});
    }
    if (frame.index != index || frame.done != (index + 1 == frame_count) ||
        frame.audio.sample_rate != sample_rate || frame.audio.channels != 1 || frame.audio.samples.size() != hop ||
        !std::all_of(frame.audio.samples.begin(), frame.audio.samples.end(),
            [](float sample) { return std::isfinite(sample) && std::abs(sample) <= 1.0F; })) {
        throw std::runtime_error("invalid Haru conversation frame");
    }
    return frame;
}

bool same_frame(const haru::Frame & expected, const haru::Frame & actual) {
    return expected.token == actual.token && expected.text == actual.text &&
        std::equal(expected.audio.samples.begin(), expected.audio.samples.end(), actual.audio.samples.begin(),
            [](float a, float b) { return std::abs(a - b) <= 0.0001F; });
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 6 || argc > 7 || (argc == 7 && std::string_view(argv[6]) != "--cuda")) {
        std::cerr << "Usage: haru_conversation_probe PACKAGE INPUT_A.wav INPUT_B.wav REFERENCE.wav FRAMES [--cuda]\n";
        return 2;
    }
    try {
        const auto package = haru::load_package(std::filesystem::u8path(argv[1]));
        const auto hop = static_cast<size_t>(package.codec.frame_samples);
        const auto read_audio = [](const char * path) {
            return engine::audio::read_wav_f32_as_mono_linear_resampled(std::filesystem::u8path(path), sample_rate);
        };
        const std::array input{read_audio(argv[2]), read_audio(argv[3])};
        haru::ConversationOptions options;
        options.system_prompt = "You are Haru, a friendly person. Speak naturally.";
        options.reference_mono_24k = read_audio(argv[4]);
        options.reference_mono_24k.resize(std::min(options.reference_mono_24k.size(), size_t{3} * sample_rate));
        options.seed = 19;
        options.temperature = 0.0F;
        options.speak_first = true;
        size_t parsed = 0;
        options.max_frames = std::stoll(argv[5], &parsed);
        if (argv[5][parsed] != '\0' || options.max_frames < 3 || options.reference_mono_24k.empty()) {
            throw std::invalid_argument("Haru probe needs at least three frames and reference audio");
        }
        const auto input_frames = static_cast<size_t>(options.max_frames - 1);
        if (input_frames > std::min(input[0].size(), input[1].size()) / hop) {
            throw std::invalid_argument("both Haru inputs must cover the requested frames");
        }
        if (std::equal(input[0].begin(), input[0].begin() + input_frames * hop, input[1].begin())) {
            throw std::invalid_argument("Haru probe requires different audio within the tested frames");
        }
        if (!package.backbone) throw std::runtime_error("unsupported Haru dialogue package");
        engine::core::ExecutionContext execution({argc == 7 ? engine::core::BackendType::Cuda :
            engine::core::BackendType::Cpu, 0, 8});
        using engine::assets::TensorStorageType;
        const auto storage = package.backbone->iq_moe ? TensorStorageType::Native : TensorStorageType::F32;
        haru::ConversationRuntime model(package, execution, storage, TensorStorageType::F32);
        std::array<std::vector<haru::Frame>, 2> solo;
        for (size_t stream = 0; stream < solo.size(); ++stream) {
            haru::Conversation conversation(model, options);
            for (int64_t frame = 0; frame < options.max_frames; ++frame) {
                solo[stream].push_back(read_frame(conversation, input[stream], frame, hop, options.max_frames));
            }
        }
        if (!same_frame(solo[0].front(), solo[1].front())) {
            throw std::runtime_error("Haru opening frame changed between solo runs");
        }
        if (std::equal(solo[0].begin() + 1, solo[0].end(), solo[1].begin() + 1, same_frame)) {
            throw std::runtime_error("Haru inputs produced indistinguishable solo runs");
        }
        std::array interleaved{haru::Conversation(model, options), haru::Conversation(model, options)};
        for (int64_t frame = 0; frame < options.max_frames; ++frame) {
            for (size_t stream = 0; stream < interleaved.size(); ++stream) {
                const auto actual = read_frame(interleaved[stream], input[stream], frame, hop, options.max_frames);
                if (!same_frame(solo[stream][frame], actual)) {
                    throw std::runtime_error("Haru stream " + std::to_string(stream + 1) +
                        " differs from its solo run at frame " + std::to_string(frame));
                }
            }
        }
        std::cout << "Both Haru streams matched their solo runs for " << options.max_frames << " frames\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
