// Streaming Silero VAD through the driver the CLI and the server use. The model sees 512-sample windows, but a
// stream may arrive in chunks of any size and end anywhere: the last window is padded with zeros, as in offline
// runs, and no segment reaches past the input. Options of the request apply to that stream only.
//
// Usage: silero_vad_streaming_test <silero_vad model directory> <sample_16k.wav>

#include "../../app/streaming/streaming.h"
#include "engine/framework/audio/conversion.h"
#include "engine/framework/runtime/registry.h"
#include "../unittests/test_assert.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rt = engine::runtime;

namespace {

using engine::test::require;
using Options = std::unordered_map<std::string, std::string>;

std::string describe(const std::vector<rt::SpeechSegment> & segments) {
    std::string out;
    for (const auto & s : segments) {
        out += " [" + std::to_string(s.span.start_sample) + ", " + std::to_string(s.span.end_sample) + "]";
    }
    return out;
}

rt::TaskRequest request_for(std::vector<float> samples, Options options = {}) {
    rt::TaskRequest request;
    request.audio_input = rt::AudioBuffer{16000, 1, std::move(samples)};
    request.options = std::move(options);
    return request;
}

std::string stream(rt::IStreamingVoiceTaskSession & session, std::vector<float> samples, Options options = {}) {
    const auto request = request_for(std::move(samples), std::move(options));
    session.prepare(rt::build_preparation_request(request));
    return describe(minitts::app::run_streaming_task(session, request, nullptr).speech_segments);
}

// The same stream in chunks of a fixed size, as a C API host pushes them.
std::string push(rt::IStreamingVoiceTaskSession & session, const std::vector<float> & samples, size_t chunk_samples) {
    session.start_stream({});
    for (size_t start = 0; start < samples.size(); start += chunk_samples) {
        const size_t end = std::min(samples.size(), start + chunk_samples);
        session.process_audio_chunk({16000, 1, static_cast<int64_t>(start),
            std::vector<float>(samples.begin() + static_cast<std::ptrdiff_t>(start),
                samples.begin() + static_cast<std::ptrdiff_t>(end))});
    }
    return describe(session.finish_stream().speech_segments);
}

std::vector<float> padded(std::vector<float> samples) {
    samples.resize((samples.size() + 511) / 512 * 512, 0.0F);
    return samples;
}

bool ends_at(const std::string & segments, size_t sample) {
    const auto end = ", " + std::to_string(sample) + "]";
    return segments.size() >= end.size() && segments.compare(segments.size() - end.size(), end.size(), end) == 0;
}

void require_segments(const std::string & actual, const std::string & expected, const std::string & label) {
    require(actual == expected, label + ": expected" + expected + ", got" + actual);
}

}  // namespace

int main(int argc, char ** argv) try {
    require(argc == 3, "usage: silero_vad_streaming_test <silero_vad model directory> <sample_16k.wav>");

    rt::ModelLoadRequest load;
    load.model_path = argv[1];
    const auto model = rt::load_vad_model(load);
    const auto task_session =
        model->create_task_session(rt::TaskSpec{rt::VoiceTaskKind::Vad, rt::RunMode::Streaming}, rt::SessionOptions{});
    auto * session = dynamic_cast<rt::IStreamingVoiceTaskSession *>(task_session.get());
    require(session != nullptr, "Silero VAD has no streaming session");

    const auto wav = engine::audio::read_wav_f32(std::filesystem::path(argv[2]));
    require(wav.sample_rate == 16000 && wav.channels == 1, "sample_16k.wav must be 16 kHz mono");
    const auto & clip = wav.samples;
    require(clip.size() % 512 != 0, "the clip must end inside a window");

    const auto expected = stream(*session, padded(clip));
    require(!expected.empty(), "no speech found in the clip");
    require_segments(stream(*session, clip), expected, "a clip that ends inside a window");
    for (const size_t chunk_samples : {size_t{160}, size_t{1600}, clip.size()}) {
        require_segments(push(*session, clip, chunk_samples), expected, std::to_string(chunk_samples) + "-sample chunks");
    }

    // A stream abandoned inside a window leaves no audio for the next one.
    session->start_stream({});
    session->process_audio_chunk({16000, 1, 0, std::vector<float>(clip.begin() + 8224, clip.begin() + 8324)});
    require_segments(stream(*session, clip), expected, "a stream after an abandoned one");

    // 10 samples into the window whose silence ends the first segment.
    const std::vector<float> pause(clip.begin(), clip.begin() + 69 * 512 + 10);
    require_segments(stream(*session, pause), stream(*session, padded(pause)), "a clip that ends in a pause");
    const auto wide = stream(*session, pause, {{"speech_pad_ms", "1000"}});
    require(ends_at(wide, pause.size()), "padding must stop at the end of the input, got" + wide);

    // 100 samples into a window, 0.4 s into the second segment.
    const std::vector<float> speech(clip.begin(), clip.begin() + 104 * 512 + 100);
    const auto open = stream(*session, speech);
    require(ends_at(open, speech.size()), "speech at the end of the input must end with it, got" + open);

    const auto merged = stream(*session, clip, {{"min_silence_duration_ms", "1000"}});
    require(merged.find('[') == merged.rfind('['),
            "min_silence_duration_ms=1000 must bridge every pause in the clip, got" + merged);
    require_segments(stream(*session, clip), expected, "the next stream without options");

    std::cout << "Silero VAD streaming tests passed:" << expected << "\n";
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << '\n';
    return 1;
}
