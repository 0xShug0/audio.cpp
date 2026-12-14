#include "engine/framework/runtime/registry.h"
#include "engine/framework/runtime/session.h"

#include "test_assert.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace runtime = engine::runtime;
using engine::core::BackendType;
using engine::test::require;
using engine::test::require_eq;

constexpr std::size_t kSamplesPerFrame = 2048;

BackendType parse_backend(std::string_view backend) {
    if (backend == "cpu") return BackendType::Cpu;
    if (backend == "metal") return BackendType::Metal;
    if (backend == "cuda") return BackendType::Cuda;
    throw std::runtime_error("expected backend cpu, metal, or cuda");
}

std::vector<float> run_pcm(runtime::IOfflineVoiceTaskSession & session, const runtime::TaskRequest & request) {
    auto result = session.run(request);
    require(result.audio_output.has_value(), "synthesis returned no final audio");
    auto & audio = *result.audio_output;
    require_eq(audio.sample_rate, 44100, "sample rate");
    require_eq(audio.channels, 1, "channel count");
    require(std::all_of(audio.samples.begin(), audio.samples.end(), [](float x) { return std::isfinite(x); }),
        "synthesis produced non-finite PCM");
    return std::move(audio.samples);
}

void check_decode(runtime::IVoiceTaskSession & session) {
    auto * offline = dynamic_cast<runtime::IOfflineVoiceTaskSession *>(&session);
    require(offline != nullptr, "missing offline TTS session");

    runtime::TaskRequest one_frame;
    one_frame.text_input = runtime::Transcript{
        "Before the last train left the station, the conductor checked every door, read the timetable "
        "once more and waved to the children who were watching from the bridge.", "en"};
    one_frame.options = {{"seed", "42"}, {"max_tokens", "2"}, {"text_chunk_size", "200"},
                         {"text_chunk_mode", "endline"}};
    session.prepare(runtime::build_preparation_request(one_frame));
    const auto first = run_pcm(*offline, one_frame);
    require_eq(first.size(), kSamplesPerFrame, "single-frame sample count");
    require(std::any_of(first.begin(), first.end(), [](float x) { return x != 0.0F; }), "silent single frame");

    // Release and rebuild the AR graphs across several text segments in this session.
    runtime::TaskRequest multi;
    multi.text_input = runtime::Transcript{
        "At sunrise, the harbor was quiet. We checked the weather and loaded the boat. "
        "Then a small bell rang, and every passenger stepped aboard. As we left the harbor, the city lights "
        "faded behind us. By noon, the wind had dropped, and the captain invited us to watch the narrow passage ahead.",
        "en"};
    constexpr int chunk_size = 90;
    multi.options = {{"seed", "42"}, {"text_chunk_size", std::to_string(chunk_size)}};
    require(runtime::chunk_text_request(multi, chunk_size).size() > 1, "expected multiple text segments");
    require(run_pcm(*offline, multi).size() > kSamplesPerFrame, "missing multi-segment PCM");

    const auto repeated = run_pcm(*offline, one_frame);
    require_eq(repeated.size(), kSamplesPerFrame, "single-frame sample count after multi-segment synthesis");
    require(repeated == first, "single-frame PCM changed after multi-segment synthesis");
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 2 || argc > 3) {
        std::cerr << "Usage: audio8_tts_decode_regressions_test CHECKPOINT [cpu|metal|cuda]\n";
        return 2;
    }
    try {
        const auto backend = parse_backend(argc == 3 ? argv[2] : "cpu");
        const std::filesystem::path path(argv[1]);
        if (!std::filesystem::exists(path)) {
            std::cout << "SKIP: " << path << " not found\n";
            return 125;
        }

        auto registry = runtime::make_default_registry();
        runtime::ModelLoadRequest load;
        load.model_path = path;
        load.family_hint = "audio8_tts";
        const auto model = registry.load(load);
        runtime::SessionOptions options;
        options.backend.type = backend;
        options.backend.threads = 4;
        options.options["audio8_tts.mem_saver"] = "true";
        auto session = model->create_task_session({runtime::VoiceTaskKind::Tts, runtime::RunMode::Offline}, options);
        check_decode(*session);
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
