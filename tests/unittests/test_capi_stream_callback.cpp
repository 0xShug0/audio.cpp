#include "../../src/capi/audiocpp.cpp"
#include "engine/framework/runtime/streaming_tts_session.h"
#include "test_assert.h"

#include <iostream>
#include <memory>
#include <vector>

namespace {

using engine::test::require;
using engine::test::require_eq;

constexpr int kSampleRate = 48000;
constexpr int kChannels = 2;
constexpr size_t kFrameSamples = 3840;

class FakeStreamingTtsSession final : public rt::StreamingTtsSessionBase {
public:
    explicit FakeStreamingTtsSession(rt::RunMode mode) : mode_(mode) {}

    std::string family() const override { return "capi_stream_fixture"; }
    rt::VoiceTaskKind task_kind() const override { return rt::VoiceTaskKind::Tts; }
    rt::RunMode run_mode() const override { return mode_; }
    void prepare(const rt::SessionPreparationRequest &) override {}

protected:
    rt::TaskResult generate_stream(const rt::TaskRequest &) override {
        rt::AudioBuffer merged;
        merged.sample_rate = kSampleRate;
        merged.channels = kChannels;
        for (int frame_idx = 0; frame_idx < 3; ++frame_idx) {
            rt::AudioBuffer frame;
            frame.sample_rate = kSampleRate;
            frame.channels = kChannels;
            frame.samples.assign(kFrameSamples * kChannels, 0.1F * static_cast<float>(frame_idx + 1));
            merged.samples.insert(merged.samples.end(), frame.samples.begin(), frame.samples.end());
            if (stream_event_sink()) {
                rt::StreamEvent event;
                event.audio_output = std::move(frame);
                stream_event_sink()(event);
            }
        }
        rt::TaskResult result;
        result.audio_output = std::move(merged);
        return result;
    }

    void reset_stream_state() override {}

private:
    rt::RunMode mode_;
};

struct CallbackCapture {
    int count = 0;
    size_t total_frames = 0;
    int last_rate = 0;
    int last_channels = 0;
};

void on_stream_event(const audiocpp_event * event, void * user_data) {
    auto * capture = static_cast<CallbackCapture *>(user_data);
    if (capture == nullptr || event == nullptr) {
        return;
    }
    const audiocpp_result * view = audiocpp_event_as_result(event);
    const float * samples = nullptr;
    size_t frames = 0;
    int rate = 0;
    int channels = 0;
    if (view != nullptr && audiocpp_result_audio(view, &samples, &frames, &rate, &channels) == AUDIOCPP_OK) {
        capture->count++;
        capture->total_frames += frames;
        capture->last_rate = rate;
        capture->last_channels = channels;
    }
}

}  // namespace

int main() {
    try {
        require_eq(audiocpp_abi_version() >> 16, uint32_t{0}, "abi major");
        require((audiocpp_abi_version() & 0xffffU) >= 0x0500U, "abi minor >= 5");

        CallbackCapture capture;
        require_eq(
            audiocpp_stream_set_event_callback(nullptr, on_stream_event, &capture),
            AUDIOCPP_ERR_INVALID_ARGUMENT,
            "null session rejected");

        audiocpp_session offline_session;
        offline_session.mode = rt::RunMode::Offline;
        offline_session.session = std::make_unique<FakeStreamingTtsSession>(rt::RunMode::Offline);
        require_eq(
            audiocpp_stream_set_event_callback(&offline_session, on_stream_event, &capture),
            AUDIOCPP_ERR_NOT_AVAILABLE,
            "offline session rejected");

        audiocpp_session streaming_session;
        streaming_session.mode = rt::RunMode::Streaming;
        streaming_session.session = std::make_unique<FakeStreamingTtsSession>(rt::RunMode::Streaming);

        require_eq(
            audiocpp_stream_set_event_callback(&streaming_session, on_stream_event, &capture),
            AUDIOCPP_OK,
            "register callback");

        require_eq(audiocpp_stream_start(&streaming_session, nullptr), AUDIOCPP_OK, "start_stream");
        require_eq(capture.count, 3, "callback received 3 frames");
        require_eq(capture.total_frames, kFrameSamples * 3, "total frames");
        require_eq(capture.last_rate, kSampleRate, "sample rate");
        require_eq(capture.last_channels, kChannels, "channels");

        audiocpp_result * final_result = nullptr;
        require_eq(audiocpp_stream_finish(&streaming_session, &final_result), AUDIOCPP_OK, "finish_stream");
        require(final_result != nullptr, "final result non-null");
        size_t final_frames = 0;
        require_eq(audiocpp_result_audio(final_result, nullptr, &final_frames, nullptr, nullptr), AUDIOCPP_OK, "final audio");
        require_eq(final_frames, kFrameSamples * 3, "final audio frame count");
        audiocpp_result_free(final_result);

        require_eq(
            audiocpp_stream_set_event_callback(&streaming_session, nullptr, nullptr),
            AUDIOCPP_OK,
            "clear callback");
        capture = CallbackCapture{};
        require_eq(audiocpp_stream_start(&streaming_session, nullptr), AUDIOCPP_OK, "start_stream after clear");
        require_eq(capture.count, 0, "cleared callback not invoked");

        std::cout << "capi_stream_callback_test: all assertions passed\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
