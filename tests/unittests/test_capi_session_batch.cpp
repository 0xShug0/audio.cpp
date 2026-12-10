#include "../../src/capi/audiocpp.cpp"
#include "test_assert.h"

#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using engine::test::require;
using engine::test::require_eq;

class FakeOfflineOnlySession final : public rt::IOfflineVoiceTaskSession {
public:
    std::string family() const override { return "capi_offline_only_fixture"; }
    rt::VoiceTaskKind task_kind() const override { return rt::VoiceTaskKind::Asr; }
    rt::RunMode run_mode() const override { return rt::RunMode::Offline; }
    void prepare(const rt::SessionPreparationRequest &) override {}
    rt::TaskResult run(const rt::TaskRequest &) override { return {}; }
};

class FakeStreamingOnlySession final : public rt::IStreamingVoiceTaskSession {
public:
    std::string family() const override { return "capi_streaming_only_fixture"; }
    rt::VoiceTaskKind task_kind() const override { return rt::VoiceTaskKind::Vad; }
    rt::RunMode run_mode() const override { return rt::RunMode::Streaming; }
    void prepare(const rt::SessionPreparationRequest &) override {}
    void reset() override {}
    rt::StreamEvent process_audio_chunk(const rt::AudioChunk &) override { return {}; }
    rt::TaskResult finalize() override { return {}; }
};

class FakeBatchedSession final
    : public rt::IOfflineVoiceTaskSession
    , public rt::IBatchedOfflineVoiceTaskSession {
public:
    enum class Mode {
        Normal,
        ReverseOrderCallback,
        WrongCount,
        InvalidIndex,
        DuplicateIndex,
        MissingCallbackItem,
        ThrowRuntime,
        ThrowInvalidRequest,
    };

    Mode behavior = Mode::Normal;
    int prepare_calls = 0;
    int single_run_calls = 0;
    int batch_vector_calls = 0;
    int batch_callback_calls = 0;
    std::vector<std::string> observed_seeds;

    std::string family() const override { return "capi_batched_fixture"; }
    rt::VoiceTaskKind task_kind() const override { return rt::VoiceTaskKind::Tts; }
    rt::RunMode run_mode() const override { return rt::RunMode::Offline; }

    void prepare(const rt::SessionPreparationRequest &) override {
        ++prepare_calls;
    }

    rt::TaskResult run(const rt::TaskRequest & request) override {
        ++single_run_calls;
        return make_result(request, 0);
    }

    std::vector<rt::TaskResult> run_batch(const std::vector<rt::TaskRequest> & requests) override {
        ++batch_vector_calls;
        record_seeds(requests);
        if (behavior == Mode::ThrowRuntime) {
            throw std::runtime_error("simulated batch failure");
        }
        if (behavior == Mode::ThrowInvalidRequest) {
            throw rt::InvalidRequestError("simulated invalid batch request");
        }
        std::vector<rt::TaskResult> out;
        out.reserve(requests.size());
        for (size_t i = 0; i < requests.size(); ++i) {
            out.push_back(make_result(requests[i], i));
        }
        if (behavior == Mode::WrongCount && !out.empty()) {
            out.pop_back();
        }
        return out;
    }

    void run_batch(
        const std::vector<rt::TaskRequest> & requests,
        const ResultCallback & on_result) override {
        ++batch_callback_calls;
        record_seeds(requests);
        if (behavior == Mode::ThrowRuntime) {
            throw std::runtime_error("simulated callback batch failure");
        }
        if (behavior == Mode::ThrowInvalidRequest) {
            throw rt::InvalidRequestError("simulated invalid callback batch request");
        }
        if (behavior == Mode::InvalidIndex) {
            on_result(requests.size(), make_result(requests[0], 0));
            return;
        }
        if (behavior == Mode::DuplicateIndex && !requests.empty()) {
            on_result(0, make_result(requests[0], 0));
            on_result(0, make_result(requests[0], 0));
            return;
        }
        if (behavior == Mode::MissingCallbackItem && requests.size() > 1) {
            on_result(0, make_result(requests[0], 0));
            return;
        }
        if (behavior == Mode::ReverseOrderCallback) {
            for (size_t i = requests.size(); i > 0; --i) {
                const size_t idx = i - 1;
                on_result(idx, make_result(requests[idx], idx));
            }
            return;
        }
        for (size_t i = 0; i < requests.size(); ++i) {
            on_result(i, make_result(requests[i], i));
        }
    }

private:
    void record_seeds(const std::vector<rt::TaskRequest> & requests) {
        observed_seeds.clear();
        for (const auto & req : requests) {
            const auto it = req.options.find("seed");
            observed_seeds.push_back(it != req.options.end() ? it->second : "");
        }
    }

    static rt::TaskResult make_result(const rt::TaskRequest & request, size_t index) {
        rt::TaskResult res;
        rt::Transcript transcript;
        transcript.text = "item:" + std::to_string(index) + ":" +
            (request.text_input ? request.text_input->text : "");
        transcript.language = request.text_input ? request.text_input->language : "";
        res.text_output = std::move(transcript);

        rt::AudioBuffer audio;
        audio.sample_rate = 16000;
        audio.channels = 1;
        audio.samples = {static_cast<float>(index + 1) * 0.25f, static_cast<float>(index + 1) * 0.5f};
        res.audio_output = std::move(audio);
        return res;
    }
};

struct BatchCallbackCapture {
    std::vector<size_t> order;
    std::vector<std::string> texts;
    bool tried_borrowed_free = false;
};

void capture_batch_result(size_t index, const audiocpp_result * result, void * user_data) {
    auto * capture = static_cast<BatchCallbackCapture *>(user_data);
    if (capture == nullptr || result == nullptr) {
        return;
    }
    const char * text = nullptr;
    if (audiocpp_result_text(result, &text, nullptr) == AUDIOCPP_OK && text != nullptr) {
        capture->order.push_back(index);
        capture->texts.emplace_back(text);
    }
    // Freeing a borrowed callback result view must be a safe no-op.
    audiocpp_result_free(const_cast<audiocpp_result *>(result));
    const char * text_after = nullptr;
    if (audiocpp_result_text(result, &text_after, nullptr) == AUDIOCPP_OK && text_after != nullptr) {
        capture->tried_borrowed_free = true;
    }
}

void noop_batch_callback(size_t, const audiocpp_result *, void *) {}

}  // namespace

int main() {
    try {
        // 1. ABI version check.
        require_eq(audiocpp_abi_version() >> 16, uint32_t{0}, "abi major");
        require((audiocpp_abi_version() & 0xffffU) >= 0x0700U, "abi minor >= 7");

        // 2. audiocpp_session_supports_batch checks.
        require_eq(audiocpp_session_supports_batch(nullptr), 0, "null session does not support batch");

        audiocpp_session offline_only;
        offline_only.mode = rt::RunMode::Offline;
        offline_only.session = std::make_unique<FakeOfflineOnlySession>();
        require_eq(audiocpp_session_supports_batch(&offline_only), 0, "offline-only session does not support batch");

        audiocpp_session streaming_only;
        streaming_only.mode = rt::RunMode::Streaming;
        streaming_only.session = std::make_unique<FakeStreamingOnlySession>();
        require_eq(audiocpp_session_supports_batch(&streaming_only), 0, "streaming session does not support batch");

        audiocpp_session batched_as_streaming;
        batched_as_streaming.mode = rt::RunMode::Streaming;
        batched_as_streaming.session = std::make_unique<FakeBatchedSession>();
        require_eq(
            audiocpp_session_supports_batch(&batched_as_streaming),
            0,
            "streaming-mode handle does not report offline batch support");

        auto fake_batched = std::make_unique<FakeBatchedSession>();
        auto * fake_ptr = fake_batched.get();
        audiocpp_session batched_session;
        batched_session.mode = rt::RunMode::Offline;
        batched_session.session = std::move(fake_batched);
        require_eq(audiocpp_session_supports_batch(&batched_session), 1, "batched offline session supports batch");

        // 3. Invalid argument and unsupported session checks.
        audiocpp_request * req0 = audiocpp_request_create();
        audiocpp_request * req1 = audiocpp_request_create();
        require(req0 != nullptr && req1 != nullptr, "allocate requests");
        require_eq(audiocpp_request_set_text(req0, "hello", "en"), AUDIOCPP_OK, "set req0 text");
        require_eq(audiocpp_request_set_text(req1, "world", "fr"), AUDIOCPP_OK, "set req1 text");

        const audiocpp_request * reqs[2] = {req0, req1};
        audiocpp_result * sentinel = reinterpret_cast<audiocpp_result *>(uintptr_t{0x1});
        audiocpp_result * out_results[2] = {sentinel, sentinel};

        require_eq(
            audiocpp_session_run_batch(nullptr, reqs, 2, out_results),
            AUDIOCPP_ERR_INVALID_ARGUMENT,
            "null session rejected");
        require(out_results[0] == nullptr && out_results[1] == nullptr, "out_results zeroed on null session");

        require_eq(
            audiocpp_session_run_batch(&batched_session, nullptr, 2, out_results),
            AUDIOCPP_ERR_INVALID_ARGUMENT,
            "null requests with count > 0 rejected");
        require_eq(
            audiocpp_session_run_batch(&batched_session, reqs, 2, nullptr),
            AUDIOCPP_ERR_INVALID_ARGUMENT,
            "null out_results with count > 0 rejected");

        require_eq(
            audiocpp_session_run_batch(&offline_only, reqs, 2, out_results),
            AUDIOCPP_ERR_NOT_AVAILABLE,
            "non-batched offline session rejected");
        require_eq(
            audiocpp_session_run_batch(&streaming_only, reqs, 2, out_results),
            AUDIOCPP_ERR_NOT_AVAILABLE,
            "streaming session rejected");

        const audiocpp_request * with_null[2] = {req0, nullptr};
        require_eq(
            audiocpp_session_run_batch(&batched_session, with_null, 2, out_results),
            AUDIOCPP_ERR_INVALID_ARGUMENT,
            "null request element rejected");
        require(out_results[0] == nullptr && out_results[1] == nullptr, "out_results stay null on null entry");

        // Empty batch (count == 0) on batch-capable session is a no-op AUDIOCPP_OK.
        require_eq(
            audiocpp_session_run_batch(&batched_session, nullptr, 0, nullptr),
            AUDIOCPP_OK,
            "empty batch succeeds without executing");
        require_eq(fake_ptr->prepare_calls, 0, "empty batch did not call prepare");
        require_eq(fake_ptr->batch_vector_calls, 0, "empty batch did not call run_batch");

        // Empty batch on non-batched / streaming session still reports NOT_AVAILABLE.
        require_eq(
            audiocpp_session_run_batch(&offline_only, nullptr, 0, nullptr),
            AUDIOCPP_ERR_NOT_AVAILABLE,
            "empty batch on non-batched session reports NOT_AVAILABLE");
        require_eq(
            audiocpp_session_run_batch(&streaming_only, nullptr, 0, nullptr),
            AUDIOCPP_ERR_NOT_AVAILABLE,
            "empty batch on streaming session reports NOT_AVAILABLE");

        // 4. Successful native batch execution.
        require_eq(
            audiocpp_session_run_batch(&batched_session, reqs, 2, out_results),
            AUDIOCPP_OK,
            "run_batch succeeds");
        require_eq(fake_ptr->prepare_calls, 1, "prepare called once");
        require_eq(fake_ptr->batch_vector_calls, 1, "native run_batch called once");
        require_eq(fake_ptr->single_run_calls, 0, "single run() not called");
        require(out_results[0] != nullptr && out_results[1] != nullptr, "both results populated");

        const char * text0 = nullptr;
        const char * lang0 = nullptr;
        const char * text1 = nullptr;
        const char * lang1 = nullptr;
        require_eq(audiocpp_result_text(out_results[0], &text0, &lang0), AUDIOCPP_OK, "result 0 text");
        require_eq(audiocpp_result_text(out_results[1], &text1, &lang1), AUDIOCPP_OK, "result 1 text");
        require_eq(std::string(text0), std::string("item:0:hello"), "result 0 text matches");
        require_eq(std::string(lang0), std::string("en"), "result 0 lang matches");
        require_eq(std::string(text1), std::string("item:1:world"), "result 1 text matches");
        require_eq(std::string(lang1), std::string("fr"), "result 1 lang matches");

        const float * samples1 = nullptr;
        size_t frames1 = 0;
        int rate1 = 0;
        int ch1 = 0;
        require_eq(audiocpp_result_audio(out_results[1], &samples1, &frames1, &rate1, &ch1), AUDIOCPP_OK, "result 1 audio");
        require_eq(frames1, size_t{2}, "result 1 frame count");
        require_eq(rate1, 16000, "result 1 sample rate");
        require_eq(ch1, 1, "result 1 channels");
        require(samples1 != nullptr && samples1[0] == 0.5f && samples1[1] == 1.0f, "result 1 audio samples");

        audiocpp_result_free(out_results[0]);
        audiocpp_result_free(out_results[1]);

        // 5. Random seed (-1) resolution, duplicate request pointers, and prepare reuse.
        require_eq(audiocpp_request_set_option(req0, "seed", "-1"), AUDIOCPP_OK, "set seed=-1 on req0");
        require_eq(audiocpp_session_prepare(&batched_session, req0), AUDIOCPP_OK, "prepare req0 with seed=-1");
        require(batched_session.prepared_seed.has_value(), "prepared_seed stored");
        const std::string prepared_seed_val = batched_session.prepared_seed->value;

        const audiocpp_request * dup_reqs[2] = {req0, req0};
        require_eq(
            audiocpp_session_run_batch(&batched_session, dup_reqs, 2, out_results),
            AUDIOCPP_OK,
            "run_batch with duplicate request pointers and seed=-1");
        require_eq(fake_ptr->observed_seeds.size(), size_t{2}, "observed 2 seeds");
        require_eq(fake_ptr->observed_seeds[0], prepared_seed_val, "first item reused prepared seed");
        require(fake_ptr->observed_seeds[1] != "-1" && !fake_ptr->observed_seeds[1].empty(), "second item resolved seed");
        require_eq(req0->request.options.at("seed"), std::string("-1"), "caller req0 still retains seed=-1");
        require(!batched_session.prepared_seed.has_value(), "prepared_seed consumed");

        audiocpp_result_free(out_results[0]);
        audiocpp_result_free(out_results[1]);

        // 6. Error handling in run_batch: exceptions and mismatched result count.
        fake_ptr->behavior = FakeBatchedSession::Mode::ThrowRuntime;
        out_results[0] = sentinel;
        out_results[1] = sentinel;
        require_eq(
            audiocpp_session_run_batch(&batched_session, reqs, 2, out_results),
            AUDIOCPP_ERR_RUNTIME,
            "runtime exception mapped to AUDIOCPP_ERR_RUNTIME");
        require(out_results[0] == nullptr && out_results[1] == nullptr, "out_results zeroed on runtime error");
        require(std::strstr(audiocpp_last_error(), "simulated batch failure") != nullptr, "last_error populated");

        fake_ptr->behavior = FakeBatchedSession::Mode::ThrowInvalidRequest;
        require_eq(
            audiocpp_session_run_batch(&batched_session, reqs, 2, out_results),
            AUDIOCPP_ERR_INVALID_ARGUMENT,
            "InvalidRequestError mapped to AUDIOCPP_ERR_INVALID_ARGUMENT");

        fake_ptr->behavior = FakeBatchedSession::Mode::WrongCount;
        require_eq(
            audiocpp_session_run_batch(&batched_session, reqs, 2, out_results),
            AUDIOCPP_ERR_RUNTIME,
            "mismatched result count rejected");
        require(out_results[0] == nullptr && out_results[1] == nullptr, "out_results zeroed on count mismatch");

        // 7. Callback-based native batching (including out-of-order completion and borrowed free safety).
        fake_ptr->behavior = FakeBatchedSession::Mode::ReverseOrderCallback;
        BatchCallbackCapture capture;
        require_eq(
            audiocpp_session_run_batch_callback(nullptr, reqs, 2, capture_batch_result, &capture),
            AUDIOCPP_ERR_INVALID_ARGUMENT,
            "callback null session rejected");
        require_eq(
            audiocpp_session_run_batch_callback(&batched_session, reqs, 2, nullptr, &capture),
            AUDIOCPP_ERR_INVALID_ARGUMENT,
            "callback null fn rejected");
        require_eq(
            audiocpp_session_run_batch_callback(&batched_session, nullptr, 2, capture_batch_result, &capture),
            AUDIOCPP_ERR_INVALID_ARGUMENT,
            "callback null requests with count > 0 rejected");
        require_eq(
            audiocpp_session_run_batch_callback(&offline_only, reqs, 2, capture_batch_result, &capture),
            AUDIOCPP_ERR_NOT_AVAILABLE,
            "callback on non-batched session rejected");
        require_eq(
            audiocpp_session_run_batch_callback(&streaming_only, reqs, 2, capture_batch_result, &capture),
            AUDIOCPP_ERR_NOT_AVAILABLE,
            "callback on streaming session rejected");
        require_eq(
            audiocpp_session_run_batch_callback(&batched_session, nullptr, 0, noop_batch_callback, nullptr),
            AUDIOCPP_OK,
            "callback empty batch succeeds");

        require_eq(
            audiocpp_session_run_batch_callback(&batched_session, reqs, 2, capture_batch_result, &capture),
            AUDIOCPP_OK,
            "run_batch_callback succeeds");
        require_eq(fake_ptr->batch_callback_calls, 1, "native callback run_batch called once");
        require_eq(capture.order.size(), size_t{2}, "callback received 2 items");
        require_eq(capture.order[0], size_t{1}, "first callback index is 1 (out of order)");
        require_eq(capture.order[1], size_t{0}, "second callback index is 0");
        require_eq(capture.texts[0], std::string("item:1:world"), "callback item 1 text");
        require_eq(capture.texts[1], std::string("item:0:hello"), "callback item 0 text");
        require(capture.tried_borrowed_free, "borrowed callback result survived audiocpp_result_free");

        // 8. Callback defensive checks: invalid index, duplicate index, missing item.
        fake_ptr->behavior = FakeBatchedSession::Mode::InvalidIndex;
        require_eq(
            audiocpp_session_run_batch_callback(&batched_session, reqs, 2, noop_batch_callback, nullptr),
            AUDIOCPP_ERR_RUNTIME,
            "out-of-range callback index rejected");

        fake_ptr->behavior = FakeBatchedSession::Mode::DuplicateIndex;
        require_eq(
            audiocpp_session_run_batch_callback(&batched_session, reqs, 2, noop_batch_callback, nullptr),
            AUDIOCPP_ERR_RUNTIME,
            "duplicate callback index rejected");

        fake_ptr->behavior = FakeBatchedSession::Mode::MissingCallbackItem;
        require_eq(
            audiocpp_session_run_batch_callback(&batched_session, reqs, 2, noop_batch_callback, nullptr),
            AUDIOCPP_ERR_RUNTIME,
            "incomplete callback batch rejected");

        audiocpp_request_free(req0);
        audiocpp_request_free(req1);

        std::cout << "capi_session_batch_test: all assertions passed\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
