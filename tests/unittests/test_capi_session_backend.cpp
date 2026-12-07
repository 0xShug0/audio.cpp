#include "../../src/capi/audiocpp.cpp"
#include "test_assert.h"

#include <cstring>
#include <iostream>
#include <memory>
#include <string>

namespace {

using engine::test::require;
using engine::test::require_eq;

class FakeOfflineSession final : public rt::IOfflineVoiceTaskSession {
public:
    std::string family() const override { return "capi_backend_fixture"; }
    rt::VoiceTaskKind task_kind() const override { return rt::VoiceTaskKind::Tts; }
    rt::RunMode run_mode() const override { return rt::RunMode::Offline; }
    void prepare(const rt::SessionPreparationRequest &) override {}
    rt::TaskResult run(const rt::TaskRequest &) override { return {}; }
};

class FakeLoadedModel final : public rt::ILoadedVoiceModel {
public:
    FakeLoadedModel() {
        metadata_.family = "capi_backend_fixture";
        metadata_.description = "C API backend resolution fixture";
        capabilities_.supported_tasks.push_back({rt::VoiceTaskKind::Tts, {rt::RunMode::Offline}});
    }

    const rt::ModelMetadata & metadata() const noexcept override { return metadata_; }
    const rt::CapabilitySet & capabilities() const noexcept override { return capabilities_; }

    std::unique_ptr<rt::IVoiceTaskSession> create_task_session(
        const rt::TaskSpec &,
        const rt::SessionOptions &) const override {
        return std::make_unique<FakeOfflineSession>();
    }

private:
    rt::ModelMetadata metadata_;
    rt::CapabilitySet capabilities_;
};

std::string expected_backend_label(const engine::core::ResolvedBackendDevice & resolved) {
    if (!resolved.info.backend_option.empty()) {
        return resolved.info.backend_option;
    }
    if (!resolved.info.backend.empty()) {
        return resolved.info.backend;
    }
    return engine::core::backend_option_label(resolved.type);
}

}  // namespace

int main() {
    try {
        require_eq(audiocpp_abi_version() >> 16, uint32_t{0}, "abi major");
        require((audiocpp_abi_version() & 0xffffU) >= 0x0600U, "abi minor >= 6");

        const char * backend = nullptr;
        int device = -1;
        const char * device_name = nullptr;
        const char * device_desc = nullptr;

        require_eq(
            audiocpp_session_backend(nullptr, &backend, &device, &device_name, &device_desc),
            AUDIOCPP_ERR_INVALID_ARGUMENT,
            "null session rejected");

        audiocpp_session unpopulated;
        require_eq(
            audiocpp_session_backend(&unpopulated, &backend, &device, &device_name, &device_desc),
            AUDIOCPP_ERR_NOT_AVAILABLE,
            "unpopulated session rejected");

        audiocpp_model fake_model;
        fake_model.model = std::make_shared<FakeLoadedModel>();

        // 1. Default backend_config == NULL -> "cpu", device 0.
        {
            audiocpp_session * session = nullptr;
            require_eq(
                audiocpp_session_create(&fake_model, "tts", "offline", nullptr, nullptr, &session),
                AUDIOCPP_OK,
                "create default session");
            require(session != nullptr, "default session non-null");

            backend = nullptr;
            device = -1;
            device_name = nullptr;
            device_desc = nullptr;
            require_eq(
                audiocpp_session_backend(session, &backend, &device, &device_name, &device_desc),
                AUDIOCPP_OK,
                "query default session backend");
            require(backend != nullptr, "default backend non-null");
            require_eq(std::string(backend), std::string("cpu"), "default backend is cpu");
            require_eq(device, 0, "default device is 0");
            require(device_name != nullptr, "default device_name non-null");
            require(device_desc != nullptr, "default device_description non-null");

            // Optional out parameters: passing NULL for any/all must succeed.
            require_eq(
                audiocpp_session_backend(session, nullptr, nullptr, nullptr, nullptr),
                AUDIOCPP_OK,
                "all-null out params allowed");
            const char * only_backend = nullptr;
            require_eq(
                audiocpp_session_backend(session, &only_backend, nullptr, nullptr, nullptr),
                AUDIOCPP_OK,
                "single out param allowed");
            require(only_backend != nullptr && std::strcmp(only_backend, "cpu") == 0, "single out backend");

            audiocpp_session_free(session);
        }

        // 2. Explicit "rocm" alias normalizes to "hip".
        {
            audiocpp_backend_config rocm_cfg{"rocm", 0, 1};
            audiocpp_session * session = nullptr;
            require_eq(
                audiocpp_session_create(&fake_model, "tts", "offline", &rocm_cfg, nullptr, &session),
                AUDIOCPP_OK,
                "create rocm session");
            backend = nullptr;
            device = -1;
            require_eq(
                audiocpp_session_backend(session, &backend, &device, nullptr, nullptr),
                AUDIOCPP_OK,
                "query rocm session backend");
            require(backend != nullptr, "rocm backend non-null");
            require_eq(std::string(backend), std::string("hip"), "rocm normalizes to hip");
            require_eq(device, 0, "rocm device is 0");
            audiocpp_session_free(session);
        }

        // 3. "best" resolves to a concrete backend matching engine::core::resolve_best_backend_device().
        {
            const auto expected = engine::core::resolve_best_backend_device();
            audiocpp_backend_config best_cfg{"best", 0, 1};
            audiocpp_session * session = nullptr;
            require_eq(
                audiocpp_session_create(&fake_model, "tts", "offline", &best_cfg, nullptr, &session),
                AUDIOCPP_OK,
                "create best session");
            backend = nullptr;
            device = -1;
            device_name = nullptr;
            device_desc = nullptr;
            require_eq(
                audiocpp_session_backend(session, &backend, &device, &device_name, &device_desc),
                AUDIOCPP_OK,
                "query best session backend");
            require(backend != nullptr, "best resolved backend non-null");
            require(std::strcmp(backend, "best") != 0, "best resolved to concrete backend, not 'best'");
            require_eq(std::string(backend), expected_backend_label(expected), "best backend matches core resolver");
            require_eq(device, expected.device, "best device matches core resolver");
            require(device_name != nullptr, "best device_name non-null");
            require_eq(std::string(device_name), expected.info.device_name, "best device_name matches core resolver");
            require(device_desc != nullptr, "best device_desc non-null");
            require_eq(std::string(device_desc), expected.info.description, "best device_desc matches core resolver");

            std::cout << "capi_session_backend_test: best -> backend=" << backend
                      << " device=" << device
                      << " name=\"" << device_name << "\""
                      << " desc=\"" << device_desc << "\"\n";
            audiocpp_session_free(session);
        }

        std::cout << "capi_session_backend_test: all assertions passed\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
