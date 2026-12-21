// Speech request errors the caller can fix are InvalidRequestError (HTTP 400),
// and top-level fields the server does not read are named, not rejected.
#include "server_protocol.h"

#include "engine/framework/debug/trace.h"
#include "engine/framework/io/json.h"
#include "engine/framework/runtime/errors.h"

#include <filesystem>
#include <functional>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

namespace fs = std::filesystem;
using minitts::server::RuntimeVoicePreset;
using minitts::server::SpeechRequestContext;

void expect(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void expect_invalid_request(const std::function<void()> & run, const std::string & what) {
    try {
        run();
    } catch (const engine::runtime::InvalidRequestError &) {
        return;
    } catch (const std::exception & error) {
        throw std::runtime_error(what + ": expected InvalidRequestError, got: " + error.what());
    }
    throw std::runtime_error(what + ": expected InvalidRequestError, nothing was thrown");
}

// accepts_speed covers both spellings the model may declare: speed and speaking_rate.
engine::runtime::TaskRequest speech(const std::string & body_text, bool accepts_speed = true) {
    static const std::unordered_map<std::string, RuntimeVoicePreset> presets;
    static const std::optional<RuntimeVoicePreset> default_preset;
    static const std::unordered_map<std::string, std::string> default_options;
    const fs::path base = fs::current_path();
    const std::optional<fs::path> voice_dir;
    return minitts::server::build_speech_request(
        engine::io::json::parse(body_text),
        SpeechRequestContext{base, voice_dir, presets, default_preset, true, accepts_speed, accepts_speed, default_options});
}

}  // namespace

int main() {
    engine::debug::configure_logging({false});
    try {
        expect_invalid_request([] { minitts::server::parse_request_body(R"({"model":)"); }, "truncated body");
        expect_invalid_request([] { minitts::server::parse_request_body("not json"); }, "body that is not JSON");
        expect(minitts::server::parse_request_body(R"({"model":"m"})").is_object(), "valid body must parse");

        expect_invalid_request(
            [] { minitts::server::require_request_model_id(engine::io::json::parse(R"({"input":"x"})")); },
            "missing model");
        expect_invalid_request(
            [] { minitts::server::require_request_model_id(engine::io::json::parse(R"({"model":3})")); },
            "non-string model");
        expect(minitts::server::require_request_model_id(engine::io::json::parse(R"({"model":"m"})")) == "m",
               "model id must be read");

        expect_invalid_request([] { speech(R"({"model":"m"})"); }, "missing input");
        expect_invalid_request([] { speech(R"({"input":3})"); }, "non-string input");
        expect_invalid_request([] { speech(R"({"input":"x","speed":-1})"); }, "negative speed");
        expect_invalid_request([] { speech(R"({"input":"x","speed":1.5})", false); }, "speed the model does not take");
        expect_invalid_request([] { speech(R"({"input":"x","instruct":"a","instructions":"b"})"); },
                               "instruct and instructions together");
        expect_invalid_request([] { speech(R"({"input":"x","voice_ref":{"type":"base64","data":""}})"); },
                               "empty voice_ref data");
        expect(speech(R"({"input":"x"})").text_input->text == "x", "a valid request must still build");

        // The compatibility alias is used only when the canonical field is absent.
        expect(speech(R"({"input":"x","lang_code":"fr"})").text_input->language == "fr",
               "lang_code must select the requested language");
        expect(speech(R"({"input":"x","lang_code":"ja"})").text_input->language == "ja",
               "lang_code must pass through other language codes");
        expect(speech(R"({"input":"x","language":"es","lang_code":"fr"})").text_input->language == "es",
               "language must take precedence over lang_code");
        expect(speech(R"({"input":"x","language":"pt"})").text_input->language == "pt",
               "canonical language changed");
        expect(speech(R"({"input":"x","language":"es","lang_code":42})").text_input->language == "es",
               "an ignored alias must not affect the canonical language");
        for (const std::string body : {R"({"input":"x"})",
                                       R"({"input":"x","lang_code":""})",
                                       R"({"input":"x","lang_code":42})",
                                       R"({"input":"x","lang_code":null})",
                                       R"({"input":"x","language":"","lang_code":"fr"})",
                                       R"({"input":"x","language":null,"lang_code":"fr"})",
                                       R"({"input":"x","language":42,"lang_code":"fr"})"}) {
            expect(speech(body).text_input->language.empty(),
                   "default language behavior changed for " + body);
        }
    } catch (const std::exception & error) {
        std::cerr << "server_request_errors_test failed: " << error.what() << "\n";
        return 1;
    }
    std::cout << "server_request_errors_test passed\n";
    return 0;
}
