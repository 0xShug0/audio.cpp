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

std::vector<std::string> ignored(const std::string & body_text) {
    return minitts::server::ignored_speech_request_fields(engine::io::json::parse(body_text));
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

        expect(ignored(R"({"model":"m","input":"x","options":{"exaggeration":"0.7"}})").empty(),
               "known fields and options must not be reported");
        const auto misplaced = ignored(R"({"model":"m","input":"x","exaggeration":0.7,"cfg_weight":0.3})");
        expect(misplaced == std::vector<std::string>{"cfg_weight", "exaggeration"},
               "misplaced model controls must be reported, sorted");
        expect(ignored("[1]").empty(), "a non-object body has no fields to report");

        std::unordered_map<std::string, std::string> headers;
        minitts::server::add_ignored_fields_header(headers, {});
        expect(headers.empty(), "no header when nothing is ignored");
        minitts::server::add_ignored_fields_header(headers, misplaced);
        expect(headers.at("X-AudioCPP-Ignored-Fields") == "cfg_weight, exaggeration", "header lists the fields");
    } catch (const std::exception & error) {
        std::cerr << "server_request_errors_test failed: " << error.what() << "\n";
        return 1;
    }
    std::cout << "server_request_errors_test passed\n";
    return 0;
}
