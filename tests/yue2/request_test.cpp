// YuE2 takes no input artifacts. A request that carries one is the caller's
// to fix, so it is turned away with InvalidRequestError, which the server
// answers with 400, before anything else in it is read.
#include "engine/models/yue2/request.h"

#include "engine/framework/runtime/errors.h"

#include <iostream>
#include <stdexcept>
#include <string>

int main() {
    namespace runtime = engine::runtime;
    runtime::TaskRequest request;
    request.options["style"] = "English acoustic pop";
    auto parsed = engine::models::yue2::parse_yue2_request(request, {});
    if (parsed.lyrics_guidance_scale != -1.0F) return 1;
    request.options["guidance_scale"] = "2.4";
    request.options["lyrics_guidance_scale"] = "1.6";
    parsed = engine::models::yue2::parse_yue2_request(request, {});
    if (parsed.cfg_scale != 2.4F || parsed.lyrics_guidance_scale != 1.6F) return 1;
    for (const auto * invalid : {"-1", "20.1", "nan", "inf"}) {
        request.options["lyrics_guidance_scale"] = invalid;
        bool rejected = false;
        try { (void) engine::models::yue2::parse_yue2_request(request, {}); }
        catch (const std::exception &) { rejected = true; }
        if (!rejected) return 1;
    }
    request.options.erase("lyrics_guidance_scale");
    request.options["semantic_codes"] = "[0,32767,42]";
    parsed = engine::models::yue2::parse_yue2_request(request, {});
    if (parsed.cot != engine::models::yue2::Yue2CotMode::Off ||
        parsed.semantic_codes != std::vector<int32_t>{0, 32767, 42} || !parsed.semantic_prefix.empty()) return 1;
    for (const auto * invalid : {"[]", "[-1]", "[32768]", "[1.5]", "null"}) {
        request.options["semantic_codes"] = invalid;
        try {
            (void) engine::models::yue2::parse_yue2_request(request, {});
            return 1;
        } catch (const runtime::InvalidRequestError &) {}
    }
    request.options["semantic_codes"] = "[1,2]";
    for (const auto * key : {"semantic_prefix", "semantic_codes_file", "cot"}) {
        request.options[key] = std::string(key) == "cot" ? "full" : "[3]";
        try {
            (void) engine::models::yue2::parse_yue2_request(request, {});
            return 1;
        } catch (const runtime::InvalidRequestError &) {}
        request.options.erase(key);
    }
    request.options.erase("semantic_codes");
    request.input_artifacts.push_back(runtime::make_text_artifact(runtime::ArtifactKind::Custom, "example.state", "x"));
    try {
        (void) engine::models::yue2::parse_yue2_request(request, {});
    } catch (const runtime::InvalidRequestError & error) {
        if (std::string(error.what()) != "Yue2 does not consume input artifacts") {
            std::cerr << "input artifacts turned away with \"" << error.what() << "\"\n";
            return 1;
        }
        std::cout << "yue2 request test passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "input artifacts were not an InvalidRequestError: " << error.what() << '\n';
        return 1;
    }
    std::cerr << "input artifacts were accepted\n";
    return 1;
}
