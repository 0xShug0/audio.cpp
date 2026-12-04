// Fish Audio S2 request defaults: long text is chunked tag-aware, so a [bracket] direction is never cut in two.
// word_budget split "[whisper in small voice]" at the 200-codepoint default and the model read "small voice" aloud.
#include "engine/framework/runtime/session.h"
#include "engine/framework/text/chunking.h"
#include "engine/models/fish_audio/session.h"

#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

void require(bool ok, const std::string & what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << "\n";
        std::exit(1);
    }
}

std::string shown(const std::vector<std::string> & chunks) {
    std::string out;
    for (const auto & chunk : chunks) out += "[" + chunk + "]";
    return out;
}

// The chunks the session generates for request: its text, cut with the request's own size and mode.
std::vector<std::string> chunks_for(const engine::runtime::TaskRequest & request) {
    const auto options = engine::models::fish_audio::generation_options_from_request(request);
    std::vector<std::string> out;
    for (const auto & chunk : engine::runtime::chunk_text_request(request, options.text_chunk_size, options.text_chunk_mode)) {
        out.push_back(chunk.text_input->text);
    }
    return out;
}

}  // namespace

int main() {
    const std::string direction = "[whisper in small voice]";
    // 265 codepoints; the 200-codepoint budget ends after "[whisper in".
    const std::string text =
        "The old keeper leaned across the table toward the frightened boy and the guttering lamp and the long shadows "
        "on the wall and the rain that ran down the dark glass of the window and he said " + direction +
        " they are already inside the house with us tonight.";

    engine::runtime::TaskRequest request;
    request.text_input = engine::runtime::Transcript{text, ""};
    const auto chunks = chunks_for(request);
    size_t whole = 0;
    for (const auto & chunk : chunks) {
        whole += chunk.find(direction) != std::string::npos;
    }
    require(chunks.size() == 2 && whole == 1, "default chunking keeps the direction whole: " + shown(chunks));

    // An explicit mode still wins: word_budget cuts the direction, as the default did before.
    request.options["text_chunk_mode"] = "word_budget";
    const auto words = chunks_for(request);
    require(words.size() == 2 && words[0].substr(words[0].size() - 11) == "[whisper in" &&
                words[1].rfind("small voice]", 0) == 0,
            "word_budget splits at the budget: " + shown(words));

    std::cout << "fish_audio_text_chunk_mode_test: all passed\n";
    return 0;
}
