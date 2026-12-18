// zonos3_small_chat_test <backbone.gguf> <prompt_cases.json>
// ZONOS3-Small prompts with the checkpoint tokenizer stored in the backbone GGUF (zonos3_small.tokenizer.json) against
// the Python runtime (section "chat" of tests/zonos3_small/make_prompt_cases.py): raw and chat text ids, token bytes,
// TTS prompt rows with reference segments, transcription-instruction budgets and streamed UTF-8 decoding.
#include "engine/framework/assets/gguf_metadata.h"

#include "prompt_checks.h"

#include <cstdio>
#include <iostream>

namespace {

using namespace zonos3_small_checks;

std::string hex(const std::string & bytes) {
    std::string out;
    char buffer[4];
    for (const unsigned char c : bytes) {
        std::snprintf(buffer, sizeof(buffer), "%02x", c);
        out += buffer;
    }
    return out;
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        if (argc != 3) throw std::runtime_error("usage: zonos3_small_chat_test BACKBONE_GGUF CASES_JSON");
        const engine::assets::GgufMetadata meta(argv[1]);
        const Tokenizer tokenizer(meta.require_string("zonos3_small.tokenizer.json"));
        const auto chat = json::parse_file(argv[2]).require("chat");

        expect(tokenizer.vocab_size() == chat.require("vocab_size").as_i64(), "vocabulary size");
        int bytes = 0;
        for (const auto & record : chat.require("token_bytes").as_array()) {
            const auto id = static_cast<int32_t>(record.as_array()[0].as_i64());
            expect(hex(tokenizer.token_bytes(id)) == record.as_array()[1].as_string(),
                   "bytes of token " + std::to_string(id));
            ++bytes;
        }
        int text = 0;
        for (const auto & record : chat.require("text_ids").as_array()) {
            const auto & input = record.as_array()[0].as_string();
            expect_ids(small::text_ids(tokenizer, input), record.as_array()[1], "text_ids \"" + input + "\"");
            ++text;
        }
        const int chat_ids = check_chat_ids(tokenizer, chat.require("chat_ids"));
        const int tts = check_tts(tokenizer, chat);
        const int instructions = check_asr_instructions(tokenizer, chat.require("asr_instructions"));
        const int stream = check_stream(tokenizer, chat.require("stream"));
        std::cout << "zonos3_small chat cases passed: token_bytes=" << bytes << " text_ids=" << text
                  << " chat_ids=" << chat_ids << " tts=" << tts << " asr_instructions=" << instructions
                  << " stream=" << stream << "\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "zonos3_small_chat_test: " << error.what() << "\n";
        return 1;
    }
}
