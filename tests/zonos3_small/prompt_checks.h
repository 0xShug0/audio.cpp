// Tokenizer-dependent checks of the ZONOS3-Small prompts against tests/zonos3_small/prompt_cases.json, shared by
// prompt_test.cpp (synthetic byte tokenizer) and chat_test.cpp (the checkpoint tokenizer).
#pragma once

#include "engine/community_models/zonos3_small/prompt.h"
#include "engine/framework/io/json.h"
#include "engine/framework/runtime/errors.h"

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace zonos3_small_checks {

namespace json = engine::io::json;
namespace small = engine::models::zonos3::small;
using Tokenizer = engine::models::zonos3::Zonos3Tokenizer;

inline void expect(bool condition, const std::string & message) {
    if (!condition) throw std::runtime_error(message);
}

inline std::vector<int32_t> ints(const json::Value & value) {
    std::vector<int32_t> out;
    for (const auto & v : value.as_array()) out.push_back(static_cast<int32_t>(v.as_i64()));
    return out;
}

inline std::vector<std::string> strings(const json::Value & value) {
    std::vector<std::string> out;
    for (const auto & v : value.as_array()) out.push_back(v.as_string());
    return out;
}

inline std::string join(const std::vector<int32_t> & ids) {
    std::string out;
    for (const auto id : ids) out += std::to_string(id) + " ";
    return out;
}

inline void expect_ids(const std::vector<int32_t> & got, const json::Value & expected, const std::string & what) {
    const auto want = ints(expected);
    expect(got == want, what + ": got " + join(got) + "| expected " + join(want));
}

template <class Action>
bool rejected(Action action) {
    try {
        action();
    } catch (const engine::runtime::InvalidRequestError &) {
        return true;
    }
    return false;
}

inline std::string program_kind(const small::Program & program) {
    if (dynamic_cast<const small::AudioOnce *>(&program)) return "audio_once";
    if (dynamic_cast<const small::TurnsTts *>(&program)) return "turns";
    if (dynamic_cast<const small::TextOnce *>(&program)) return "text_once";
    return "?";
}

constexpr size_t kLatentDim = 16;  // make_prompt_cases.py LATENT_DIM

// Built rows, reference segments, cut and program of a prompt against a record of make_prompt_cases.py.
inline void check_prompt(const json::Value & record, const small::Prompt & prompt, const std::string & what) {
    const auto rows = small::build_rows(prompt.ops);
    expect_ids(rows.tokens, record.require("tokens"), what + " rows");
    const auto & ctx = record.require("ctx").as_array();
    expect(rows.ctx.size() == ctx.size(), what + " reference segment count");
    for (size_t i = 0; i < ctx.size(); ++i) {
        const auto & seg = rows.ctx[i];
        expect_ids({seg.row, seg.rows, seg.x, seg.frames}, ctx[i], what + " reference segment " + std::to_string(i));
        expect(seg.latents.size() == static_cast<size_t>(seg.frames) * kLatentDim, what + " segment latents");
    }
    expect(prompt.cut == record.require("cut").as_i64(), what + " cut");
    expect(program_kind(*prompt.program) == record.require("program").as_string(), what + " program");
    if (const auto * max_rows = record.find("max_rows")) {
        expect(prompt.program->max_rows == max_rows->as_i64(), what + " max_rows " +
               std::to_string(prompt.program->max_rows));
    }
}

// Zero latents of a context segment: prompt rows depend only on its frame count.
inline small::ContextAudio context_audio(int64_t frames) {
    return {std::vector<float>(static_cast<size_t>(frames) * kLatentDim), static_cast<int>(frames)};
}

// prompt.tts cases; `section` holds "tts", "voice_frames" and "history_codes".
inline int check_tts(const Tokenizer & tokenizer, const json::Value & section) {
    const auto & voice_frames = section.require("voice_frames").as_array();
    const auto history_codes = ints(section.require("history_codes"));
    int n = 0;
    for (const auto & record : section.require("tts").as_array()) {
        const auto & text = record.require("text").as_string();
        std::vector<small::Reference> voices;
        for (const auto & v : record.require("voices").as_array()) {
            small::Reference reference;
            static_cast<small::ContextAudio &>(reference) =
                context_audio(voice_frames[static_cast<size_t>(v.as_array()[0].as_i64())].as_i64());
            reference.transcript = v.as_array()[1].as_string();
            voices.push_back(std::move(reference));
        }
        std::vector<small::HistoryTurn> history;
        for (const auto & h : record.require("history").as_array()) {
            small::HistoryTurn turn;
            turn.text = h.as_array()[0].as_string();
            turn.speaker = static_cast<int>(h.as_array()[1].as_i64());
            if (h.as_array()[2].as_i64()) {
                turn.codes = history_codes;
                turn.frames = static_cast<int>(history_codes.size() / small::kCodebooks);
            }
            history.push_back(std::move(turn));
        }
        const auto * max_frames_value = record.find("max_frames");
        const std::optional<int> max_frames = max_frames_value && !max_frames_value->is_null()
            ? std::optional<int>(static_cast<int>(max_frames_value->as_i64()))
            : std::nullopt;
        const auto instructions = strings(record.require("instructions"));
        const bool pauses = record.require("pauses").as_bool();
        const int x_tts = static_cast<int>(record.require("x_tts").as_i64());
        auto build = [&] { return small::tts_prompt(tokenizer, text, voices, instructions, pauses, history, max_frames, x_tts); };
        const auto * error = record.find("error");
        if (error && error->is_bool() && error->as_bool()) {
            expect(rejected(build), "tts \"" + text + "\" was accepted");
        } else {
            check_prompt(record, build(), "tts \"" + text + "\"");
        }
        ++n;
    }
    return n;
}

inline int check_asr_instructions(const Tokenizer & tokenizer, const json::Value & cases) {
    int n = 0;
    for (const auto & record : cases.as_array()) {
        const auto instructions = strings(record.require("instructions"));
        const bool labels = record.require("speaker_labels").as_bool();
        const auto & context = record.require("context").as_string();
        const bool pauses = record.require("pauses").as_bool();
        auto run = [&] { return small::asr_instructions(tokenizer, instructions, labels, context, pauses); };
        const auto & out = record.require("out");
        const std::string what = "asr_instructions case " + std::to_string(n);
        if (out.is_null()) {
            expect(rejected(run), what + " was accepted");
        } else {
            expect(run() == strings(out), what);
        }
        ++n;
    }
    return n;
}

inline int check_chat_ids(const Tokenizer & tokenizer, const json::Value & cases) {
    int n = 0;
    for (const auto & record : cases.as_array()) {
        const auto & text = record.as_array()[0].as_string();
        expect_ids(small::chat_text_ids(tokenizer, text), record.as_array()[1], "chat_text_ids \"" + text + "\"");
        ++n;
    }
    return n;
}

inline int check_stream(const Tokenizer & tokenizer, const json::Value & cases) {
    int n = 0;
    for (const auto & record : cases.as_array()) {
        small::StreamDecoder decoder(tokenizer);
        const auto ids = ints(record.require("ids"));
        const auto deltas = strings(record.require("deltas"));
        for (size_t i = 0; i < ids.size(); ++i) {
            const auto got = decoder.push(ids[i]);
            expect(got == deltas[i], "stream case " + std::to_string(n) + " push " + std::to_string(i) + ": \"" + got +
                   "\" expected \"" + deltas[i] + "\"");
        }
        expect(decoder.flush() == record.require("flush").as_string(), "stream case " + std::to_string(n) + " flush");
        ++n;
    }
    return n;
}

}  // namespace zonos3_small_checks
