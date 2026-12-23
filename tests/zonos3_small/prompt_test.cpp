// zonos3_small_prompt_test <prompt_cases.json>
// ZONOS3-Small chat-format rows, generation programs, tag normalization, text helpers and host sampling against the
// Python runtime (tests/zonos3_small/make_prompt_cases.py). Tokenizer-dependent prompts use the fixture's synthetic
// byte-level tokenizer; chat_test.cpp repeats them with the checkpoint tokenizer.
#include "engine/community_models/zonos3_small/sampler.h"

#include "prompt_checks.h"

#include <cstdio>
#include <iostream>
#include <limits>
#include <map>

namespace {

using namespace zonos3_small_checks;

std::string hex(const std::string & text) {
    std::string out;
    char buffer[4];
    for (const unsigned char c : text) {
        std::snprintf(buffer, sizeof(buffer), "%02x", c);
        out += buffer;
    }
    return out;
}

small::Op op_of(const json::Value & record) {
    const auto & a = record.as_array();
    const auto & kind = a[0].as_string();
    if (kind == "t") return small::text_op(ints(a[1]));
    if (kind == "l") {  // latents [frames][dim]
        const auto frames = a[1].as_i64(), dim = a[2].as_i64();
        return small::ctx_op(small::ContextAudio{std::vector<float>(static_cast<size_t>(frames * dim)), static_cast<int>(frames)},
                             static_cast<int>(a[3].as_i64()));
    }
    return small::span_op(ints(a[1]), a[2].as_i64() != 0);
}

std::vector<small::Op> ops_of(const json::Value & record) {
    std::vector<small::Op> ops;
    for (const auto & op : record.require("ops").as_array()) ops.push_back(op_of(op));
    return ops;
}

int check_rows(const json::Value & cases) {
    int n = 0;
    for (const auto & record : cases.require("rows").as_array()) {
        const auto ops = ops_of(record);
        const auto rows = small::build_rows(ops);
        expect(rows.n == small::count_rows(ops), "count_rows");
        expect_ids(rows.tokens, record.require("tokens"), "build_rows case " + std::to_string(n));
        const auto & ctx = record.require("ctx").as_array();
        expect(rows.ctx.size() == ctx.size(), "build_rows reference segments");
        for (size_t i = 0; i < ctx.size(); ++i) {
            const auto & seg = rows.ctx[i];
            expect_ids({seg.row, seg.rows, seg.x, seg.frames}, ctx[i], "build_rows segment");
        }
        ++n;
    }
    const auto & too_long = cases.require("rows_too_long");
    const auto ops = ops_of(too_long);
    expect(rejected([&] { (void) small::build_rows(ops, static_cast<int>(too_long.require("max_rows").as_i64())); }),
           "an over-long prompt was accepted");
    expect(rejected([&] { (void) small::build_rows({small::ctx_op({}, 2)}); }), "empty reference codes were accepted");
    ++n;
    for (const auto & record : cases.require("shear").as_array()) {
        const auto codes = ints(record.require("codes"));
        const int frames = static_cast<int>(codes.size() / small::kCodebooks);
        expect_ids(small::shear(codes.data(), frames, record.require("closed").as_i64() != 0), record.require("out"),
                   "shear");
        ++n;
    }
    return n;
}

void check_events(const small::ProgramEvents & events, small::Program & program, const json::Value & step,
                  const std::string & what) {
    expect_ids(events.frames, step.require("frames"), what + " frames");
    expect(events.text == step.require("text").as_string(),
           what + " text \"" + events.text + "\" expected \"" + step.require("text").as_string() + "\"");
    const auto & finished = step.require("finished");
    expect(finished.is_null() ? !events.finished : events.finished && *events.finished == finished.as_string(),
           what + " finish reason");
    std::vector<int32_t> pending;
    for (const auto & row : program.pending) pending.insert(pending.end(), row.begin(), row.end());
    std::vector<int32_t> expected;
    for (const auto & row : step.require("pending").as_array()) {
        const auto r = ints(row);
        expected.insert(expected.end(), r.begin(), r.end());
    }
    expect(pending == expected, what + " queued rows " + join(pending));
    program.pending.clear();
}

small::TextMask mask_of(const std::string & name) {
    if (name == "PLAIN") return small::TextMask::Plain;
    if (name == "TRANSCRIPT") return small::TextMask::Transcript;
    if (name == "RAW") return small::TextMask::Raw;
    return small::TextMask::None;
}

int check_programs(const Tokenizer & tokenizer, const json::Value & cases) {
    int n = 0;
    for (const auto & record : cases.require("programs").as_array()) {
        const auto & kind = record.require("kind").as_string();
        const std::string what = kind + " case " + std::to_string(n);
        const auto & steps = record.require("steps").as_array();
        if (kind == "text_once") {
            small::TextOnce program(tokenizer, mask_of(record.require("mask").as_string()),
                                    static_cast<int32_t>(record.require("stop").as_i64()),
                                    static_cast<int>(record.require("max_tokens").as_i64()));
            for (size_t i = 0; i < steps.size(); ++i) {
                expect(program.mode() == small::Mode::Text, what + " mode");
                expect(program.text_controls().mask == mask_of(record.require("mask").as_string()), what + " mask");
                small::ProgramEvents events;
                program.on_text(static_cast<int32_t>(steps[i].require("id").as_i64()), events);
                check_events(events, program, steps[i], what + " step " + std::to_string(i));
            }
            expect(program.mode() == small::Mode::Done, what + " not done");
            ++n;
            continue;
        }
        std::unique_ptr<small::Program> program;
        const int max_frames_or_null = record.require("max_frames").is_null()
            ? -1 : static_cast<int>(record.require("max_frames").as_i64());
        if (kind == "audio_once") {
            program = std::make_unique<small::AudioOnce>(max_frames_or_null, ints(record.require("prefix")));
        } else {
            std::vector<std::pair<int, std::string>> turns;
            for (const auto & t : record.require("turns").as_array()) {
                turns.emplace_back(static_cast<int>(t.as_array()[0].as_i64()), t.as_array()[1].as_string());
            }
            program = std::make_unique<small::TurnsTts>(
                tokenizer, std::move(turns),
                max_frames_or_null < 0 ? std::nullopt : std::optional<int>(max_frames_or_null));
        }
        expect(program->max_rows == record.require("max_rows").as_i64(), what + " max_rows");
        for (size_t i = 0; i < steps.size(); ++i) {
            const std::string at = what + " step " + std::to_string(i);
            expect(program->mode() == small::Mode::Audio, at + " mode");
            const auto controls = program->audio_controls();
            expect_ids(std::vector<int32_t>(controls.force.begin(), controls.force.end()), steps[i].require("force"),
                       at + " force");
            expect_ids(std::vector<int32_t>(controls.allow_eoa.begin(), controls.allow_eoa.end()),
                       steps[i].require("allow"), at + " allow_eoa");
            const auto row = ints(steps[i].require("row"));
            small::ProgramEvents events;
            program->on_audio(row.data(), events);
            check_events(events, *program, steps[i], at);
        }
        expect(program->mode() == small::Mode::Done, what + " not done");
        ++n;
    }
    expect(rejected([] { (void) small::AudioOnce(0); }), "max_frames 0 was accepted");
    expect(rejected([&] { (void) small::TurnsTts(tokenizer, {{17, "x"}}, std::nullopt); }), "speaker 17 was accepted");
    return n + 2;
}

int check_masks(const json::Value & cases) {
    int n = 0;
    for (const auto & [name, spans] : cases.require("masks").as_object()) {
        std::vector<bool> allowed(small::kTextVocab, false);
        for (const auto & span : spans.as_array()) {
            for (auto id = span.as_array()[0].as_i64(); id < span.as_array()[1].as_i64(); ++id) {
                allowed[static_cast<size_t>(id)] = true;
            }
        }
        for (int32_t id = 0; id < small::kTextVocab; ++id) {
            expect(small::text_allowed(mask_of(name), id) == allowed[static_cast<size_t>(id)],
                   "text mask " + name + " at id " + std::to_string(id));
        }
        ++n;
    }
    for (int32_t id = 0; id < small::kTextVocab; ++id) expect(small::text_allowed(small::TextMask::None, id), "no mask");
    return n + 1;
}

void check_text_helpers(const json::Value & cases, std::map<std::string, int> & counts) {
    for (const auto & pair : cases.require("tags").as_array()) {
        const auto & input = pair.as_array()[0].as_string();
        const auto got = small::normalize_tags(input);
        const auto & want = pair.as_array()[1].as_string();
        expect(got == want, "normalize_tags \"" + input + "\": \"" + got + "\" expected \"" + want + "\" (" + hex(got) + ")");
        ++counts["tags"];
    }
    for (const auto & pair : cases.require("pause_bucket").as_array()) {
        expect(small::pause_bucket(pair.as_array()[0].as_number()) == pair.as_array()[1].as_i64(), "pause_bucket");
        ++counts["pauses"];
    }
    const auto surfaces = strings(cases.require("pause_surface"));
    for (int k = 1; k <= 10; ++k) expect(small::pause_surface(k) == surfaces[static_cast<size_t>(k - 1)], "pause_surface");
    counts["pauses"] += 10;
    for (const auto & pair : cases.require("drop_short_pauses").as_array()) {
        const auto got = small::drop_short_pauses(pair.as_array()[0].as_string());
        expect(got == pair.as_array()[1].as_string(), "drop_short_pauses \"" + pair.as_array()[0].as_string() + "\": \"" +
               got + "\"");
        ++counts["pauses"];
    }
    for (const auto & pair : cases.require("drop_enclosing_quote").as_array()) {
        const auto got = small::drop_enclosing_quote(pair.as_array()[0].as_string());
        expect(got == pair.as_array()[1].as_string(), "drop_enclosing_quote \"" + pair.as_array()[0].as_string() +
               "\": \"" + got + "\"");
        ++counts["quotes"];
    }
    for (const auto & pair : cases.require("chunk_max_frames").as_array()) {
        expect(small::chunk_max_frames(pair.as_array()[0].as_string()) == pair.as_array()[1].as_i64(),
               "chunk_max_frames");
        ++counts["chunk"];
    }
    expect(small::translate_instruction("German") == cases.require("translate").as_string(), "translate instruction");
}

int check_asr(const Tokenizer & tokenizer, const json::Value & cases) {
    const auto audio = context_audio(cases.require("asr_frames").as_i64());
    int n = 0;
    for (const auto & record : cases.require("asr").as_array()) {
        const auto prompt = small::asr_prompt(tokenizer, audio, static_cast<int>(record.require("x_user").as_i64()),
                                              strings(record.require("instructions")), record.require("pauses").as_bool(), 77);
        check_prompt(record, prompt, "asr case " + std::to_string(n));
        expect(prompt.program->text_controls().mask == small::TextMask::Transcript, "asr mask");
        ++n;
    }
    return n;
}

// ------------------------------------------------------------------------------------------------ sampler
uint64_t splitmix(uint64_t seed, uint64_t i) {
    uint64_t z = seed * (uint64_t{1} << 20) + i + 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

std::vector<float> gen_logits(uint64_t seed, int n, bool coarse) {
    std::vector<float> out(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        const uint64_t z = splitmix(seed, static_cast<uint64_t>(i));
        out[static_cast<size_t>(i)] = coarse
            ? static_cast<float>(static_cast<double>(static_cast<int64_t>(z % 9) - 4) * 1.5)
            : static_cast<float>(static_cast<double>(static_cast<int64_t>(z % 24001) - 12000) / 1000.0);
    }
    return out;
}

small::Sampling sampling_of(const json::Value & values) {
    const auto & a = values.as_array();
    small::Sampling s;
    s.temperature = a[0].as_f32();
    s.top_k = static_cast<int>(a[1].as_i64());
    s.top_p = a[2].as_f32();
    s.repetition_penalty = a.size() > 3 ? a[3].as_f32() : 1.0f;
    return s;
}

int check_sampler(const json::Value & cases) {
    const auto & sampler = cases.require("sampler");
    int n = 0;
    for (const auto & record : sampler.require("audio").as_array()) {
        small::AudioSampler audio(sampling_of(record.require("sampling")));
        for (const auto & row : record.require("window").as_array()) audio.push(ints(row).data());
        const auto logits = gen_logits(static_cast<uint64_t>(record.require("seed").as_i64()),
                                       small::kCodebooks * small::kAudioVocab, record.require("coarse").as_bool());
        small::AudioControls controls;
        const auto force = ints(record.require("force"));
        const auto allow = ints(record.require("allow"));
        for (int c = 0; c < small::kCodebooks; ++c) {
            controls.force[static_cast<size_t>(c)] = force[static_cast<size_t>(c)];
            controls.allow_eoa[static_cast<size_t>(c)] = static_cast<uint8_t>(allow[static_cast<size_t>(c)]);
        }
        std::vector<float> u;
        for (const auto & v : record.require("u").as_array()) u.push_back(v.as_f32());
        std::vector<int32_t> out(small::kCodebooks);
        audio.sample(logits.data(), u.data(), controls, out.data());
        expect_ids(out, record.require("out"), "audio sampler case " + std::to_string(n));
        ++n;
    }
    for (const auto & record : sampler.require("text").as_array()) {
        const auto logits = gen_logits(static_cast<uint64_t>(record.require("seed").as_i64()), small::kTextVocab, false);
        const auto got = small::sample_text(logits.data(), sampling_of(record.require("sampling")),
                                            record.require("u").as_f32(), mask_of(record.require("mask").as_string()),
                                            static_cast<int32_t>(record.require("force").as_i64()));
        expect(got == record.require("out").as_i64(), "text sampler case: got " + std::to_string(got));
        ++n;
    }
    for (const auto & record : sampler.require("column").as_array()) {
        const int size = static_cast<int>(record.require("n").as_i64());
        const auto x = gen_logits(static_cast<uint64_t>(record.require("seed").as_i64()), size,
                                  record.require("coarse").as_bool());
        const auto got = small::sample_column(x.data(), size, sampling_of(record.require("sampling")),
                                              record.require("u").as_f32());
        expect(got == record.require("out").as_i64(), "sample_column case: got " + std::to_string(got));
        ++n;
    }
    const auto & uniforms = cases.require("uniforms");
    small::Uniforms stream(static_cast<uint32_t>(uniforms.require("seed").as_i64()));
    std::vector<float> got;
    for (int step = 0; step < 2; ++step) {
        const auto u = stream.next();
        got.insert(got.end(), u.begin(), u.end());
    }
    const auto & want = uniforms.require("values").as_array();
    for (size_t i = 0; i < want.size(); ++i) expect(got[i] == want[i].as_f32(), "uniform " + std::to_string(i));
    return n + 1;
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        if (argc != 2) throw std::runtime_error("usage: zonos3_small_prompt_test CASES_JSON");
        const auto cases = json::parse_file(argv[1]);
        const Tokenizer tokenizer(cases.require("tokenizer_json").as_string());
        std::map<std::string, int> counts;
        counts["rows"] = check_rows(cases);
        counts["programs"] = check_programs(tokenizer, cases);
        counts["masks"] = check_masks(cases);
        check_text_helpers(cases, counts);
        counts["chat_ids"] = check_chat_ids(tokenizer, cases.require("chat_ids"));
        counts["tts"] = check_tts(tokenizer, cases);
        counts["asr"] = check_asr(tokenizer, cases);
        counts["asr_instructions"] = check_asr_instructions(tokenizer, cases.require("asr_instructions"));
        counts["stream"] = check_stream(tokenizer, cases.require("stream"));
        counts["sampler"] = check_sampler(cases);
        std::cout << "zonos3_small prompt cases passed:";
        for (const auto & [area, n] : counts) std::cout << " " << area << "=" << n;
        std::cout << "\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "zonos3_small_prompt_test: " << error.what() << "\n";
        return 1;
    }
}
