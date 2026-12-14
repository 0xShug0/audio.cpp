// GigaAM-v4 streaming session test: the transcript and word timestamps of sample_16k.wav at 160 ms chunks must
// match the checkpoint's own GigaAMStreaming (PyTorch fp32, see README.md: python_reference.py
// --future-context-ms 160 --word-timestamps) and must not depend on how the audio is packetized or on its
// sample rate and channel count (the stream resamples like the offline path). On a longer input (three clips back
// to back, 42 s) the stream's word timestamps must not drift (as the Parakeet window timestamp check): against each
// clip streamed alone and shifted by its offset, most words match, at a median start difference of at most one encoder
// frame and at most three frames for any word (a word may be emitted a little earlier or later with another left
// context; drift would move them all).
//
// Requires models/GigaAM-ASR-GGUF/gigaam-v4-rnnt-f16.gguf (see docs/models/gigaam_asr.md); without it the test
// SKIPs via SKIP_RETURN_CODE. Pass --model to use another file and --spec for a model spec directory. The vad_gate
// checks need the bundled Silero VAD; the check with a VAD that caps speech length runs when
// models/FireRedVAD-GGUF/firered-stream-vad-f32.gguf is there (see docs/models/firered_vad.md).

#include "engine/framework/audio/resampling.h"
#include "engine/framework/audio/wav_reader.h"
#include "engine/framework/runtime/model.h"
#include "engine/framework/runtime/registry.h"
#include "engine/framework/runtime/session.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef ENGINE_REPO_ROOT
#define ENGINE_REPO_ROOT "."
#endif

namespace {

constexpr int kExitSkip = 125;
const char * kExpectedText =
    "Some call me nature, others call me Mother Nature. I've been here for over 4.5 billion years. "
    "22 500 times longer than you.";
// First and last words of the reference (16 kHz samples; frames of 40 ms).
const engine::runtime::WordTimestamp kFirstWord{{15360, 16640}, "Some", 0.0f};
const engine::runtime::WordTimestamp kLastWord{{221440, 225151}, "you.", 0.0f};  // end clipped to the audio

std::string arg_value(int argc, char ** argv, const std::string & name, const std::string & fallback) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (argv[i] == name) return argv[i + 1];
    }
    return fallback;
}

struct StreamResult {
    std::string text;
    std::string deltas;
    std::vector<engine::runtime::WordTimestamp> words;
    std::vector<engine::runtime::SpeechSegment> segments;
};

StreamResult run_stream(engine::runtime::IStreamingVoiceTaskSession & session, const std::vector<float> & samples,
    int sample_rate, int channels, size_t packet_frames, const std::map<std::string, std::string> & extra = {}) {
    StreamResult out;
    session.set_stream_event_sink([&](const engine::runtime::StreamEvent & event) {
        if (event.partial_text) out.deltas += event.partial_text->text;
    });
    engine::runtime::TaskRequest request;
    request.options["return_timestamps"] = "true";
    for (const auto & [key, value] : extra) request.options[key] = value;
    session.start_stream(request);
    const size_t step = packet_frames * static_cast<size_t>(channels);
    for (size_t offset = 0; offset < samples.size(); offset += step) {
        const size_t count = std::min(step, samples.size() - offset);
        session.process_audio_chunk({sample_rate, channels, static_cast<int64_t>(offset / channels),
            std::vector<float>(samples.begin() + static_cast<std::ptrdiff_t>(offset),
                               samples.begin() + static_cast<std::ptrdiff_t>(offset + count))});
    }
    const auto result = session.finish_stream();
    session.set_stream_event_sink(nullptr);
    out.text = result.text_output ? result.text_output->text : "";
    out.words = result.word_timestamps;
    out.segments = result.speech_segments;
    return out;
}

bool same_word(const engine::runtime::WordTimestamp & a, const engine::runtime::WordTimestamp & b) {
    return a.word == b.word && a.span.start_sample == b.span.start_sample && a.span.end_sample == b.span.end_sample;
}

bool same_stream(const StreamResult & a, const StreamResult & b) {
    if (a.text != b.text || a.deltas != b.deltas || a.words.size() != b.words.size() ||
        a.segments.size() != b.segments.size()) {
        return false;
    }
    for (size_t i = 0; i < a.words.size(); ++i) {
        if (!same_word(a.words[i], b.words[i])) return false;
    }
    for (size_t i = 0; i < a.segments.size(); ++i) {
        if (a.segments[i].span.start_sample != b.segments[i].span.start_sample ||
            a.segments[i].span.end_sample != b.segments[i].span.end_sample || a.segments[i].text != b.segments[i].text) {
            return false;
        }
    }
    return true;
}

}  // namespace

int main(int argc, char ** argv) {
    const std::filesystem::path root(ENGINE_REPO_ROOT);
    const std::filesystem::path model_path =
        arg_value(argc, argv, "--model", (root / "models/GigaAM-ASR-GGUF/gigaam-v4-rnnt-f16.gguf").string());
    const std::string spec = arg_value(argc, argv, "--spec", "");
    if (!std::filesystem::exists(model_path)) {
        std::printf("SKIP: %s not found\n", model_path.string().c_str());
        return kExitSkip;
    }
    try {
        const auto wav = engine::audio::read_wav_f32(root / "assets/resources/sample_16k.wav");
        if (wav.sample_rate != 16000 || wav.channels != 1) throw std::runtime_error("sample_16k.wav must be 16 kHz mono");

        auto registry = engine::runtime::make_default_registry();
        engine::runtime::ModelLoadRequest load;
        load.model_path = model_path;
        load.family_hint = "gigaam_asr";
        if (!spec.empty()) load.model_spec_override = std::filesystem::path(spec);
        auto model = registry.load(load);
        engine::runtime::SessionOptions options;
        options.backend.type = engine::core::BackendType::Cpu;
        options.backend.threads = 4;
        options.options["gigaam_asr.future_context_ms"] = "160";
        auto session = model->create_task_session(
            {engine::runtime::VoiceTaskKind::Asr, engine::runtime::RunMode::Streaming}, options);
        auto * streaming = dynamic_cast<engine::runtime::IStreamingVoiceTaskSession *>(session.get());
        if (streaming == nullptr) throw std::runtime_error("gigaam_asr has no streaming session");
        engine::runtime::AudioBuffer contract{16000, 1, {}};
        session->prepare(engine::runtime::build_preparation_request(contract));

        int failures = 0;
        const auto check = [&](bool ok, const std::string & what) {
            if (!ok) {
                std::fprintf(stderr, "FAIL: %s\n", what.c_str());
                ++failures;
            }
        };
        // Packets of 7 ms, one chunk (160 ms), 1 s and the whole file in one call: the same stream.
        StreamResult first;
        for (const size_t packet : {112u, 2560u, 16000u, static_cast<unsigned>(wav.samples.size())}) {
            const auto result = run_stream(*streaming, wav.samples, 16000, 1, packet);
            const std::string label = "packet " + std::to_string(packet) + " samples";
            check(result.text == kExpectedText, label + ": text \"" + result.text + "\"");
            check(result.deltas == result.text, label + ": the deltas do not add up to the final text");
            check(result.words.size() == 23, label + ": " + std::to_string(result.words.size()) + " words");
            if (!result.words.empty()) {
                check(same_word(result.words.front(), kFirstWord) && same_word(result.words.back(), kLastWord),
                    label + ": first/last word timestamps");
            }
            if (packet == 112u) {
                first = result;
            } else {
                bool same = result.words.size() == first.words.size();
                for (size_t i = 0; same && i < first.words.size(); ++i) same = same_word(result.words[i], first.words[i]);
                check(same, label + ": words differ from 7 ms packets");
            }
        }
        // 48 kHz stereo: the stream resamples exactly as the offline linear resampler does, so it equals streaming
        // the resampled 16 kHz signal; word times come back in 48 kHz samples.
        const auto up = engine::audio::resample_mono_linear(wav.samples, 16000, 48000);
        std::vector<float> stereo;
        for (const float value : up) {
            stereo.push_back(value);
            stereo.push_back(value);
        }
        const auto down = engine::audio::resample_mono_linear(up, 48000, 16000);
        const auto expected = run_stream(*streaming, down, 16000, 1, 2560);
        const auto resampled = run_stream(*streaming, stereo, 48000, 2, 1501);
        check(resampled.text == expected.text, "48 kHz stereo: text \"" + resampled.text + "\"");
        bool scaled = resampled.words.size() == expected.words.size();
        for (size_t i = 0; scaled && i < expected.words.size(); ++i) {
            scaled = resampled.words[i].word == expected.words[i].word &&
                     resampled.words[i].span.start_sample == 3 * expected.words[i].span.start_sample;
        }
        check(scaled, "48 kHz stereo: word timestamps");
        // No drift on a longer stream: three clips back to back (42 s) against each clip streamed alone, shifted by its
        // offset. Only the left context differs, so after aligning the words most must match and start at the same
        // frames, give or take a few.
        const auto other = engine::audio::read_wav_f32(
            root / "assets/asr_validation/librispeech/librispeech_test_clean_6930-75918-0001.wav");
        std::vector<std::vector<float>> clips{wav.samples, other.samples, wav.samples};
        for (auto & clip : clips) {  // whole 320 ms chunks, so the clips keep their chunk grid in the long stream
            clip.resize((clip.size() + 5119) / 5120 * 5120, 0.0f);
        }
        std::vector<float> joined;
        for (const auto & clip : clips) joined.insert(joined.end(), clip.begin(), clip.end());
        const auto streamed = run_stream(*streaming, joined, 16000, 1, 320);
        std::vector<engine::runtime::WordTimestamp> alone;
        int64_t offset = 0;
        for (const auto & clip : clips) {
            for (auto word : run_stream(*streaming, clip, 16000, 1, 320).words) {
                word.span.start_sample += offset;
                word.span.end_sample += offset;
                alone.push_back(word);
            }
            offset += static_cast<int64_t>(clip.size());
        }
        const auto & a = alone;
        const auto & b = streamed.words;
        check(!a.empty() && !b.empty(), "42 s: no words");
        // Longest common subsequence of the two word lists.
        std::vector<std::vector<int>> lcs(a.size() + 1, std::vector<int>(b.size() + 1, 0));
        for (size_t i = a.size(); i-- > 0;) {
            for (size_t j = b.size(); j-- > 0;) {
                lcs[i][j] = a[i].word == b[j].word ? lcs[i + 1][j + 1] + 1 : std::max(lcs[i + 1][j], lcs[i][j + 1]);
            }
        }
        std::vector<int64_t> differences;
        for (size_t i = 0, j = 0; i < a.size() && j < b.size();) {
            if (a[i].word == b[j].word) {
                differences.push_back(std::llabs(a[i].span.start_sample - b[j].span.start_sample));
                ++i, ++j;
            } else if (lcs[i + 1][j] >= lcs[i][j + 1]) {
                ++i;
            } else {
                ++j;
            }
        }
        const size_t matched = differences.size();
        std::sort(differences.begin(), differences.end());
        const int64_t median = matched ? differences[matched / 2] : 0, worst = matched ? differences.back() : 0;
        check(matched * 10 >= b.size() * 9, "42 s: only " + std::to_string(matched) + " of " +
            std::to_string(b.size()) + " words match the clips streamed alone");
        // A word may be emitted up to three frames earlier or later with another left context; drift moves them all.
        check(median <= 640 && worst <= 1920, "42 s: timestamp drift, median " + std::to_string(median) +
            ", largest " + std::to_string(worst) + " samples");
        std::printf("42 s: %zu words, %zu match the clips streamed alone; start difference median %lld, largest %lld "
            "samples\n", b.size(), matched, static_cast<long long>(median), static_cast<long long>(worst));
        // endpoint_silence_ms is a request option: streams of one session may use different values (the endpoint VAD
        // session is rebuilt when it changes); the same value again gives the same result.
        const auto vad = root / "assets/framework/models/silero_vad/silero_vad_16k.safetensors";
        if (std::filesystem::exists(vad)) {
            auto vad_options = options;
            vad_options.options["gigaam_asr.vad_model_path"] = vad.string();
            auto vad_session = model->create_task_session(
                {engine::runtime::VoiceTaskKind::Asr, engine::runtime::RunMode::Streaming}, vad_options);
            auto * vad_streaming = dynamic_cast<engine::runtime::IStreamingVoiceTaskSession *>(vad_session.get());
            vad_session->prepare(engine::runtime::build_preparation_request(contract));
            std::vector<float> paused = wav.samples;
            paused.insert(paused.end(), 16000, 0.0f);
            paused.insert(paused.end(), wav.samples.begin(), wav.samples.end());
            const auto first = run_stream(*vad_streaming, paused, 16000, 1, 320, {{"endpoint_silence_ms", "300"}});
            const auto longer = run_stream(*vad_streaming, paused, 16000, 1, 320, {{"endpoint_silence_ms", "700"}});
            const auto again = run_stream(*vad_streaming, paused, 16000, 1, 320, {{"endpoint_silence_ms", "300"}});
            check(first.segments.size() >= 2 && longer.segments.size() >= 2, "endpoints: a 1 s pause ends a segment");
            bool same = again.text == first.text && again.segments.size() == first.segments.size();
            for (size_t i = 0; same && i < first.segments.size(); ++i) {
                same = again.segments[i].span.end_sample == first.segments[i].span.end_sample;
            }
            check(same, "endpoints: the same endpoint_silence_ms again gives the same segments");
            std::printf("endpoints: %zu segments at 300 ms, %zu at 700 ms, then 300 ms again\n", first.segments.size(),
                longer.segments.size());
            // vad_gate is off by default: without the option the stream is the same as with vad_gate=false (text,
            // deltas, words, segments). With vad_gate=true a segment's text is held until the VAD hears speech: speech
            // keeps all its text, 20 s of near-silence (+-1 LSB of noise; GigaAM-v4 decodes "Да." from it) gives none.
            const auto ungated = run_stream(*vad_streaming, paused, 16000, 1, 320,
                {{"endpoint_silence_ms", "300"}, {"vad_gate", "false"}});
            const auto gated = run_stream(*vad_streaming, paused, 16000, 1, 320,
                {{"endpoint_silence_ms", "300"}, {"vad_gate", "true"}});
            check(same_stream(first, ungated), "vad_gate: the default differs from vad_gate=false");
            check(gated.text == first.text && gated.deltas == gated.text,
                "vad_gate: speech text \"" + gated.text + "\" with the gate, \"" + first.text + "\" without");
            std::vector<float> hiss(static_cast<size_t>(20 * 16000));  // the word comes after 10-20 s of it
            uint32_t state = 1;
            for (auto & x : hiss) {
                state = state * 1664525u + 1013904223u;
                x = static_cast<float>(static_cast<int>((state >> 16) % 3u) - 1) / 32768.0f;
            }
            const auto hiss_default = run_stream(*vad_streaming, hiss, 16000, 1, 320, {{"endpoint_silence_ms", "300"}});
            const auto hiss_ungated = run_stream(*vad_streaming, hiss, 16000, 1, 320,
                {{"endpoint_silence_ms", "300"}, {"vad_gate", "false"}});
            const auto hiss_gated = run_stream(*vad_streaming, hiss, 16000, 1, 320,
                {{"endpoint_silence_ms", "300"}, {"vad_gate", "true"}});
            check(same_stream(hiss_default, hiss_ungated), "vad_gate: near-silence, the default differs from false");
            check(hiss_gated.text.empty() && hiss_gated.deltas.empty() && hiss_gated.segments.empty() &&
                      hiss_gated.words.empty(),
                "vad_gate: near-silence gave \"" + hiss_gated.text + "\" with the gate");
            if (hiss_ungated.text.empty()) {
                std::printf("note: without the gate the near-silence gives no text here either, so the near-silence "
                            "check proves nothing on this build\n");
            }
            std::printf("vad_gate: default = false; speech text kept with the gate; near-silence \"%s\" without the "
                        "gate, \"\" with it\n", hiss_ungated.text.c_str());
        }
        // A VAD that caps speech length ends a segment and starts the next one in the same window (FireRed Stream-VAD,
        // max_speech_duration_sec 20 by default): the gate must keep the speech after the cut. Three shifted copies
        // of the 42 s stream mixed leave no pause, so the VAD stays in speech until the cap.
        const auto firered = root / "models/FireRedVAD-GGUF/firered-stream-vad-f32.gguf";
        if (std::filesystem::exists(firered)) {
            std::vector<float> babble(joined.size(), 0.0f);
            for (const size_t shift : {size_t{0}, size_t{84800}, size_t{177600}}) {
                for (size_t i = 0; i < joined.size(); ++i) babble[i] += 0.5f * joined[(i + shift) % joined.size()];
            }
            auto capped_options = options;
            capped_options.options["gigaam_asr.vad_model_path"] = firered.string();
            auto capped_session = model->create_task_session(
                {engine::runtime::VoiceTaskKind::Asr, engine::runtime::RunMode::Streaming}, capped_options);
            auto * capped = dynamic_cast<engine::runtime::IStreamingVoiceTaskSession *>(capped_session.get());
            capped_session->prepare(engine::runtime::build_preparation_request(contract));
            const auto gated = run_stream(*capped, babble, 16000, 1, 320,
                {{"endpoint_silence_ms", "300"}, {"vad_gate", "true"}});
            const auto ungated = run_stream(*capped, babble, 16000, 1, 320,
                {{"endpoint_silence_ms", "300"}, {"vad_gate", "false"}});
            const bool cap = std::any_of(ungated.segments.begin(), ungated.segments.end(),
                [](const engine::runtime::SpeechSegment & s) {
                    return s.span.end_sample - s.span.start_sample >= 19 * 16000;
                });
            check(cap, "vad_gate, capped speech: no segment reached the 20 s cap");
            check(gated.text == ungated.text && gated.segments.size() == ungated.segments.size(),
                "vad_gate, capped speech: \"" + gated.text + "\" with the gate, \"" + ungated.text + "\" without");
            std::printf("vad_gate, capped speech: %zu segments with the gate, %zu without\n", gated.segments.size(),
                ungated.segments.size());
        }
        if (failures == 0) std::printf("gigaam_asr streaming session test passed\n");
        return failures == 0 ? 0 : 1;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
