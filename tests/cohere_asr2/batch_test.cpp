#include "app/cli/args.h"
#include "engine/models/cohere_asr2/model.h"
#include "engine/framework/audio/wav_reader.h"
#include "engine/framework/audio/conversion.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/io/json.h"
#include "test_assert.h"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
using namespace engine;
using engine::test::require_eq;
using Clock = std::chrono::steady_clock;
runtime::TaskRequest recording(const std::string & path, const std::string & language) {
    const auto wav = audio::read_wav_f32(std::filesystem::path(path));
    runtime::TaskRequest request;
    request.audio_input = runtime::AudioBuffer{wav.sample_rate, wav.channels, wav.samples};
    request.options = {{"language", language}, {"return_timestamps", "true"}};
    return request;
}
io::json::Value describe(const runtime::TaskResult & result) {
    using J = io::json::Value;
    J::Array words;
    for (const auto & word : result.word_timestamps)
        words.push_back(J::make_object({{"word", J::make_string(word.word)},
            {"start", J::make_number(word.span.start_sample)}, {"end", J::make_number(word.span.end_sample)}}));
    return J::make_object({{"text", J::make_string(result.text_output->text)},
        {"language", J::make_string(result.text_output->language)}, {"words", J::make_array(std::move(words))},
        {"custom", result.custom_schema_output ? result.custom_schema_output->data : J::make_null()}});
}
bool equal_json(const io::json::Value & a, const io::json::Value & b) {
    if (a.kind() != b.kind()) return false;
    if (a.is_object()) {
        if (a.as_object().size() != b.as_object().size()) return false;
        for (const auto & entry : a.as_object()) {
            const auto * value = b.find(entry.first);
            if (!value || !equal_json(entry.second, *value)) return false;
        }
        return true;
    }
    if (a.is_array()) {
        if (a.as_array().size() != b.as_array().size()) return false;
        for (size_t i = 0; i < a.as_array().size(); ++i)
            if (!equal_json(a.as_array()[i], b.as_array()[i])) return false;
        return true;
    }
    return io::json::stringify(a) == io::json::stringify(b);
}
void same(const runtime::TaskResult & actual, const runtime::TaskResult & expected, const std::string & label) {
    require_eq(equal_json(describe(actual), describe(expected)), true, label);
}
void valid(const runtime::TaskResult & result, const runtime::TaskRequest & request) {
    if (!result.text_output || result.text_output->text.empty()) throw std::runtime_error("empty transcript");
    if (request.options.at("return_timestamps") == "true" && result.word_timestamps.empty())
        throw std::runtime_error("missing timestamps");
    const auto frames = static_cast<int64_t>(request.audio_input->samples.size() / request.audio_input->channels);
    for (const auto & word : result.word_timestamps)
        if (word.span.start_sample < 0 || word.span.end_sample < word.span.start_sample || word.span.end_sample > frames)
            throw std::runtime_error("timestamp outside source clock");
}
}
int main(int argc, char ** argv) {
    using namespace engine;
    debug::configure_logging({true, std::nullopt});
    const auto started = Clock::now();
    try {
        const auto arg = [&](const char * name) { auto value = minitts::cli::find_arg(argc, argv, name); if (!value) throw std::runtime_error(std::string("missing ") + name); return *value; };
        auto a = recording(arg("--audio"), "en");
        auto b = recording(arg("--other-audio"), "auto");
        // Same frame count, different real speech: catches content reuse hidden by shape-only caches.
        b.audio_input->samples = audio::convert_interleaved_audio_to_mono_linear_resampled(
            b.audio_input->samples, b.audio_input->sample_rate, b.audio_input->channels, a.audio_input->sample_rate);
        b.audio_input->channels = 1; b.audio_input->sample_rate = a.audio_input->sample_rate;
        if (a.audio_input->channels != 1) throw std::runtime_error("first fixture must be mono");
        b.audio_input->samples.resize(a.audio_input->samples.size(), 0);
        b.options["transcript_mode"] = "clean";
        if (minitts::cli::has_arg(argc, argv, "--check-alignment-defaults")) {
            using namespace models::cohere_asr2;
            const auto assets = load_assets(arg("--model"));
            core::ExecutionContext execution({minitts::cli::parse_backend(
                minitts::cli::find_arg(argc, argv, "--backend").value_or("cuda")), 0, 8});
            const auto weights = load_weights(*assets, execution);
            Pipeline pipeline(*assets, *weights, execution);
            std::vector<Pipeline::BatchItem> items(2);
            items[0].samples = audio::convert_interleaved_audio_to_mono_linear_resampled(
                a.audio_input->samples, a.audio_input->sample_rate, a.audio_input->channels, 16000);
            items[1].samples = audio::convert_interleaved_audio_to_mono_linear_resampled(
                b.audio_input->samples, b.audio_input->sample_rate, b.audio_input->channels, 16000);
            const auto defaults = pipeline.alignment_batch(items);
            for (auto & item : items) item.timestamps = true;
            const auto explicit_flags = pipeline.alignment_batch(items);
            require_eq(defaults.size(), items.size(), "alignment batch row count");
            for (size_t row = 0; row < items.size(); ++row) {
                test::require(!defaults[row].ctc.empty() && !defaults[row].boundaries.empty(), "explicit alignment omitted its heads");
                require_eq(defaults[row].mel_frames, static_cast<int64_t>(items[row].samples.size()) / 160, "alignment valid frames");
                test::require(defaults[row].ctc == explicit_flags[row].ctc &&
                    defaults[row].boundaries == explicit_flags[row].boundaries, "alignment depends on transcription timestamps option");
            }
            std::cout << "batch.alignment_defaults=pass\n";
            debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started));
            return 0;
        }
        auto c = recording(arg("--third-audio"), "zh"); c.options["num_beams"] = "2";
        auto d = a; d.options["num_beams"] = "2"; d.options["length_penalty"] = "0.6";
        auto e = recording(arg("--other-audio"), "en");
        e.options["audio_chunk_mode"] = "fixed"; e.options["audio_chunk_duration_sec"] = "6";
        auto f = a; f.options["return_timestamps"] = "false";
        std::vector<runtime::TaskRequest> requests{a,b,c,d,e,f};
        const bool smoke = minitts::cli::has_arg(argc, argv, "--smoke");
        if (smoke) requests.resize(2);
        runtime::ModelLoadRequest load; load.model_path = arg("--model"); load.family_hint = "cohere_asr2";
        auto model = models::cohere_asr2::make_cohere_asr2_loader()->load(load);
        runtime::SessionOptions options;
        options.backend.type = minitts::cli::parse_backend(minitts::cli::find_arg(argc, argv, "--backend").value_or("cuda"));
        options.backend.threads = 8;
        auto session = model->create_task_session({runtime::VoiceTaskKind::Asr, runtime::RunMode::Offline}, options);
        session->prepare(runtime::build_preparation_request(a));
        auto & offline = dynamic_cast<runtime::IOfflineVoiceTaskSession &>(*session);
        std::vector<runtime::TaskResult> controls;
        double serial_ms = 0;
        for (size_t i = 0; i < requests.size(); ++i) {
            auto result = offline.run(requests[i]); // populate the exact single graph before timing
            const auto t = Clock::now();
            auto repeat = offline.run(requests[i]);
            const auto ms = debug::elapsed_ms(t);
            same(repeat, result, "single repeated request"); valid(result, requests[i]);
            std::cout << "control.row=" << i << " ms=" << ms << " result=" << io::json::stringify(describe(result)) << '\n';
            if (i < 2) serial_ms += ms;
            controls.push_back(std::move(result));
        }
        io::json::Value::Array records;
        for (const auto & control : controls) records.push_back(describe(control));
        if (const auto path = minitts::cli::find_arg(argc, argv, "--record-controls")) {
            std::ofstream out(*path); if (!out) throw std::runtime_error("cannot write controls");
            out << io::json::stringify(io::json::Value::make_array(records));
        }
        if (const auto path = minitts::cli::find_arg(argc, argv, "--compare-controls")) {
            const auto expected = io::json::parse_file(*path).as_array();
            require_eq(expected.size(), records.size(), "control count");
            for (size_t i = 0; i < records.size(); ++i)
                require_eq(equal_json(records[i], expected[i]), true, "main versus candidate single " + std::to_string(i));
        }
        if (!minitts::cli::has_arg(argc, argv, "--controls-only")) {
            auto & batch = dynamic_cast<runtime::IBatchedOfflineVoiceTaskSession &>(*session);
            const auto execute = [&](const std::vector<size_t> & indices, const std::string & label) {
                std::vector<runtime::TaskRequest> selected;
                for (auto index : indices) selected.push_back(requests[index]);
                std::vector<runtime::TaskResult> results(indices.size());
                std::vector<bool> seen(indices.size(), false);
                const auto t = Clock::now();
                batch.run_batch(selected, [&](size_t row, runtime::TaskResult result) {
                    if (row >= results.size() || seen[row]) throw std::runtime_error("duplicate or invalid batch callback");
                    valid(result, selected[row]); seen[row] = true;
                    std::cout << label << ".completed=" << row << " elapsed_ms=" << debug::elapsed_ms(t) << '\n';
                    results[row] = std::move(result);
                });
                const auto ms = debug::elapsed_ms(t);
                for (size_t row = 0; row < indices.size(); ++row) {
                    require_eq(seen[row], true, "missing callback");
                    std::cout << label << ".row=" << row << " result=" << io::json::stringify(describe(results[row])) << '\n';
                    const auto & control = controls[indices[row]];
                    require_eq(results[row].text_output->text, control.text_output->text, label + " transcript versus single");
                    require_eq(results[row].word_timestamps.size(), control.word_timestamps.size(), label + " word count versus single");
                    for (size_t word = 0; word < control.word_timestamps.size(); ++word)
                        require_eq(results[row].word_timestamps[word].word, control.word_timestamps[word].word, label + " complete word sequence versus single");
                }
                std::cout << label << ".wall_ms=" << ms << '\n';
                return results;
            };
            auto first = execute({0,1}, "greedy");
            auto swapped = execute({1,0}, "greedy_swapped");
            same(swapped[0], first[1], "same-shape request moved to other lane");
            same(swapped[1], first[0], "same-shape request moved to other lane");
            auto repeated = execute({0,1}, "greedy_repeat");
            same(repeated[0], first[0], "batch repeat A"); same(repeated[1], first[1], "batch repeat B");
            if (minitts::cli::has_arg(argc, argv, "--check-hotwords")) {
                // Same audio, different policies. Each row must retain its own compiled bias
                // even when the next row replaces the decoder's single-entry cache.
                for (const auto * beams : {"1", "3"}) {
                    auto left = a;
                    left.options["return_timestamps"] = "false";
                    left.options["num_beams"] = beams;
                    left.options["hotwords_score"] = "9";
                    left.options["hotwords"] = "tense";
                    auto right = left;
                    right.options["hotwords"] = "tens";
                    const auto left_control = offline.run(left);
                    const auto right_control = offline.run(right);
                    test::require(left_control.text_output->text != right_control.text_output->text,
                                  "hotword controls must produce distinct transcripts");
                    auto rows = batch.run_batch({left, right, left});
                    require_eq(rows.size(), size_t(3), "hotword batch result count");
                    same(rows[0], left_control, "hotword A");
                    same(rows[1], right_control, "hotword B");
                    same(rows[2], left_control, "hotword A after B");
                }
            }
            std::cout << "serial.greedy.wall_ms=" << serial_ms << '\n';
            if (!smoke) {
            auto beam_first = execute({2,3}, "beam");
            auto beam_repeat = execute({2,3}, "beam_repeat");
            same(beam_repeat[0], beam_first[0], "beam batch repeat C");
            same(beam_repeat[1], beam_first[1], "beam batch repeat D");
            execute({0,4,5}, "ragged");
            execute({0,2}, "mixed_beams");
            auto resampled = a;
            const auto mono48 = audio::convert_interleaved_audio_to_mono_linear_resampled(
                a.audio_input->samples, a.audio_input->sample_rate, 1, 48000);
            resampled.audio_input = runtime::AudioBuffer{48000, 2, {}};
            for (auto value : mono48) { resampled.audio_input->samples.push_back(value); resampled.audio_input->samples.push_back(value); }
            const auto resampled_control = offline.run(resampled);
            const auto mixed_rates = batch.run_batch({a, resampled});
            valid(mixed_rates[1], resampled);
            same(mixed_rates[1], resampled_control, "48 kHz stereo source clock");
            }
            auto single = batch.run_batch({a}); same(single.front(), controls[0], "batch singleton follows existing path");
            auto after = offline.run(a); same(after, controls[0], "batch does not pollute single graph");
            size_t callbacks = 0;
            auto invalid = a; invalid.options["language"] = "invalid";
            bool rejected = false;
            try { batch.run_batch({a, invalid}, [&](size_t, runtime::TaskResult) { ++callbacks; }); }
            catch (const std::exception &) { rejected = true; }
            require_eq(rejected, true, "invalid row rejected"); require_eq(callbacks, size_t{0}, "invalid batch produced partial results");
            auto recovered = execute({0,1}, "after_error"); same(recovered[0], first[0], "batch recovered after rejection");
            session.reset();
            auto align_session = model->create_task_session({runtime::VoiceTaskKind::Alignment, runtime::RunMode::Offline}, options);
            auto aa = a, ab = b;
            aa.text_input = controls[0].text_output; ab.text_input = controls[1].text_output;
            aa.options["language"] = "en"; ab.options["language"] = "en";
            align_session->prepare(runtime::build_preparation_request(aa));
            auto & align_single = dynamic_cast<runtime::IOfflineVoiceTaskSession &>(*align_session);
            const auto align_a = align_single.run(aa), align_b = align_single.run(ab);
            auto aligned = dynamic_cast<runtime::IBatchedOfflineVoiceTaskSession &>(*align_session).run_batch({aa,ab});
            same(aligned[0], align_a, "forced alignment A"); same(aligned[1], align_b, "forced alignment B");
            std::cout << "batch.lifecycle_passed=true\n";
        }
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started));
    } catch (const std::exception & error) { std::cerr << error.what() << '\n'; return 1; }
}
