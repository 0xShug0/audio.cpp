#include "app/cli/args.h"
#include "engine/models/cohere_asr2/model.h"
#include "engine/framework/audio/wav_reader.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/debug/trace.h"
#include "engine/framework/runtime/errors.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <iomanip>
#include <stdexcept>
#include <utility>

int main(int argc, char ** argv) {
    try {
        using namespace engine;
        using namespace engine::models::cohere_asr2;
        const auto started = std::chrono::steady_clock::now();
        debug::configure_logging({true, std::nullopt});
        const auto model_path = minitts::cli::find_arg(argc, argv, "--model").value();
        const auto wav = audio::read_wav_f32(std::filesystem::path(minitts::cli::find_arg(argc, argv, "--audio").value()));
        if (minitts::cli::has_arg(argc, argv, "--check-vad-final-tail")) {
            runtime::ModelLoadRequest load;
            load.model_path = model_path;
            load.family_hint = "cohere_asr2";
            auto model = make_cohere_asr2_loader()->load(load);
            runtime::SessionOptions options;
            options.backend.type = minitts::cli::parse_backend(minitts::cli::find_arg(argc, argv, "--backend").value_or("cuda"));
            options.backend.threads = 8;
            runtime::TaskRequest request;
            request.audio_input = runtime::AudioBuffer{wav.sample_rate, wav.channels, wav.samples};
            request.options = {{"language", "en"}, {"audio_chunk_mode", "vad"}, {"return_timestamps", "true"}};
            auto offline = model->create_task_session({runtime::VoiceTaskKind::Asr, runtime::RunMode::Offline}, options);
            offline->prepare(runtime::build_preparation_request(request));
            const auto control = dynamic_cast<runtime::IOfflineVoiceTaskSession &>(*offline).run(request);
            auto session = model->create_task_session({runtime::VoiceTaskKind::Asr, runtime::RunMode::Streaming}, options);
            session->prepare(runtime::build_preparation_request(request));
            auto & stream = dynamic_cast<runtime::IStreamingVoiceTaskSession &>(*session);
            stream.start_stream(request);
            stream.process_audio_chunk({wav.sample_rate, wav.channels, 0, wav.samples});
            const auto result = stream.finalize();
            if (control.word_timestamps.empty() || result.word_timestamps.empty())
                throw std::runtime_error("VAD final-tail test requires speech with aligned words");
            for (const auto & word : result.word_timestamps)
                if (word.span.start_sample < 0 || word.span.end_sample < word.span.start_sample ||
                    word.span.end_sample > static_cast<int64_t>(wav.samples.size() / wav.channels))
                    throw std::runtime_error("VAD final-tail timestamps exceed the source clock");
            std::cout << "stream.vad_final_tail.sample_rate=" << wav.sample_rate
                << " samples=" << wav.samples.size() / wav.channels
                << " words=" << result.word_timestamps.size() << '\n';
            debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started));
            return 0;
        }
        if (wav.channels != 1 || wav.sample_rate != 16000) throw std::runtime_error("Reference input must be mono 16 kHz");
        core::ExecutionContext execution({minitts::cli::parse_backend(minitts::cli::find_arg(argc, argv, "--backend").value_or("cuda")), 0, 8});
        if (minitts::cli::has_arg(argc, argv, "--check-stream-tail")) {
            runtime::ModelLoadRequest load;
            load.model_path = model_path;
            load.family_hint = "cohere_asr2";
            auto model = make_cohere_asr2_loader()->load(load);
            runtime::SessionOptions options;
            options.backend.type = minitts::cli::parse_backend(minitts::cli::find_arg(argc, argv, "--backend").value_or("cuda"));
            options.backend.threads = 8;
            auto session = model->create_task_session({runtime::VoiceTaskKind::Asr, runtime::RunMode::Streaming}, options);
            auto & stream = dynamic_cast<runtime::IStreamingVoiceTaskSession &>(*session);
            runtime::TaskRequest request;
            request.options = {{"language", "en"}, {"audio_chunk_mode", "auto"},
                {"audio_chunk_duration_sec", "0.04"}, {"max_tokens", "1"}};
            // 45 ms failed wholly at finalization; 75 ms failed after an earlier window.
            // 40/50 ms bound that interval. Fixed mode is the unchanged control.
            const std::pair<int, const char *> cases[] = {
                {40, "auto"}, {45, "auto"}, {50, "auto"}, {75, "auto"}, {45, "fixed"}, {15, "fixed"}};
            for (const auto & [ms, mode] : cases) {
                request.options["audio_chunk_mode"] = mode;
                session->prepare(runtime::build_preparation_request(request));
                stream.start_stream(request);
                bool rejected = false;
                try {
                    const size_t total = static_cast<size_t>(ms * 16);
                    if (wav.samples.size() < total) throw std::runtime_error("Tail test requires at least 75 ms of input");
                    for (size_t pos = 0; pos < total; pos += 320) {
                        const auto end = std::min(total, pos + 320);
                        stream.process_audio_chunk({16000, 1, static_cast<int64_t>(pos),
                            std::vector<float>(wav.samples.begin() + pos, wav.samples.begin() + end)});
                    }
                    stream.finalize();
                } catch (const std::runtime_error & error) {
                    if (ms != 15 || std::string(error.what()) != "Cohere live ASR requires at least 20 ms of audio") throw;
                    rejected = true;
                }
                if ((ms == 15) != rejected) throw std::runtime_error("Tail test accepted an undersized recording");
                std::cout << "stream.tail_ms=" << ms << " mode=" << request.options["audio_chunk_mode"]
                    << " rejected=" << rejected << '\n';
            }
            debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started));
            return 0;
        }
        if (minitts::cli::has_arg(argc, argv, "--check-provisional-streaming")) {
            runtime::ModelLoadRequest load;
            load.model_path = model_path;
            auto model = make_cohere_asr2_loader()->load(load);
            runtime::SessionOptions options;
            options.backend.type = minitts::cli::parse_backend(minitts::cli::find_arg(argc, argv, "--backend").value_or("cuda"));
            options.backend.threads = 8;
            auto session = model->create_task_session({runtime::VoiceTaskKind::Asr, runtime::RunMode::Streaming}, options);
            auto & stream = dynamic_cast<runtime::IStreamingVoiceTaskSession &>(*session);
            runtime::TaskRequest request;
            request.options = {{"language", "en"}, {"audio_chunk_mode", "fixed"},
                {"audio_chunk_duration_sec", "4"}, {"return_timestamps", "true"}};
            std::vector<float> a(wav.samples.begin(), wav.samples.begin() + std::min<size_t>(wav.samples.size(), 201920));
            if (a.size() < 144000) throw std::runtime_error("Provisional checks require at least nine seconds of speech");
            int rate = 16000, channels = 1;
            size_t snapshots = 0, snapshot_nonempty = 0;
            std::vector<int64_t> snapshot_ends;
            std::string committed;
            const auto replay = [&](const std::vector<float> & samples, const std::string & interval, bool callback, size_t packet) {
                request.audio_input = runtime::AudioBuffer{rate, channels, {}};
                request.options.erase("streaming_partial_interval_sec");
                if (!interval.empty()) request.options["streaming_partial_interval_sec"] = interval;
                session->prepare(runtime::build_preparation_request(request));
                snapshots = snapshot_nonempty = 0; snapshot_ends.clear(); committed.clear();
                size_t supplied = 0;
                const auto receive = [&](const runtime::StreamEvent & event) {
                    if (event.partial_text) committed += event.partial_text->text;
                    if (event.partial_text_snapshot) {
                        ++snapshots;
                        snapshot_nonempty += !event.partial_text_snapshot->text.empty();
                        snapshot_ends.push_back(static_cast<int64_t>(supplied / channels));
                        if (event.partial_text_snapshot->text.rfind(committed, 0) != 0)
                            throw std::runtime_error("Hypothesis revised committed text");
                        if (!event.word_timestamps.empty() && !event.partial_text)
                            throw std::runtime_error("Provisional-only event exposed word timestamps");
                    }
                };
                stream.set_stream_event_sink(callback ? runtime::StreamEventCallback(receive) : runtime::StreamEventCallback{});
                stream.start_stream(request);
                for (size_t pos = 0; pos < samples.size(); pos += packet) {
                    supplied = std::min(samples.size(), pos + packet);
                    auto event = stream.process_audio_chunk({rate, channels, static_cast<int64_t>(pos / channels),
                        std::vector<float>(samples.begin() + pos, samples.begin() + supplied)});
                    if (!callback) receive(event);
                }
                const auto result = stream.finalize();
                if (callback && committed != result.text_output->text)
                    throw std::runtime_error("Committed events differ from final output");
                return result;
            };
            const auto compare = [&](const runtime::TaskResult & x, const runtime::TaskResult & y) {
                if (x.text_output->text != y.text_output->text || x.word_timestamps.size() != y.word_timestamps.size())
                    throw std::runtime_error("Provisional decoding changed final text or word count");
                for (size_t i = 0; i < x.word_timestamps.size(); ++i) {
                    const auto & p = x.word_timestamps[i]; const auto & q = y.word_timestamps[i];
                    if (p.word != q.word || p.span.start_sample != q.span.start_sample || p.span.end_sample != q.span.end_sample)
                        throw std::runtime_error("Provisional decoding changed final word timestamps");
                }
            };
            const auto original = replay(a, "", true, 317);
            if (snapshots) throw std::runtime_error("Default path emitted a provisional snapshot");
            compare(original, replay(a, "0", true, 317));
            if (snapshots) throw std::runtime_error("Explicit zero emitted a provisional snapshot");
            compare(original, replay(a, "0.5", true, 317));
            if (snapshots < 10 || snapshot_ends.front() < 8000 || snapshot_ends.front() >= 8317)
                throw std::runtime_error("Provisional cadence is absent or uses future source samples");
            for (size_t i = 0; i < snapshot_ends.size(); ++i)
                if (snapshot_ends[i] < static_cast<int64_t>(i + 1) * 8000 || snapshot_ends[i] >= static_cast<int64_t>(i + 1) * 8000 + 317)
                    throw std::runtime_error("Irregular packet cadence drifted");
            auto b = a; std::rotate(b.begin(), b.begin() + b.size() / 3, b.end());
            if (replay(b, "0.5", true, 320).text_output->text == original.text_output->text)
                throw std::runtime_error("Changed audio reused stale text");
            compare(original, replay(a, "0", true, 317));
            compare(original, replay(a, "0.5", false, 59200));
            if (!snapshots) throw std::runtime_error("Returned-event path lost provisional snapshots");
            request.options["num_beams"] = "2";
            const auto beam = replay(a, "0", true, 5003);
            compare(beam, replay(a, "0.5", true, 5003));
            request.options.erase("num_beams");
            rate = 48000; channels = 2;
            std::vector<float> stereo; stereo.reserve(a.size() * 6);
            for (float value : a) for (int i = 0; i < 6; ++i) stereo.push_back(value);
            const auto source_clock = replay(stereo, "0", true, 1894);
            compare(source_clock, replay(stereo, "0.5", true, 1894));
            if (snapshot_ends.empty() || snapshot_ends.front() < 24000 || snapshot_ends.front() >= 24947)
                throw std::runtime_error("Stereo partial cadence used the wrong sample clock");
            rate = 16000; channels = 1;
            request.options["return_timestamps"] = "false";
            request.options["audio_chunk_duration_sec"] = "7";
            auto long_audio = wav.samples;
            while (long_audio.size() < 40 * 16000)
                long_audio.insert(long_audio.end(), wav.samples.begin(), wav.samples.end());
            const auto long_reference = replay(long_audio, "0", true, 1600);
            compare(long_reference, replay(long_audio, "2", true, 1600));
            if (snapshots < 20) throw std::runtime_error("Long stream stopped publishing snapshots");
            for (const auto * interval : {"-1", "0.001", "6", "nan"}) {
                bool rejected = false;
                try { replay(a, interval, true, 317); }
                catch (const runtime::InvalidRequestError &) { rejected = true; }
                if (!rejected) throw std::runtime_error("Invalid provisional interval was not a request error");
            }
            request.audio_input = runtime::AudioBuffer{1, 1, {}};
            request.options["streaming_partial_interval_sec"] = "0.02";
            session->prepare(runtime::build_preparation_request(request));
            stream.start_stream(request);
            bool sub_sample_rejected = false;
            try { stream.process_audio_chunk({1, 1, 0, {0.0f}}); }
            catch (const runtime::InvalidRequestError &) { sub_sample_rejected = true; }
            if (!sub_sample_rejected) throw std::runtime_error("Sub-sample provisional interval was accepted");
            request.options["audio_chunk_duration_sec"] = "4";
            request.options["return_timestamps"] = "true";
            compare(original, replay(a, "0", true, 317));
            if (snapshots) throw std::runtime_error("Rejected request leaked provisional state");
            std::cout << "provisional.cadence_reuse_beam_timestamps_returned_stereo_long=pass\n";
            debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started));
            return 0;
        }
        if (minitts::cli::has_arg(argc, argv, "--check-streaming")) {
            runtime::ModelLoadRequest load;
            load.model_path = model_path;
            load.family_hint = "cohere_asr2";
            auto model = make_cohere_asr2_loader()->load(load);
            runtime::SessionOptions options;
            options.backend.type = minitts::cli::parse_backend(minitts::cli::find_arg(argc, argv, "--backend").value_or("cuda"));
            options.backend.threads = 8;
            auto offline = model->create_task_session({runtime::VoiceTaskKind::Asr, runtime::RunMode::Offline}, options);
            auto live = model->create_task_session({runtime::VoiceTaskKind::Asr, runtime::RunMode::Streaming}, options);
            runtime::TaskRequest request;
            request.options = {{"language", "en"}, {"audio_chunk_mode", "fixed"},
                {"audio_chunk_duration_sec", "6"}, {"return_timestamps", "true"}};
            request.audio_input = runtime::AudioBuffer{16000, 1, wav.samples};
            offline->prepare(runtime::build_preparation_request(request));
            auto reference = dynamic_cast<runtime::IOfflineVoiceTaskSession &>(*offline).run(request);
            auto & stream = dynamic_cast<runtime::IStreamingVoiceTaskSession &>(*live);
            const auto compare = [&](const runtime::TaskResult & actual) {
                if (actual.text_output->text != reference.text_output->text || actual.word_timestamps.size() != reference.word_timestamps.size())
                    throw std::runtime_error("Streaming text or word count differs from offline fixed windows");
                for (size_t i = 0; i < actual.word_timestamps.size(); ++i) {
                    const auto & a = actual.word_timestamps[i];
                    const auto & b = reference.word_timestamps[i];
                    if (a.word != b.word || a.span.start_sample != b.span.start_sample || a.span.end_sample != b.span.end_sample)
                        throw std::runtime_error("Streaming word sequence or timestamp differs from offline");
                }
            };
            const auto replay = [&](const std::vector<float> & samples, size_t packet, bool callback) {
                live->prepare(runtime::build_preparation_request(request));
                std::string deltas;
                size_t events = 0, early = 0;
                const auto receive = [&](const runtime::StreamEvent & event) {
                    if (event.partial_text) { deltas += event.partial_text->text; ++events; }
                };
                stream.set_stream_event_sink(callback ? runtime::StreamEventCallback(receive) : runtime::StreamEventCallback{});
                stream.start_stream(request);
                for (size_t pos = 0; pos < samples.size(); pos += packet) {
                    const auto end = std::min(samples.size(), pos + packet);
                    auto event = stream.process_audio_chunk({16000, 1, static_cast<int64_t>(pos),
                        std::vector<float>(samples.begin() + pos, samples.begin() + end)});
                    if (!callback) receive(event);
                    early = events;
                }
                const auto result = stream.finalize();
                // Finalization delivers final-window events through the registered sink.
                if (callback && deltas != result.text_output->text)
                    throw std::runtime_error("Streaming deltas do not reconstruct the final transcript");
                if (samples.size() > 6 * 16000 + 320 && early == 0) throw std::runtime_error("No transcript was emitted before end of input");
                std::cout << "stream.events=" << events << " early=" << early << '\n';
                return result;
            };
            compare(replay(wav.samples, 317, true));
            auto other = wav.samples;
            std::rotate(other.begin(), other.begin() + other.size() / 2, other.end());
            if (replay(other, 16000, true).text_output->text == reference.text_output->text)
                throw std::runtime_error("Same-shape changed audio reused stale transcription");
            compare(replay(wav.samples, wav.samples.size(), false));
            request.options["audio_chunk_mode"] = "auto";
            request.options["num_beams"] = "2";
            request.options["return_timestamps"] = "false";
            const auto quiet = replay(wav.samples, 5003, true);
            if (quiet.text_output->text.empty() || !quiet.word_timestamps.empty())
                throw std::runtime_error("Quiet-window beam stream returned no text or unwanted timestamps");
            request.options = {{"language", "en"}, {"audio_chunk_mode", "fixed"},
                {"audio_chunk_duration_sec", "6"}, {"return_timestamps", "true"}};
            auto tail = wav.samples;
            tail.resize(6 * 16000 + 160);
            request.audio_input->samples = tail;
            reference = dynamic_cast<runtime::IOfflineVoiceTaskSession &>(*offline).run(request);
            compare(replay(tail, 317, true));
            // Stereo 48 kHz packets retain the source clock, not the model's 16 kHz clock.
            request.audio_input = runtime::AudioBuffer{48000, 2, {}};
            for (float value : tail) for (int i = 0; i < 6; ++i) request.audio_input->samples.push_back(value);
            reference = dynamic_cast<runtime::IOfflineVoiceTaskSession &>(*offline).run(request);
            live->prepare(runtime::build_preparation_request(request));
            stream.set_stream_event_sink({});
            stream.start_stream(request);
            stream.process_audio_chunk({48000, 2, 0, request.audio_input->samples});
            compare(stream.finalize());
            std::cout << "stream.lifecycle_offline_parity_beam_quiet_tail_source_clock=pass\n";
            debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started));
            return 0;
        }
        const auto a = load_assets(model_path);
        const auto w = load_weights(*a, execution);
        Pipeline pipeline(*a, *w, execution);
        if (const auto beam_reference = minitts::cli::find_arg(argc, argv, "--beam-reference")) {
            const auto expected = io::json::parse_file(*beam_reference).as_array().front();
            const auto & ids = expected.require("tokens").as_array().front().as_array();
            const auto & prefix = expected.require("prompt").as_array().front().as_array();
            std::vector<int32_t> prompt, target;
            for (const auto & id : prefix) prompt.push_back(static_cast<int32_t>(id.as_i64()));
            for (size_t i = prompt.size(); i < ids.size(); ++i) {
                if (ids[i].as_i64() == a->config.eos) break;
                target.push_back(static_cast<int32_t>(ids[i].as_i64()));
            }
            const auto beams = minitts::cli::find_arg(argc, argv, "--num-beams").value_or("4");
            const auto max_tokens = minitts::cli::find_arg(argc, argv, "--max-tokens").value_or("512");
            const auto penalty = minitts::cli::find_arg(argc, argv, "--length-penalty").value_or("1");
            const auto started = std::chrono::steady_clock::now();
            const auto actual = pipeline.transcribe(wav.samples, prompt, std::stoll(max_tokens), nullptr, std::stoll(beams), std::stof(penalty));
            debug::timing_log_scalar("cohere_asr2.beam.first_ms", debug::elapsed_ms(started));
            if (actual != target) {
                std::cout << "expected=" << a->tokenizer->decode_ids(target) << "\nactual=" << a->tokenizer->decode_ids(actual) << '\n';
                throw std::runtime_error("Beam token sequence differs from official Python");
            }
            if (minitts::cli::has_arg(argc, argv, "--check-repeat")) {
                const auto repeat_start = std::chrono::steady_clock::now();
                const auto repeated = pipeline.transcribe(wav.samples, prompt, std::stoll(max_tokens), nullptr, std::stoll(beams), std::stof(penalty));
                debug::timing_log_scalar("cohere_asr2.beam.repeat_ms", debug::elapsed_ms(repeat_start));
                if (repeated != actual) throw std::runtime_error("Consecutive beam requests changed token IDs");
                std::cout << "beam.consecutive_tokens_identical=" << actual.size() << '\n';
            }
            if (minitts::cli::has_arg(argc, argv, "--check-kv")) {
                auto sequence = prompt;
                sequence.insert(sequence.end(), target.begin(), target.begin() + std::min<size_t>(12, target.size()));
                if (sequence.size() < prompt.size() + 4) throw std::runtime_error("Beam KV check needs at least four text tokens");
                std::vector<std::vector<int32_t>> batch(4, sequence);
                for (size_t row = 1; row < batch.size(); ++row)
                    batch[row][prompt.size() + 1] = target[(row + 1) % target.size()];
                const std::vector<int32_t> parents{1, 1, 3, 0};
                const auto logits = pipeline.evaluate(wav.samples, batch, parents);
                const size_t vocab = static_cast<size_t>(a->config.vocab_size);
                for (size_t row = 0; row < batch.size(); ++row) {
                    auto selected = batch[static_cast<size_t>(parents[row])];
                    selected.back() = batch[row].back();
                    const auto reference = pipeline.evaluate(wav.samples, selected);
                    double dot = 0, xx = 0, yy = 0;
                    for (size_t id = 0; id < vocab; ++id) {
                        const double x = logits[row * vocab + id], y = reference[(selected.size() - 1) * vocab + id];
                        dot += x * y; xx += x * x; yy += y * y;
                    }
                    const double cosine = dot / std::sqrt(xx * yy);
                    std::cout << std::setprecision(12) << "beam.kv.row=" << row << " cosine=" << cosine << '\n';
                    if (!std::isfinite(cosine) || cosine < 0.99999) throw std::runtime_error("Batched beam parent selection disagrees with full teacher forcing");
                }
            }
            if (minitts::cli::has_arg(argc, argv, "--check-reuse")) {
                auto other = audio::read_wav_f32(std::filesystem::path(minitts::cli::find_arg(argc, argv, "--other-audio").value()));
                if (other.sample_rate != 16000 || other.channels != 1 || other.samples.size() < wav.samples.size())
                    throw std::runtime_error("Other recording must be mono 16 kHz and at least as long as the reference");
                other.samples.resize(wav.samples.size() - 160);
                if (pipeline.transcribe(other.samples, prompt, std::stoll(max_tokens), nullptr, std::stoll(beams), std::stof(penalty)) == actual)
                    throw std::runtime_error("Beam search retained stale same-shape audio");
                if (pipeline.transcribe(wav.samples, prompt, std::stoll(max_tokens), nullptr, std::stoll(beams), std::stof(penalty)) != actual)
                    throw std::runtime_error("Reused beam graph depends on earlier same-shape audio");
                // Switch beam count before returning to the original graph.
                pipeline.transcribe(wav.samples, prompt, std::stoll(max_tokens), nullptr, 2, std::stof(penalty));
                AlignmentLogits alignment;
                const auto repeat_start = std::chrono::steady_clock::now();
                const auto restored = pipeline.transcribe(wav.samples, prompt, std::stoll(max_tokens), &alignment, std::stoll(beams), std::stof(penalty));
                debug::timing_log_scalar("cohere_asr2.beam.with_alignment_ms", debug::elapsed_ms(repeat_start));
                if (restored != actual || alignment.ctc.empty() || alignment.boundaries.empty())
                    throw std::runtime_error("Beam output changed after reuse or enabling timestamps");
                AlignmentProcessor processor(*a);
                const auto words = processor.align(a->tokenizer->decode_ids(actual), "en", {alignment});
                if (words.words.empty() || !words.unaligned.empty() || !words.error.empty())
                    throw std::runtime_error("Selected beam could not be timestamped");
            }
            std::cout << "beam.tokens_match=" << actual.size() << '\n';
            debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started));
            return 0;
        }
        if (minitts::cli::has_arg(argc, argv, "--check-hotwords")) {
            const auto started = std::chrono::steady_clock::now();
            const auto prompt = a->prompt(minitts::cli::find_arg(argc, argv, "--language").value_or("en"), "verbatim");
            const auto max_tokens = std::stoll(minitts::cli::find_arg(argc, argv, "--max-tokens").value_or("512"));
            runtime::TaskRequest request;
            request.options["hotwords"] = minitts::cli::find_arg(argc, argv, "--hotwords").value_or("Tailscale,GGUF");
            request.options["hotwords_score"] = minitts::cli::find_arg(argc, argv, "--hotwords-score").value_or("3");
            const auto policy = a->hotwords->prepare(request);
            if (!policy) throw std::runtime_error("No usable hotwords for reference test");
            request.options["hotwords_score"] = "0";
            const auto disabled = a->hotwords->prepare(request);
            const auto baseline = pipeline.transcribe(wav.samples, prompt, max_tokens);
            if (pipeline.transcribe(wav.samples, prompt, max_tokens, nullptr, 1, 1.0f, disabled.get()) != baseline)
                throw std::runtime_error("Disabled hotwords changed greedy token IDs");
            const auto greedy = pipeline.transcribe(wav.samples, prompt, max_tokens, nullptr, 1, 1.0f, policy.get());
            const auto beam = pipeline.transcribe(wav.samples, prompt, max_tokens, nullptr, 4, 1.0f, policy.get());
            const auto greedy_text = a->tokenizer->decode_ids(greedy);
            const auto beam_text = a->tokenizer->decode_ids(beam);
            std::cout << "hotwords.baseline=\"" << a->tokenizer->decode_ids(baseline) << "\"\n"
                      << "hotwords.greedy=\"" << greedy_text << "\"\n"
                      << "hotwords.beam=\"" << beam_text << "\"\n";
            if (const auto expect = minitts::cli::find_arg(argc, argv, "--hotwords-expect")) {
                if (greedy_text.find(*expect) == std::string::npos || beam_text.find(*expect) == std::string::npos)
                    throw std::runtime_error("Biased decoding did not produce the expected hotword text: " + *expect);
            }
            if (minitts::cli::has_arg(argc, argv, "--check-hotword-control")) {
                const auto other = audio::read_wav_f32(std::filesystem::path(minitts::cli::find_arg(argc, argv, "--other-audio").value()));
                if (other.sample_rate != 16000 || other.channels != 1)
                    throw std::runtime_error("Hotword control audio must be mono 16 kHz");
                const auto control_baseline = pipeline.transcribe(other.samples, prompt, max_tokens);
                if (pipeline.transcribe(other.samples, prompt, max_tokens, nullptr, 1, 1.0f, policy.get()) != control_baseline ||
                    pipeline.transcribe(other.samples, prompt, max_tokens, nullptr, 4, 1.0f, policy.get()) !=
                        pipeline.transcribe(other.samples, prompt, max_tokens, nullptr, 4, 1.0f, nullptr))
                    throw std::runtime_error("Hotwords changed a recording that contains none of its terms");
                std::cout << "hotwords.control_unchanged=\"" << a->tokenizer->decode_ids(control_baseline) << "\"\n";
            }
            debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started));
            return 0;
        }
        if (const auto alignment_reference = minitts::cli::find_arg(argc, argv, "--alignment-reference")) {
            const auto ref = assets::open_tensor_source(*alignment_reference);
            const auto mask = ref->require_f32("attention_mask");
            AlignmentLogits reference;
            reference.mel_frames = static_cast<int64_t>(std::count(mask.begin(), mask.end(), 1.0f));
            reference.ctc = ref->require_f32("ctc_logits");
            reference.ctc.resize(static_cast<size_t>((reference.mel_frames + 7) / 8 * a->config.alignment_vocab_size));
            reference.boundaries = ref->require_f32("boundary_logits");
            reference.boundaries.resize(static_cast<size_t>(reference.mel_frames * 2));
            const auto actual = pipeline.alignment_logits(wav.samples);
            for (const auto & pair : {std::make_pair(&actual.ctc, &reference.ctc), std::make_pair(&actual.boundaries, &reference.boundaries)}) {
                if (pair.first->size() != pair.second->size()) throw std::runtime_error("Alignment logits shape mismatch");
                double dot = 0, aa = 0, bb = 0, max_error = 0;
                for (size_t i = 0; i < pair.first->size(); ++i) {
                    const double x = (*pair.first)[i], y = (*pair.second)[i];
                    if (!std::isfinite(x)) throw std::runtime_error("Non-finite alignment logits");
                    dot += x * y; aa += x * x; bb += y * y;
                    max_error = std::max(max_error, std::abs(x - y));
                }
                const double cosine = dot / std::sqrt(aa * bb);
                std::cout << std::setprecision(12) << (pair.first == &actual.ctc ? "alignment.ctc" : "alignment.boundary")
                    << ".cosine=" << cosine << " max_error=" << max_error << '\n';
                if (!std::isfinite(cosine) || cosine < 0.99) throw std::runtime_error("Alignment head disagrees with official reference");
            }
            AlignmentProcessor processor(*a);
            const auto expected = io::json::parse_file(minitts::cli::find_arg(argc, argv, "--alignment-expected").value());
            const auto & record = expected.as_array().front();
            const auto text = record.require("text").as_array().front().as_string();
            const auto & expected_words = record.require("alignment").as_array().front().require("chunks").as_array();
            for (const auto * logits : {static_cast<const AlignmentLogits *>(&reference), &actual}) {
                const auto aligned = processor.align(text, minitts::cli::find_arg(argc, argv, "--language").value_or("en"), {*logits});
                if (!aligned.error.empty() || !aligned.unaligned.empty() || aligned.words.size() != expected_words.size())
                    throw std::runtime_error("Alignment word count/error differs from official reference: " + aligned.error);
                int64_t maximum = 0;
                for (size_t i = 0; i < aligned.words.size(); ++i) {
                    if (aligned.words[i].word != expected_words[i].require("text").as_string())
                        throw std::runtime_error("Alignment word text differs from official reference");
                    const auto & times = expected_words[i].require("timestamp").as_array();
                    maximum = std::max<int64_t>(maximum, std::abs(aligned.words[i].span.start_sample - std::llround(times[0].as_number() * 16000)));
                    maximum = std::max<int64_t>(maximum, std::abs(aligned.words[i].span.end_sample - std::llround(times[1].as_number() * 16000)));
                }
                std::cout << "alignment." << (logits == &reference ? "reference_logits" : "native_logits") << ".max_time_error_ms=" << maximum / 16.0 << '\n';
                if (maximum > (logits == &reference ? 0 : 1280)) throw std::runtime_error("Word timestamps differ from official reference");
            }
            auto other = audio::read_wav_f32(std::filesystem::path(minitts::cli::find_arg(argc, argv, "--other-audio").value()));
            if (other.sample_rate != 16000 || other.channels != 1 || other.samples.size() < wav.samples.size())
                throw std::runtime_error("Other recording must be mono 16 kHz and at least as long as the reference");
            // Same encoder bucket with changed content AND valid-frame count.
            other.samples.resize(wav.samples.size() - 160);
            const auto changed = pipeline.alignment_logits(other.samples);
            if (changed.boundaries == actual.boundaries) throw std::runtime_error("Alignment retained stale input");
            const auto restored = pipeline.alignment_logits(wav.samples);
            if (restored.ctc != actual.ctc || restored.boundaries != actual.boundaries)
                throw std::runtime_error("Alignment logits depend on request history");
            debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started));
            return 0;
        }
        const auto ref = assets::open_tensor_source(minitts::cli::find_arg(argc, argv, "--reference").value());
        const auto ids_f32 = ref->require_f32("decoder_tokens");
        std::vector<int32_t> tokens;
        for (auto id : ids_f32) tokens.push_back(static_cast<int32_t>(id));
        const auto expected = ref->require_f32("logits");
        const auto actual = pipeline.evaluate(wav.samples, tokens);
        if (actual.size() != expected.size()) throw std::runtime_error("Teacher-forced logits shape mismatch");
        double dot = 0, aa = 0, bb = 0, max_error = 0;
        for (size_t i = 0; i < actual.size(); ++i) {
            if (!std::isfinite(actual[i])) throw std::runtime_error("Non-finite teacher-forced logits");
            dot += static_cast<double>(actual[i]) * expected[i];
            aa += static_cast<double>(actual[i]) * actual[i];
            bb += static_cast<double>(expected[i]) * expected[i];
            max_error = std::max(max_error, std::abs(static_cast<double>(actual[i]) - expected[i]));
        }
        const double cosine = dot / std::sqrt(aa * bb);
        size_t matching = 0;
        const size_t vocab = static_cast<size_t>(a->config.vocab_size);
        for (size_t row = 0; row < tokens.size(); ++row) {
            const auto x = actual.begin() + row * vocab, y = expected.begin() + row * vocab;
            matching += std::max_element(x, x + vocab) - x == std::max_element(y, y + vocab) - y;
        }
        std::cout << std::setprecision(12) << "teacher_forced.logits_cosine=" << cosine << " max_error=" << max_error
            << " argmax_matching=" << matching << "/" << tokens.size() << '\n';
        if (!std::isfinite(cosine) || cosine < 0.99) throw std::runtime_error("Teacher-forced decoder disagrees with Python reference");
        if (pipeline.evaluate(wav.samples, tokens) != actual)
            throw std::runtime_error("Repeated teacher-forced request changed logits");
        // Another real recording at the same length exercises refreshed graph
        // inputs and KV independently of tensor-shape changes.
        auto other = audio::read_wav_f32(std::filesystem::path(minitts::cli::find_arg(argc, argv, "--other-audio").value()));
        if (other.channels != 1 || other.sample_rate != 16000 || other.samples.size() < wav.samples.size())
            throw std::runtime_error("Other recording must be mono 16 kHz and at least as long as the reference");
        other.samples.resize(wav.samples.size());
        if (pipeline.evaluate(other.samples, tokens) == actual)
            throw std::runtime_error("Changed same-size audio retained stale encoder output");
        const auto repeat = pipeline.evaluate(wav.samples, tokens);
        if (actual != repeat) throw std::runtime_error("Teacher-forced logits depend on prior same-size audio");
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started));
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
