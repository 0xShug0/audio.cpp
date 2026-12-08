#include "app/cli/args.h"
#include "engine/models/cohere_asr2/model.h"
#include "engine/framework/audio/wav_reader.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/debug/trace.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <iomanip>
#include <stdexcept>

int main(int argc, char ** argv) {
    try {
        using namespace engine;
        using namespace engine::models::cohere_asr2;
        const auto started = std::chrono::steady_clock::now();
        debug::configure_logging({true, std::nullopt});
        const auto model_path = minitts::cli::find_arg(argc, argv, "--model").value();
        const auto wav = audio::read_wav_f32(std::filesystem::path(minitts::cli::find_arg(argc, argv, "--audio").value()));
        if (wav.channels != 1 || wav.sample_rate != 16000) throw std::runtime_error("Reference input must be mono 16 kHz");
        core::ExecutionContext execution({minitts::cli::parse_backend(minitts::cli::find_arg(argc, argv, "--backend").value_or("cuda")), 0, 8});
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
