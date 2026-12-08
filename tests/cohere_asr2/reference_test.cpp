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
