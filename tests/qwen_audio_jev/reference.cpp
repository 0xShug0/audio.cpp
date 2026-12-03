#include "app/cli/args.h"
#include "engine/models/qwen_audio_jev/assets.h"
#include "engine/models/qwen_audio_jev/pipeline.h"
#include "engine/framework/audio/conversion.h"
#include "engine/framework/audio/dsp.h"
#include "engine/framework/debug/trace.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>

int main(int argc, char ** argv) {
    try {
        using namespace engine;
        const auto model = minitts::cli::find_arg(argc, argv, "--model").value();
        const auto reference = minitts::cli::find_arg(argc, argv, "--reference").value();
        const auto backend = minitts::cli::find_arg(argc, argv, "--backend").value_or("cuda");
        const auto log = minitts::cli::find_arg(argc, argv, "--log").value();
        const auto weight_type = minitts::cli::find_arg(argc, argv, "--weight-type").value_or("native");
        if (weight_type != "native" && weight_type != "f32") {
            throw std::runtime_error("Reference comparison supports native or f32 weights");
        }
        debug::configure_logging({true, log});
        const auto assets = models::qwen_audio_jev::load_assets(model);
        const auto fixture = assets::open_tensor_source(reference);
        const auto raw_tokens = fixture->require_tensor_data("tokens");
        const auto raw_begins = fixture->require_tensor_data("begins");
        if (raw_tokens.metadata.dtype != "I64" || raw_begins.metadata.dtype != "I64") {
            throw std::runtime_error("Reference token IDs and span starts must be I64");
        }
        std::vector<int32_t> tokens;
        for (size_t offset = 0; offset < raw_tokens.bytes.size(); offset += sizeof(int64_t)) {
            int64_t token;
            std::memcpy(&token, raw_tokens.bytes.data() + offset, sizeof(token));
            tokens.push_back(static_cast<int32_t>(token));
        }
        std::vector<models::qwen_audio_jev::AudioSpan> spans;
        for (size_t offset = 0; offset < raw_begins.bytes.size(); offset += sizeof(int64_t)) {
            int64_t begin;
            std::memcpy(&begin, raw_begins.bytes.data() + offset, sizeof(begin));
            spans.push_back({begin, fixture->require_f32("features." + std::to_string(spans.size()))});
        }
        if (minitts::cli::has_arg(argc, argv, "--frontend-only")) {
            const auto audio_path = minitts::cli::find_arg(argc, argv, "--audio").value();
            const auto waveform = audio::read_wav_f32_as_mono_linear_resampled(audio_path, 16000);
            const auto mel = audio::WhisperLogMelExtractor({16000, 400, 160, 128, audio::STFTFamily::PeriodicF32}).compute(waveform, 8);
            const auto & expected = spans.front().features;
            if (mel.values.size() != expected.size()) throw std::runtime_error("Frontend shape differs from upstream");
            double dot = 0.0, a2 = 0.0, b2 = 0.0, maximum = 0.0;
            for (int64_t frame = 0; frame < mel.frames; ++frame) {
                for (int64_t bin = 0; bin < mel.mel_bins; ++bin) {
                    const auto a = static_cast<double>(mel.values[static_cast<size_t>(bin * mel.frames + frame)]);
                    const auto b = static_cast<double>(expected[static_cast<size_t>(frame * mel.mel_bins + bin)]);
                    dot += a * b;
                    a2 += a * a;
                    b2 += b * b;
                    maximum = std::max(maximum, std::abs(a - b));
                }
            }
            const auto cosine = dot / std::sqrt(a2 * b2);
            std::cout << "frontend cosine=" << cosine << " max_abs=" << maximum << '\n';
            return cosine >= 0.99999 && maximum <= 0.001 ? 0 : 1;
        }
        core::ExecutionContext execution({minitts::cli::parse_backend(backend), 0, 8});
        if (minitts::cli::has_arg(argc, argv, "--encoder-only")) {
            const auto embeddings = fixture->require_f32("embeddings");
            models::qwen_audio_jev::AudioEncoder encoder(*assets->resources.open_tensor_source("weights"),
                assets->config.audio, execution,
                weight_type == "f32" ? assets::TensorStorageType::F32 : assets::TensorStorageType::Native);
            double dot = 0.0, a2 = 0.0, b2 = 0.0, maximum = 0.0;
            const auto width = assets->config.text.hidden_size;
            for (const auto & span : spans) {
                const auto actual = encoder.encode(span.features,
                    static_cast<int64_t>(span.features.size()) / assets->config.audio.mel_bins);
                for (size_t i = 0; i < actual.size(); ++i) {
                    const auto a = static_cast<double>(actual[i]);
                    const auto b = static_cast<double>(embeddings.at(static_cast<size_t>(span.begin * width) + i));
                    dot += a * b;
                    a2 += a * a;
                    b2 += b * b;
                    maximum = std::max(maximum, std::abs(a - b));
                }
            }
            const auto cosine = dot / std::sqrt(a2 * b2);
            std::cout << "encoder cosine=" << cosine << " max_abs=" << maximum << '\n';
            return cosine >= 0.99999 && maximum <= 0.1 ? 0 : 1;
        }
        if (minitts::cli::has_arg(argc, argv, "--backbone-only")) {
            const auto embeddings = fixture->require_f32("embeddings");
            const auto expected = fixture->require_f32("decision_state");
            modules::Qwen35DecoderRuntime backbone(assets->resources.open_tensor_source("weights"),
                assets->config.text, execution, 128U << 20, 8U << 20,
                weight_type == "f32" ? assets::TensorStorageType::F32 : assets::TensorStorageType::Native);
            const auto output = backbone.forward_embeddings(embeddings, static_cast<int64_t>(tokens.size()));
            const int64_t width = assets->config.text.hidden_size;
            std::vector<float> full, cached;
            if (fixture->has_tensor("streaming")) {
                const auto prefix_size = spans.front().begin;
                auto decode = backbone.create_decode_session(2048);
                decode->prefill_embeddings(std::vector<float>(embeddings.begin(), embeddings.begin() + prefix_size * width), prefix_size);
                for (const auto & span : spans) {
                    const auto offset = span.begin * width;
                    decode->run_embedding_step(std::vector<float>(embeddings.begin() + offset, embeddings.begin() + offset + width));
                    const auto hidden = decode->run_embedding_step(std::vector<float>(
                        embeddings.begin() + offset + width, embeddings.begin() + offset + width * 2));
                    cached.insert(cached.end(), hidden.begin(), hidden.end());
                    full.insert(full.end(), output.hidden.begin() + offset + width, output.hidden.begin() + offset + width * 2);
                }
            } else {
                full.assign(output.hidden.end() - width, output.hidden.end());
            }
            bool matches = true;
            for (const auto & named : {std::make_pair("full", &full), std::make_pair("cached", &cached)}) {
                if (named.second->empty()) continue;
                if (named.second->size() != expected.size()) throw std::runtime_error("Backbone state size differs");
                double dot = 0.0, a2 = 0.0, b2 = 0.0, maximum = 0.0;
                for (size_t i = 0; i < expected.size(); ++i) {
                    const auto a = static_cast<double>((*named.second)[i]);
                    const auto b = static_cast<double>(expected[i]);
                    dot += a * b;
                    a2 += a * a;
                    b2 += b * b;
                    maximum = std::max(maximum, std::abs(a - b));
                }
                const auto cosine = dot / std::sqrt(a2 * b2);
                std::cout << named.first << " cosine=" << cosine << " max_abs=" << maximum << '\n';
                matches = matches && cosine >= 0.99999;
            }
            return matches ? 0 : 1;
        }
        models::qwen_audio_jev::Pipeline pipeline(assets->resources.open_tensor_source("weights"),
            assets->config, execution, weight_type == "f32" ? assets::TensorStorageType::F32 : assets::TensorStorageType::Native);
        models::qwen_audio_jev::DecisionLogits result;
        std::vector<float> noul;
        if (fixture->has_tensor("streaming")) {
            const auto begin = static_cast<size_t>(spans.front().begin);
            pipeline.start_stream(std::vector<int32_t>(tokens.begin(), tokens.begin() + static_cast<ptrdiff_t>(begin)),
                tokens.at(begin + 1));
            for (const auto & span : spans) {
                const auto step = pipeline.stream_chunk(span.features);
                result.choice.insert(result.choice.end(), step.choice.begin(), step.choice.end());
                noul.push_back(step.noul);
                result.score.insert(result.score.end(), step.score.begin(), step.score.end());
            }
        } else {
            const auto first = pipeline.decide(tokens, spans);
            result = pipeline.decide(tokens, spans);
            if (first.choice != result.choice || first.noul != result.noul || first.score != result.score) {
                throw std::runtime_error("Repeated identical request changed decision logits");
            }
            noul.push_back(result.noul);
        }
        bool matches = true;
        const auto compare = [&](const char * name, const std::vector<float> & actual) {
            const auto expected = fixture->require_f32(name);
            if (expected.size() != actual.size()) throw std::runtime_error("Decision head size mismatch");
            double dot = 0.0, a2 = 0.0, b2 = 0.0, maximum = 0.0;
            for (size_t i = 0; i < actual.size(); ++i) {
                if (!std::isfinite(actual[i])) throw std::runtime_error("Non-finite decision logit");
                dot += static_cast<double>(actual[i]) * expected[i];
                a2 += static_cast<double>(actual[i]) * actual[i];
                b2 += static_cast<double>(expected[i]) * expected[i];
                maximum = std::max(maximum, std::abs(static_cast<double>(actual[i]) - expected[i]));
            }
            const double cosine = dot / std::sqrt(a2 * b2);
            std::cout << name << " cosine=" << cosine << " max_abs=" << maximum << '\n';
            // BF16 weights are evaluated with F32 activations in native modules.
            // Require both directional agreement and bounded absolute drift.
            matches = matches && cosine >= 0.99999 && maximum <= 0.1;
        };
        compare("choice", result.choice);
        compare("noul", noul);
        compare("score", result.score);
        return matches ? 0 : 1;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
