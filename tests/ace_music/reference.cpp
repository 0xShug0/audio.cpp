#include "app/cli/args.h"
#include "engine/models/ace_music/assets.h"
#include "engine/models/ace_music/decoder.h"
#include "engine/models/ace_music/denoiser.h"
#include "engine/models/ace_music/language_model.h"
#include "engine/models/ace_music/render.h"
#include "engine/framework/debug/profiler.h"

#include <cmath>
#include <algorithm>
#include <iostream>
#include <stdexcept>

using namespace engine;

int main(int argc, char ** argv) {
    const auto started = std::chrono::steady_clock::now();
    try {
        const auto model = minitts::cli::find_arg(argc, argv, "--model").value();
        const auto reference = minitts::cli::find_arg(argc, argv, "--reference").value();
        const auto backend = minitts::cli::find_arg(argc, argv, "--backend").value_or("cuda");
        const auto log_file = minitts::cli::find_arg(argc, argv, "--log-file").value();
        const auto decoder_impl = minitts::cli::find_arg(argc, argv, "--decoder-impl").value_or("ggml");
        const auto component = minitts::cli::find_arg(argc, argv, "--component").value_or("decoder");
        const bool direct_output_conv = minitts::cli::has_arg(argc, argv, "--decoder-direct-output-conv");
        const auto tile_frames = minitts::cli::parse_int_arg(argc, argv, "--decoder-tile-frames", 0);
        if (component != "decoder" && component != "dit" && component != "flow" && component != "language" && component != "lm")
            throw std::invalid_argument("--component must be decoder, dit, flow, language or lm");
        if (decoder_impl != "ggml" && decoder_impl != "cudnn")
            throw std::invalid_argument("--decoder-impl must be ggml or cudnn");
        if (!minitts::cli::has_arg(argc, argv, "--log"))
            throw std::invalid_argument("--log required");
        minitts::cli::require_known_args(argc, argv);
        debug::configure_logging({true, log_file});
        auto model_assets = models::ace_music::load_assets(model);
        if (component == "language") {
            const auto cases = io::json::parse_file(reference);
            for (const auto & item : cases.as_array()) {
                const auto actual = model_assets->lyric_language->resolve(
                    item.require("planned").as_string(), item.require("lyrics").as_string());
                if (actual != item.require("expected").as_string())
                    throw std::runtime_error("ACE Music lyric language differs from Python: " + actual);
            }
            debug::trace_log_scalar("ace_music.reference.language.cases", cases.as_array().size());
            debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started));
            std::cout << "ACE Music language reference passed\n";
            return 0;
        }
        if (component == "lm") {
            core::ExecutionContext execution({minitts::cli::parse_backend(backend), 0, 8});
            models::ace_music::LanguageModel model(execution, model_assets, assets::TensorStorageType::Native);
            const auto first = *model_assets->lm_tokenizer->find_token_id("<|00000|>");
            const auto last = *model_assets->lm_tokenizer->find_token_id("<|32767|>");
            const auto stop = *model_assets->lm_tokenizer->find_token_id("<|endoftext|>");
            const auto end = *model_assets->lm_tokenizer->find_token_id("<|im_end|>");
            const auto offset = std::min({first, stop, end});
            const auto count = std::max({last, stop, end}) - offset + 1;
            const auto tokens = model_assets->lm_tokenizer->encode("<|im_start|>user\nA song. <|im_end|>\n<|im_start|>assistant\n", true);
            std::vector<std::vector<float>> full;
            full.push_back(model.prefill(tokens, 2, tokens.size() + 4));
            for (int i = 0; i < 3; ++i)
                full.push_back(model.step(first + i));
            const auto compare = [&](const std::vector<float> & actual, size_t step) {
                if (actual.size() != static_cast<size_t>(count))
                    throw std::runtime_error("ACE Music LM restricted logit count differs");
                double maximum = 0;
                for (size_t i = 0; i < actual.size(); ++i) {
                    const auto expected = full[step][i + offset];
                    maximum = std::max(maximum, double(std::abs(actual[i] - expected)));
                    if (!std::isfinite(actual[i]) || std::abs(actual[i] - expected) > 2e-5F * (1 + std::abs(expected)))
                        throw std::runtime_error("ACE Music LM restricted logits differ from full projection");
                }
                debug::trace_log_scalar("ace_music.reference.lm.max_abs", maximum);
            };
            compare(model.prefill(tokens, 2, tokens.size() + 4, offset, count), 0);
            for (int i = 0; i < 3; ++i)
                compare(model.step(first + i), i + 1);
            const auto restored = model.prefill(tokens, 2, tokens.size() + 4);
            if (restored != full[0])
                throw std::runtime_error("ACE Music LM full projection changed after restricted reuse");
            auto prompt = tokens;
            prompt.resize(269, first + 45);
            std::vector<std::vector<float>> single{model.prefill(prompt, 2, 512, offset, count)};
            for (int i = 0; i < 3; ++i) single.push_back(model.step(first + i));
            // Teacher-force distinct histories and compare every lane to independent inference.
            auto other = prompt;
            other[other.size() / 2] = first + 11;
            std::vector<std::vector<float>> second{model.prefill(other, 2, 512, offset, count)};
            for (int i = 0; i < 3; ++i) second.push_back(model.step(first + 20 + i));
            auto batch = prompt;
            batch.insert(batch.end(), other.begin(), other.end());
            auto scores = model.prefill(batch, 2, 512, offset, count, 2);
            std::vector<std::vector<float>> history;
            for (int i = 0; i < 4; ++i) {
                if (scores.size() != size_t(2 * count)) throw std::runtime_error("wrong batch size");
                double error = 0, squared = 0, norm = 0;
                for (int j = 0; j < count; ++j) {
                    for (int lane = 0; lane < 2; ++lane) {
                        const auto expected = lane ? second[i][j] : single[i][j];
                        const auto diff = std::abs(scores[lane * count + j] - expected);
                        if (!std::isfinite(diff)) throw std::runtime_error("nonfinite batch logits");
                        error = std::max(error, double(diff)); squared += diff * diff; norm += expected * expected;
                    }
                }
                debug::trace_log_scalar("ace_music.reference.batch.max_abs", error);
                debug::trace_log_scalar("ace_music.reference.batch.relative_l2", std::sqrt(squared/norm));
                history.push_back(scores);
                if (i < 3) scores = model.step({first + i, first + 20 + i});
            }
            std::rotate(batch.begin(), batch.begin() + prompt.size(), batch.end());
            scores = model.prefill(batch, 2, 512, offset, count, 2);
            for (int i = 0; i < 4; ++i) {
                for (int lane = 0; lane < 2; ++lane)
                    if (!std::equal(scores.begin() + lane * count, scores.begin() + (lane + 1) * count,
                                    history[i].begin() + (1 - lane) * count))
                        throw std::runtime_error("ACE Music logits changed when swapping lanes at " + std::to_string(i));
                if (i < 3) scores = model.step({first + 20 + i, first + i});
            }
            std::copy(prompt.begin(), prompt.end(), batch.begin());
            scores = model.prefill(batch, 2, 512, offset, count, 2);
            for (int i = 0; i < 4; ++i) {
                for (int lane = 0; lane < 2; ++lane)
                    if (!std::equal(scores.begin() + lane * count, scores.begin() + (lane + 1) * count, history[i].begin()))
                        throw std::runtime_error("ACE Music lane depends on another song");
                if (i < 3) scores = model.step({first + i, first + i});
            }
            debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started));
            std::cout << "ACE Music LM restricted projection reference passed\n";
            return 0;
        }
        auto fixture = assets::open_tensor_source(reference);
        const auto read = [&](const std::string & name) {
            return fixture->require_f32(name, fixture->require_metadata(name).shape);
        };
        core::ExecutionContext execution({minitts::cli::parse_backend(backend), 0, 8});
        std::vector<float> actual;
        std::vector<float> expected;
        if (component == "decoder") {
            models::ace_music::Decoder decoder(execution, model_assets,
                decoder_impl == "cudnn" ? models::ace_music::DecoderImpl::Cudnn : models::ace_music::DecoderImpl::Ggml,
                tile_frames, direct_output_conv);
            decoder.decode(read("decoder.latent"), 0, [&](const std::vector<float> & piece) {
                actual.insert(actual.end(), piece.begin(), piece.end());
            });
            expected = read("decoder.audio");
        } else {
            models::ace_music::TextConditioning text;
            text.prompt = read("dit.prompt");
            text.lyrics = read("dit.lyric");
            text.prompt_tokens = fixture->require_metadata("dit.prompt").shape[1];
            text.lyric_tokens = fixture->require_metadata("dit.lyric").shape[1];
            const auto integers = [&](const std::string & name) {
                const auto values = read(name);
                return std::vector<int32_t>(values.begin(), values.end());
            };
            models::ace_music::Denoiser denoiser(execution, model_assets, assets::TensorStorageType::Native);
            if (component == "flow") {
                models::ace_music::RenderRequest request;
                request.music_tokens = integers("dit.music");
                actual = models::ace_music::render_latents(denoiser, text, read("dit.source"), request);
                expected = read("dit.latent");
            } else {
                denoiser.prepare(text, integers("dit.music"), read("dit.source"), integers("dit.mask"));
                actual = denoiser.predict(read("dit.value"), read("dit.time").at(0));
                expected = read("dit.velocity");
            }
        }
        if (actual.size() != expected.size())
            throw std::runtime_error("ACE Music reference output dimensions differ");
        double xx = 0, yy = 0, xy = 0, error = 0;
        for (size_t i = 0; i < actual.size(); ++i) {
            if (!std::isfinite(actual[i]))
                throw std::runtime_error("ACE Music reference output is nonfinite");
            xx += double(actual[i]) * actual[i];
            yy += double(expected[i]) * expected[i];
            xy += double(actual[i]) * expected[i];
            error += std::pow(double(actual[i]) - expected[i], 2);
        }
        const auto cosine = xy / std::sqrt(xx * yy);
        debug::trace_log_scalar("ace_music.reference." + component + ".cosine", cosine);
        debug::trace_log_scalar("ace_music.reference." + component + ".snr_db", 10 * std::log10(yy / error));
        if (!std::isfinite(cosine) || cosine < (component == "decoder" ? .9999 : .99))
            throw std::runtime_error("ACE Music " + component + " Python reference comparison failed");
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started));
        std::cout << "ACE Music " << component << " reference passed\n";
        return 0;
    } catch (const std::exception & error) {
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started));
        std::cerr << error.what() << '\n';
        return 1;
    }
}
