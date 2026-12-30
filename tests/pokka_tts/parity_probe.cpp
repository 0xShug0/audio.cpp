// Stage-parity probe for Pokka TTS.
//
// Loads a converted GGUF and runs the pipeline stages on inputs taken from a
// reference run (tests/pokka_tts/reference.py), writing raw little-endian
// arrays for tests/pokka_tts/compare.py:
//   <prefix>.tokens.i32       frontend token ids for --text (--tokens-only stops here)
//   <prefix>.tokens.txt       one line of token ids per line of --text-file
//   <prefix>.eos.f32          per-frame EOS logits      (with --noise-file: reference noise)
//   <prefix>.latents.f32      denormalized latents      [frames, latent_dim]
//   <prefix>.wav.f32          waveform
//   <prefix>.vocos_spec.f32   Vocos head output for --latents-file
//   <prefix>.vocos_wav.f32    Vocos waveform for --latents-file
// Without --noise-file the seeded upstream frame noise is used, so the
// waveform can be compared with the upstream runtime's output directly.
//
// The traced run drives FlowLm::step() here, so noise overrides and per-frame
// values stay out of the production Pipeline. --repeat times Pipeline::synthesize().

#include "engine/community_models/pokka_tts/noise.h"
#include "engine/community_models/pokka_tts/pipeline.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/debug/profiler.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

template <typename T>
std::vector<T> read_raw(const std::string & path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot read " + path);
    const auto bytes = static_cast<size_t>(in.tellg());
    std::vector<T> values(bytes / sizeof(T));
    in.seekg(0);
    in.read(reinterpret_cast<char *>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(T)));
    return values;
}

template <typename T>
void write_raw(const std::string & path, const std::vector<T> & values) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path);
    out.write(reinterpret_cast<const char *>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(T)));
}

double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

}  // namespace

int main(int argc, char ** argv) {
    namespace pokka = engine::community_models::pokka_tts;
    try {
        engine::core::BackendConfig config;
        config.type = engine::core::BackendType::Cpu;
        config.threads = 8;
        std::string model_path, out_prefix = "pokka_parity", text, text_file, tokens_file, noise_file, latents_file;
        std::string voice_id = "en-us-f", variety, weight_type = "native";
        uint32_t seed = 470;
        float temperature = 0.25F;
        int repeats = 0;
        bool tokens_only = false;
        for (int i = 1; i < argc; ++i) {
            const std::string flag = argv[i];
            auto value = [&]() -> std::string {
                if (++i >= argc) throw std::runtime_error("Missing argument for " + flag);
                return argv[i];
            };
            if (flag == "--model") model_path = value();
            else if (flag == "--text") text = value();
            else if (flag == "--text-file") text_file = value();
            else if (flag == "--variety") variety = value();
            else if (flag == "--tokens-file") tokens_file = value();
            else if (flag == "--noise-file") noise_file = value();
            else if (flag == "--latents-file") latents_file = value();
            else if (flag == "--voice-id") voice_id = value();
            else if (flag == "--seed") seed = static_cast<uint32_t>(std::stoul(value()));
            else if (flag == "--temperature") temperature = std::stof(value());
            else if (flag == "--weight-type") weight_type = value();
            else if (flag == "--repeat") repeats = std::stoi(value());
            else if (flag == "--tokens-only") tokens_only = true;
            else if (flag == "--backend") {
                const std::string backend = value();
                if (backend == "cuda") config.type = engine::core::BackendType::Cuda;
                else if (backend == "vulkan") config.type = engine::core::BackendType::Vulkan;
                else if (backend != "cpu") throw std::runtime_error("Unknown backend");
            } else if (flag == "--threads") config.threads = std::stoi(value());
            else if (flag == "--out-prefix") out_prefix = value();
            else if (flag == "--log") engine::debug::configure_logging({true, value()});
            else throw std::runtime_error("Unknown argument: " + flag);
        }
        if (model_path.empty()) throw std::runtime_error("--model is required");

        const auto load_start = std::chrono::steady_clock::now();
        engine::core::ExecutionContext execution(config);
        const auto assets = pokka::load_pokka_assets(model_path);
        pokka::Pipeline pipeline(assets, execution, engine::assets::parse_tensor_storage_type(weight_type));
        std::cout << "load_s=" << seconds_since(load_start) << '\n';

        if (!text_file.empty()) {
            // One sentence per line in, one line of token ids per sentence out.
            std::ifstream in(text_file);
            std::ofstream out(out_prefix + ".tokens.txt");
            if (!in || !out) throw std::runtime_error("cannot open --text-file or its output");
            for (std::string line; std::getline(in, line);) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                const auto ids = pipeline.frontend().encode(pipeline.frontend().normalize(line), variety);
                for (size_t k = 0; k < ids.size(); ++k) out << (k ? " " : "") << ids[k];
                out << '\n';
            }
            if (tokens_only) return 0;
        }
        if (!text.empty()) {
            const auto normalized = pipeline.frontend().normalize(text);
            write_raw(out_prefix + ".tokens.i32", pipeline.frontend().encode(normalized, variety));
            std::cout << "normalized=" << normalized << '\n';
            if (tokens_only) return 0;
        }
        if (!latents_file.empty()) {
            const auto latents = read_raw<float>(latents_file);
            const auto wav = pipeline.vocoder().decode(latents);
            write_raw(out_prefix + ".vocos_wav.f32", wav);
            write_raw(out_prefix + ".vocos_spec.f32", pipeline.vocoder().last_spectrum());
            std::cout << "vocos_samples=" << wav.size() << '\n';
        }
        if (!tokens_file.empty() || !text.empty()) {
            const auto tokens = tokens_file.empty() ? read_raw<int32_t>(out_prefix + ".tokens.i32")
                                                    : read_raw<int32_t>(tokens_file);
            const auto prepare_start = std::chrono::steady_clock::now();
            const auto voice = pipeline.flow_lm().prepare_voice(assets->voice_latents(voice_id));
            std::cout << "prepare_voice_s=" << seconds_since(prepare_start) << " voice_rows=" << voice.rows << '\n';
            pokka::GenerationOptions options;
            options.temperature = temperature;
            options.max_frames = 300;

            // Traced run: reference noise from --noise-file, else the seeded frame noise.
            const auto latent_dim = static_cast<size_t>(assets->arch.latent_dim);
            std::vector<float> noise_override;
            if (!noise_file.empty()) noise_override = read_raw<float>(noise_file);
            pokka::FrameNoise rng(seed);
            const float std_dev = std::sqrt(std::max(temperature, 0.0F));
            std::vector<float> noise(latent_dim), eos, latents;
            auto & flow = pipeline.flow_lm();
            flow.prefill(tokens, voice, options.max_frames);
            pokka::EosRule rule(options);
            for (int64_t frame = 0; frame < options.max_frames && !rule.done(frame); ++frame) {
                if (noise_override.empty()) {
                    rng.fill(noise.data(), noise.size(), std_dev);
                } else {
                    const auto offset = static_cast<size_t>(frame) * latent_dim;
                    if (offset + latent_dim > noise_override.size()) break;
                    std::copy_n(noise_override.begin() + static_cast<std::ptrdiff_t>(offset), latent_dim, noise.begin());
                }
                const float * previous = frame == 0 ? nullptr : latents.data() + static_cast<size_t>(frame - 1) * latent_dim;
                const auto step = flow.step(previous, noise);
                latents.insert(latents.end(), step.latent.begin(), step.latent.end());
                eos.push_back(step.eos_logit);
                rule.observe(frame, step.eos_logit);
            }
            pipeline.denormalize(latents);
            const auto wav = pipeline.vocoder().decode(latents);
            std::cout << "frames=" << eos.size() << " eos_frame=" << rule.trigger().value_or(-1)
                      << " samples=" << wav.size() << '\n';
            write_raw(out_prefix + ".eos.f32", eos);
            write_raw(out_prefix + ".latents.f32", latents);
            write_raw(out_prefix + ".wav.f32", wav);

            // Production path timing. With seeded noise it must reproduce the traced waveform.
            for (int repeat = 0; repeat < repeats; ++repeat) {
                const auto start = std::chrono::steady_clock::now();
                const auto audio = pipeline.synthesize(tokens, voice, options, seed);
                const double elapsed = seconds_since(start);
                const double audio_s = static_cast<double>(audio.size()) / static_cast<double>(assets->vocos.sample_rate);
                std::cout << "repeat=" << repeat << " samples=" << audio.size() << " synth_s=" << elapsed
                          << " rtf=" << elapsed / audio_s << " graph_rebuilds=" << flow.graph_rebuilds();
                if (noise_override.empty()) {
                    float max_abs = audio.size() == wav.size() ? 0.0F : std::numeric_limits<float>::infinity();
                    for (size_t i = 0; i < audio.size() && i < wav.size(); ++i)
                        max_abs = std::max(max_abs, std::fabs(audio[i] - wav[i]));
                    std::cout << " vs_traced_max_abs=" << max_abs;
                }
                const auto memory = engine::core::query_backend_memory(config);
                if (memory.available) std::cout << " device_used_mib=" << memory.used_bytes / (1024 * 1024);
                std::cout << '\n';
            }
        }
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
