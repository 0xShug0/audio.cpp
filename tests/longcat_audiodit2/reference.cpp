#include "app/cli/args.h"
#include "engine/models/longcat_audiodit2/assets.h"
#include "engine/models/longcat_audiodit2/frontend.h"
#include "engine/models/longcat_audiodit2/denoiser.h"
#include "engine/framework/codecs/oobleck_audio_vae_runtime.h"
#include "engine/framework/audio/wav_reader.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/sampling/torch_random.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace engine;
int main(int argc, char **argv) {
    const auto started = std::chrono::steady_clock::now();
    try {
        const auto model = minitts::cli::find_arg(argc, argv, "--model").value();
        const auto reference = minitts::cli::find_arg(argc, argv, "--reference").value();
        const auto text = minitts::cli::find_arg(argc, argv, "--text").value_or("");
        const auto mode = minitts::cli::find_arg(argc, argv, "--mode").value_or("all");
        if (mode != "all" && mode != "frontend" && mode != "dit" && mode != "codec")
            throw std::invalid_argument("--mode must be all, frontend, dit or codec");
        const auto log = minitts::cli::find_arg(argc, argv, "--log-file").value();
        const auto backend = minitts::cli::find_arg(argc, argv, "--backend").value_or("cuda");
        if (!minitts::cli::has_arg(argc, argv, "--log"))
            throw std::invalid_argument("--log required");
        minitts::cli::require_known_args(argc, argv);
        debug::configure_logging({true, log});
        auto fixture = assets::open_tensor_source(reference);
        auto a = models::longcat_audiodit2::load_assets(model);
        core::ExecutionContext execution({minitts::cli::parse_backend(backend), 0, 8});
        const auto get = [&](const std::string &name) {
            return fixture->require_f32(name, fixture->require_metadata(name).shape);
        };
        const auto compare = [&](const std::string &name, const std::vector<float> &x, const std::vector<float> &y,
                                 double threshold) {
            if (x.size() != y.size())
                throw std::runtime_error(name + " shape differs");
            double xx = 0, yy = 0, xy = 0, error = 0;
            for (size_t i = 0; i < x.size(); ++i) {
                xx += double(x[i]) * x[i];
                yy += double(y[i]) * y[i];
                xy += double(x[i]) * y[i];
                error = std::max(error, std::abs(double(x[i]) - y[i]));
            }
            const auto cosine = xy / std::sqrt(xx * yy);
            debug::trace_log_scalar("longcat_audiodit2.reference." + name + ".cosine", cosine);
            debug::trace_log_scalar("longcat_audiodit2.reference." + name + ".max_abs", error);
            if (!std::isfinite(cosine) || cosine < threshold)
                throw std::runtime_error(name + " reference comparison failed");
        };
        if (mode == "all" || mode == "frontend") {
            models::longcat_audiodit2::Frontend frontend(execution, a, assets::TensorStorageType::Native);
            const auto actual = frontend.encode(models::longcat_audiodit2::normalize_text(text));
            compare("text", actual, get("text.0"), .99999);
        }
        if (mode == "all" || mode == "dit") {
            models::longcat_audiodit2::Denoiser denoiser(execution, a, assets::TensorStorageType::Native);
            const auto context = get("text.0"), reference_latent = get("latent_cond.0");
            const auto shape = fixture->require_metadata("x.0").shape;
            denoiser.prepare(context, fixture->require_metadata("text.0").shape[1], reference_latent, shape[1]);
            if (std::all_of(reference_latent.begin(), reference_latent.end(), [](float v) { return v == 0; })) {
                const auto policy = sampling::resolve_torch_cuda_sampling_policy(
                    execution.backend_type(), 0, "longcat_audiodit2.rng", "LongCat reference");
                compare("noise",
                        sampling::generate_torch_cuda_tensor_iterator_randn(static_cast<size_t>(shape[1] * shape[2]),
                                                                            1024, 0, policy),
                        get("x.0"), .999999);
            }
            for (int i = 0; i < 2; ++i) {
                const auto suffix = std::to_string(i);
                compare("velocity." + suffix, denoiser.predict(get("x." + suffix), get("time." + suffix).at(0)),
                        get("velocity." + suffix), .99999);
            }
        }
        if (mode == "all" || mode == "codec") {
            codecs::OobleckAudioVaeRuntime codec(a->weights, execution, a->vae, a->vae_options);
            const auto latent = get("latent");
            const auto shape = fixture->require_metadata("latent").shape;
            std::vector<float> planar(latent.size());
            for (int64_t t = 0; t < shape[1]; ++t)
                for (int64_t c = 0; c < shape[2]; ++c)
                    planar[static_cast<size_t>(c * shape[1] + t)] = latent[static_cast<size_t>(t * shape[2] + c)];
            auto path = std::filesystem::path(reference);
            path.replace_extension(".wav");
            compare("waveform", codec.decode_planar(planar, 1, shape[1]), audio::read_wav_f32(path).samples, .99999);
        }
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started));
        std::cout << "LongCat reference comparison passed\n";
        return 0;
    } catch (const std::exception &e) {
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started));
        std::cerr << e.what() << '\n';
        return 1;
    }
}
