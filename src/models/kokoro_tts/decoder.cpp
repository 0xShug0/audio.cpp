#include "engine/models/kokoro_tts/decoder.h"
#include "cpu_kernels.h"

#include "engine/models/kokoro_tts/assets.h"
#include "engine/models/kokoro_tts/rknn_generator.h"
#ifdef ENGINE_HAVE_NEON
#include "engine/models/kokoro_tts/neon_generator.h"
#endif

#include "engine/framework/core/backend.h"
#include "engine/framework/debug/profiler.h"

#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <memory>
#include <string>
#include <stdexcept>
#include <vector>

namespace kokoro_ggml {

namespace {

namespace modules = engine::modules;

using engine::debug::measure_ms;

// The predictor's decoder latent as one row-major [rows][cols] block, read out of the
// predictor's graph tensor when it keeps one.
std::vector<float> read_decoder_x(const PredictorOutputs & predictor) {
    if (predictor.decoder_x_tensor == nullptr) {
        return predictor.decoder_x;
    }
    std::vector<float> values(
        static_cast<size_t>(std::max(int64_t{0}, predictor.decoder_x_rows) *
                            std::max(int64_t{0}, predictor.decoder_x_cols)),
        0.0f);
    const size_t elements = std::min(
        values.size(), static_cast<size_t>(ggml_nelements(predictor.decoder_x_tensor)));
    ggml_backend_tensor_get(
        predictor.decoder_x_tensor, values.data(), 0, elements * sizeof(float));
    return values;
}

} // namespace

struct KokoroIstftNetDecoderRuntime::Impl {
    std::shared_ptr<const KokoroWeights> weights;
    int n_threads = 1;
    modules::StyleTts2GeneratorRuntime generator;
#ifdef ENGINE_HAVE_NEON
    std::unique_ptr<KokoroNeonGenerator> neon_generator;
#endif
    // Selected by `kokoro_tts.exec_plan.generator`: the generator stage runs on
    // the NPU, so the ggml generator graph is never prepared.
    std::unique_ptr<engine::models::kokoro_tts::KokoroTtsRknnGenerator> rknn_generator;
    // Set by exec_plan.generator.params.gain: the ggml generator graph stays prepared to
    // render one full-length CPU decode per utterance, whose loudness corrects each NPU
    // window (see KokoroTtsRknnGenerator::run's `reference`).
    bool rknn_generator_gain = false;

    Impl(
        std::shared_ptr<const KokoroWeights> weights_in,
        const engine::core::ExecutionContext & execution,
        const std::string & rknn_generator_path = {},
        int64_t rknn_generator_overlap = 0,
        bool rknn_generator_gain_in = false,
        bool use_neon_generator = false)
        : weights(std::move(weights_in)),
          n_threads(std::max(1, execution.config().threads)),
          generator(execution, *weights, {
              "kokoro", modules::StyleTts2GeneratorConfig::Normalization::ExplicitMoments,
              cpu_detail::kokoro_adain_cpu, cpu_detail::kokoro_snake_cpu,
              cpu_detail::kokoro_im2col_rows<KokoroWeights::Conv1d>, false,
              modules::StyleTts2GeneratorConfig::InitialPhase::Zero,
              modules::StyleTts2GeneratorConfig::Synthesis::Exp}),
          rknn_generator_gain(rknn_generator_gain_in) {
        if (use_neon_generator) {
#ifdef ENGINE_HAVE_NEON
            if (!execution.uses_host_graph_plan()) throw std::runtime_error("Kokoro NEON generator requires CPU");
            neon_generator = std::make_unique<KokoroNeonGenerator>(weights->decoder.generator, int(weights->style_dim));
#else
            throw std::runtime_error("Kokoro NEON generator requires ENGINE_ENABLE_NEON=ON");
#endif
        }
        if (!rknn_generator_path.empty()) {
            const auto & gen = weights->decoder.generator;
            int64_t per_frame = gen.gen_istft_hop_size;
            for (const auto & up : gen.ups) {
                per_frame *= up.config.stride;
            }
            rknn_generator = std::make_unique<engine::models::kokoro_tts::KokoroTtsRknnGenerator>(
                rknn_generator_path,
                int64_t{512},
                (gen.gen_istft_n_fft / 2 + 1) * 2,
                per_frame,
                rknn_generator_overlap);
        }
    }

};

KokoroIstftNetDecoderRuntime::KokoroIstftNetDecoderRuntime(
    std::shared_ptr<const KokoroWeights> weights,
    const engine::core::ExecutionContext & execution,
    const std::string & rknn_generator_path,
    int64_t rknn_generator_overlap,
    bool rknn_generator_gain,
    bool neon_generator)
    : impl_(std::make_unique<Impl>(
          std::move(weights), execution,
          rknn_generator_path,
          rknn_generator_overlap,
          rknn_generator_gain, neon_generator)) {}

KokoroIstftNetDecoderRuntime::~KokoroIstftNetDecoderRuntime() = default;

std::vector<float> KokoroIstftNetDecoderRuntime::decode(
    const PredictorOutputs & predictor,
    const std::vector<float> & ref_s, uint64_t seed) {
    bool external = impl_->rknn_generator != nullptr;
#ifdef ENGINE_HAVE_NEON
    external = external || impl_->neon_generator;
#endif
    if (!external) return impl_->generator.decode(predictor, ref_s, seed);

    predictor.validate();
    if (static_cast<int64_t>(ref_s.size()) != 256) {
        throw std::runtime_error("Kokoro decoder requires ref_s with 256 elements");
    }

    // Only gain correction needs a full-length GGML reference alongside RKNN.
    if (impl_->rknn_generator_gain)
        impl_->generator.prepare(predictor.decoder_x_cols);
    const std::vector<float> style_decoder(ref_s.begin(), ref_s.begin() + 128);
    const modules::StyleTts2Conditioning * conditioning = nullptr;
    const double conditioning_ms = measure_ms([&]() {
        conditioning = &impl_->generator.condition(predictor.f0_curve, seed);
    });

    std::vector<float> generator_output;
    int64_t generator_output_cols = 0;
    const double generator_ms = measure_ms([&]() {
#ifdef ENGINE_HAVE_NEON
        if (impl_->neon_generator) {
            const int64_t bins = impl_->weights->decoder.generator.gen_istft_n_fft / 2 + 1;
            generator_output = impl_->neon_generator->run(read_decoder_x(predictor), int(predictor.decoder_x_cols),
                conditioning->features, int(conditioning->feature_cols), style_decoder, impl_->n_threads).values;
            generator_output_cols = static_cast<int64_t>(generator_output.size()) / bins / 2;
            return;
        }
#endif
        const std::vector<float> decoder_x = read_decoder_x(predictor);
        // The conditioning is measured in spectrogram columns (60 per latent frame plus
        // the reflect pad); the generator window is measured in latent frames.
        const int64_t columns_per_frame = impl_->rknn_generator->columns_per_frame();
        const int64_t latent_frames = (conditioning->feature_cols - 1) / columns_per_frame;
        // The gain knob's reference: one full-length CPU decode, whose per-window
        // loudness the NPU windows are corrected toward.
        std::vector<float> full_out;
        if (impl_->rknn_generator_gain) {
            full_out = impl_->generator.generate_spectrum(predictor, *conditioning, style_decoder);
        }
        generator_output = impl_->rknn_generator->run(
            decoder_x.data(),
            predictor.decoder_x_cols,
            conditioning->features.data(),
            conditioning->feature_cols,
            style_decoder.data(),
            latent_frames,
            impl_->rknn_generator_gain ? full_out.data() : nullptr);
        generator_output_cols = latent_frames * columns_per_frame + 1;
    });
    const int64_t generated_frames = generator_output_cols;
    std::vector<float> waveform;
    const double istft_ms = measure_ms([&]() {
        waveform = impl_->generator.synthesize(generator_output, generated_frames, conditioning->feature_cols);
    });
    engine::debug::timing_log_scalar("kokoro.decoder.conditioning_ms", conditioning_ms);
    engine::debug::timing_log_scalar("kokoro.decoder.generator_ms", generator_ms);
    engine::debug::timing_log_scalar("kokoro.decoder.istft_ms", istft_ms);

    return waveform;
}

}  // namespace kokoro_ggml
