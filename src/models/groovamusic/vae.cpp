#include "engine/models/groovamusic/vae.h"

#include <algorithm>
#include <numeric>

namespace engine::models::groovamusic {

MsVaeDecoder::MsVaeDecoder(core::ExecutionContext & execution, const assets::TensorSource & source,
                           const std::string & prefix, modules::BigVganVocoderConfig config)
    : store_(execution.backend(), execution.backend_type(), "bigvgan_vae", 2 << 20),
      weights_(modules::load_direct_bigvgan_from_tensor_source(store_, source, prefix, config,
                                                               modules::BigVganActivationLayout::InterleavedPairs)),
      graph_(execution, {"bigvgan_vae.decode", 32 << 20, 32768}) {
    if (std::accumulate(config.upsample_rates.begin(), config.upsample_rates.end(), int64_t{1},
                        std::multiplies<int64_t>()) != config.hop_size)
        throw std::invalid_argument("Invalid BigVGAN VAE hop size");
    store_.upload();
}

void MsVaeDecoder::prepare(int64_t frames) {
    if (input_ && input_->ne[1] == frames)
        return;
    if (input_) {
        graph_.reset();
        input_ = output_ = nullptr;
    }
    auto * ctx = graph_.build_context().ggml;
    auto * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, weights_.config.num_mels, frames);
    ggml_set_input(input);
    auto * channels = ggml_cont(ctx, ggml_transpose(ctx, input));
    modules::BigVganGraphOptions options;
    options.activation_layout = modules::BigVganActivationLayout::InterleavedPairs;
    options.use_depthwise_transpose_module = true;
    options.lower_padded_conv_transpose_as_crop = true;
    auto * pcm = modules::build_bigvgan_graph(ctx, graph_.execution().backend_type(), weights_, channels, options);
    if (pcm->ne[0] != frames * weights_.config.hop_size || pcm->ne[1] != 2)
        throw std::runtime_error("BigVGAN VAE output shape mismatch");
    auto * output = ggml_cont(ctx, ggml_transpose(ctx, pcm));
    ggml_set_output(output);
    ggml_build_forward_expand(graph_.graph(), output);
    graph_.allocate();
    input_ = input;
    output_ = output;
}

runtime::AudioBuffer MsVaeDecoder::decode(const runtime::StreamingAudioWindow<float> & window) {
    prepare(window.frames());
    ggml_backend_tensor_set(input_, window.data, 0, ggml_nbytes(input_));
    graph_.compute();
    const size_t stride = 2 * weights_.config.hop_size;
    runtime::AudioBuffer audio{static_cast<int>(weights_.config.sampling_rate), 2, {}};
    audio.samples.resize(window.new_frames * stride);
    ggml_backend_tensor_get(output_, audio.samples.data(), window.left_frames * stride * sizeof(float),
                            audio.samples.size() * sizeof(float));
    return audio;
}
} // namespace engine::models::groovamusic
